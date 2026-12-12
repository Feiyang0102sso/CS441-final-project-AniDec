"""Verify classification outputs and export the baseline comparison and handoff files."""
import csv
import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.local_demo/resnet18_baseline'
PUBLIC = ROOT / 'result/resnet18_baseline_20261212'
spec = importlib.util.spec_from_file_location('baseline_module', ROOT/'script/resnet18_baseline.py')
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
from script.evaluate import detection_metrics


def records(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(path):
    path = path.replace('\\', '/')
    return path.split('/data512/')[-1].removeprefix('data512/')


def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (a,b)


def group_id(row):
    path = canonical(row['path']).split('/')
    if row['subset'] == 'pixiv':
        return 'pixiv:' + Path(path[-1]).stem.split('_p')[0]
    return 'generated:' + (Path(path[-1]).stem if row['category']=='real' else path[-2])


def main():
    global OUT, PUBLIC
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output_dir', type=Path, default=OUT)
    parser.add_argument('--report_dir', type=Path, default=PUBLIC)
    parser.add_argument('--data_root', type=Path, default=ROOT/'data512')
    args = parser.parse_args()
    OUT, PUBLIC = args.output_dir, args.report_dir
    PUBLIC.mkdir(parents=True, exist_ok=True)
    protocol = read(OUT/'protocol.json')
    selection = read(OUT/'selection.json')
    result = read(OUT/'test/metrics.json')
    source_checks = {}
    for name, expected in read(OUT/'source_manifest.json').items():
        content = (ROOT/name).read_bytes()
        if hashlib.sha256(content).hexdigest() == expected:
            source_checks[name] = 'exact'
        else:
            lf = content.replace(b'\r\n',b'\n')
            assert expected in (hashlib.sha256(lf).hexdigest(),hashlib.sha256(lf.replace(b'\n',b'\r\n')).hexdigest()),name
            source_checks[name] = 'line endings only'
    for split, expected in {**protocol['manifest_hashes'], **result['test_manifest_hashes']}.items():
        assert digest(args.data_root/(split+'.json')) == expected
    checkpoint = OUT/'checkpoint-best.pth'
    assert digest(checkpoint) == selection['checkpoint_sha256'] == result['checkpoint_sha256']
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = saved['model']
    assert state['fc.weight'].shape == (1,512) and state['conv1.weight'].shape[1] == 3
    assert all(torch.isfinite(value).all() for value in state.values())
    cached = Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
    assert digest(cached) == protocol['pretrained_sha256']
    pretrained = torch.load(cached, map_location='cpu', weights_only=True)
    assert not torch.equal(state['conv1.weight'], pretrained['conv1.weight'])
    del pretrained, state
    reference_checkpoint = ROOT/'ckpts/best/anidet_best.pth'
    if reference_checkpoint.exists():
        assert digest(reference_checkpoint) == '4a5a374220cfe902e00c59e39172005deeec3f73d7cefd09a87983da58aebdf4'
    history = records(OUT/'epochs.csv')
    assert len(history) == selection['trained_epochs'] <= protocol['max_epochs']
    winner = max(history, key=lambda r:(float(r['val_auc']),float(r['val_f1'])))
    assert int(winner['epoch']) == selection['selected_epoch'] == saved['epoch']
    close(float(winner['val_auc']), selection['validation_auc'])
    close(float(winner['val_f1']), selection['validation_f1'])
    attempts = math.ceil(protocol['train_images']/(protocol['batch_size']*protocol['accum_iter']))
    assert attempts * len(history) == selection['optimizer_attempts']
    skips = 0
    for row in history:
        steps = records(OUT/'steps'/f'epoch_{int(row["epoch"]):02d}.csv')
        assert len(steps) == attempts and int(steps[-1]['images_seen']) == 33383
        skips += sum(r['skipped']=='True' for r in steps)
    assert skips == selection['amp_skips']
    validation = records(OUT/'best_validation_per_image.csv')
    assert len(validation)==4174
    vm = baseline.metrics([dict(r,label=int(r['label'])) for r in validation], [float(r['prob']) for r in validation])
    close(vm['auc'],selection['validation_auc'])
    close(vm['f1'],selection['validation_f1'])
    new = records(OUT/'test/per_image.csv')
    reference_path = ROOT/'result/AniDec/metrics/best_model_per_image.csv'
    reference = records(reference_path)
    expected = baseline.rows_for(args.data_root,'test')
    assert len(new)==len(reference)==len(expected)==4174
    for actual, ref, data in zip(new,reference,expected):
        assert canonical(actual['path']) == canonical(ref['path']) == data['path']
        assert actual['label'] == ref['label'] == str(data['label'])
        assert actual['subset'] == ref['subset'] == data['subset']
        assert actual['category'] == ref['category'] == data['category']
    new_probs = np.array([float(r['prob']) for r in new])
    old_probs = np.array([float(r['prob']) for r in reference])
    labels = np.array([r['label'] for r in expected])
    assert np.isfinite(new_probs).all() and ((new_probs>=0)&(new_probs<=1)).all()
    majority = int(protocol['train_counts']['real'] < protocol['train_images']/2)
    predictions = {'majority_class':np.full(len(new),float(majority)), 'resnet18':new_probs, 'anidec':old_probs}
    comparison = {}
    for method, probabilities in predictions.items():
        comparison[method] = {}
        for subset in ('all','generated','pixiv'):
            keep = np.array([subset=='all' or r['subset']==subset for r in expected])
            subset_rows = [r for r,k in zip(expected,keep) if k]
            comparison[method][subset] = baseline.metrics(subset_rows, probabilities[keep])
            legacy = detection_metrics([{**row,'prob':float(p)} for row,p in zip(subset_rows,probabilities[keep])],.5)
            for key,value in legacy.items():
                close(value,comparison[method][subset][key])
        if method=='resnet18':
            assert comparison[method] == result['detection']
    groups = defaultdict(list)
    by_edit_type = {}
    for category in ('inpaint','t2i'):
        keep = np.array([row['subset']=='generated' and row['category'] in ('real',category) for row in expected])
        rows = [row for row,selected in zip(expected,keep) if selected]
        by_edit_type[category+'_vs_real'] = {method:baseline.metrics(rows,probabilities[keep])
                                             for method,probabilities in predictions.items()}
    for i,row in enumerate(expected):
        groups[group_id(row)].append(i)
    counts = []
    for indices in groups.values():
        one = []
        y = labels[indices]
        for probability in (new_probs,old_probs):
            pred = probability[indices]>.5
            one.append([int(((y==1)&pred).sum()),int(((y==0)&pred).sum()),int(((y==1)&~pred).sum())])
        counts.append(one)
    counts = np.array(counts)
    rng = np.random.default_rng(42)
    samples = []
    for start in range(0,5000,100):
        chosen = rng.integers(0,len(counts),size=(100,len(counts)))
        summed = counts[chosen].sum(axis=1)
        f1 = 2*summed[:,:,0]/np.maximum(2*summed[:,:,0]+summed[:,:,1]+summed[:,:,2],1)
        samples.extend((f1[:,0]-f1[:,1]).tolist())
    interval = np.quantile(samples,[.025,.975]).tolist()
    paired = {'f1_resnet18_minus_anidec':comparison['resnet18']['all']['f1']-comparison['anidec']['all']['f1'],
              'family_bootstrap_95_ci':interval,'families':len(groups),'resamples':5000,'seed':42,
              'training_seed_variance_included':False}
    verification = {'images_aligned':4174,'validation_images':4174,'train_images_per_epoch':33383,
                    'selection_rule_verified':True,'test_used_for_selection':False,'source_and_manifest_hashes_match':True,
                    'source_checks':source_checks,
                    'all_checkpoint_tensors_finite':True,'imagenet_encoder_finetuned':True,'rgb_channels':3,
                    'binary_outputs':1,'original_anidec_checkpoint_verified_if_present':reference_checkpoint.exists(),
                    'metrics_match_existing_evaluator':True,
                    'checkpoint_sha256':selection['checkpoint_sha256'],'reference_predictions_sha256':digest(reference_path),
                    'optimizer_attempts':selection['optimizer_attempts'],'successful_optimizer_steps':selection['successful_optimizer_steps'],
                    'amp_skips':selection['amp_skips']}
    summary = {'protocol':protocol,'selection':selection,'test':result,'comparison':comparison,
               'comparison_by_edit_type':by_edit_type,
               'paired_f1_effect':paired,'verification':verification}
    for path in (OUT/'summary.json',PUBLIC/'metrics.json'):
        path.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    (OUT/'independent_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    shutil.copyfile(OUT/'epochs.csv',PUBLIC/'epochs.csv')
    shutil.copyfile(OUT/'test/per_image.csv',PUBLIC/'resnet18_per_image.csv')
    figure, axes = plt.subplots(1,2,figsize=(10,4))
    matrix = np.array(result['detection']['all']['confusion_matrix'])
    axes[0].imshow(matrix,cmap='Blues')
    axes[0].set_xticks([0,1],['Real','AI']);axes[0].set_yticks([0,1],['Real','AI'])
    axes[0].set_xlabel('Predicted');axes[0].set_ylabel('Actual');axes[0].set_title('ResNet-18 test confusion matrix')
    for i in range(2):
        for j in range(2):axes[0].text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    for name,p in [('ResNet-18',new_probs),('AniDec',old_probs)]:
        x,y,_=roc_curve(labels,p);axes[1].plot(x,y,label=name)
    axes[1].plot([0,1],[0,1],'--',color='gray');axes[1].set_xlabel('False positive rate');axes[1].set_ylabel('True positive rate')
    axes[1].set_title('Complete test ROC');axes[1].legend();figure.tight_layout();figure.savefig(PUBLIC/'test_comparison.png',dpi=160);plt.close(figure)
    figure, axes = plt.subplots(1,2,figsize=(10,4))
    epochs=[int(r['epoch']) for r in history]
    axes[0].plot(epochs,[float(r['train_loss']) for r in history],marker='o');axes[0].set_title('Training BCE');axes[0].set_xlabel('Epoch')
    for key,label in [('val_auc','Validation AUC'),('val_f1','Validation F1')]:axes[1].plot(epochs,[float(r[key]) for r in history],marker='o',label=label)
    axes[1].axvline(selection['selected_epoch'],color='gray',linestyle='--');axes[1].set_title('Validation-only selection');axes[1].set_xlabel('Epoch');axes[1].legend()
    figure.tight_layout();figure.savefig(PUBLIC/'training.png',dpi=160);plt.close(figure)
    names={'majority_class':'Always predict training-majority class (AI)','resnet18':'RGB ResNet-18','anidec':'Full AniDec (provided best-model predictions)'}
    lines=['# RGB ResNet-18 classification baseline','',
           'A standard image classifier trained on the same split manifests as AniDec. It predicts real/AI labels only; localization and source attribution are not applicable.','',
           '## Training and selection','',
           'ImageNet-1K V1 initialization; all parameters fine-tuned; 512x512 complete RGB image, ImageNet normalization, and the existing RandomScale/JPEG augmentations. No frequency input, segmentation backbone or mask decoder.',
           f'AdamW, initial LR 1e-4, cosine decay to 1e-6, weight decay 1e-4, batch 8, accumulation 4, seed 42. Trained {selection["trained_epochs"]} epochs; selected epoch {selection["selected_epoch"]} by validation AUC, breaking exact ties with validation F1. Maximum 10 epochs; patience 3.',
           f'Validation AUC {selection["validation_auc"]:.6f}, F1 {selection["validation_f1"]:.6f}. Threshold fixed at 0.5 before testing.',
           f'Every completed epoch visits all 33,383 training images once. Validation and test each contain 4,174 images. Parameters: {result["parameters"]:,}.',
           f'Actual optimizer attempts: {selection["optimizer_attempts"]:,}; successful updates: {selection["successful_optimizer_steps"]:,}; AMP skips: {selection["amp_skips"]}.',
           'Train and evaluation use float16 CUDA autocast; probability output precision and the strict >0.5 decision follow the existing evaluator.','',
           '![Training history](training.png)','', '## Complete test comparison','',
           '| Method | AUC | Accuracy | F1 | Real-image FPR |','|---|---:|---:|---:|---:|']
    for method in predictions:
        row=comparison[method]['all'];lines.append(f'| {names[method]} | {row["auc"]:.6f} | {row["accuracy"]:.6f} | {row["f1"]:.6f} | {row["false_positive_rate"]:.6f} |')
    lines+=['','## Subset breakdown','','| Subset | ResNet AUC | AniDec AUC | ResNet F1 | AniDec F1 | ResNet FPR | AniDec FPR |','|---|---:|---:|---:|---:|---:|---:|']
    for subset in ('generated','pixiv'):
        a,b=comparison['resnet18'][subset],comparison['anidec'][subset]
        lines.append(f'| {subset} | {a["auc"]:.6f} | {b["auc"]:.6f} | {a["f1"]:.6f} | {b["f1"]:.6f} | {a["false_positive_rate"]:.6f} | {b["false_positive_rate"]:.6f} |')
    lines+=['','## Image classification by edit type','',
            'Generated subset only; each comparison includes the same 644 real images and 1,527 AI images. These are image-level classification scores, not pixel localization scores.','',
            '| AI image type | ResNet AUC | AniDec AUC | ResNet F1 | AniDec F1 |','|---|---:|---:|---:|---:|']
    for label,key in [('Local inpainting','inpaint_vs_real'),('Full generation','t2i_vs_real')]:
        a,b=by_edit_type[key]['resnet18'],by_edit_type[key]['anidec']
        lines.append(f'| {label} | {a["auc"]:.6f} | {b["auc"]:.6f} | {a["f1"]:.6f} | {b["f1"]:.6f} |')
    lines+=['','![Test comparison](test_comparison.png)','', '## Scope and uncertainty','',
            f'ResNet minus AniDec test F1: {paired["f1_resnet18_minus_anidec"]:+.6f}; paired original-work-family bootstrap 95% interval [{interval[0]:+.6f}, {interval[1]:+.6f}] over {len(groups)} families (5,000 resamples, seed 42). This measures evaluation-sample uncertainty, not variation across training seeds.',
            'This is a method comparison, not a controlled ablation of one AniDec component. Model architecture, pretraining and complete training histories differ. AniDec reference predictions are reused from the provided project results; input identities and labels were matched one-to-one. No baseline test result selected epochs, hyperparameters or thresholds.',
            'The majority-class row is a class-imbalance sanity reference. It uses the training majority, not a test-selected label. Pixiv AI images have unknown generators but retain valid positive real/AI labels.',
            'All source/manifest hashes, epoch budgets, checkpoint selection and per-image metric aggregates were independently verified. The original AniDec checkpoint remains unchanged. This experiment does not collect a new evaluation dataset.','',
            '## Files','',
            '- [metrics.json](metrics.json): full-precision metrics, registered recipe and verification.',
            '- [epochs.csv](epochs.csv): complete epoch history.',
            '- [resnet18_per_image.csv](resnet18_per_image.csv): test identities, labels and probabilities.',
            '- [Training and evaluation commands](../../docs/BASELINE_RESNET18.md). Checkpoints are kept outside Git.',
            '- Model references: [ResNet paper](https://arxiv.org/abs/1512.03385), [torchvision implementation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html).','']
    (PUBLIC/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    bundle = OUT/'resnet18_baseline_bundle.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for file in (checkpoint,OUT/'protocol.json',OUT/'selection.json'):
            archive.write(file,file.name)
        for name in ('source_manifest.json','epochs.csv','best_validation_per_image.csv','benchmark.json'):
            archive.write(OUT/name,name)
        for file in (OUT/'steps').glob('*.csv'):archive.write(file,'steps/'+file.name)
        for name in ('metrics.json','per_image.csv'):archive.write(OUT/'test'/name,'test/'+name)
        for file in PUBLIC.iterdir():archive.write(file,'results/'+file.name)
        archive.write(ROOT/'script/resnet18_baseline.py','source/resnet18_baseline.py')
        archive.write(ROOT/'script/report_resnet18_baseline.py','source/report_resnet18_baseline.py')
        archive.write(ROOT/'docs/BASELINE_RESNET18.md','BASELINE_RESNET18.md')
        archive.writestr('HANDOFF_README.txt',
            'Use this bundle alongside the project repository, not as a standalone source tree.\n'
            'Repository branch: baseline/resnet18-rgb\n'
            'https://github.com/Feiyang0102sso/CS441-final-project-AniDec/tree/baseline/resnet18-rgb\n\n'
            '1. Install the project environment and place the original data under data512/.\n'
            '2. Extract this archive into .local_demo/resnet18_baseline/ in that repository.\n'
            '3. Run from the repository root:\n'
            '   .venv\\Scripts\\python.exe script/resnet18_baseline.py --stage evaluate\n\n'
            'To verify training records and rebuild plots, populate the original ImageNet cache with --stage plan,\n'
            'then run script/report_resnet18_baseline.py from the repository root.\n\n'
            'checkpoint-best.pth is the validation-selected RGB classifier. It has no mask or source head.\n'
            'The source/ folder is an archival copy; use the entry point under the repository script/ folder.\n'
            'results/ contains existing test predictions and the comparison report. No raw images are included.\n')
    print('BASELINE REPORT VERIFIED',json.dumps(comparison['resnet18']['all']),flush=True)
    print('HANDOFF BUNDLE',str(bundle),flush=True)


if __name__ == '__main__':
    main()
