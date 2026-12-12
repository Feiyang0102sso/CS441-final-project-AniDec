"""Verify and export aligned three-task baseline comparisons and selected weights."""
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'script'))
import task_baselines as tasks
import resnet18_baseline as detection
from evaluate import pixel_metrics, source_metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

OUT = ROOT/'.local_demo/task_baselines'
PUBLIC = ROOT/'result/task_baselines_20261212'


def read_csv(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def typed(rows):
    output = []
    for original in rows:
        row = dict(original)
        row['path'] = row['path'].replace('\\','/').removeprefix('data512/')
        for key,value in list(row.items()):
            if key in ('source_label','source_pred','label') and value != '':
                row[key] = int(value)
            elif key.startswith(('px_','tuned_px_')) or key in ('mask_area','pred_area','prob'):
                if value == '':
                    row.pop(key)
                else:
                    row[key] = float(value)
        output.append(row)
    return output


def near(a,b):
    assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)


def independent_source(rows):
    y = [r['source_label'] for r in rows if r['source_label']!=-100]
    p = [r['source_pred'] for r in rows if r['source_label']!=-100]
    result = source_metrics(rows)
    if y:
        near(result['accuracy'],accuracy_score(y,p))
        near(result['macro_f1'],f1_score(y,p,labels=sorted(set(y)),average='macro',zero_division=0))
        assert result['confusion']==confusion_matrix(y,p,labels=[0,1,2,3]).tolist()
    return result


def independent_pixels(rows):
    result = pixel_metrics(rows)
    for key in ('f1','iou','precision','recall','auc'):
        values = [r['px_'+key] for r in rows if r.get('px_'+key,'')!='']
        if values:
            near(result[key],sum(values)/len(values))
    for row in rows:
        f1,iou = row['px_f1'],row['px_iou']
        near(f1,2*iou/(1+iou))
    return result


def family(row):
    path = Path(row['path'])
    if row['subset']=='pixiv':
        return 'pixiv:'+path.stem.split('_p')[0]
    return 'generated:'+(path.stem if row['category']=='real' else path.parent.name)


def paired_effect(new, old, task):
    grouped = defaultdict(list)
    for index,row in enumerate(new):
        grouped[family(row)].append(index)
    rng = np.random.default_rng(42)
    if task=='localization':
        aggregate = np.array([[sum(new[i]['px_f1'] for i in ix),sum(old[i]['px_f1'] for i in ix),len(ix)] for ix in grouped.values()])
        point = np.mean([r['px_f1'] for r in new])-np.mean([r['px_f1'] for r in old])
    else:
        aggregate = []
        for indices in grouped.values():
            aggregate.append([confusion_matrix([new[i]['source_label'] for i in indices], [rows[i]['source_pred'] for i in indices],labels=[0,1,2,3]) for rows in (new,old)])
        aggregate = np.array(aggregate)
        point = source_metrics(new)['macro_f1']-source_metrics(old)['macro_f1']
    samples = []
    for _ in range(50):
        ix = rng.integers(0,len(aggregate),size=(100,len(aggregate)))
        totals = aggregate[ix].sum(axis=1)
        if task=='localization':
            delta = (totals[:,0]-totals[:,1])/totals[:,2]
        else:
            tp = np.diagonal(totals,axis1=2,axis2=3)
            score = (2*tp/np.maximum(totals.sum(axis=2)+totals.sum(axis=3),1)).mean(axis=2)
            delta = score[:,0]-score[:,1]
        samples.extend(delta.tolist())
    return {'baseline_minus_anidec':float(point),'family_bootstrap_95_ci':np.quantile(samples,[.025,.975]).tolist(),
            'families':len(grouped),'resamples':5000,'seed':42,'training_seed_variance_included':False}


def verify_task(task, reference):
    folder = OUT/task
    protocol = detection.read(folder/'protocol.json')
    selection = detection.read(folder/'selection.json')
    result = detection.read(folder/'test/metrics.json')
    source_checks = {}
    for path,expected in detection.read(folder/'source_manifest.json').items():
        content = (ROOT/path).read_bytes()
        if detection.sha(ROOT/path)==expected:
            source_checks[path]='exact'
        else:
            import hashlib
            lf=content.replace(b'\r\n',b'\n')
            assert expected in (hashlib.sha256(lf).hexdigest(),hashlib.sha256(lf.replace(b'\n',b'\r\n')).hexdigest()),path
            source_checks[path]='line endings only'
    for split,expected in {**protocol['manifest_hashes'],**result['test_manifest_hashes']}.items():
        assert detection.sha(ROOT/'data512'/(split+'.json'))==expected
    assert detection.sha(folder/'checkpoint-best.pth')==selection['checkpoint_sha256']==result['checkpoint_sha256']
    saved = torch.load(folder/'checkpoint-best.pth',map_location='cpu',weights_only=False)
    assert saved['protocol']==protocol and all(torch.isfinite(t).all() for t in saved['model'].values())
    if task=='source':
        cached = Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
        assert detection.sha(cached)==protocol['pretrained_sha256']
        initial = torch.load(cached,map_location='cpu',weights_only=True)
        assert not torch.equal(initial['conv1.weight'],saved['model']['conv1.weight'])
        assert saved['model']['fc.weight'].shape==(4,512)
    else:
        assert saved['model']['head.weight'].shape==(1,32,1,1)
    if task=='localization':
        detection.seed_all(protocol['seed'])
    model = tasks.model_for(task)
    initial_conv = model.encoder[0][0].weight.detach().clone() if task=='localization' else None
    model.load_state_dict(saved['model'],strict=True)
    if task=='localization':
        assert not torch.equal(initial_conv,model.encoder[0][0].weight.detach())
    assert sum(p.numel() for p in model.parameters())==result['parameters']
    history = read_csv(folder/'epochs.csv')
    assert len(history)==selection['trained_epochs']<=protocol['max_epochs']
    winner = max(history,key=lambda row:(float(row['val_primary']),float(row['val_secondary'])))
    assert int(winner['epoch'])==selection['selected_epoch']==saved['epoch']
    near(float(winner['val_primary']),selection['validation_primary'])
    attempts = math.ceil(protocol['train_images']/(protocol['batch_size']*protocol['accum_iter']))
    assert attempts*len(history)==selection['optimizer_attempts']
    skips = 0
    for epoch,row in enumerate(history,1):
        assert int(row['epoch'])==epoch and int(row['images_seen'])==protocol['train_images']
        steps = read_csv(folder/f'steps/epoch_{epoch:02d}.csv')
        assert len(steps)==attempts and int(steps[-1]['images_seen'])==protocol['train_images']
        assert [int(r['optimizer_attempt']) for r in steps]==list(range((epoch-1)*attempts+1,epoch*attempts+1))
        skips += sum(r['skipped']=='True' for r in steps)
    assert skips==selection['amp_skips'] and selection['successful_updates']==selection['optimizer_attempts']-skips
    validation = typed(read_csv(folder/'best_validation_per_image.csv'))
    expected_validation = tasks.task_rows(ROOT/'data512','val',task)
    expected_validation = [r for r in expected_validation if task=='source' or r['category']=='inpaint']
    assert [r['path'] for r in validation]==[r['path'] for r in expected_validation]
    assert len(validation)==protocol['validation_images']
    rank,_ = tasks.rank_metrics(validation,task)
    near(rank[0],selection['validation_primary']);near(rank[1],selection['validation_secondary'])
    new = typed(read_csv(folder/'test/per_image.csv'))
    expected = tasks.task_rows(ROOT/'data512','test',task)
    assert len(new)==len(expected)==result['images_evaluated']==(3874 if task=='source' else 4174)
    reference_map = {row['path']:row for row in reference}
    old = []
    for row,expected_row in zip(new,expected):
        previous = reference_map[row['path']]
        assert row['path']==expected_row['path']
        for key in ('category','subset','label','source_label'):
            assert row[key]==expected_row[key]==previous[key],(key,row['path'])
        if task=='localization' and row['category']=='inpaint':
            near(row['mask_area'],previous['mask_area'])
        old.append(previous)
    comparison = {'baseline':{},'anidec':{}}
    for method,rows in (('baseline',new),('anidec',old)):
        for subset in ('all','generated','pixiv'):
            selected = [r for r in rows if subset=='all' or r['subset']==subset]
            comparison[method][subset] = independent_source(selected) if task=='source' else independent_pixels([r for r in selected if r['category']=='inpaint'])
    assert comparison['baseline']==result['metrics']
    sanity = {}
    if task=='localization':
        assert sum(r['category']=='inpaint' for r in new)==1527
        assert independent_pixels([r for r in new if r['category']=='t2i'])==result['t2i_reference']
        near(float(np.mean([r['pred_area'] for r in new if r['category']=='real'])),result['real_mean_pred_area'])
        for method,rows in (('baseline',new),('anidec',old)):
            comparison[method]['small_region'] = independent_pixels([r for r in rows if r['category']=='inpaint' and r['mask_area']<=.05])
        assert comparison['baseline']['small_region']==result['small_region']
        keep = [i for i,r in enumerate(new) if r['category']=='inpaint']
        paired = paired_effect([new[i] for i in keep],[old[i] for i in keep],task)
        areas = np.array([new[i]['mask_area'] for i in keep])
        sanity = {'predict_all_pixels_ai':{'images':len(areas),'f1':float(np.mean(2*areas/(1+areas))),
                                          'iou':float(areas.mean()),'auc':.5}}
    else:
        paired = paired_effect(new,old,task)
        counts = protocol['training_source_counts']
        majority = min(counts,key=lambda key:(-counts[key],int(key)))
        sanity = {'training_majority_class':int(majority),'majority_class_name':tasks.CLASS_NAMES[int(majority)],
                  'predict_training_majority':independent_source([{**row,'source_pred':int(majority)} for row in new])}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(folder/'epochs.csv',PUBLIC/f'{task}_epochs.csv')
    shutil.copyfile(folder/'test/per_image.csv',PUBLIC/f'{task}_per_image.csv')
    return {'protocol':protocol,'source_manifest':detection.read(folder/'source_manifest.json'),
            'selection':selection,'test':result,'comparison':comparison,'paired_effect':paired,'sanity':sanity,
            'verification':{'source_and_manifest_hashes_match':True,'checkpoint_finite_and_loadable':True,
                            'source_checks':source_checks,
                            'validation_selection_verified':True,'test_identities_and_labels_aligned':True,
                            'metrics_cross_checked':True,'training_counts_and_steps_verified':True}},history,new


def plot_runs(details, histories):
    figure,axes = plt.subplots(2,2,figsize=(10,7))
    for i,task in enumerate(('source','localization')):
        history = histories[task]
        x = [int(row['epoch']) for row in history]
        axes[i,0].plot(x,[float(row['train_loss']) for row in history],marker='o')
        axes[i,0].set_title(task.title()+' training loss');axes[i,0].set_xlabel('Epoch')
        axes[i,1].plot(x,[float(row['val_primary']) for row in history],marker='o')
        axes[i,1].axvline(details[task]['selection']['selected_epoch'],color='gray',linestyle='--')
        axes[i,1].set_title('Validation '+('Macro-F1' if task=='source' else 'inpainting pixel F1'))
        axes[i,1].set_xlabel('Epoch')
    figure.tight_layout();figure.savefig(PUBLIC/'training.png',dpi=160);plt.close(figure)
    figure,axes = plt.subplots(1,2,figsize=(10,4))
    for axis,method,title in zip(axes,('baseline','anidec'),('ResNet-18 source','AniDec source')):
        matrix = np.array(details['source']['comparison'][method]['all']['confusion'])
        axis.imshow(matrix,cmap='Blues');axis.set_xticks(range(4),tasks.CLASS_NAMES);axis.set_yticks(range(4),tasks.CLASS_NAMES)
        axis.set_xlabel('Predicted');axis.set_ylabel('Actual');axis.set_title(title)
        for i in range(4):
            for j in range(4):axis.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    figure.tight_layout();figure.savefig(PUBLIC/'source_confusion.png',dpi=160);plt.close(figure)


def main():
    torch.set_num_threads(4)
    reference_path = ROOT/'result/AniDec/metrics/best_model_per_image.csv'
    reference = typed(read_csv(reference_path))
    assert len(reference)==4174
    details,histories,predictions = {},{},{}
    for task in ('source','localization'):
        details[task],histories[task],predictions[task] = verify_task(task,reference)
    binary_dir = ROOT/'.local_demo/resnet18_baseline'
    binary = detection.read(ROOT/'result/resnet18_baseline_20261212/metrics.json')
    assert binary['verification']['reference_predictions_sha256']==detection.sha(reference_path)
    binary_rows = typed(read_csv(ROOT/'result/resnet18_baseline_20261212/resnet18_per_image.csv'))
    assert detection.sha(binary_dir/'checkpoint-best.pth')==binary['selection']['checkpoint_sha256']
    assert len(binary_rows)==4174 and [r['path'] for r in binary_rows]==[r['path'] for r in reference]
    for row,old in zip(binary_rows,reference):assert row['label']==old['label']
    recomputed = detection.metrics(binary_rows,[r['prob'] for r in binary_rows])
    assert recomputed==binary['comparison']['resnet18']['all']
    assert detection.metrics(reference,[r['prob'] for r in reference])==binary['comparison']['anidec']['all']
    details['detection'] = {'baseline':recomputed,'anidec':binary['comparison']['anidec']['all'],
                            'checkpoint_sha256':binary['selection']['checkpoint_sha256'],'reused_without_retraining':True}
    details['reference_predictions_sha256'] = detection.sha(reference_path)
    prior_path=ROOT/'result/localization_20261128/metrics.json'
    sampling_path=ROOT/'result/without_replacement_20261128/metrics.json'
    prior=detection.read(prior_path)
    sampling=detection.read(sampling_path)
    details['finetuned_anidec_references']={
        'low_lr_frozen_bn':{'localization':prior['test']['optimized']['localization_inpainting']['all'],
                            'small_region_f1':prior['test_small_f1']['selected'],'report_sha256':detection.sha(prior_path)},
        'without_replacement':{'localization':sampling['test']['selected']['metrics']['localization_inpainting']['all'],
                                'small_region_f1':sampling['test']['selected']['small_f1'],'report_sha256':detection.sha(sampling_path)}}
    data_audit = OUT/'data_verification.json'
    if data_audit.exists():
        audit = detection.read(data_audit)
        for split,values in audit.items():
            assert values['images']==len(tasks.task_rows(ROOT/'data512',split,'localization'))
            for path,record in values['masks'].items():
                assert detection.sha(ROOT/'data512'/path)==record['sha256']
                assert 0<record['area']<1
        details['data_audit'] = {'sha256':detection.sha(data_audit),
            'splits':{split:{k:v for k,v in values.items() if k!='masks'} for split,values in audit.items()},
            'mask_hashes_rechecked':True}
    details['scope'] = 'Independent models; method comparison; one seed; no test selection; no new dataset collection'
    failed_run=OUT/'fp16_failure.json'
    if failed_run.exists():
        details['localization_fp16_failure']=detection.read(failed_run)
        details['localization_fp16_failure_record_sha256']=detection.sha(failed_run)
        shutil.copyfile(failed_run,PUBLIC/'fp16_failure.json')
    (PUBLIC/'metrics.json').write_text(json.dumps(details,indent=2)+'\n',encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({task:details[task]['verification'] for task in ('source','localization')},indent=2),encoding='utf-8')
    plot_runs(details,histories)
    figure,axis=plt.subplots(figsize=(8,4))
    loc_rows=[r for r in predictions['localization'] if r['category']=='inpaint']
    ref_map={r['path']:r for r in reference}
    groups=[('<=5%',0,.05),('5%-20%',.05,.2),('>20%',.2,1.)]
    for offset,method,color in [(-.25,'baseline','#2878b5'),(0,'anidec','#ed7d31'),(.25,'all_ai','#999999')]:
        values=[]
        for _,lo,hi in groups:
            selected=[r for r in loc_rows if lo<r['mask_area']<=hi]
            values.append(float(np.mean([2*r['mask_area']/(1+r['mask_area']) if method=='all_ai' else r['px_f1'] if method=='baseline' else ref_map[r['path']]['px_f1'] for r in selected])))
        axis.bar(np.arange(3)+offset,values,width=.25,color=color,label={'baseline':'U-Net','anidec':'AniDec','all_ai':'All pixels AI'}[method])
    axis.set_xticks(range(3),[f'{name}\n(n={sum(lo<r["mask_area"]<=hi for r in loc_rows)})' for name,lo,hi in groups])
    axis.set_xlabel('Ground-truth inpainting mask area');axis.set_ylabel('Mean per-image pixel F1');axis.set_ylim(0,1);axis.legend()
    figure.tight_layout();figure.savefig(PUBLIC/'localization_by_area.png',dpi=160);plt.close(figure)
    det,src,loc = details['detection'],details['source'],details['localization']
    lines = ['# Independent RGB baselines: all three tasks','',
        'Three independently trained standard RGB models cover detection, source attribution and pixel localization. The completed binary ResNet-18 is reused unchanged. The provided AniDec best-model per-image predictions supply the reference; image identities and labels are aligned.','',
        '## Main test comparison','',
        '| Task | Baseline | Eligible test images | Metric | Baseline result | AniDec result |','|---|---|---:|---|---:|---:|',
        f'| Detection | ImageNet ResNet-18, binary head | 4,174 | AUC | {det["baseline"]["auc"]:.6f} | {det["anidec"]["auc"]:.6f} |',
        f'| Detection | Same model | 4,174 | F1 | {det["baseline"]["f1"]:.6f} | {det["anidec"]["f1"]:.6f} |']
    for task,model,metric,label,n in [('source','ImageNet ResNet-18, four classes','macro_f1','Macro-F1',3874),('source','Same model','accuracy','Accuracy',3874),('localization','U-Net width32, random initialization','f1','Mean pixel F1',1527),('localization','Same model','iou','Mean pixel IoU',1527),('localization','Same model','auc','Mean pixel AUC',1527)]:
        a,b = details[task]['comparison']['baseline']['all'],details[task]['comparison']['anidec']['all']
        lines.append(f'| {task.title()} | {model} | {n:,} | {label} | {a[metric]:.6f} | {b[metric]:.6f} |')
    lines += ['','## Training and selection','',
        '| Model | Eligible training images | Completed epochs | Selected epoch | Validation primary score | Successful updates |','|---|---:|---:|---:|---:|---:|']
    for task in ('source','localization'):
        p,s = details[task]['protocol'],details[task]['selection']
        lines.append(f'| {task.title()} | {p["train_images"]:,} | {s["trained_epochs"]} | {s["selected_epoch"]} | {s["validation_primary"]:.6f} | {s["successful_updates"]:,} |')
    lines += ['',f'Parameters: source ResNet-18 {src["test"]["parameters"]:,}; U-Net {loc["test"]["parameters"]:,}. AMP-skipped updates: source {src["selection"]["amp_skips"]}; localization {loc["selection"]["amp_skips"]}.']
    lines += ['','Source selection maximizes validation Macro-F1, using accuracy for exact ties. Localization selection maximizes mean inpainting validation pixel F1 at threshold 0.5, using IoU for exact ties. Maximum 10 epochs, patience 3. Each completed epoch visits every eligible training image once. Both models use effective batch 32, AdamW, cosine decay and seed42. Source uses float16 autocast with GradScaler. U-Net uses bfloat16 autocast, FP32 loss/probability arithmetic, and gradient norm clipping at1.0 without GradScaler. The U-Net has encoder width32, padded convolutions, BatchNorm and transposed upsampling; it is not an exact reproduction of the original biomedical U-Net recipe.','',
        'Source starts independently from ImageNet-1K V1 (LR1e-4, unweighted cross entropy). U-Net starts from random initialization (LR1e-3, equal-weight BCE and soft Dice). Full architecture, label construction and reproduction commands are in [TASK_BASELINES.md](../../docs/TASK_BASELINES.md).','',
        'The initial FP16 U-Net attempt stopped near the end of epoch2 on a non-finite loss after one completed epoch (validation F1 0.432528). Before any localization test, training restarted from scratch with the BF16/clipping stability recipe. Data, architecture, loss formula and selection rule were retained. The exact numerical failure cause was not isolated; this is not an ablation of precision versus clipping. [Failure record](fp16_failure.json) and the training guide preserve the amendment. The detection and source experiments are unchanged.','',
        '![Training curves](training.png)','', '## Source attribution','',
        'Classes: Real / FLUX / SDXL / SD. Unknown-generator Pixiv AI images are excluded. The Pixiv known-source subset contains only 176 real images; its score does not measure recognition of unknown AI sources. Macro-F1 uses classes present in each subset, matching the project evaluator.','',
        '| Subset | Images | ResNet Macro-F1 | AniDec Macro-F1 | ResNet accuracy | AniDec accuracy |','|---|---:|---:|---:|---:|---:|']
    for subset in ('all','generated','pixiv'):
        a,b=src['comparison']['baseline'][subset],src['comparison']['anidec'][subset]
        lines.append(f'| {subset} | {a["images"]} | {a["macro_f1"]:.6f} | {b["macro_f1"]:.6f} | {a["accuracy"]:.6f} | {b["accuracy"]:.6f} |')
    lines += ['','| Class | ResNet F1 | AniDec F1 |','|---|---:|---:|']
    for name in tasks.CLASS_NAMES:
        a,b=src['comparison']['baseline']['all'],src['comparison']['anidec']['all']
        lines.append(f'| {name} | {a["f1_"+name]:.6f} | {b["f1_"+name]:.6f} |')
    lines += ['',f'Sanity reference: always predict the training-majority class ({src["sanity"]["majority_class_name"]}, smallest-label tie-break). Test Macro-F1: {src["sanity"]["predict_training_majority"]["macro_f1"]:.6f}. This class is chosen from training counts only.']
    lines += ['','![Source confusion matrices](source_confusion.png)','', '## Pixel localization','',
        'Main results are averages of per-image scores over inpainting images only. Full-generation all-one masks and authentic all-zero masks do not enter this main mean. Threshold0.5 is fixed before test; no post-test tuning.','',
        '| Region group | Images | U-Net F1 | AniDec F1 | U-Net IoU | AniDec IoU |','|---|---:|---:|---:|---:|---:|']
    for subset in ('all','small_region'):
        a,b=loc['comparison']['baseline'][subset],loc['comparison']['anidec'][subset]
        lines.append(f'| {"All inpainting" if subset=="all" else "Mask area <=5%"} | {a["images"]} | {a["f1"]:.6f} | {b["f1"]:.6f} | {a["iou"]:.6f} | {b["iou"]:.6f} |')
    lines += ['',f'Sanity reference: predicting every pixel as AI gives inpainting F1 {loc["sanity"]["predict_all_pixels_ai"]["f1"]:.6f} and IoU {loc["sanity"]["predict_all_pixels_ai"]["iou"]:.6f}.',
        '',f'The U-Net is a weak localization baseline under this recipe: test precision {loc["test"]["metrics"]["all"]["precision"]:.6f} versus recall {loc["test"]["metrics"]["all"]["recall"]:.6f} indicates substantial overprediction. Validation F1 declined after the selected epoch; the early-stopped result does not establish a well-tuned segmentation model. No additional settings were selected using the test scores.',
        '', '![Localization by mask area](localization_by_area.png)','',
        f'U-Net mean predicted AI-mask area on the 820 real test images: {loc["test"]["real_mean_pred_area"]:.6f}. Full-generation reference mask scores are available in metrics.json.','', '## Paired comparison','',
        '| Task / metric | Baseline minus AniDec | Family bootstrap 95% interval | Original-work families |','|---|---:|---|---:|']
    for task,label in [('source','Source Macro-F1'),('localization','Inpainting pixel F1')]:
        effect=details[task]['paired_effect'];lo,hi=effect['family_bootstrap_95_ci']
        lines.append(f'| {label} | {effect["baseline_minus_anidec"]:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {effect["families"]} |')
    lines += ['','## Existing AniDec finetuning references','',
        'The main comparison uses the provided original best-model CSV, consistently with the completed detection baseline. Prior finetuned AniDec candidates are listed separately from their already published studies; these baseline test results do not select between them.','',
        '| Existing candidate | Inpainting pixel F1 | Inpainting IoU | Small-region F1 |','|---|---:|---:|---:|']
    for key,label in [('low_lr_frozen_bn','[Low LR + frozen BN](../localization_20261128/README.md)'),('without_replacement','[Without replacement](../without_replacement_20261128/README.md)')]:
        row=details['finetuned_anidec_references'][key]
        lines.append(f'| {label} | {row["localization"]["f1"]:.6f} | {row["localization"]["iou"]:.6f} | {row["small_region_f1"]:.6f} |')
    lines += ['','## Scope and verification','',
        'Paired bootstrap uses5,000 resamples, seed42, grouping generated variants by original work and Pixiv images by work ID. Intervals measure evaluation-sample uncertainty only; one training seed does not estimate training variability. A finite budget does not establish convergence.','',
        'Architectures, pretraining and complete training histories differ. These are independent method comparisons, not causal evidence for any one AniDec module or for multitask learning. AniDec reference predictions are reused from the provided project CSV; source/labels/mask areas were matched. Separately reported finetuned AniDec models are not selected using these baseline test results. No new evaluation dataset was collected.','',
        'Wall-clock fields include local data-loader startup and varying GPU/thermal load; they are not controlled speed comparisons.','',
        'Verification checked source/split/checkpoint hashes, finite and loadable weights, completed-epoch image counts, optimizer steps, validation-only selection, per-image test alignment, source confusion matrices and pixel-score aggregates. Weight files and raw data stay outside Git.','',
        '## Files','',
        '- [metrics.json](metrics.json): full-precision metrics, recipes, selection and verification.',
        '- [Source per-image predictions](source_per_image.csv) and [epoch history](source_epochs.csv).',
        '- [Localization per-image scores](localization_per_image.csv) and [epoch history](localization_epochs.csv).',
        '- [Detection baseline report](../resnet18_baseline_20261212/README.md).',
        '- [Reproduction and label definitions](../../docs/TASK_BASELINES.md).',
        '- Model references: [U-Net](https://arxiv.org/abs/1505.04597), [ResNet](https://arxiv.org/abs/1512.03385).','']
    (PUBLIC/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    bundle=OUT/'task_baselines_bundle.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for folder in (binary_dir,OUT/'source',OUT/'localization'):
            for name in ('checkpoint-best.pth','protocol.json','source_manifest.json','selection.json','epochs.csv','best_validation_per_image.csv','benchmark.json'):
                archive.write(folder/name,(folder/name).relative_to(ROOT).as_posix())
            for file in (folder/'steps').glob('*.csv'):archive.write(file,file.relative_to(ROOT).as_posix())
            for file in (folder/'test').glob('*.csv'):archive.write(file,file.relative_to(ROOT).as_posix())
            archive.write(folder/'test/metrics.json',(folder/'test/metrics.json').relative_to(ROOT).as_posix())
        for file in PUBLIC.iterdir():archive.write(file,file.relative_to(ROOT).as_posix())
        if data_audit.exists():archive.write(data_audit,data_audit.relative_to(ROOT).as_posix())
        if failed_run.exists():archive.write(failed_run,failed_run.relative_to(ROOT).as_posix())
        for name in ('script/task_baselines.py','script/unet_baseline.py','script/report_task_baselines.py','script/resnet18_baseline.py','script/evaluate.py','src/transforms/iml_transforms.py','docs/TASK_BASELINES.md','tests/test_task_baselines.py'):
            archive.write(ROOT/name,'source/'+name)
        archive.writestr('HANDOFF_README.txt',
            'Use with the project repository on branch baseline/localization-source.\n'
            'Extract into the repository root; .local_demo/ paths contain the three selected checkpoints.\n'
            'Install the tested environment and extract the original data under data512/. No raw images are included.\n'
            'Run script/task_baselines.py --task source --stage evaluate.\n'
            'For the localization model, run script/unet_baseline.py --stage evaluate (CUDA BF16 required).\n'
            'Existing locked test results are reused; to recompute, copy checkpoint/protocol/selection/source_manifest\n'
            'to a fresh --output_dir without test/ and then run --stage evaluate.\n'
            'Checkpoint evaluation verifies source bytes exactly. If a checkout changes LF/CRLF, restore the\n'
            'recorded files from source/ to their matching repository paths before evaluating these weights.\n'
            'Detection uses script/resnet18_baseline.py --stage evaluate.\n'
            'Run script/report_task_baselines.py to verify and rebuild the combined report (original ImageNet cache required).\n'
            'source/ contains archival source copies; use entry points in the repository script/ directory.\n')
    print('THREE TASK REPORT VERIFIED',json.dumps({task:details[task]['test']['metrics']['all'] for task in ('source','localization')}),flush=True)
    print('HANDOFF',bundle,flush=True)


if __name__=='__main__':
    main()
