"""Paired, validation-selected localization fine-tuning; test data are never loaded here."""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.utils.data import ConcatDataset, default_collate
from timm.optim.optim_factory import param_groups_weight_decay
from src.datasets import AnimeDataset
from src.models import AniDet
from src.transforms import get_albu_transforms

MASK_PREFIXES=('featurePyramid_net.','predict_head.','mask_refiner.')
OUT=ROOT/'.local_demo/small_region_experiment'
BASE=ROOT/'ckpts/best/anidet_best.pth'
PROTOCOL={
    'seed':42,'epochs_per_arm':1,'batch_size':1,'accum_iter':16,
    'learning_rate':5e-5,'min_learning_rate':1e-6,'weight_decay':.05,
    'amp_dtype':'float16','amp_initial_scale':1024.,
    'small_area_cutoff':.05,'small_sampling_weight':4.,
    'loss':'bce_dice_edge','dice_weight':1.,'edge_weight':4.,'edge_width':7,
    'sampler':'both arms use replacement; same draw count and seed; only small-region weights differ',
    'checkpoint_selection':'maximize validation <5% inpainting F1, with overall F1 no more than .005 below baseline',
    'overall_f1_guard':.005,'threshold':.5,'test_used_for_selection':False,
    'hypothesis_origin':'prior error analysis; no further test-set feedback during this experiment',
}


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def table(split):
    areas=json.loads((OUT/'mask_areas.json').read_text(encoding='utf-8'))
    result=[]
    for folder in (split,split+'-pixiv'):
        records=json.loads((ROOT/'.local_demo/manifests'/(folder+'.json')).read_text(encoding='utf-8'))
        for record in records:
            for field,category in [('raw','real'),('inpaint','inpaint'),('t2i','t2i')]:
                values=record.get(field)
                if not values or values=='null':continue
                for path in values if isinstance(values,list) else [values]:
                    area=areas[record['mask']] if category=='inpaint' else float(category=='t2i')
                    group=Path(record['raw']).stem if record.get('raw') else Path(path).stem.split('_p')[0]
                    result.append({'path':path,'category':category,'area':area,'group':folder+':'+group,
                                   'mask':record['mask'] if category=='inpaint' else None,
                                   'small':category=='inpaint' and 0<area<PROTOCOL['small_area_cutoff']})
    return result


def make_plan():
    OUT.mkdir(exist_ok=True)
    rows=table('train');assert len(rows)==33383
    total=len(rows)//PROTOCOL['accum_iter']*PROTOCOL['accum_iter']
    small=np.array([r['small'] for r in rows])
    plans={};statistics={}
    for arm in ('control','weighted'):
        weights=np.where(small,PROTOCOL['small_sampling_weight'] if arm=='weighted' else 1.,1.)
        generator=torch.Generator().manual_seed(PROTOCOL['seed'])
        indices=torch.multinomial(torch.from_numpy(weights),total,True,generator=generator).numpy()
        target=OUT/(arm+'_indices.npy')
        if target.exists():assert np.array_equal(np.load(target),indices),'Sampling plan changed'
        else:np.save(target,indices)
        plans[arm]=indices
        statistics[arm]={'draws':total,'unique_images_drawn':int(len(np.unique(indices))),
                         'small_draws':int(small[indices].sum()),'small_draw_fraction':float(small[indices].mean()),
                         'expected_small_fraction':float(weights[small].sum()/weights.sum()),
                         'indices_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    assert statistics['weighted']['small_draw_fraction']>statistics['control']['small_draw_fraction']
    assert all(not r['path'].startswith(('test/','test-pixiv/','val/','val-pixiv/')) for r in rows)
    checkpoint_hash=hashlib.sha256(BASE.read_bytes()).hexdigest()
    protocol={**PROTOCOL,'checkpoint_sha256':checkpoint_hash,'training_pool':len(rows),
              'training_small_images':int(small.sum()),'sampling':statistics,
              'candidate_counts':dict(Counter(r['category'] for r in rows)),
              'validation_images':len(table('val')),
              'validation_small_images':sum(r['small'] for r in table('val'))}
    target=OUT/'protocol.json'
    if target.exists():assert json.loads(target.read_text())==protocol,'Protocol changed after registration'
    else:target.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (OUT/'training_inventory.json').write_text(json.dumps(rows),encoding='utf-8')
    print('REGISTERED PROTOCOL',json.dumps(protocol),flush=True)
    return rows,plans,protocol


class StrictDataset(AnimeDataset):
    def __getitem__(self,index,num_trials=3):
        item=super().__getitem__(index,num_trials)
        if item.get('name')!=Path(self.tp_path[index]).name:
            raise RuntimeError(f'Dataset substituted a different image for {self.tp_path[index]}')
        return item


def dataset(split,training):
    parts=[]
    transform=get_albu_transforms('train' if training else 'test')
    for folder in (split,split+'-pixiv'):
        parts.append(StrictDataset(str(ROOT/'.local_demo/manifests'/(folder+'.json')),
                     is_resizing=True,output_size=(512,512),common_transforms=transform,
                     edge_width=PROTOCOL['edge_width'] if training else None,
                     raw_img_data_root=str(ROOT/'data512'),edited_img_data_root=str(ROOT/'data512')))
    result=ConcatDataset(parts)
    expected=table(split)
    actual=[p.replace('\\','/') for ds in parts for p in ds.tp_path]
    assert actual==[str(ROOT/'data512'/r['path']).replace('\\','/') for r in expected]
    return result


def load_model(checkpoint=BASE):
    model=AniDet(seg_pretrain_path=None,conv_pretrain_path=None,image_size=512,
                 mask_loss_type='bce_dice_edge',dice_weight=1.,edge_weight=4.,use_mask_refiner=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True)
    for name,p in model.named_parameters():p.requires_grad=name.startswith(MASK_PREFIXES)
    model.to('cuda');model.eval()
    return model


def frozen_hash(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if not name.startswith(MASK_PREFIXES):
            digest.update(name.encode());digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def move(batch):
    return {k:v.to('cuda') if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def validate(checkpoint,label):
    directory=OUT/label;directory.mkdir(exist_ok=True)
    if (directory/'validation.json').exists():
        return json.loads((directory/'validation.json').read_text())
    model=load_model(checkpoint);model.eval()
    ds=dataset('val',False);meta=table('val');rows=[];start=time.perf_counter()
    with torch.no_grad():
        for i,entry in enumerate(meta):
            batch=default_collate([ds[i]])
            gt=batch['mask'][0,0].numpy()>.5
            with torch.autocast('cuda',dtype=torch.float16):out=model(**move(batch))
            probability=out['pred_mask'][0,0].float().cpu().numpy();pred=probability>.5
            tp=int((gt&pred).sum());fp=int((~gt&pred).sum());fn=int((gt&~pred).sum())
            row={**entry,'f1':2*tp/max(2*tp+fp+fn,1),'iou':tp/max(tp+fp+fn,1),
                 'pred_area':float(pred.mean()),'ai_probability':float(out['pred_label_prob'].item()),
                 'source_prediction':int(out['pred_source'].item())}
            rows.append(row)
            if (i+1)%256==0:print(f'VAL {label} {i+1}/{len(meta)} {time.perf_counter()-start:.0f}s',flush=True)
    partial=[r for r in rows if r['category']=='inpaint'];small=[r for r in rows if r['small']]
    real=[r for r in rows if r['category']=='real'];t2i=[r for r in rows if r['category']=='t2i']
    summary={'checkpoint':str(checkpoint),'images':len(rows),'inpainting_images':len(partial),'small_images':len(small),
             'small_f1':float(np.mean([r['f1'] for r in small])),
             'overall_f1':float(np.mean([r['f1'] for r in partial])),
             'overall_iou':float(np.mean([r['iou'] for r in partial])),
             'real_mean_predicted_area':float(np.mean([r['pred_area'] for r in real])),
             't2i_pixel_f1':float(np.mean([r['f1'] for r in t2i])),
             'frozen_hash':frozen_hash(model),'elapsed_seconds':time.perf_counter()-start}
    with (directory/'validation_per_image.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (directory/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('VALIDATION RESULT',label,summary,flush=True)
    del model,ds;gc.collect();torch.cuda.empty_cache()
    return summary


def save_checkpoint(path,model,optimizer,scaler,next_step,protocol,frozen,amp_skips=0):
    payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
             'epoch':0,'next_step':next_step,'protocol':protocol,'frozen_hash':frozen,'amp_skips':amp_skips,
             'args':{'mask_refiner':True,'mask_loss_type':'bce_dice_edge','train_mask_only':True},
             'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
             'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
    temporary=path.with_suffix('.part');torch.save(payload,temporary);temporary.replace(path)


def train_arm(arm,indices,protocol,benchmark_steps=0):
    directory=OUT/arm;directory.mkdir(exist_ok=True)
    final=directory/'checkpoint-final.pth'
    if final.exists() and not benchmark_steps:return final
    model=load_model();original_frozen=frozen_hash(model)
    model.eval()
    for name,module in model.named_children():
        if name+'.' in MASK_PREFIXES:module.train(True)
    optimizer=torch.optim.AdamW(param_groups_weight_decay(model,weight_decay=PROTOCOL['weight_decay']),
                               lr=PROTOCOL['learning_rate'],betas=(.9,.999))
    scaler=torch.amp.GradScaler('cuda',init_scale=PROTOCOL['amp_initial_scale']);ds=dataset('train',True)
    last=directory/'checkpoint-last.pth';start_step=0;amp_skips=0
    trainable_before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad} if benchmark_steps else None
    if last.exists() and not benchmark_steps:
        saved=torch.load(last,map_location='cpu',weights_only=False)
        assert saved['protocol']==protocol and saved['frozen_hash']==original_frozen
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        start_step=saved['next_step'];amp_skips=saved.get('amp_skips',0);random.setstate(saved['rng_python']);np.random.set_state(saved['rng_numpy'])
        torch.set_rng_state(saved['rng_torch']);torch.cuda.set_rng_state_all(saved['rng_cuda'])
        del saved
    else:seed_all(PROTOCOL['seed'])
    optimizer.zero_grad(set_to_none=True)
    accum=PROTOCOL['accum_iter'];total=benchmark_steps or len(indices)
    history=directory/('benchmark_steps.csv' if benchmark_steps else 'steps.csv')
    started=time.perf_counter();segment_loss=0.;torch.cuda.reset_peak_memory_stats()
    with history.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','optimizer_step','mask_loss','lr','seconds','peak_allocated_mb','amp_scale','optimizer_step_skipped'])
        if f.tell()==0:writer.writeheader()
        for step in range(start_step,total):
            progress=step/total
            lr=PROTOCOL['min_learning_rate']+.5*(PROTOCOL['learning_rate']-PROTOCOL['min_learning_rate'])*(1+math.cos(math.pi*progress))
            for group in optimizer.param_groups:group['lr']=lr
            batch=move(default_collate([ds[int(indices[step])]]))
            with torch.autocast('cuda',dtype=torch.float16):
                output=model(**batch,disable_source_loss=True)
                loss=output['backward_loss']/accum
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at {arm} step {step}')
            scaler.scale(loss).backward();segment_loss+=float(output['visual_loss']['predict_loss'].item())
            if (step+1)%accum==0:
                old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                skipped=scaler.get_scale()<old_scale;amp_skips+=int(skipped)
                row={'step':step+1,'optimizer_step':(step+1)//accum,'mask_loss':segment_loss/accum,'lr':lr,
                     'seconds':time.perf_counter()-started,'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
                     'amp_scale':scaler.get_scale(),'optimizer_step_skipped':skipped}
                writer.writerow(row);segment_loss=0.
                if (step+1)%128==0 or benchmark_steps:
                    f.flush();print(f'TRAIN {arm} {step+1}/{total} loss={row["mask_loss"]:.4f} '
                                    f'elapsed={row["seconds"]:.0f}s peak={row["peak_allocated_mb"]:.0f}MiB',flush=True)
                if (step+1)%1024==0 and not benchmark_steps:
                    assert frozen_hash(model)==original_frozen
                    save_checkpoint(last,model,optimizer,scaler,step+1,protocol,original_frozen,amp_skips)
    assert frozen_hash(model)==original_frozen,'Detection/backbone weights or buffers changed'
    if benchmark_steps:
        changed=any(not torch.equal(trainable_before[n],p.detach().cpu()) for n,p in model.named_parameters() if p.requires_grad)
        assert changed and amp_skips==0,'Benchmark did not make a clean optimizer update'
        result={'steps':total,'seconds':time.perf_counter()-started,
                'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
                'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20,'frozen_unchanged':True,'mask_weights_changed':changed,'amp_skips':amp_skips}
        (OUT/'benchmark.json').write_text(json.dumps(result,indent=2));print('BENCHMARK',result,flush=True)
    else:
        save_checkpoint(final,model,optimizer,scaler,total,protocol,original_frozen,amp_skips)
        (directory/'training.json').write_text(json.dumps({'microbatches':total,'planned_optimizer_steps':total//accum,
            'amp_skips':amp_skips,'successful_optimizer_steps':total//accum-amp_skips,'frozen_unchanged':True,
            'elapsed_seconds_this_process':time.perf_counter()-started},indent=2))
        print('TRAINING ARM COMPLETE',arm,flush=True)
    del model,optimizer,scaler,ds;gc.collect();torch.cuda.empty_cache()
    return final


def select_result(summaries):
    budgets={arm:json.loads((OUT/arm/'training.json').read_text()) for arm in ('control','weighted')}
    assert all(r['amp_skips']==0 and r['successful_optimizer_steps']==2086 for r in budgets.values()),'Optimizer budgets differ; do not select a test candidate'
    baseline=summaries['baseline'];eligible={}
    for label,result in summaries.items():
        if result['overall_f1']>=baseline['overall_f1']-PROTOCOL['overall_f1_guard']:eligible[label]=result
        assert result['frozen_hash']==baseline['frozen_hash']
    winner=max(eligible,key=lambda label:eligible[label]['small_f1'])
    summary={'protocol':json.loads((OUT/'protocol.json').read_text()),'validation':summaries,'training_budgets':budgets,
             'selected_arm':winner,'selected_checkpoint':eligible[winner]['checkpoint'],
             'test_used_for_selection':False}
    (OUT/'selection.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('VALIDATION-ONLY SELECTION',winner,flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--plan_only',action='store_true')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--benchmark_steps',type=int,default=64)
    args=parser.parse_args();torch.set_num_threads(4);seed_all(PROTOCOL['seed'])
    rows,plans,protocol=make_plan()
    if args.plan_only:return
    if args.benchmark:
        if args.benchmark_steps%PROTOCOL['accum_iter']:raise ValueError('Benchmark steps must end at an optimizer boundary')
        choices=[next(i for i,r in enumerate(rows) if r['small']),
                 next(i for i,r in enumerate(rows) if r['category']=='real'),
                 next(i for i,r in enumerate(rows) if r['category']=='inpaint' and not r['small']),
                 next(i for i,r in enumerate(rows) if r['category']=='t2i')]
        train_arm('benchmark',np.resize(choices,args.benchmark_steps),protocol,benchmark_steps=args.benchmark_steps);return
    preflight=json.loads((OUT/'data_preflight.json').read_text())
    assert preflight['images']==37557 and preflight['crc_verified'] and preflight['fully_decoded']
    summaries={'baseline':validate(BASE,'baseline')}
    for arm in ('control','weighted'):
        checkpoint=train_arm(arm,plans[arm],protocol)
        summaries[arm]=validate(checkpoint,arm)
    select_result(summaries)


if __name__=='__main__':main()
