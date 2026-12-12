"""Train the RGB U-Net localization baseline with BF16 and FP32 dense losses."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'script'))
import task_baselines as shared
import torch
import numpy as np

common = shared.common


def stable_loss(logits, targets):
    with torch.autocast(logits.device.type, enabled=False):
        return shared.losses(logits.float(), targets.float(), 'localization')


def probabilities(logits):
    with torch.autocast(logits.device.type, enabled=False):
        return logits.float().sigmoid()


def plan(args):
    training = shared.task_rows(args.data_root, 'train', args.task)
    validation = [r for r in shared.task_rows(args.data_root, 'val', args.task) if r['category']=='inpaint']
    assert len(training)==33383 and len(validation)==1530
    for row in training+validation:
        for key in ('path','mask_path'):
            if row[key] and not (args.data_root/row[key]).is_file():
                raise FileNotFoundError(row[key])
    protocol = {
        'task':'localization','model':'U-Net width32, BN, padded conv, transposed upsampling, four down/up stages',
        'initialization':'PyTorch random initialization; fresh start for the stability retry',
        'classes':['authentic pixel','AI pixel'],'image_size':512,
        'input':'complete RGB, ImageNet normalization, no center crop',
        'augmentation':'existing RandomScale/JPEG; jointly transform image and mask',
        'mask_rule':'raw=zeros, t2i=ones, inpaint=RGB mean>127.5; nearest-neighbor resize',
        'loss':'0.5 pixel-mean BCEWithLogits + 0.5 per-image soft Dice; smoothing=1; FP32 arithmetic',
        'train_images':len(training),'validation_images':len(validation),
        'training_category_counts':dict(Counter(r['category'] for r in training)),
        'training_source_counts':dict(Counter(str(r['source_label']) for r in training)),
        'batch_size':args.batch_size,'accum_iter':args.accum_iter,'effective_batch':args.batch_size*args.accum_iter,
        'seed':args.seed,'num_workers':args.num_workers,'max_epochs':args.epochs,'patience':args.patience,
        'optimizer':'AdamW all parameters','lr':args.lr,'min_lr':1e-6,'weight_decay':1e-4,
        'scheduler':'cosine over planned optimizer attempts; no warmup',
        'amp':'bfloat16 CUDA convolution; FP32 loss and sigmoid probabilities; no GradScaler',
        'gradient_clip_norm':1.,'sampling':'without replacement; every training image once per epoch; retain partial batch',
        'selection':'validation mean inpainting pixel F1 at0.5; IoU tie-break','threshold':.5,
        'test_used_for_selection':False,'unknown_source_rule':'retain Pixiv AI for localization, with all-one masks',
        'manifest_hashes':{s:common.sha(args.data_root/(s+'.json')) for s in ('train','train-pixiv','val','val-pixiv')},
        'torch':torch.__version__}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    common.register(args.output_dir/'protocol.json',protocol)
    sources=['script/unet_baseline.py','script/task_baselines.py','script/resnet18_baseline.py',
             'src/transforms/iml_transforms.py','script/evaluate.py']
    common.register(args.output_dir/'source_manifest.json',{p:common.sha(ROOT/p) for p in sources})
    print('REGISTERED BF16 UNET',json.dumps(protocol),flush=True)
    return training,validation,protocol


def capture_failure(model, optimizer, images, targets, indices, args, epoch, batch, updates, reason):
    common.save_checkpoint(args.output_dir/'failure_snapshot.pth',model=model.state_dict(),
                           optimizer=optimizer.state_dict(),images=images.detach().cpu(),
                           targets=targets.detach().cpu(),indices=indices,epoch=epoch+1,batch=batch,updates=updates)
    common.write(args.output_dir/'failure.json',{'reason':reason,'epoch':epoch+1,'batch':batch,'updates':updates,
                 'images_finite':bool(torch.isfinite(images).all()),'targets_finite':bool(torch.isfinite(targets).all())})


def train_epoch(model, optimizer, training, args, epoch, updates, benchmark=False):
    common.seed_all(args.seed+epoch)
    model.train(); optimizer.zero_grad(set_to_none=True)
    batches = shared.make_loader(training,args,True,epoch)
    maximum = args.epochs*math.ceil(len(training)/(args.batch_size*args.accum_iter))
    total,seen,steps,max_norm,clipped = 0.,0,[],0.,0
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for i,(images,targets,indices) in enumerate(batches):
        group_size=min(args.batch_size*args.accum_iter,len(training)-(i//args.accum_iter)*args.batch_size*args.accum_iter)
        lr=1e-6+.5*(args.lr-1e-6)*(1+math.cos(math.pi*updates/maximum))
        for group in optimizer.param_groups:group['lr']=lr
        images=images.to(args.device,non_blocking=True);targets=targets.to(args.device,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(images)
        loss=stable_loss(logits,targets).sum()
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            capture_failure(model,optimizer,images,targets,indices,args,epoch,i,updates,'Non-finite forward/loss')
            raise RuntimeError(f'Non-finite forward/loss at epoch{epoch+1}, batch{i}; snapshot saved')
        (loss/group_size).backward()
        total+=float(loss.detach());seen+=len(images)
        if (i+1)%args.accum_iter==0 or i+1==len(batches):
            try:
                norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            except RuntimeError:
                capture_failure(model,optimizer,images,targets,indices,args,epoch,i,updates,'Non-finite gradient norm')
                raise
            max_norm=max(max_norm,norm);clipped+=int(norm>1.)
            optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1
            steps.append({'optimizer_attempt':updates,'images_seen':seen,'loss':total/seen,'lr':lr,
                          'grad_norm_before_clip':norm,'skipped':False})
        if (i+1)%128==0 or i+1==len(batches):
            print(f'TRAIN BF16 UNET epoch{epoch+1} {seen}/{len(training)} loss={total/seen:.5f} elapsed={time.perf_counter()-started:.0f}s peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB',flush=True)
    shared.save_rows(args.output_dir/('benchmark_steps.csv' if benchmark else f'steps/epoch_{epoch+1:02d}.csv'),steps)
    return {'train_loss':total/seen,'optimizer_attempts':updates,'amp_skips':0,
            'train_seconds':time.perf_counter()-started,'images_seen':seen,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'max_gradient_norm':max_norm,'clipped_updates':clipped}


def infer(model,rows,args,test=False):
    model.eval();results=[None]*len(rows);started=time.perf_counter()
    with torch.inference_mode():
        for batch,(images,targets,indices) in enumerate(shared.make_loader(rows,args)):
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(images.to(args.device,non_blocking=True))
            if not torch.isfinite(logits).all():raise RuntimeError('Non-finite evaluation logits')
            scores=probabilities(logits).cpu()
            for i,index in enumerate(indices.tolist()):
                row=dict(rows[index]);p,mask=scores[i,0],targets[i,0]
                row.update({'pred_area':float((p>.5).float().mean()),'mask_area':float(mask.mean())})
                if row['category']!='real':row.update(shared.pixel_scores(p,mask,.5,test and row['category']=='inpaint'))
                results[index]=row
            if (batch+1)%128==0:print(f'EVAL BF16 {min((batch+1)*args.batch_size,len(rows))}/{len(rows)}',flush=True)
    return results,time.perf_counter()-started


def train(args,training,validation,protocol):
    if (args.output_dir/'selection.json').exists():
        print('Selection locked; training complete.',flush=True);return
    benchmark=common.read(args.output_dir/'benchmark.json')
    assert benchmark['finite_loss'] and benchmark['head_updated']
    common.seed_all(args.seed)
    model=shared.UNet().to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    history,best_rank,best_epoch,bad,updates,start=[],(-1.,-1.),0,0,0,0
    last=args.output_dir/'checkpoint-last.pth'
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False);assert saved['protocol']==protocol
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history,best_rank,best_epoch,bad,updates,start=(saved[k] for k in ('history','best_rank','best_epoch','bad','updates','epoch'))
        best_rank=tuple(best_rank)
    for epoch in range(start,args.epochs):
        if bad>=args.patience:break
        row=train_epoch(model,optimizer,training,args,epoch,updates);updates=row['optimizer_attempts']
        predictions,seconds=infer(model,validation,args)
        rank,metrics=shared.rank_metrics(predictions,'localization');improved=rank>best_rank
        if improved:
            best_rank,best_epoch,bad=rank,epoch+1,0
            common.save_checkpoint(args.output_dir/'checkpoint-best.pth',model=model.state_dict(),epoch=epoch+1,protocol=protocol,validation=metrics)
            shared.save_rows(args.output_dir/'best_validation_per_image.csv',predictions)
        else:bad+=1
        row.update({'epoch':epoch+1,'val_primary':rank[0],'val_secondary':rank[1],'selected_best':improved,'validation_seconds':seconds})
        history.append(row);shared.save_rows(args.output_dir/'epochs.csv',history)
        common.save_checkpoint(last,model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,
                               protocol=protocol,history=history,best_rank=best_rank,best_epoch=best_epoch,bad=bad,updates=updates)
        print('EPOCH RESULT',json.dumps(row),flush=True)
    selection={'selected_epoch':best_epoch,'validation_primary':best_rank[0],'validation_secondary':best_rank[1],
               'trained_epochs':len(history),'optimizer_attempts':updates,'amp_skips':0,'successful_updates':updates,
               'checkpoint_sha256':common.sha(args.output_dir/'checkpoint-best.pth'),'test_used_for_selection':False}
    common.write(args.output_dir/'selection.json',selection);print('TRAINING COMPLETE',json.dumps(selection),flush=True)


def evaluate(args):
    protocol=common.read(args.output_dir/'protocol.json');selection=common.read(args.output_dir/'selection.json')
    checkpoint=args.output_dir/'checkpoint-best.pth'
    assert common.sha(checkpoint)==selection['checkpoint_sha256']
    for path,digest in common.read(args.output_dir/'source_manifest.json').items():assert common.sha(ROOT/path)==digest,path
    assert args.batch_size==protocol['batch_size']
    hashes={s:common.sha(args.data_root/(s+'.json')) for s in ('test','test-pixiv')}
    directory=args.output_dir/'test'
    if (directory/'metrics.json').exists():
        cached=common.read(directory/'metrics.json')
        assert cached['checkpoint_sha256']==selection['checkpoint_sha256'] and cached['test_manifest_hashes']==hashes
        print('Reusing locked test output.',flush=True);return
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['protocol']==protocol
    model=shared.UNet().to(args.device);model.load_state_dict(saved['model'],strict=True)
    rows=shared.task_rows(args.data_root,'test','localization');assert len(rows)==4174
    predictions,seconds=infer(model,rows,args,True)
    result={'task':'localization','epoch':saved['epoch'],'checkpoint_sha256':selection['checkpoint_sha256'],
            'test_manifest_hashes':hashes,'metrics':{s:shared.pixel_metrics([r for r in predictions if r['category']=='inpaint' and (s=='all' or r['subset']==s)]) for s in ('all','generated','pixiv')},
            'inference_seconds':seconds,'parameters':sum(p.numel() for p in model.parameters()),
            'images_evaluated':len(rows),'test_used_for_selection':False,
            'small_region':shared.pixel_metrics([r for r in predictions if r['category']=='inpaint' and r['mask_area']<=.05]),
            't2i_reference':shared.pixel_metrics([r for r in predictions if r['category']=='t2i']),
            'real_mean_pred_area':float(np.mean([r['pred_area'] for r in predictions if r['category']=='real']))}
    shared.save_rows(directory/'per_image.csv',predictions);common.write(directory/'metrics.json',result)
    print('TEST RESULT',json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage',choices=['plan','benchmark','train','evaluate'],required=True)
    parser.add_argument('--data_root',type=Path,default=ROOT/'data512')
    parser.add_argument('--output_dir',type=Path,default=ROOT/'.local_demo/task_baselines/localization')
    parser.add_argument('--batch_size',type=int,default=4);parser.add_argument('--accum_iter',type=int,default=8)
    parser.add_argument('--lr',type=float,default=1e-3);parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--patience',type=int,default=3);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--num_workers',type=int,default=2);parser.add_argument('--device',default='cuda')
    args=parser.parse_args();args.task='localization'
    if not args.device.startswith('cuda') or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The registered recipe requires CUDA BF16 support')
    torch.set_num_threads(4);common.seed_all(args.seed)
    if args.stage=='evaluate':evaluate(args);return
    training,validation,protocol=plan(args)
    if args.stage=='plan':return
    if args.stage=='benchmark':
        indices=torch.randperm(len(training),generator=torch.Generator().manual_seed(args.seed))[:64].tolist()
        model=shared.UNet().to(args.device);before=model.head.weight.detach().cpu().clone()
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        result=train_epoch(model,optimizer,[training[i] for i in indices],args,0,0,True)
        result.update({'examples':64,'finite_loss':math.isfinite(result['train_loss']),'head_updated':not torch.equal(before,model.head.weight.detach().cpu())})
        common.write(args.output_dir/'benchmark.json',result);print('BF16 BENCHMARK',json.dumps(result),flush=True);return
    train(args,training,validation,protocol)


if __name__=='__main__':main()
