"""Independent RGB baselines for pixel localization and four-class source attribution."""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'script'))

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18, ResNet18_Weights

import resnet18_baseline as common
from evaluate import pixel_scores, pixel_metrics, source_metrics
from src.transforms import get_albu_transforms

CLASS_NAMES = ['Real', 'FLUX', 'SDXL', 'SD']


def safe_path(data_root, path, folder):
    path = str(path).replace('\\', '/')
    if path.split('/')[0] != folder or not (data_root / path).resolve().is_relative_to(data_root.resolve()):
        raise ValueError(f'Invalid split path: {path}')
    return path


def task_rows(data_root, split, task):
    rows = common.rows_for(data_root, split)
    mask_paths = {}
    for folder in (split, split + '-pixiv'):
        for entry in common.read(data_root / (folder + '.json')):
            paths = entry.get('inpaint')
            if not paths or paths == 'null':
                continue
            for path in paths:
                if not entry.get('mask') or entry['mask'] == 'null':
                    raise ValueError(f'Missing mask entry: {path}')
                mask_paths[safe_path(data_root, path, folder)] = safe_path(data_root, entry['mask'], folder)
    for row in rows:
        row['mask_path'] = mask_paths.get(row['path'], '')
        path = row['path']
        if row['category'] == 'real':
            label = 0
        elif row['subset'] == 'pixiv':
            label = -100
        elif 'FLUX' in path:
            label = 1
        elif any(name in path for name in ('SDXL', 'Pony', 'Illustrious')):
            label = 2
        elif 'SD' in path:
            label = 3
        else:
            raise ValueError(f'Unknown generated source: {path}')
        row['source_label'] = label
        if row['category'] == 'inpaint' and not row['mask_path']:
            raise ValueError(f'Missing inpainting mask: {path}')
    return [row for row in rows if task != 'source' or row['source_label'] != -100]


class TaskDataset(Dataset):
    def __init__(self, rows, data_root, task, training=False):
        self.rows, self.data_root, self.task = rows, data_root, task
        self.augment = get_albu_transforms('train') if training else None
        self.resize = get_albu_transforms('resize', (512, 512))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.data_root / row['path']) as file:
            image = np.array(file.convert('RGB'))
        if self.task == 'source':
            if self.augment:
                image = self.augment(image=image)['image']
            image = self.resize(image=image)['image']
            return image, row['source_label'], index
        if row['category'] == 'inpaint':
            with Image.open(self.data_root / row['mask_path']) as file:
                mask = np.array(file.convert('RGB'))
            if mask.shape[:2] != image.shape[:2]:
                raise ValueError(f'Mask shape mismatch: {row["path"]}')
            mask = (mask.mean(axis=2) > 127.5).astype(np.uint8)
        else:
            mask = np.full(image.shape[:2], int(row['category'] != 'real'), dtype=np.uint8)
        if self.augment:
            transformed = self.augment(image=image, mask=mask)
            image, mask = transformed['image'], transformed['mask']
        transformed = self.resize(image=image, mask=mask)
        return transformed['image'], transformed['mask'].float().unsqueeze(0), index


class DoubleConv(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Padded U-Net with four down/up stages, BN, transposed convolutions, width 32."""
    def __init__(self):
        super().__init__()
        widths = [32, 64, 128, 256, 512]
        self.encoder = nn.ModuleList([DoubleConv(3 if i == 0 else widths[i-1], width)
                                      for i, width in enumerate(widths)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i-1], 2, stride=2)
                                 for i in range(4, 0, -1)])
        self.decoder = nn.ModuleList([DoubleConv(widths[i], widths[i-1]) for i in range(4, 0, -1)])
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, image):
        features = []
        for i, block in enumerate(self.encoder):
            image = block(image if i == 0 else F.max_pool2d(image, 2))
            features.append(image)
        for up, block, skip in zip(self.up, self.decoder, reversed(features[:-1])):
            image = block(torch.cat([up(image), skip], dim=1))
        return self.head(image)


def model_for(task, pretrained=False):
    if task == 'localization':
        return UNet()
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(512, 4)
    return model


def make_loader(rows, args, training=False, epoch=0):
    return DataLoader(TaskDataset(rows, args.data_root, args.task, training), batch_size=args.batch_size,
                      shuffle=training, drop_last=False, num_workers=args.num_workers, pin_memory=True,
                      worker_init_fn=common.worker_seed,
                      generator=torch.Generator().manual_seed(args.seed + epoch))


def losses(logits, targets, task):
    if task == 'source':
        return F.cross_entropy(logits.float(), targets, reduction='none')
    logits, targets = logits.float(), targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none').mean((1, 2, 3))
    probabilities = logits.sigmoid()
    dice = 1 - (2*(probabilities*targets).sum((1, 2, 3))+1)/(probabilities.sum((1, 2, 3))+targets.sum((1, 2, 3))+1)
    return .5*bce + .5*dice


def rank_metrics(rows, task):
    if task == 'source':
        result = source_metrics(rows)
        return (result['macro_f1'], result['accuracy']), result
    result = pixel_metrics([r for r in rows if r['category'] == 'inpaint'])
    return (result['f1'], result['iou']), result


def infer(model, rows, args, test=False):
    model.eval()
    started = time.perf_counter()
    results = [None] * len(rows)
    # Keep per-image pixel reductions off the GPU to avoid repeated tiny synchronizations.
    with torch.inference_mode():
        for batch, (images, targets, indices) in enumerate(make_loader(rows, args)):
            with torch.autocast('cuda', dtype=torch.float16):
                logits = model(images.to(args.device, non_blocking=True))
                prediction = logits.argmax(1) if args.task == 'source' else logits.sigmoid()
            if not torch.isfinite(logits).all():
                raise RuntimeError('Non-finite model output')
            prediction = prediction.cpu()
            for i, index in enumerate(indices.tolist()):
                row = dict(rows[index])
                if args.task == 'source':
                    row['source_pred'] = int(prediction[i])
                else:
                    probability, mask = prediction[i, 0], targets[i, 0]
                    row['pred_area'] = float((probability > .5).float().mean())
                    row['mask_area'] = float(mask.mean())
                    if row['category'] != 'real':
                        row.update(pixel_scores(probability, mask, .5, test and row['category'] == 'inpaint'))
                results[index] = row
            if (batch+1) % 128 == 0:
                print(f'EVAL {min((batch+1)*args.batch_size,len(rows))}/{len(rows)}', flush=True)
    return results, time.perf_counter()-started


def save_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plan(args):
    training = task_rows(args.data_root, 'train', args.task)
    validation = task_rows(args.data_root, 'val', args.task)
    validation = [r for r in validation if args.task == 'source' or r['category'] == 'inpaint']
    assert len(training) > 30000 and len(validation) > 1500
    assert {r['path'] for r in training}.isdisjoint(r['path'] for r in validation)
    for row in training + validation:
        if not (args.data_root/row['path']).is_file():
            raise FileNotFoundError(row['path'])
        if args.task == 'localization' and row['mask_path'] and not (args.data_root/row['mask_path']).is_file():
            raise FileNotFoundError(row['mask_path'])
    pretrained_hash = None
    if args.task == 'source':
        cached = Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
        if not cached.exists():
            model_for('source', True)
        pretrained_hash = common.sha(cached)
        assert pretrained_hash == 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    protocol = {
        'task': args.task, 'model': 'ResNet-18, Linear(512,4)' if args.task == 'source' else 'U-Net width32, BN, padded conv, transposed upsampling, four down/up stages',
        'initialization': 'ImageNet-1K V1' if args.task == 'source' else 'PyTorch random initialization',
        'pretrained_sha256': pretrained_hash, 'classes': CLASS_NAMES if args.task == 'source' else ['authentic pixel','AI pixel'],
        'image_size':512, 'input':'complete RGB, ImageNet normalization, no center crop',
        'augmentation':'existing RandomScale/JPEG; jointly transform image and mask',
        'mask_rule':'raw=zeros, t2i=ones, inpaint=RGB mean>127.5; nearest-neighbor resize',
        'loss':'unweighted cross entropy' if args.task == 'source' else '0.5 pixel-mean BCEWithLogits + 0.5 per-image soft Dice; smoothing=1',
        'train_images':len(training), 'validation_images':len(validation),
        'training_category_counts':dict(Counter(r['category'] for r in training)),
        'training_source_counts':dict(Counter(str(r['source_label']) for r in training)),
        'batch_size':args.batch_size, 'accum_iter':args.accum_iter, 'effective_batch':args.batch_size*args.accum_iter,
        'seed':args.seed, 'num_workers':args.num_workers, 'max_epochs':args.epochs, 'patience':args.patience,
        'optimizer':'AdamW all parameters', 'lr':args.lr, 'min_lr':1e-6, 'weight_decay':1e-4,
        'scheduler':'cosine over planned optimizer attempts; no warmup', 'amp':'float16 CUDA, initial scale1024',
        'sampling':'without replacement; every eligible training image once per epoch; retain partial batch',
        'selection':'validation Macro-F1; accuracy tie-break' if args.task == 'source' else 'validation mean inpainting pixel F1 at0.5; IoU tie-break',
        'threshold':None if args.task == 'source' else .5, 'test_used_for_selection':False,
        'unknown_source_rule':'exclude Pixiv AI (-100); retain Pixiv real as Real',
        'manifest_hashes':{s:common.sha(args.data_root/(s+'.json')) for s in ('train','train-pixiv','val','val-pixiv')},
        'torch':torch.__version__}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common.register(args.output_dir/'protocol.json', protocol)
    sources = ['script/task_baselines.py','script/resnet18_baseline.py','src/transforms/iml_transforms.py','script/evaluate.py']
    common.register(args.output_dir/'source_manifest.json',{p:common.sha(ROOT/p) for p in sources})
    print('REGISTERED',json.dumps(protocol),flush=True)
    return training, validation, protocol


def train_epoch(model, optimizer, scaler, training, args, epoch, updates, benchmark=False):
    common.seed_all(args.seed+epoch)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batches = make_loader(training,args,True,epoch)
    maximum = args.epochs*math.ceil(len(training)/(args.batch_size*args.accum_iter))
    seen, total, skipped, steps = 0, 0., 0, []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for i,(images,targets,indices) in enumerate(batches):
        group_size = min(args.batch_size*args.accum_iter,len(training)-(i//args.accum_iter)*args.batch_size*args.accum_iter)
        lr = 1e-6+.5*(args.lr-1e-6)*(1+math.cos(math.pi*updates/maximum))
        for group in optimizer.param_groups:
            group['lr'] = lr
        with torch.autocast('cuda',dtype=torch.float16):
            logits = model(images.to(args.device,non_blocking=True))
            loss = losses(logits,targets.to(args.device,non_blocking=True),args.task).sum()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        scaler.scale(loss/group_size).backward()
        total += float(loss.detach()); seen += len(images)
        if (i+1)%args.accum_iter == 0 or i+1 == len(batches):
            old = scaler.get_scale()
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            did_skip = scaler.get_scale()<old
            skipped += int(did_skip); updates += 1
            steps.append({'optimizer_attempt':updates,'images_seen':seen,'loss':total/seen,'lr':lr,'amp_scale':scaler.get_scale(),'skipped':did_skip})
        if (i+1)%128 == 0 or i+1 == len(batches):
            print(f'TRAIN {args.task} epoch{epoch+1} {seen}/{len(training)} loss={total/seen:.5f} elapsed={time.perf_counter()-started:.0f}s peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB',flush=True)
    save_rows(args.output_dir/('benchmark_steps.csv' if benchmark else f'steps/epoch_{epoch+1:02d}.csv'),steps)
    return {'train_loss':total/seen,'optimizer_attempts':updates,'amp_skips':skipped,'train_seconds':time.perf_counter()-started,
            'images_seen':seen,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}


def train(args, training, validation, protocol):
    if (args.output_dir/'selection.json').exists():
        print('Selection locked; training already complete.',flush=True)
        return
    benchmark = common.read(args.output_dir/'benchmark.json')
    assert benchmark['head_updated'] and benchmark['finite_loss'] and benchmark['amp_skips']==0
    common.seed_all(args.seed)
    model = model_for(args.task,True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda',init_scale=1024.)
    history, best_rank, best_epoch, bad, updates, skips, start = [],(-1.,-1.),0,0,0,0,0
    last = args.output_dir/'checkpoint-last.pth'
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=False)
        assert saved['protocol']==protocol
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler'])
        history,best_rank,best_epoch,bad,updates,skips,start = (saved[k] for k in ('history','best_rank','best_epoch','bad','updates','skips','epoch'))
        best_rank = tuple(best_rank)
    for epoch in range(start,args.epochs):
        if bad>=args.patience:
            break
        row = train_epoch(model,optimizer,scaler,training,args,epoch,updates)
        updates = row['optimizer_attempts']; skips += row['amp_skips']
        predictions,seconds = infer(model,validation,args)
        rank,metrics = rank_metrics(predictions,args.task)
        improved = rank>best_rank
        if improved:
            best_rank,best_epoch,bad = rank,epoch+1,0
            common.save_checkpoint(args.output_dir/'checkpoint-best.pth',model=model.state_dict(),epoch=epoch+1,protocol=protocol,validation=metrics)
            save_rows(args.output_dir/'best_validation_per_image.csv',predictions)
        else:
            bad += 1
        row.update({'epoch':epoch+1,'val_primary':rank[0],'val_secondary':rank[1],'selected_best':improved,'validation_seconds':seconds})
        history.append(row); save_rows(args.output_dir/'epochs.csv',history)
        common.save_checkpoint(last,model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,
                               protocol=protocol,history=history,best_rank=best_rank,best_epoch=best_epoch,bad=bad,updates=updates,skips=skips)
        print('EPOCH RESULT',json.dumps(row),flush=True)
    selection = {'selected_epoch':best_epoch,'validation_primary':best_rank[0],'validation_secondary':best_rank[1],
                 'trained_epochs':len(history),'optimizer_attempts':updates,'amp_skips':skips,'successful_updates':updates-skips,
                 'checkpoint_sha256':common.sha(args.output_dir/'checkpoint-best.pth'),'test_used_for_selection':False}
    common.write(args.output_dir/'selection.json',selection)
    print('TRAINING COMPLETE',json.dumps(selection),flush=True)


def evaluate(args):
    protocol = common.read(args.output_dir/'protocol.json')
    selection = common.read(args.output_dir/'selection.json')
    checkpoint = args.output_dir/'checkpoint-best.pth'
    assert common.sha(checkpoint)==selection['checkpoint_sha256']
    for name,digest in common.read(args.output_dir/'source_manifest.json').items():
        assert common.sha(ROOT/name)==digest,name
    assert args.task==protocol['task'] and args.batch_size==protocol['batch_size']
    test_hashes = {s:common.sha(args.data_root/(s+'.json')) for s in ('test','test-pixiv')}
    test_dir = args.output_dir/'test'
    if (test_dir/'metrics.json').exists():
        previous = common.read(test_dir/'metrics.json')
        assert previous['checkpoint_sha256']==selection['checkpoint_sha256'] and previous['test_manifest_hashes']==test_hashes
        print('Reusing locked test output.',flush=True)
        return
    rows = task_rows(args.data_root,'test',args.task)
    saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['protocol']==protocol
    model = model_for(args.task).to(args.device)
    model.load_state_dict(saved['model'],strict=True)
    predictions,seconds = infer(model,rows,args,True)
    aggregate = {}
    for subset in ('all','generated','pixiv'):
        selected = [r for r in predictions if subset=='all' or r['subset']==subset]
        aggregate[subset] = source_metrics(selected) if args.task=='source' else pixel_metrics([r for r in selected if r['category']=='inpaint'])
    result = {'task':args.task,'epoch':saved['epoch'],'checkpoint_sha256':selection['checkpoint_sha256'],
              'test_manifest_hashes':test_hashes,'metrics':aggregate,'inference_seconds':seconds,
              'parameters':sum(p.numel() for p in model.parameters()),'images_evaluated':len(rows),'test_used_for_selection':False}
    if args.task=='localization':
        result['small_region'] = pixel_metrics([r for r in predictions if r['category']=='inpaint' and r['mask_area']<=.05])
        result['t2i_reference'] = pixel_metrics([r for r in predictions if r['category']=='t2i'])
        result['real_mean_pred_area'] = float(np.mean([r['pred_area'] for r in predictions if r['category']=='real']))
    save_rows(test_dir/'per_image.csv',predictions)
    common.write(test_dir/'metrics.json',result)
    print('TEST RESULT',json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--task',choices=['source','localization'],required=True)
    parser.add_argument('--stage',choices=['plan','benchmark','train','evaluate'],required=True)
    parser.add_argument('--data_root',type=Path,default=ROOT/'data512')
    parser.add_argument('--output_dir',type=Path)
    parser.add_argument('--batch_size',type=int)
    parser.add_argument('--accum_iter',type=int)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--patience',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--num_workers',type=int,default=2)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    args.output_dir = args.output_dir or ROOT/'.local_demo/task_baselines'/args.task
    args.batch_size = args.batch_size or (8 if args.task=='source' else 4)
    args.accum_iter = args.accum_iter or (4 if args.task=='source' else 8)
    args.lr = args.lr or (1e-4 if args.task=='source' else 1e-3)
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('This registered training recipe requires CUDA')
    torch.set_num_threads(4)
    common.seed_all(args.seed)
    if args.stage=='evaluate':
        evaluate(args)
        return
    training,validation,protocol = plan(args)
    if args.stage=='plan':
        return
    if args.stage=='benchmark':
        sample = [training[i] for i in torch.randperm(len(training),generator=torch.Generator().manual_seed(args.seed))[:64].tolist()]
        model = model_for(args.task,True).to(args.device)
        head = model.fc if args.task=='source' else model.head
        before = head.weight.detach().cpu().clone()
        optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda',init_scale=1024.)
        result = train_epoch(model,optimizer,scaler,sample,args,0,0,True)
        result.update({'finite_loss':math.isfinite(result['train_loss']),'head_updated':not torch.equal(before,head.weight.detach().cpu()),'examples':len(sample)})
        common.write(args.output_dir/'benchmark.json',result)
        print('BENCHMARK',json.dumps(result),flush=True)
        return
    train(args,training,validation,protocol)


if __name__=='__main__':
    main()
