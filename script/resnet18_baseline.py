"""Train and evaluate an RGB-only ResNet-18 baseline for real/AI classification."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src.transforms import get_albu_transforms


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(path, value):
    if path.exists():
        assert read(path) == value, f'Registered settings changed: {path}'
    else:
        write(path, value)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def rows_for(data_root, split):
    rows = []
    for folder in (split, split + '-pixiv'):
        for entry in read(data_root / (folder + '.json')):
            for field, category in (('raw', 'real'), ('inpaint', 'inpaint'), ('t2i', 't2i')):
                values = entry.get(field)
                if not values or values == 'null':
                    continue
                for value in values if isinstance(values, list) else [values]:
                    path = str(value).replace('\\', '/')
                    target = (data_root / path).resolve()
                    if not target.is_relative_to(data_root.resolve()) or path.split('/')[0] != folder:
                        raise ValueError(f'Invalid split path: {path}')
                    generator = 'Real' if category == 'real' else 'Pixiv AI' if folder.endswith('pixiv') else (
                        'FLUX' if 'FLUX' in path else 'SDXL' if 'SDXL' in path else 'SD')
                    rows.append({'path': path, 'subset': 'pixiv' if folder.endswith('pixiv') else 'generated',
                                 'category': category, 'generator': generator, 'label': int(category != 'real')})
    assert len({row['path'] for row in rows}) == len(rows), 'Duplicate image references'
    return rows


class RGBDataset(Dataset):
    def __init__(self, rows, data_root, image_size, training=False):
        self.rows, self.data_root = rows, data_root
        self.augment = get_albu_transforms('train') if training else None
        self.resize = get_albu_transforms('resize', (image_size, image_size))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        # Fail on a bad file rather than substituting an image with another label.
        with Image.open(self.data_root / row['path']) as image:
            image = np.array(image.convert('RGB'))
        if self.augment is not None:
            image = self.augment(image=image)['image']
        tensor = self.resize(image=image)['image']
        return tensor, float(row['label']), index


def loader(rows, args, training=False, epoch=0):
    return DataLoader(RGBDataset(rows, args.data_root, args.image_size, training),
                      batch_size=args.batch_size, shuffle=training, drop_last=False,
                      num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'),
                      worker_init_fn=worker_seed, generator=torch.Generator().manual_seed(args.seed + epoch))


def model_for(pretrained=False):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


def metrics(rows, probabilities, threshold=.5):
    labels = np.array([row['label'] for row in rows])
    probabilities = np.asarray(probabilities)
    predicted = (probabilities > threshold).astype(int)
    result = {'images': len(rows), 'real': int((labels == 0).sum()), 'ai': int((labels == 1).sum()),
              'accuracy': float(accuracy_score(labels, predicted)), 'f1': float(f1_score(labels, predicted, zero_division=0)),
              'precision': float(precision_score(labels, predicted, zero_division=0)),
              'recall': float(recall_score(labels, predicted, zero_division=0)),
              'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1]).tolist()}
    if len(np.unique(labels)) == 2:
        result['auc'] = float(roc_auc_score(labels, probabilities))
    if (labels == 0).any():
        result['false_positive_rate'] = float(predicted[labels == 0].mean())
    return result


def inference(model, rows, args):
    model.eval()
    probabilities = np.empty(len(rows), dtype=np.float64)
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_index, (images, labels, indices) in enumerate(loader(rows, args)):
            images = images.to(args.device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.device.startswith('cuda')):
                logits = model(images).squeeze(1)
                probability = torch.sigmoid(logits)
            if not torch.isfinite(probability).all():
                raise RuntimeError('Non-finite prediction')
            probabilities[indices.numpy()] = probability.float().cpu().numpy()
            if (batch_index + 1) % 128 == 0:
                print(f'EVAL {min((batch_index+1)*args.batch_size,len(rows))}/{len(rows)}', flush=True)
    return probabilities, time.perf_counter() - started


def save_checkpoint(path, **value):
    temporary = path.with_suffix('.part')
    torch.save(value, temporary)
    temporary.replace(path)


def csv_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plan(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training, validation = rows_for(args.data_root, 'train'), rows_for(args.data_root, 'val')
    assert len(training) == 33383 and len(validation) == 4174
    assert {row['path'] for row in training}.isdisjoint(row['path'] for row in validation)
    weights = ResNet18_Weights.IMAGENET1K_V1
    cached = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
    if not cached.exists():
        model_for(pretrained=True)
    pretrained_hash = sha(cached)
    assert pretrained_hash.startswith('f37072fd')
    protocol = {'model': 'torchvision ResNet-18; fc=Linear(512,1)', 'task': 'RGB real/AI classification only',
                'image_size': args.image_size, 'input': 'RGB, complete image, bilinear resize; no center crop',
                'normalization': 'ImageNet mean/std', 'augmentation': 'existing train RandomScale and JPEG compression',
                'pretraining': 'ImageNet-1K V1', 'pretrained_sha256': pretrained_hash,
                'batch_size': args.batch_size, 'accum_iter': args.accum_iter, 'num_workers': args.num_workers,
                'max_epochs': args.epochs, 'early_stopping_patience': args.patience, 'seed': args.seed,
                'learning_rate': args.lr, 'min_learning_rate': args.min_lr, 'weight_decay': args.weight_decay,
                'optimizer': 'AdamW, betas=(0.9,0.999), all parameters trainable',
                'scheduler': 'cosine over planned optimizer attempts; no warmup', 'loss': 'unweighted BCEWithLogits',
                'amp_initial_scale': 1024., 'amp_dtype': 'float16 on CUDA, including probability output',
                'threshold': .5, 'selection': 'highest validation ROC-AUC; break exact ties with fixed-threshold F1',
                'sampling': 'shuffle once per epoch without replacement; include final partial batch',
                'train_images': len(training), 'validation_images': len(validation),
                'train_counts': dict(Counter(row['category'] for row in training)),
                'validation_counts': dict(Counter(row['category'] for row in validation)),
                'manifest_hashes': {split: sha(args.data_root / (split+'.json'))
                                    for split in ('train', 'train-pixiv', 'val', 'val-pixiv')},
                'torch': torch.__version__, 'torchvision_weights': weights.name,
                'test_used_for_selection': False, 'mask_and_source_metrics': 'not applicable'}
    register(args.output_dir / 'protocol.json', protocol)
    print('BASELINE PROTOCOL', json.dumps(protocol), flush=True)
    return training, validation, protocol


def train_epoch(model, optimizer, scaler, training, args, epoch, updates, benchmark=False):
    seed_all(args.seed + epoch)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batches = loader(training, args, True, epoch)
    total_attempts = args.epochs * math.ceil(len(training) / (args.batch_size * args.accum_iter))
    loss_total, skips, seen = 0., 0, 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    steps = []
    for i, (images, targets, indices) in enumerate(batches):
        group_start = (i // args.accum_iter) * args.accum_iter * args.batch_size
        group_size = min(args.batch_size * args.accum_iter, len(training) - group_start)
        lr = args.min_lr + .5*(args.lr-args.min_lr)*(1+math.cos(math.pi*updates/max(total_attempts,1)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        images, targets = images.to(args.device, non_blocking=True), targets.to(args.device, dtype=torch.float32, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(images).squeeze(1)
            loss_sum = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='sum')
        if not torch.isfinite(loss_sum):
            raise RuntimeError(f'Non-finite training loss at epoch {epoch+1}, batch {i}')
        scaler.scale(loss_sum / group_size).backward()
        loss_total += float(loss_sum.detach())
        seen += len(images)
        if (i+1) % args.accum_iter == 0 or i+1 == len(batches):
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            skipped = scaler.get_scale() < old_scale
            skips += int(skipped)
            updates += 1
            steps.append({'optimizer_attempt': updates, 'images_seen': seen, 'mean_loss': loss_total/seen,
                          'lr': lr, 'amp_scale': scaler.get_scale(), 'skipped': bool(skipped)})
        if (i+1) % 128 == 0 or i+1 == len(batches):
            print(f'TRAIN epoch={epoch+1} {seen}/{len(training)} loss={loss_total/seen:.5f} '
                  f'elapsed={time.perf_counter()-started:.0f}s peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB', flush=True)
    step_path = args.output_dir / 'benchmark_steps.csv' if benchmark else args.output_dir / 'steps' / f'epoch_{epoch+1:02d}.csv'
    csv_write(step_path, steps)
    return {'train_loss': loss_total/seen, 'optimizer_attempts': updates, 'amp_skips': skips,
            'train_seconds': time.perf_counter()-started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}


def train(args, training, validation, protocol):
    sources = ['script/resnet18_baseline.py', 'src/transforms/iml_transforms.py']
    register(args.output_dir / 'source_manifest.json', {name: sha(ROOT/name) for name in sources})
    if (args.output_dir / 'selection.json').exists():
        print('Training already completed; selection is locked.', flush=True)
        return
    benchmark = read(args.output_dir / 'benchmark.json')
    assert benchmark['head_updated'] and benchmark['finite_loss']
    seed_all(args.seed)
    model = model_for(pretrained=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    history, best_rank, best_epoch, bad_epochs, updates, total_skips, start_epoch = [], (-1.,-1.), 0, 0, 0, 0, 0
    last = args.output_dir / 'checkpoint-last.pth'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        assert saved['protocol'] == protocol
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        history, best_rank, best_epoch = saved['history'], tuple(saved['best_rank']), saved['best_epoch']
        bad_epochs, updates, total_skips, start_epoch = saved['bad_epochs'], saved['updates'], saved['total_skips'], saved['epoch']
        print('RESUMING AFTER EPOCH', start_epoch, flush=True)
    for epoch in range(start_epoch, args.epochs):
        if bad_epochs >= args.patience:
            break
        row = train_epoch(model, optimizer, scaler, training, args, epoch, updates)
        updates = row['optimizer_attempts']
        total_skips += row['amp_skips']
        probabilities, seconds = inference(model, validation, args)
        result = metrics(validation, probabilities)
        rank = (result['auc'], result['f1'])
        improved = rank > best_rank
        if improved:
            best_rank, best_epoch, bad_epochs = rank, epoch+1, 0
            save_checkpoint(args.output_dir / 'checkpoint-best.pth', model=model.state_dict(),
                            epoch=epoch+1, protocol=protocol, validation=result)
            csv_write(args.output_dir / 'best_validation_per_image.csv',
                      [{**info, 'prob': float(prob)} for info, prob in zip(validation, probabilities)])
        else:
            bad_epochs += 1
        row.update({'epoch': epoch+1, 'val_auc': result['auc'], 'val_f1': result['f1'],
                    'val_accuracy': result['accuracy'], 'val_fpr': result['false_positive_rate'],
                    'validation_seconds': seconds, 'selected_best': improved})
        history.append(row)
        csv_write(args.output_dir / 'epochs.csv', history)
        save_checkpoint(last, model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch+1, protocol=protocol, history=history, best_rank=best_rank, best_epoch=best_epoch,
                        bad_epochs=bad_epochs, updates=updates, total_skips=total_skips)
        print('EPOCH RESULT', json.dumps(row), flush=True)
    write(args.output_dir / 'selection.json', {'selected_epoch': best_epoch, 'validation_auc': best_rank[0],
          'validation_f1': best_rank[1], 'trained_epochs': len(history), 'optimizer_attempts': updates,
          'successful_optimizer_steps': updates-total_skips, 'amp_skips': total_skips,
          'checkpoint_sha256': sha(args.output_dir / 'checkpoint-best.pth'), 'test_used_for_selection': False})
    print('BASELINE TRAINING COMPLETE', json.dumps(read(args.output_dir/'selection.json')), flush=True)


def evaluate(args):
    selection = read(args.output_dir / 'selection.json')
    checkpoint = args.output_dir / 'checkpoint-best.pth'
    assert sha(checkpoint) == selection['checkpoint_sha256']
    test = rows_for(args.data_root, 'test')
    assert len(test) == 4174
    directory = args.output_dir / 'test'
    if (directory/'metrics.json').exists():
        assert read(directory/'metrics.json')['checkpoint_sha256'] == selection['checkpoint_sha256']
        print('Reusing the locked candidate test evaluation.', flush=True)
        return
    seed_all(args.seed)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = model_for().to(args.device)
    model.load_state_dict(saved['model'], strict=True)
    probabilities, seconds = inference(model, test, args)
    result = {'checkpoint_sha256': selection['checkpoint_sha256'], 'epoch': saved['epoch'], 'threshold': .5,
              'detection': {subset: metrics([row for row in test if subset=='all' or row['subset']==subset],
                             [prob for row,prob in zip(test,probabilities) if subset=='all' or row['subset']==subset])
                            for subset in ('all','generated','pixiv')},
              'by_generator': {}, 'test_manifest_hashes': {split: sha(args.data_root/(split+'.json')) for split in ('test','test-pixiv')},
              'inference_seconds': seconds, 'parameters': sum(p.numel() for p in model.parameters()),
              'source_attribution': 'not applicable', 'localization': 'not applicable'}
    for generator in ('FLUX','SDXL','SD','Pixiv AI'):
        scores = [prob for row,prob in zip(test,probabilities) if row['generator']==generator]
        result['by_generator'][generator] = {'images': len(scores), 'detection_rate': float(np.mean(np.array(scores)>.5))}
    csv_write(directory/'per_image.csv', [{**row,'prob':float(prob)} for row,prob in zip(test,probabilities)])
    write(directory/'metrics.json', result)
    print('BASELINE TEST RESULT', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=['plan','benchmark','train','evaluate'], required=True)
    parser.add_argument('--data_root', type=Path, default=ROOT/'data512')
    parser.add_argument('--output_dir', type=Path, default=ROOT/'.local_demo/resnet18_baseline')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--accum_iter', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_all(args.seed)
    if args.stage == 'evaluate':
        protocol = read(args.output_dir/'protocol.json')
        for key in ('image_size','batch_size','seed','num_workers'):
            assert getattr(args,key) == protocol[key]
        evaluate(args)
        return
    training, validation, protocol = plan(args)
    if args.stage == 'plan':
        return
    if args.stage == 'benchmark':
        seed_all(args.seed)
        indices = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed))[:64].tolist()
        model = model_for(pretrained=True).to(args.device)
        before = model.fc.weight.detach().cpu().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
        outcome = train_epoch(model, optimizer, scaler, [training[i] for i in indices], args, 0, 0, True)
        outcome.update({'examples':64,'finite_loss':math.isfinite(outcome['train_loss']),
                        'head_updated':not torch.equal(before,model.fc.weight.detach().cpu())})
        write(args.output_dir/'benchmark.json', outcome)
        print('BASELINE BENCHMARK',json.dumps(outcome),flush=True)
        return
    train(args, training, validation, protocol)


if __name__ == '__main__':
    main()
