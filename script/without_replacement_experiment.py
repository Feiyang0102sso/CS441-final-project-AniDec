"""Compare uniform sampling without replacement with the completed frozen-BN trial."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from script import small_region_experiment as experiment
from script.optimize_localization import freeze_bn_statistics

OLD = ROOT / '.local_demo/small_region_experiment'
INCUMBENT = ROOT / '.local_demo/bn_optimization'
OUT = ROOT / '.local_demo/without_replacement'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(path, value):
    if path.exists():
        assert read(path) == value, f'Registered metadata changed: {path}'
    else:
        path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    areas = OLD / 'mask_areas.json'
    if (OUT / areas.name).exists():
        assert digest(OUT / areas.name) == digest(areas)
    else:
        shutil.copyfile(areas, OUT / areas.name)
    experiment.OUT = OUT
    control = read(INCUMBENT / 'training_protocol.json')
    assert control['learning_rate'] == 1e-5 and control['bn_statistics_frozen']
    for key in experiment.PROTOCOL:
        if key not in ('sampler', 'hypothesis_origin', 'checkpoint_selection'):
            experiment.PROTOCOL[key] = control[key]
    rows = experiment.table('train')
    assert len(rows) == 33383
    assert all(row['path'].startswith(('train/', 'train-pixiv/')) for row in rows)
    draws = control['draws']
    generator = torch.Generator().manual_seed(control['seed'])
    permutation = torch.randperm(len(rows), generator=generator).numpy()
    indices = permutation[:draws]
    target = OUT / 'indices.npy'
    if target.exists():
        assert np.array_equal(np.load(target), indices)
    else:
        np.save(target, indices)
    assert len(indices) == len(np.unique(indices)) == 33376
    control_indices = np.load(OLD / 'control_indices.npy')
    assert digest(OLD / 'control_indices.npy') == control['indices_sha256']
    assert len(control_indices) == len(indices)
    numeric = {key: control[key] for key in experiment.PROTOCOL
               if key not in ('sampler', 'hypothesis_origin', 'checkpoint_selection')}
    small = np.array([row['small'] for row in rows])
    base = read(OLD / 'baseline/validation.json')
    incumbent = read(INCUMBENT / 'optimized/validation.json')
    protocol = {
        **numeric, 'sampling': 'uniform permutation without replacement; omit final seven to preserve update budget',
        'hypothesis': 'Higher unique-image coverage at the same draw/update budget improves localization.',
        'training_pool': len(rows), 'draws': len(indices), 'optimizer_updates': 2086,
        'unique_images': len(np.unique(indices)), 'omitted_images': len(rows) - len(indices),
        'coverage_fraction': len(indices) / len(rows), 'small_draws': int(small[indices].sum()),
        'category_draws': dict(Counter(rows[int(i)]['category'] for i in indices)),
        'control_unique_images': int(len(np.unique(control_indices))),
        'control_small_draws': int(small[control_indices].sum()),
        'indices_sha256': digest(target), 'control_indices_sha256': control['indices_sha256'],
        'checkpoint_sha256': digest(experiment.BASE),
        'control_checkpoint_sha256': digest(INCUMBENT / 'optimized/checkpoint-final.pth'),
        'bn_statistics_frozen': True, 'bn_affine_parameters_trainable': True,
        'overall_f1_reference': 'previous low-LR frozen-BN uniform-with-replacement candidate',
        'overall_f1_minimum': incumbent['overall_f1'] - .005,
        'selection': 'maximize validation small-region F1 among original, incumbent and new candidate passing overall guard',
        'test_used_for_selection': False, 'test_feedback_used_to_adjust_recipe': False,
        'validation_images': base['images'], 'validation_small_images': base['small_images'],
        'manifest_hashes': {split: digest(ROOT / '.local_demo/manifests' / (split + '.json'))
                            for split in ('train', 'train-pixiv', 'val', 'val-pixiv')},
        'mask_areas_sha256': digest(areas), 'data_preflight_sha256': digest(OLD / 'data_preflight.json'),
    }
    assert protocol['checkpoint_sha256'] == control['checkpoint_sha256']
    register(OUT / 'protocol.json', protocol)
    register(OUT / 'omitted_images.json', [rows[int(i)]['path'] for i in permutation[draws:]])
    sources = ['script/without_replacement_experiment.py', 'script/optimize_localization.py',
               'script/small_region_experiment.py', 'src/models/AniDet/AniDet.py',
               'src/models/AniDet/mask_loss.py', 'src/transforms/iml_transforms.py',
               'src/datasets/iml_datasets.py']
    register(OUT / 'source_manifest.json', {name: digest(ROOT / name) for name in sources})
    print('WITHOUT-REPLACEMENT PLAN', json.dumps(protocol), flush=True)
    return indices, protocol


def paired_effect():
    def records(path):
        with path.open(encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    control = records(INCUMBENT / 'optimized/validation_per_image.csv')
    treatment = records(OUT / 'without_replacement/validation_per_image.csv')
    assert len(control) == len(treatment) == 4174
    grouped = defaultdict(list)
    for a, b in zip(control, treatment):
        assert a['path'] == b['path']
        if a['small'] == 'True':
            grouped[a['group']].append(float(b['f1']) - float(a['f1']))
    values = np.array([np.mean(v) for v in grouped.values()])
    assert len(values) == 109 and all(len(v) == 3 for v in grouped.values())
    rng = np.random.default_rng(42)
    bootstrap = values[rng.integers(0, len(values), size=(5000, len(values)))].mean(axis=1)
    result = {'small_f1_without_minus_with_replacement': float(values.mean()),
              'family_bootstrap_95_ci': np.quantile(bootstrap, [.025, .975]).tolist(),
              'families': len(values), 'resamples': 5000, 'seed': 42,
              'retraining_variance_measured': False, 'multiplicity_adjusted': False}
    (OUT / 'paired_effect.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--plan_only', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    experiment.seed_all(42)
    indices, protocol = plan()
    if args.plan_only:
        return
    preflight = read(OLD / 'data_preflight.json')
    assert preflight['images'] == 37557 and preflight['crc_verified'] and preflight['fully_decoded']
    loader = experiment.load_model
    experiment.load_model = lambda checkpoint=experiment.BASE: freeze_bn_statistics(loader(checkpoint))
    if args.benchmark:
        experiment.train_arm('benchmark', indices[:16], protocol, benchmark_steps=16)
        return
    assert read(OUT / 'benchmark.json')['amp_skips'] == 0
    checkpoint = experiment.train_arm('without_replacement', indices, protocol)
    budget = read(OUT / 'without_replacement/training.json')
    assert budget['successful_optimizer_steps'] == 2086 and budget['amp_skips'] == 0
    original = torch.load(experiment.BASE, map_location='cpu', weights_only=False)['model']
    updated = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    buffers = [key for key in original if key.startswith(experiment.MASK_PREFIXES)
               and key.endswith(('.running_mean', '.running_var', '.num_batches_tracked'))]
    assert len(buffers) == 24 and all(torch.equal(original[k], updated[k]) for k in buffers)
    (OUT / 'without_replacement/bn_freeze_verified.json').write_text(
        json.dumps({'buffers': len(buffers), 'unchanged': True}, indent=2), encoding='utf-8')
    del original, updated
    experiment.load_model = loader
    new = experiment.validate(checkpoint, 'without_replacement')
    summaries = {'with_replacement': read(INCUMBENT / 'optimized/validation.json'),
                 'original': read(OLD / 'baseline/validation.json'), 'without_replacement': new}
    assert all(value['frozen_hash'] == new['frozen_hash'] for value in summaries.values())
    eligible = {label: value for label, value in summaries.items()
                if value['overall_f1'] >= protocol['overall_f1_minimum']}
    selected = max(eligible, key=lambda label: eligible[label]['small_f1'])
    selection = {'validation': summaries, 'selected_arm': selected,
                 'selected_checkpoint': summaries[selected]['checkpoint'],
                 'overall_f1_minimum': protocol['overall_f1_minimum'], 'test_used_for_selection': False}
    paired_effect()
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print('WITHOUT-REPLACEMENT SELECTION', json.dumps(selection), flush=True)


if __name__ == '__main__':
    main()
