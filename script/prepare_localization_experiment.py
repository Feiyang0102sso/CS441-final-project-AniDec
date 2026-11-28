"""Verify extracted train/validation files and prepare localization experiment metadata."""
import argparse
import io
import json
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'train-pixiv', 'val', 'val-pixiv')


def archive_entries(path):
    """Read size/CRC metadata, including Info-ZIP Unicode path extra fields."""
    entries = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            extra = info.extra
            while len(extra) >= 4:
                kind, size = struct.unpack_from('<HH', extra)
                payload, extra = extra[4:4 + size], extra[4 + size:]
                if kind == 0x7075 and len(payload) >= 5 and payload[0] == 1:
                    encoding = 'utf-8' if info.flag_bits & 0x800 else 'cp437'
                    raw = info.orig_filename.encode(encoding)
                    if zlib.crc32(raw) == struct.unpack_from('<I', payload, 1)[0]:
                        name = payload[5:].decode('utf-8')
            name = name.replace('\\', '/')
            if name in entries:
                raise ValueError(f'Duplicate archive entry: {name}')
            entries[name] = {'size': info.file_size, 'crc': info.CRC}
    return entries


def safe_path(data_root, relative):
    relative = PurePosixPath(relative.replace('\\', '/'))
    target = (data_root / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(data_root.resolve()):
        raise ValueError(f'Unsafe dataset path: {relative}')
    return target


def verify_file(data_root, relative, expected, is_mask):
    data = safe_path(data_root, relative).read_bytes()
    if len(data) != expected['size'] or zlib.crc32(data) != expected['crc']:
        raise ValueError(f'ZIP size/CRC mismatch: {relative}')
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.size != (512, 512):
            raise ValueError(f'Expected 512x512 image: {relative}')
        area = float((np.asarray(image.convert('RGB')).mean(axis=2) > 127.5).mean()) if is_mask else None
    return relative, area


def prepare(manifest_dir, data_root, workspace, entries, workers=4):
    required, masks, manifests = set(), set(), {}
    for split in SPLITS:
        content = (manifest_dir / f'{split}.json').read_text(encoding='utf-8-sig')
        manifests[split] = content
        for record in json.loads(content):
            for field in ('raw', 'mask', 'inpaint', 't2i'):
                values = record.get(field)
                if not values or values == 'null':
                    continue
                for value in values if isinstance(values, list) else [values]:
                    relative = str(PurePosixPath(value.replace('\\', '/')))
                    safe_path(data_root, relative)
                    if PurePosixPath(relative).parts[0] != split:
                        raise ValueError(f'Wrong split in {split}.json: {relative}')
                    required.add(relative)
                    if field == 'mask':
                        masks.add(relative)
    for relative in required:
        if 'data512/' + relative not in entries:
            raise ValueError(f'File absent from archive metadata: {relative}')
    areas = {}
    ordered = sorted(required)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = pool.map(lambda name: verify_file(data_root, name, entries['data512/' + name], name in masks), ordered)
        for count, (relative, area) in enumerate(tasks, 1):
            if area is not None:
                areas[relative] = area
            if count % 2000 == 0 or count == len(ordered):
                print(f'Verified {count}/{len(ordered)} files', flush=True)
    output = workspace / 'small_region_experiment'
    output.mkdir(parents=True, exist_ok=True)
    (workspace / 'manifests').mkdir(exist_ok=True)
    summary = {'files': len(required), 'images': len(required - masks), 'masks': len(masks),
               'crc_verified': True, 'fully_decoded': True, 'dimensions': [512, 512]}
    generated = {output / 'mask_areas.json': json.dumps(areas, indent=2),
                 output / 'data_preflight.json': json.dumps(summary, indent=2)}
    generated.update({workspace / 'manifests' / f'{split}.json': content for split, content in manifests.items()})
    # Refuse to replace metadata belonging to a different registered experiment.
    for path, content in generated.items():
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != json.loads(content):
            raise ValueError(f'Existing experiment metadata differs: {path}')
    for path, content in generated.items():
        if not path.exists():
            path.write_text(content, encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive_zip', type=Path, help='Single-volume ZIP containing data512/ paths')
    source.add_argument('--archive_index', type=Path, help='Original ZIP metadata JSON: path -> {size, crc}')
    parser.add_argument('--manifest_dir', type=Path, default=ROOT / 'data512')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    entries = archive_entries(args.archive_zip) if args.archive_zip else json.loads(args.archive_index.read_text(encoding='utf-8'))
    print(json.dumps(prepare(args.manifest_dir, ROOT / 'data512', ROOT / '.local_demo', entries, args.workers), indent=2))


if __name__ == '__main__':
    main()
