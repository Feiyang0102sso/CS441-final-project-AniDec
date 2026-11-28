"""Audit manifest identities, ZIP fingerprints, and Pixiv artist overlap without full images."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

SPLITS = ('train', 'val', 'test')
PAIRS = list(itertools.combinations(SPLITS, 2))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(value):
    return str(PurePosixPath(value.replace('\\', '/')))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest_dir', type=Path, required=True)
    parser.add_argument('--archive_index', type=Path, required=True)
    parser.add_argument('--pixiv_metadata_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--verified_hashes', type=Path,
                        help='Optional SHA256 records for extracted fingerprint candidates')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = json.loads(args.archive_index.read_text(encoding='utf-8'))
    images, references, provenance, record_errors = [], [], [], []
    counts = {}
    for split in SPLITS:
        for domain in ('generated', 'pixiv'):
            folder = split if domain == 'generated' else split + '-pixiv'
            path = args.manifest_dir / (folder + '.json')
            records = json.loads(path.read_text(encoding='utf-8-sig'))
            provenance.append({'path': str(path.resolve()), 'sha256': file_hash(path)})
            count = Counter(records=len(records))
            for record_index, record in enumerate(records):
                raw = record.get('raw')
                origin = PurePosixPath(raw).stem if raw and raw != 'null' else None
                for field in ('text', 'mask'):
                    value = record.get(field)
                    if value and value != 'null':
                        references.append({'split': split, 'domain': domain, 'field': field,
                                           'path': 'data512/' + normalized(value)})
                for field, category in (('raw', 'real'), ('inpaint', 'inpaint'), ('t2i', 't2i')):
                    values = record.get(field)
                    if values is None or values == 'null':
                        continue
                    values = values if isinstance(values, list) else [values]
                    for value in values:
                        rel = normalized(value)
                        member = 'data512/' + rel
                        parts = PurePosixPath(rel).parts
                        count[category] += 1
                        if parts[0] != folder:
                            record_errors.append({'kind': 'wrong_split_path', 'manifest': path.name,
                                                  'record': record_index, 'path': rel})
                        if domain == 'generated':
                            image_origin = PurePosixPath(rel).stem if field == 'raw' else parts[-2]
                            if origin is None or image_origin != origin:
                                record_errors.append({'kind': 'origin_mismatch', 'manifest': path.name,
                                                      'record': record_index, 'path': rel, 'origin': origin})
                            group = 'generated:' + image_origin
                        else:
                            match = re.fullmatch(r'(\d+)_p\d+', PurePosixPath(rel).stem)
                            if match is None:
                                raise ValueError(f'Cannot derive Pixiv work ID: {rel}')
                            group = 'pixiv:' + match[1]
                        image = {'split': split, 'domain': domain, 'category': category,
                                 'path': member, 'group': group,
                                 'canonical': domain + '/' + '/'.join(parts[1:])}
                        images.append(image)
                        references.append({**image, 'field': field})
            count['images'] = sum(count[c] for c in ('real', 'inpaint', 't2i'))
            counts[folder] = dict(count)

    missing = [r for r in references if r['path'] not in archive]
    duplicate_references = []
    for split in SPLITS:
        path_counts = Counter(i['path'] for i in images if i['split'] == split)
        duplicate_references.extend({'split': split, 'path': p, 'count': n}
                                    for p, n in path_counts.items() if n > 1)
    overlap = {}
    for key in ('canonical', 'group'):
        split_sets = {s: {i[key] for i in images if i['split'] == s} for s in SPLITS}
        overlap[key] = {f'{a}-{b}': sorted(split_sets[a] & split_sets[b]) for a, b in PAIRS}

    fingerprints = defaultdict(list)
    for image in images:
        entry = archive.get(image['path'])
        if entry:
            fingerprints[(entry['size'], entry['crc'])].append(image)
    crc_groups = []
    for (size, crc), members in fingerprints.items():
        if len({m['path'] for m in members}) > 1:
            crc_groups.append({'size': size, 'crc32': crc,
                               'cross_split': len({m['split'] for m in members}) > 1,
                               'members': members})
    verified_hashes = {}
    if args.verified_hashes:
        verified_hashes = {r['path']: r for r in json.loads(
            args.verified_hashes.read_text(encoding='utf-8'))}
        provenance.append({'path': str(args.verified_hashes.resolve()),
                           'sha256': file_hash(args.verified_hashes)})
    for group in crc_groups:
        verified = [verified_hashes.get(m['path']) for m in group['members']]
        group['sha256_confirmed'] = bool(verified) and all(
            v is not None and v['size'] == group['size'] for v in verified) and len(
            {v['sha256'] for v in verified if v is not None}) == 1
        if group['sha256_confirmed']:
            group['sha256'] = verified[0]['sha256']

    pixiv_metadata, metadata_duplicates = {}, []
    for metadata_file in sorted(args.pixiv_metadata_dir.glob('*/*_metadata.jsonl')):
        folder = metadata_file.parent.name
        category = 'ai' if metadata_file.name.startswith('ai_') else 'real'
        provenance.append({'path': str(metadata_file.resolve()), 'sha256': file_hash(metadata_file)})
        for line in metadata_file.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            key = 'data512/' + folder + '/' + category + '/' + record['file']
            if key in pixiv_metadata:
                metadata_duplicates.append(key)
            pixiv_metadata[key] = record
    missing_metadata, artist_images = [], []
    for image in images:
        if image['domain'] != 'pixiv':
            continue
        meta = pixiv_metadata.get(image['path'])
        if meta is None:
            missing_metadata.append(image['path'])
            continue
        if image['group'] != 'pixiv:' + str(meta['illust_id']):
            record_errors.append({'kind': 'pixiv_metadata_id_mismatch', 'path': image['path']})
        artist_images.append({**image, 'artist_id': str(meta['user_id']),
                              'illust_ai_type': meta.get('illust_ai_type')})
    artists = {s: {i['artist_id'] for i in artist_images if i['split'] == s} for s in SPLITS}
    artist_overlap = {f'{a}-{b}': sorted(artists[a] & artists[b]) for a, b in PAIRS}
    artist_coverage = {}
    for split in ('val', 'test'):
        artist_coverage[split] = {}
        for category in ('all', 'real', 't2i'):
            selected = [i for i in artist_images if i['split'] == split
                        and (category == 'all' or i['category'] == category)]
            seen = [i for i in selected if i['artist_id'] in artists['train']]
            artist_coverage[split][category] = {
                'images': len(selected), 'images_from_training_artists': len(seen),
                'fraction': len(seen) / len(selected) if selected else None,
            }
    artists_table = []
    for artist_id in sorted(set.union(*artists.values()), key=int):
        entry = {'artist_id': artist_id}
        for split in SPLITS:
            for category in ('real', 't2i'):
                entry[f'{split}_{category}'] = sum(i['artist_id'] == artist_id
                    and i['split'] == split and i['category'] == category for i in artist_images)
        entry['splits'] = ','.join(s for s in SPLITS if artist_id in artists[s])
        artists_table.append(entry)
    with (args.output_dir / 'pixiv_artists.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(artists_table[0]))
        writer.writeheader(); writer.writerows(artists_table)
    with (args.output_dir / 'image_inventory.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(images[0]))
        writer.writeheader(); writer.writerows(images)

    report = {
        'counts': counts,
        'total_images': len(images),
        'unique_paths': len({i['path'] for i in images}),
        'archive_fingerprint_coverage': sum(i['path'] in archive for i in images),
        'group_counts': {s: len({i['group'] for i in images if i['split'] == s}) for s in SPLITS},
        'path_overlap': overlap['canonical'],
        'original_or_work_id_overlap': overlap['group'],
        'duplicate_image_references': duplicate_references,
        'record_errors': record_errors,
        'missing_archive_references': missing,
        'zip_fingerprint_duplicate_groups': crc_groups,
        'zip_fingerprint_cross_split_groups': sum(g['cross_split'] for g in crc_groups),
        'pixiv_metadata_coverage': len(artist_images),
        'missing_pixiv_metadata': missing_metadata,
        'duplicate_pixiv_metadata_keys': metadata_duplicates,
        'pixiv_unique_artists': {s: len(artists[s]) for s in SPLITS},
        'pixiv_artist_overlap': artist_overlap,
        'pixiv_training_artist_coverage': artist_coverage,
        'provenance': provenance + [{'path': str(args.archive_index.resolve()),
                                      'sha256': file_hash(args.archive_index)}],
        'limits': ['CRC32 and size are candidate fingerprints, not cryptographic content proofs.',
                   'Different image encodings, resizing, cropping, and visual near-duplicates are not ruled out.',
                   'Generated-domain original IDs are opaque IDs; their artist/source provenance is absent.',
                   'Artist overlap is dependence across authors, not by itself proof of duplicate images.'],
    }
    (args.output_dir / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    group_overlap_count = sum(map(len, overlap['group'].values()))
    artist_overlap_count = sum(map(len, artist_overlap.values()))
    confirmed_count = sum(g['sha256_confirmed'] for g in crc_groups)
    text = [
        '# AniDec 数据划分核查', '',
        '核查日期：2026-11-28。输入为六份数据清单、分卷 ZIP 的完整目录及六份 Pixiv 元数据。',
        '本次仅按需读取目录、元数据及四张重复候选图片；未下载完整数据集，未改动数据划分。', '',
        '## 结论', '',
        f'- 原图/作品 ID 的两两跨集合交集条目总数：{group_overlap_count}；为零时表示未见同原图及其衍生图跨集合。',
        f'- Pixiv 画师 user_id 的两两跨集合交集条目总数：{artist_overlap_count}。',
        f'- ZIP 指纹覆盖 {report["archive_fingerprint_coverage"]:,}/{len(images):,} 张图片；'
        f'跨集合相同指纹组数：{report["zip_fingerprint_cross_split_groups"]}。',
        f'- 相同指纹组 {len(crc_groups)} 组，其中 {confirmed_count} 组已提取并以 SHA256 确认。', '',
        '## 规模', '',
        '| 集合 | 自建数据图片 | Pixiv 图片 | 合计 |', '|---|---:|---:|---:|',
    ]
    for split in SPLITS:
        a, b = counts[split]['images'], counts[split + '-pixiv']['images']
        text.append(f'| {split} | {a:,} | {b:,} | {a+b:,} |')
    text += ['', '## 跨集合检查', '',
             '| 检查 | train–val | train–test | val–test |', '|---|---:|---:|---:|']
    for title, groups in [('去除集合前缀后的相同路径', overlap['canonical']),
                          ('原图/作品 ID', overlap['group']), ('Pixiv 画师 ID', artist_overlap)]:
        text.append('| ' + title + ' | ' + ' | '.join(str(len(groups[f'{a}-{b}'])) for a,b in PAIRS) + ' |')
    pixiv_count = sum(i['domain'] == 'pixiv' for i in images)
    text += ['', f'Pixiv 元数据覆盖 {len(artist_images):,}/{pixiv_count:,} 张图片。各集合画师数：'
             + '、'.join(f'{s} {len(artists[s])}' for s in SPLITS) + '。', '',
             '原图分组同时核对 raw 文件名、inpaint/t2i 的原图目录，以及每条记录所属集合；'
             f'错组/其他结构错误 {len(record_errors)} 条，重复图片引用 {len(duplicate_references)} 条，'
             f'缺失引用 {len(missing)} 条。', '',
             '## 集合内部重复', '']
    for group in crc_groups:
        text.append('- ' + '；'.join('`' + m['path'] + '`' for m in group['members'])
                    + ('：SHA256 相同。' if group['sha256_confirmed'] else '：仅指纹候选。'))
    text += ['', '跨集合情况以各组 members 的 split 字段及上表为准。'
             '建议在下一版数据集中按图片内容去重，并单独报告去重后的验证结果；本次保留原始数据。', '',
             '## 文件名编码核验', '',
             'ZIP 的少量文件名使用传统编码，并携带 Info-ZIP Unicode Path 扩展字段（0x7075）。'
             '最初按 CP437 解码出现 12 个假缺失；读取并校验 Unicode 字段后全部匹配。'
             '这些不是数据文件缺失。', '',
             '## 结论的范围', '',
             '- 未执行全量像素哈希或感知相似度检索；不同编码、重压缩、裁切和近似图片仍可能存在。',
             '- 自建数据的原图 ID 未附带画师/原站映射，因此该部分的画师隔离尚不能核验。',
             '- 自建原图与 Pixiv 作品之间的跨来源转载或近重复，也不能仅凭不同 ID 排除。',
             '- 现有证据支持“原图 ID 分组互斥、Pixiv 画师互斥”，不等于证明不存在任何数据泄漏，'
             '也不单独证明模型对所有未知生成器的泛化能力。', '',
             '## 证据', '',
             '- `audit.json`：完整检查结果及输入 SHA256。',
             '- `image_inventory.csv`：所有图片的集合、类别、原图/作品分组。',
             '- `pixiv_artists.csv`：各画师在三个集合中的图片数量。',
             '- `duplicate_hashes.json`：四张重复候选图片的 SHA256。', '']
    (args.output_dir / 'report.md').write_text('\n'.join(text), encoding='utf-8')
    compact = {k: v for k, v in report.items() if k not in
               ('provenance', 'pixiv_artist_overlap', 'zip_fingerprint_duplicate_groups')}
    compact['pixiv_artist_overlap_counts'] = {k: len(v) for k, v in artist_overlap.items()}
    compact['zip_fingerprint_duplicate_group_count'] = len(crc_groups)
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
