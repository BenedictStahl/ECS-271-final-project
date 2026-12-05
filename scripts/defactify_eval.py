"""Audit original Defactify test images and load eligible rows for evaluation."""
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

from dataset_io import REPO_ROOT, DATASET_REVISION, SOURCE_NAMES, split_files
from finetune import load_inputs
from extract_features import image_transform


def digest(content):
    return hashlib.sha256(content).hexdigest()


def pixels(content):
    with Image.open(io.BytesIO(content)) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        return digest(str(rgb.size).encode() + b'\0' + rgb.tobytes())


def test_rows(directory, worker=None):
    for path in split_files(directory)['test']:
        if worker and int(path.name.split('-')[1]) % worker.num_workers != worker.id:
            continue
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                label, target = row['Label_B'], row['Label_A']
                if label not in range(6) or target != int(label != 0) or not row['Image']['bytes']:
                    raise ValueError(f'Invalid labels/image: {path.name}:{offset}')
                yield path, offset, row
                offset += 1


def eligible_rows(records):
    """Caption matches are informational; only established exact exclusions apply."""
    return [row for row in records if not row['exclusions']]


def prepare(directory, output):
    """Write an eligibility manifest without running model inference."""
    if output.exists():
        raise ValueError('Choose a new audit manifest path')
    if directory.resolve().name != 'data' or directory.resolve().parent.name != DATASET_REVISION:
        raise ValueError('Use the retained revision-pinned snapshot data/ directory')
    selected, summary, manifest, _ = load_inputs(REPO_ROOT / 'training_protocol.json')
    fitting = selected['train'] + selected['validation']
    forbidden_bytes = {r['sha256'] for r in fitting}
    forbidden_pixels, forbidden_captions = set(), set()
    for i,r in enumerate(fitting,1):
        root = Path(summary['image_roots'][r['image_root']])
        content = (root / r['path']).read_bytes()
        if digest(content) != r['sha256']:
            raise ValueError('Replacement fitting image changed')
        forbidden_pixels.add(pixels(content))
        if i % 5000 == 0:
            print(f'Audited fitting/selection image hashes: {i}/{len(fitting)}',flush=True)
        if r.get('caption', '').strip():
            forbidden_captions.add(r['caption'].strip())
        if r.get('reference_caption', '').strip():
            forbidden_captions.add(r['reference_caption'].strip())
    # Include original real captions, since replacement generation uses expanded captions.
    index_path = REPO_ROOT / 'data/replacement-holdouts-2026-11-25/index.jsonl'
    index = [json.loads(line) for line in index_path.read_text(encoding='utf-8').splitlines()]
    real_refs = {r['reference_id']: r for r in index if r['source'] == 'real' and r['split'] == 'test'}
    for r in index:
        if r['source'] == 'real' and r['split'] in ['train', 'validation']:
            forbidden_captions.add(r['caption'].strip())
    records, groups = [], defaultdict(list)
    for path, offset, r in test_rows(directory):
        content = r['Image']['bytes']
        caption = r['Caption'].strip()
        image_id = f'{path.name}:{offset}'
        record = dict(id=image_id,split='test',source=SOURCE_NAMES[r['Label_B']],target=r['Label_A'],
                      sha256=digest(content),pixel_sha256=pixels(content),
                      reference_id=None,content_group_id='caption:'+digest(caption.encode()) if caption else 'row:'+image_id,
                      exclusions=[], review_flags=[])
        if record['sha256'] in forbidden_bytes or record['pixel_sha256'] in forbidden_pixels:
            record['exclusions'].append('actual_fitting_or_selection_image_overlap')
        if caption and caption in forbidden_captions:
            record['review_flags'].append('cross_split_caption_match')
            record['flagged_caption'] = caption
        if record['source'] == 'real':
            ref = real_refs.get(image_id)
            if ref is None or ref['sha256'] != record['sha256']:
                raise ValueError('Original test real does not match reviewed replacement test identity')
            record['reference_id'] = image_id
            if record['review_flags']:
                record['existing_real_review'] = manifest.get('reference_family_overrides',{}).get(image_id)
        records.append(record)
        groups[record['pixel_sha256']].append(record)
        if len(records) % 5000 == 0:
            print(f'Audited original test rows: {len(records)}/45000',flush=True)
    if Counter(r['source'] for r in records) != dict.fromkeys(SOURCE_NAMES,7500):
        raise ValueError('Unexpected original test count/source distribution')
    for members in groups.values():
        if len(members) < 2:
            continue
        conflicting = len({(r['source'],r['target']) for r in members}) > 1
        representative = min(r['id'] for r in members)
        for r in members:
            if conflicting or r['id'] != representative:
                r['exclusions'].append('conflicting_duplicate_labels' if conflicting else 'within_test_duplicate')
    candidates = [r for r in records if not r['exclusions']]
    output.parent.mkdir(parents=True,exist_ok=True)
    result = dict(format_version=1,dataset_revision=DATASET_REVISION,status='audited_not_scored',
        replacement_index_sha256=manifest['index_sha256'],replacement_manifest_sha256=digest((REPO_ROOT/'data/replacement-holdouts-2026-11-25/holdout-qwen_image_2_1.json').read_bytes()),
        shards={p.name:digest(p.read_bytes()) for p in split_files(directory)['test']},
        published_counts=dict(Counter(r['source'] for r in records)),eligible_counts=dict(Counter(r['source'] for r in candidates)),
        informational_caption_flags=sum(bool(r['review_flags']) for r in candidates),
        exclusion_counts=dict(Counter(reason for r in records for reason in r['exclusions'])),
        grouping='Conservative stripped-caption families; unknown synthetic parents are not fabricated. Exact duplicates deduplicated by decoded pixels.',
        rows=records)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','published_counts','eligible_counts','informational_caption_flags','exclusion_counts']},indent=2))


def load_audit(directory, path):
    audit = json.loads(path.read_text(encoding='utf-8'))
    if audit['dataset_revision'] != DATASET_REVISION or audit['status'] != 'audited_not_scored':
        raise ValueError('Unsupported original-dataset audit')
    if {p.name:digest(p.read_bytes()) for p in split_files(directory)['test']} != audit['shards']:
        raise ValueError('Original test shards changed')
    _,_,manifest,_ = load_inputs(REPO_ROOT/'training_protocol.json')
    if audit['replacement_index_sha256'] != manifest['index_sha256']:
        raise ValueError('Replacement audit binding changed')
    rows = eligible_rows(audit['rows'])
    if len({r['id'] for r in audit['rows']}) != 45000 or any(r['split'] != 'test' or r['source'] not in SOURCE_NAMES or r['target'] != int(r['source']!='real') for r in rows):
        raise ValueError('Invalid audited cohort')
    if set(r['source'] for r in rows) != set(SOURCE_NAMES):
        raise ValueError('Audit removed an entire source; review before evaluation')
    return rows


class DefactifyImages(IterableDataset):
    def __init__(self, directory, rows, model):
        self.directory,self.rows,self.transform = directory,rows,image_transform(model)

    def __iter__(self):
        wanted = {r['id']:(i,r) for i,r in enumerate(self.rows)}
        worker = get_worker_info()
        for path,offset,raw in test_rows(self.directory,worker):
            key = f'{path.name}:{offset}'
            if key not in wanted:
                continue
            i, row = wanted[key]
            content = raw['Image']['bytes']
            if digest(content) != row['sha256'] or SOURCE_NAMES[raw['Label_B']] != row['source'] or raw['Label_A'] != row['target']:
                raise ValueError('Parquet image/label differs from audit')
            with Image.open(io.BytesIO(content)) as image:
                yield self.transform(image),i
