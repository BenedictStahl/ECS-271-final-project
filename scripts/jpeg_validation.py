"""Evaluate four JPEG conditions and compare results with paired family bootstrap."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor
from sklearn.metrics import roc_auc_score

from dataset_io import REPO_ROOT
from finetune import load_inputs, load_finetuned, worker_init
from extract_features import load_encoder, image_crop, image_normalization, patch_tokens

CONDITIONS = ['original', 'full_jpeg75', 'crop_jpeg75', 'crop_jpeg50']
SOURCES = ['real', 'flux3', 'sdxl_turbo', 'z_image_turbo', 'mage_flow']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def validate_rows(rows, canonical):
    if len(rows) != 7500 or len({r['id'] for r in rows}) != 7500:
        raise ValueError('Expected 7500 unique validation rows')
    if {r['id'] for r in rows} != {r['id'] for r in canonical}:
        raise ValueError('Validation IDs differ from approved manifest')
    lookup = {r['id']: r for r in canonical}
    if Counter(r['source'] for r in rows) != dict.fromkeys(SOURCES, 1500):
        raise ValueError('Validation sources/counts differ')
    for row in rows:
        if row['split'] != 'validation' or row['source'] == 'qwen_image_2_1':
            raise ValueError('Non-validation or held-out row')
        for key in ['source', 'reference_id', 'content_group_id', 'sha256']:
            if row[key] != lookup[row['id']][key]:
                raise ValueError(f'Canonical {key} differs')
        if int(row['target']) != lookup[row['id']]['target']:
            raise ValueError('Label differs')


def image_path(resources, row):
    root = (resources / 'validation/images').resolve()
    path = (root / row['file']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Image escapes validation root')
    return path


def inputs(config, verify_images=False):
    resources = (REPO_ROOT / config['resources']).resolve()
    for relative, expected in config['resource_sha256'].items():
        if sha(resources / relative) != expected:
            raise ValueError(f'Resource changed: {relative}')
    for relative, expected in config['base_sha256'].items():
        if sha(REPO_ROOT / relative) != expected:
            raise ValueError(f'Base weights/config changed: {relative}')
    selected, _, manifest, _ = load_inputs(REPO_ROOT / 'training_protocol.json')
    if manifest['index_sha256'] != config['approved_index_sha256']:
        raise ValueError('Index differs from plan')
    with (resources / 'validation/predictions.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    validate_rows(rows, selected['validation'])
    for row in rows:
        for model in config['models']:
            for stage in config['stages']:
                p = float(row[f'{model}_{stage}'])
                if not np.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError('Invalid saved probability')
        if verify_images and sha(image_path(resources, row)) != row['sha256']:
            raise ValueError(f'Image changed: {row["id"]}')
    return resources, rows


@lru_cache(maxsize=2)
def expected_tables(quality):
    buffer = io.BytesIO()
    Image.new('RGB',(16,16)).save(buffer,format='JPEG',quality=quality,subsampling=2,optimize=False,progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return image.quantization


def recompress(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        if decoded.quantization != expected_tables(quality) or JpegImagePlugin.get_sampling(decoded) != 2 or decoded.info.get('progressive'):
            raise ValueError('Unexpected JPEG tables/subsampling/progressive setting')
        return decoded.convert('RGB')


def crops(image):
    upright = ImageOps.exif_transpose(image).convert('RGB')
    original = image_crop(upright)
    return [original, image_crop(recompress(upright, 75)), recompress(original, 75), recompress(original, 50)]


class Views(Dataset):
    def __init__(self, resources, rows, model):
        self.resources, self.rows, self.normalization = resources, rows, image_normalization(model)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = image_path(self.resources, row)
        if sha(path) != row['sha256']:
            raise ValueError('Image hash mismatch')
        with Image.open(path) as image:
            pixels = torch.stack([self.normalization(to_tensor(c)) for c in crops(image)])
        return pixels, i


def inference(args):
    config = read(args.config)
    resources, rows = inputs(config)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    local_dino = REPO_ROOT / 'data/models/dinov3' if args.model == 'dinov3' else None
    if args.stage == 'finetuned':
        model = load_finetuned(resources / f'checkpoints/{args.model}-finetuned.pt', device, local_dino)
        selection = read(resources / 'checkpoints/selected_models.json')[args.model]['selection']
        saved = torch.load(resources / f'checkpoints/{args.model}-finetuned.pt', map_location='cpu', weights_only=True)
        if saved['metadata']['epoch'] != selection['epoch'] or saved['metadata']['config'] != selection['recipe']:
            raise ValueError('Selected checkpoint metadata differs')
        encoder, weight, bias = model.encoder, model.head.weight.reshape(768), model.head.bias[0]
    else:
        encoder = load_encoder(args.model, device, offline=True, local_checkpoint=local_dino)
        with np.load(resources / f'frozen_heads/{args.model}/linear_head.npz', allow_pickle=False) as head:
            if str(head['pooling']) != 'mean_patch_v1':
                raise ValueError('Wrong pooling')
            weight = torch.tensor(head['weight'], device=device).float().reshape(768)
            bias = torch.tensor(float(head['bias']), device=device)

    def score(pixels, parity=False):
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            tokens = patch_tokens(encoder, args.model, pixels.to(device)).float()
        with torch.inference_mode(), torch.autocast(device.type, enabled=False):
            features = tokens.mean(1)
            logits = (torch.nn.functional.linear(features, weight.reshape(1, 768), bias.reshape(1)).flatten()
                      if args.stage == 'finetuned' else features @ weight + bias)
            if parity:
                reference = tokens.double().mean(1) @ weight.double() + bias.double()
                torch.testing.assert_close(logits.double(), reference, rtol=1e-4, atol=1e-4)
                patch_mean = (tokens.double() @ weight.double()).mean(1) + bias.double()
                torch.testing.assert_close(reference, patch_mean, rtol=1e-9, atol=1e-9)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite logits')
            return logits.cpu().numpy(), logits.sigmoid().cpu().numpy()

    # Check one image per source under every condition, independent of predictions.
    probe_rows = [next(r for r in rows if r['source'] == source) for source in SOURCES]
    probe = Views(resources, probe_rows, args.model)
    max_probe_error = 0.
    for i, row in enumerate(probe_rows):
        pixels, _ = probe[i]
        _, probabilities = score(pixels, parity=True)
        max_probe_error = max(max_probe_error, abs(float(probabilities[0]) - float(row[f'{args.model}_{args.stage}'])))
    tolerance = config['execution']['cuda_original_probability_max_abs_tolerance']
    if max_probe_error > tolerance:
        raise ValueError(f'Technical original parity failed: {max_probe_error}')
    write(args.output / 'technical_check.json', dict(status='passed',sources=SOURCES,max_probability_error=max_probe_error,views=20))
    print(f'{args.model}-{args.stage}: technical check passed ({max_probe_error:.6g})', flush=True)
    loader = DataLoader(Views(resources, rows, args.model), batch_size=8, shuffle=False,
                        num_workers=2, worker_init_fn=worker_init, pin_memory=device.type == 'cuda')
    started = time.perf_counter()
    count, max_error, threshold_changes = 0, 0., 0
    errors = []
    with (args.output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for pixels, indices in loader:
            logits, probabilities = score(pixels.flatten(0, 1))
            logits, probabilities = logits.reshape(-1, 4), probabilities.reshape(-1, 4)
            for j, i in enumerate(indices.tolist()):
                row = rows[i]
                expected = float(row[f'{args.model}_{args.stage}'])
                error = abs(float(probabilities[j, 0]) - expected)
                max_error = max(max_error, error)
                errors.append(error)
                threshold_changes += int((logits[j, 0] >= 0) != (expected >= .5))
                if error > tolerance:
                    raise ValueError(f'Original reproduction failed: {row["id"]}: {error}')
                for k, condition in enumerate(CONDITIONS):
                    record = {key: row[key] for key in ['id','source','reference_id','content_group_id','sha256']}
                    record.update(target=int(row['target']), split='validation',model=args.model,stage=args.stage,
                                  condition=condition,logit=float(logits[j,k]),probability=float(probabilities[j,k]))
                    stream.write(json.dumps(record) + '\n')
            count += len(indices)
            if count % 200 == 0 or count == len(rows):
                stream.flush()
                elapsed = time.perf_counter() - started
                write(args.output / 'progress.json',dict(phase='inference',images=count,total_images=len(rows),views=count*4,
                    elapsed_seconds=elapsed,views_per_second=count*4/elapsed,remaining_seconds=(len(rows)-count)*elapsed/count,
                    updated_utc=datetime.now(timezone.utc).isoformat()))
                print(f'{args.model}-{args.stage}: {count}/{len(rows)} images',flush=True)
    write(args.output / 'verification.json',dict(status='passed',images=count,predictions=count*4,
        max_original_probability_error=max_error,original_probability_error_quantiles=np.quantile(errors,[0,.5,.95,.99,1]).tolist(),
        original_threshold_changes=threshold_changes,seconds=time.perf_counter()-started))
    write(args.output / 'progress.json',dict(phase='complete',images=count,views=count*4,finished_utc=datetime.now(timezone.utc).isoformat()))


def metric_values(y, logits, weights=None):
    weights = np.ones(len(y)) if weights is None else weights
    real, fake = y == 0, y == 1
    fpr = np.average(logits[real] >= 0, weights=weights[real])
    tpr = np.average(logits[fake] >= 0, weights=weights[fake])
    return dict(auroc=float(roc_auc_score(y,logits,sample_weight=weights)),balanced_accuracy=float((1-fpr+tpr)/2),
                real_fpr=float(fpr),fake_tpr=float(tpr))


def prepared_metrics(y, logits):
    """Exact weighted tie-aware AUROC with one sort, reused for family draws."""
    order = np.argsort(logits, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(logits[order]))+1]
    real, fake, positive = y == 0, y == 1, logits >= 0
    def evaluate(weights):
        a = weights[order] * real[order]
        b = weights[order] * fake[order]
        negative = np.add.reduceat(a, starts)
        positive_weight = np.add.reduceat(b, starts)
        denominator = negative.sum()*positive_weight.sum()
        if denominator <= 0:
            raise ValueError('Bootstrap draw lacks a class')
        auc = (positive_weight*(np.cumsum(negative)-negative/2)).sum()/denominator
        fpr = weights[real & positive].sum()/weights[real].sum()
        tpr = weights[fake & positive].sum()/weights[fake].sum()
        return dict(auroc=float(auc),balanced_accuracy=float((1-fpr+tpr)/2),real_fpr=float(fpr),fake_tpr=float(tpr))
    return evaluate


def analyze(args):
    config = read(args.config)
    resources, rows = inputs(config)
    ids = [r['id'] for r in rows]
    canonical = {r['id']:r for r in rows}
    y = np.array([int(r['target']) for r in rows])
    families = sorted({r['content_group_id'] for r in rows})
    family_index = {f:i for i,f in enumerate(families)}
    membership = np.array([family_index[r['content_group_id']] for r in rows])
    rng = np.random.default_rng(config['bootstrap']['seed'])
    draws = [np.bincount(rng.integers(len(families),size=len(families)),minlength=len(families))
             for _ in range(config['bootstrap']['draws'])]
    report, bootstrap, matrices = {}, {}, {}
    for model in config['models']:
        for stage in config['stages']:
            key = f'{model}-{stage}'
            path = args.output / key / 'predictions.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines()]
            if len(records) != 30000:
                raise ValueError('Incomplete prediction shard')
            lookup = {(r['id'],r['condition']):r for r in records}
            if len(lookup) != 30000 or set(lookup) != {(i,c) for i in ids for c in CONDITIONS}:
                raise ValueError('Duplicate/missing prediction keys')
            for r in records:
                if r['split'] != 'validation' or r['model'] != model or r['stage'] != stage:
                    raise ValueError('Unexpected shard identity')
                for field in ['source','reference_id','content_group_id','sha256']:
                    if r[field] != canonical[r['id']][field]:
                        raise ValueError('Prediction metadata differs from canonical row')
                if r['target'] != int(canonical[r['id']]['target']):
                    raise ValueError('Prediction label differs')
            logits = np.array([[lookup[i,c]['logit'] for c in CONDITIONS] for i in ids])
            probabilities = np.array([[lookup[i,c]['probability'] for c in CONDITIONS] for i in ids])
            if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
                raise ValueError('Nonfinite saved predictions')
            matrices[key] = logits
            report[key] = {}
            for cohort in ['all_seen'] + SOURCES[1:]:
                mask = np.ones(len(rows),dtype=bool) if cohort == 'all_seen' else np.array([r['source'] in ['real',cohort] for r in rows])
                yy, vv, pp, mm = y[mask], logits[mask], probabilities[mask], membership[mask]
                estimates = [metric_values(yy,vv[:,k]) for k in range(4)]
                evaluators = [prepared_metrics(yy,vv[:,k]) for k in range(4)]
                samples = {metric:np.empty((len(draws),4)) for metric in estimates[0]}
                for d, draw in enumerate(draws):
                    for k in range(4):
                        values = evaluators[k](draw[mm])
                        for metric, value in values.items():
                            samples[metric][d,k] = value
                cells = {}
                for k,c in enumerate(CONDITIONS):
                    point = estimates[k]
                    point['probability_auroc'] = float(roc_auc_score(yy,pp[:,k]))
                    pred = vv[:,k]>=0
                    original_pred = vv[:,0]>=0
                    cells[c] = dict(n=len(yy),metrics=point,confusion_matrix_real_fake=[
                        [int(((yy==0)&~pred).sum()),int(((yy==0)&pred).sum())],
                        [int(((yy==1)&~pred).sum()),int(((yy==1)&pred).sum())]],
                        real_flips=int(((yy==0)&(pred!=original_pred)).sum()),fake_flips=int(((yy==1)&(pred!=original_pred)).sum()),
                        median_real_logit=float(np.median(vv[yy==0,k])),median_fake_logit=float(np.median(vv[yy==1,k])),
                        median_real_logit_change=float(np.median(vv[yy==0,k]-vv[yy==0,0])),
                        median_fake_logit_change=float(np.median(vv[yy==1,k]-vv[yy==1,0])),
                        intervals={m:np.percentile(s[:,k],[2.5,97.5]).tolist() for m,s in samples.items()},
                        changes={m:dict(point=estimates[k][m]-estimates[0][m],interval=np.percentile(s[:,k]-s[:,0],[2.5,97.5]).tolist()) for m,s in samples.items()})
                report[key][cohort] = cells
                bootstrap[key,cohort] = samples
                write(args.output / 'analysis_progress.json',dict(model=key,cohort=cohort,updated_utc=datetime.now(timezone.utc).isoformat()))
                print('Analyzed',key,cohort,flush=True)
    differences={}
    for model in config['models']:
        for cohort in ['all_seen']+SOURCES[1:]:
            values={}
            for metric in ['auroc','balanced_accuracy','real_fpr','fake_tpr']:
                f = bootstrap[f'{model}-frozen',cohort][metric]
                t = bootstrap[f'{model}-finetuned',cohort][metric]
                delta=(t-t[:,[0]])-(f-f[:,[0]])
                values[metric]={c:dict(interval=np.percentile(delta[:,k],[2.5,97.5]).tolist(),point=
                    report[f'{model}-finetuned'][cohort][c]['changes'][metric]['point']-
                    report[f'{model}-frozen'][cohort][c]['changes'][metric]['point']) for k,c in enumerate(CONDITIONS)}
            differences[model+'-'+cohort]=values
    write(args.output / 'metrics.json',report)
    write(args.output / 'paired_intervals.json',dict(draws=len(draws),seed=42,families=len(families),
        method='paired content-family percentile bootstrap; exploratory marginal intervals',finetuned_minus_frozen_changes=differences))
    lines=['# Four-condition validation JPEG robustness','',
        'Secondary analysis informed by the prior subset. Recompression does not erase JPEG history or identify causal shortcut reliance.',
        '', '| Variant | Condition | Logit AUROC | Balanced accuracy | Real FPR | Fake TPR |','|---|---|---:|---:|---:|---:|']
    for key,cells in report.items():
        for condition,cell in cells['all_seen'].items():
            m = cell['metrics']
            lines.append(f"| {key} | {condition} | {m['auroc']:.6f} | {m['balanced_accuracy']:.4%} | {m['real_fpr']:.4%} | {m['fake_tpr']:.4%} |")
    lines += ['', 'All per-source estimates and paired intervals are in metrics.json. No models or thresholds were tuned. No Qwen/test images were scored.']
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(args.output/'COMPLETE.json',dict(status='complete',images=7500,predictions=180000,finished_utc=datetime.now(timezone.utc).isoformat()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['infer','analyze'])
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=['deit3','siglip2','dinov3'])
    p.add_argument('--stage',choices=['frozen','finetuned'])
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.action=='infer':
        if not args.model or not args.stage:
            p.error('infer requires model and stage')
        inference(args)
    else:analyze(args)


if __name__ == '__main__':
    main()
