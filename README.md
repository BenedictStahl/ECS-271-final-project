# ECS 271: AI-image detection with pretrained vision transformers

Compare DeiT III Base/16, SigLIP 2 Base/16, and DINOv3 Base/16 using a common
mean-patch representation and a separately trained linear classifier per encoder.
Qwen is excluded from training and validation. The experiments include frozen
baselines, a twelve-run fine-tuning grid, JPEG robustness, and transfer to original
Defactify. Trained checkpoints and large datasets are not included; training
starts from the public pretrained weights below.

## 1. Environment

Run commands from the repository root. Save Python blocks as temporary `.py`
files there and run `.\.venv\Scripts\python.exe filename.py` in section order.
Our training environment was Windows,
64-bit Python 3.12, and NVIDIA GPUs. One GPU is sufficient for individual runs;
the historical launchers use two. No separate CUDA toolkit is required for the
provided PyTorch wheels, but a compatible NVIDIA driver is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m pip install pandas==2.3.3 matplotlib==3.10.7
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\check_training_env.py
```

Analysis and XAI use pandas/matplotlib in addition to the training requirements.
`requirements-training-mac.txt` is the separate Mac analysis/XAI environment;
CUDA training was tested on Windows. Root `requirements.txt` is the separate
upstream generation/notebook environment; do not install both pin sets together.
See `local_img_gen/README.md` for the alternative generation workflow.

## 2. Downloads

Links below were checked on December 4, 2026. Use the pinned revisions so changes
on the model/dataset repositories do not silently change an experiment.

| Asset | Repository | Revision |
|---|---|---|
| Replacement images | [ICBIN-COCO](https://huggingface.co/datasets/joshualawson/ICBIN-COCO/tree/f5230a34c68ffa1cd99667553664786250cfdae7) | `f5230a34c68ffa1cd99667553664786250cfdae7` |
| Original images for transfer evaluation | [Defactify](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset/tree/1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0) | `1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0` |
| Supervised encoder | [DeiT III Base/16, ImageNet-21k then ImageNet-1k](https://huggingface.co/timm/deit3_base_patch16_224.fb_in22k_ft_in1k/tree/b5791d4983082b0c680da556954beb5b1962e85f) | `b5791d4983082b0c680da556954beb5b1962e85f` |
| Image-text encoder | [SigLIP 2 Base/16, 224](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |
| Self-supervised encoder | [DINOv3 ViT-Base/16, LVD-1689M](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/tree/5931719e67bbdb9737e363e781fb0c67687896bc) | `5931719e67bbdb9737e363e781fb0c67687896bc` |

DINO requires repository approval and authentication. From PowerShell, run
`.\.venv\Scripts\hf.exe auth login` before downloading it. The other assets are
public. DINOv3 ViT-Small is not interchangeable with the selected Base checkpoint.

### Replacement download and image extraction

The public upload contains Parquet shards, whereas our training pipeline reads
image folders plus a reviewed index. Save the following as a temporary Python
script in the repository root and run it with `.venv/Scripts/python.exe`.
It extracts embedded image bytes without re-encoding.

```python
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

snapshot = Path(snapshot_download(
    repo_id="joshualawson/ICBIN-COCO", repo_type="dataset",
    revision="f5230a34c68ffa1cd99667553664786250cfdae7",
    local_dir="data/icbin-download", allow_patterns=["data/*.parquet"],
))
root = Path("data/replacement-images")
for shard in sorted((snapshot / "data").glob("*.parquet")):
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            image = row["image"]
            if image["bytes"] is None:
                raise ValueError("Expected embedded image bytes")
            path = root / row["split"] / row["source"] / f'{row["index"]:05d}.jpg'
            if path.exists():
                raise FileExistsError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image["bytes"])
```

The dataset card reports 42,000 training, 9,000 validation, and 45,000 test rows.
The reviewed Qwen-holdout manifest selects 35,000/7,500/45,000 respectively.
Use `source` for generator identity; its label-number mapping differs from original
Defactify. Image hashes are checked against the original training dataset. If the
public download differs, confirm image identities and splits before updating
hashes and the dependent manifest/protocol checksums.

### Reviewed metadata required by the training code

Extract the included metadata to `data/replacement-holdouts-2026-11-25/`:

- `index.jsonl`: canonical image identities, hashes, reference/content families.
- `dataset_summary.json`: image-root locations and inventory information.
- `review_decisions.json`: resolved caption ambiguities and family assignments.
- `holdout-qwen_image_2_1.json`: reviewed train/validation/test selections.

The required files are included in `metadata/reviewed-qwen-metadata.zip`.
Extract from the repository root:

```powershell
Expand-Archive -LiteralPath metadata/reviewed-qwen-metadata.zip -DestinationPath .
```

The summary points all image roots to `data/replacement-images`. If images are
elsewhere, update `dataset_root` and every `image_roots` entry in that summary.
Keep the index, review, holdout manifest, and `training_protocol.json` unchanged;
the code verifies their checksums. See `metadata/README.md` for archive checksums.

### Original Defactify

```powershell
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\profile_dataset.py
```

The downloader pins the original revision above and writes Parquet files under
`data/raw/data/`. The transfer audit additionally expects the revision-named
snapshot directory described in `experiments/defactify-transfer.json`; its
`--data-dir` must end in `<revision>/data/`. Arrange the downloaded shards there
before using `prepare-defactify`.

## 3. Features and frozen baselines

After the reviewed metadata and image layout are ready, run these commands for
each model name: `deit3`, `siglip2`, `dinov3`. The first command downloads the exact
pretrained encoder and checks a few training images; subsequent commands reuse it.
Use a new output directory for every feature extraction or fitting run.

```powershell
$encoderName = "deit3"
.\.venv\Scripts\python.exe scripts\extract_features.py check --model $encoderName --replacement data\replacement-holdouts-2026-11-25\index.jsonl
.\.venv\Scripts\python.exe scripts\extract_features.py cache --model $encoderName --offline --replacement data\replacement-holdouts-2026-11-25\index.jsonl --output "data/features/full-replacement-2026-11-25/$encoderName-original"
.\.venv\Scripts\python.exe scripts\extract_features.py cache --model $encoderName --offline --replacement data\replacement-holdouts-2026-11-25\index.jsonl --augment-views 1 --output "data/features/full-replacement-2026-11-25/$encoderName-aug1"
.\.venv\Scripts\python.exe scripts\train_frozen_head.py --cache "data/features/full-replacement-2026-11-25/$encoderName-original" --cache "data/features/full-replacement-2026-11-25/$encoderName-aug1" --manifest data\replacement-holdouts-2026-11-25\holdout-qwen_image_2_1.json --output "data/runs/frozen-qwen-holdout-2026-11-25/$encoderName" --defer-test
```

Original features may be cached for every split without fitting the encoder.
Only approved training rows and their augmented views enter classifier fitting.
`--defer-test` keeps test evaluation separate from training/model selection.

The trainer expects a `verification.json` next to each fitted head. The fitting
CLI saves the fitted head and an internal export-equivalence check, but does not
write that additional file. After fitting, run this Python snippet once to record
the new head hashes. The trainer checks this binding before loading a head:

```python
from pathlib import Path
import hashlib, json
for name in ("deit3", "siglip2", "dinov3"):
    folder = Path("data/runs/frozen-qwen-holdout-2026-11-25") / name
    head = folder / "linear_head.npz"
    result = {"artifact_hashes": {"linear_head.npz":
        hashlib.sha256(head.read_bytes()).hexdigest()}}
    (folder / "verification.json").write_text(json.dumps(result, indent=2))
```

## 4. Individual fine-tuning runs and the grid

```powershell
.\.venv\Scripts\python.exe scripts\finetune.py smoke --model deit3 --device cuda:0 --output data\runs\smoke-deit3
.\.venv\Scripts\python.exe scripts\finetune.py train --model deit3 --config finetuning_initial.json --device cuda:0 --output data\runs\initial-deit3
```

Repeat for SigLIP and DINO using their model names. Training loads downloaded
bases offline. Each model starts with its own fitted frozen head. The trainer
checks cached augmentation identities at the exact paths used above.
`best.pt` is selected by seen-generator validation AUROC; no test scoring occurs.

The grid varies only encoder learning rate and the number of final unfrozen
transformer blocks. Copy `finetuning_initial.json` into four recipe files and set:

| Configuration | `unfrozen_blocks` | `encoder_lr` |
|---|---:|---:|
| A | 2 | `1e-5` |
| B | 2 | `3e-6` |
| C | 4 | `1e-5` |
| D | 4 | `3e-6` |

Pass each recipe through `--config` and use a distinct `--output` for each of the
three encoders. Keep the other settings fixed. Our selected configuration was C
for all encoders, with selected epochs 5/3/5 for DeiT/SigLIP/DINO. A fresh run is
not guaranteed bitwise identical across hardware or library environments.

`run_initial_finetunes.py` launches the initial three models across two GPUs.
`run_finetuning_grid.py` continues our original experiment sequence: it requires
existing A runs, a B-DeiT run, and their dated recipe/protocol/status files. It is
not a standalone fresh-start or checkpoint-resume launcher. Use individual
`finetune.py` commands to reproduce the grid from scratch.

## 5. Evaluation, analysis and XAI

Evaluation runs after training and validation-based selection. Fine-tuned
checkpoints contain updated parameters and require their original pretrained base.
`finetune.load_finetuned` reconstructs a detector; `extract_features.image_transform`
provides its preprocessing. Use inference mode, FP16 encoder autocast on CUDA,
and sigmoid on the scalar output. The classification threshold is 0.5.

| Entry point | Purpose / required inputs |
|---|---|
| `scripts/evaluate_handoff.py` | Verify assets or evaluate replacement/Defactify test images. Requires `handoff.json`, selected checkpoints, frozen heads, test-row mappings, and checksum records. |
| `scripts/defactify_eval.py` | Audits original Defactify against actual train/validation images; invoked by `evaluate_handoff.py prepare-defactify`. |
| `scripts/jpeg_validation.py` | `infer` and `analyze` actions for the four-condition validation experiment. |
| `scripts/run_jpeg_validation.py` | GPU launcher; use the fresh config prepared below with one or two GPUs. |
| `scripts/check_jpeg_control.py` | Earlier frozen-only full-image JPEG75 diagnostic. |
| `analysis/` | Tables, grouped confidence intervals and figures. Input paths are defined near the top of each script. |
| `xai/` | Patch maps and explanation checks; see [xai/README.md](xai/README.md) for resource layout and commands. |

After training and validation-based selection, prepare XAI resources first,
then evaluation and JPEG resources using the examples below.

### Prepare validation resources for XAI

Do this after selecting each fine-tuned run using validation AUROC. The examples
below assume selected runs are `data/runs/C-deit3`, `C-siglip2`, and `C-dinov3`;
change those paths if you used other output names or selected other configurations.
Use the `best.pt` and `validation_predictions.jsonl` from the same selected run.
Frozen predictions come from the corresponding `--defer-test` head-fitting run.
No test/Qwen images are needed for these XAI scripts.

Because the head is a linear layer on mean-pooled patch tokens, the image logit
is exactly the mean of 196 per-patch logits (`logit = mean(w · h_i + b)`). The
maps are therefore exact attributions without gradients or approximation. The
XAI scripts run on CPU; `requirements-training-mac.txt` is sufficient. Method,
all checks and their interpretation are described in [xai/README.md](xai/README.md).

Create this layout under `data/xai_resources/`:

```text
code/                         current scripts/*.py
checkpoints/
  deit3-finetuned.pt           selected run's best.pt, copied unchanged
  siglip2-finetuned.pt
  dinov3-finetuned.pt
frozen_heads/<model>/linear_head.npz
validation/
  images/<source>/<filename>.jpg
  predictions.csv
```

Save this example as a temporary Python script at the repository root and run
it with `.venv/Scripts/python.exe`. It uses saved predictions without inference.

```python
from pathlib import Path
import csv, hashlib, json, shutil

root = Path("data/xai_resources")
root.mkdir(parents=True, exist_ok=False)
models = ("deit3", "siglip2", "dinov3")
index_root = Path("data/replacement-holdouts-2026-11-25")
manifest = json.loads((index_root / "holdout-qwen_image_2_1.json").read_text(encoding="utf-8"))
summary = json.loads((index_root / "dataset_summary.json").read_text(encoding="utf-8"))
canonical = {r["id"]: r for r in map(json.loads,
    (index_root / "index.jsonl").read_text(encoding="utf-8").splitlines())}
ids = manifest["splits"]["validation"]
assert len(ids) == len(set(ids)) == 7500
predictions = {}
for model in models:
    frozen = Path("data/runs/frozen-qwen-holdout-2026-11-25") / model
    selected = Path("data/runs") / f"C-{model}"
    checkpoint = root / "checkpoints" / f"{model}-finetuned.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    shutil.copy2(selected / "best.pt", checkpoint)
    head = root / "frozen_heads" / model / "linear_head.npz"
    head.parent.mkdir(parents=True)
    shutil.copy2(frozen / "linear_head.npz", head)
    for stage, path in (("frozen", frozen / "predictions.jsonl"),
                        ("finetuned", selected / "validation_predictions.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        by_id = {r["id"]: r for r in rows}
        assert len(rows) == len(by_id) == len(ids) and set(by_id) == set(ids)
        assert all(r["target"] == canonical[i]["target"] and
                   r["source"] == canonical[i]["source"] for i, r in by_id.items())
        predictions[f"{model}_{stage}"] = by_id
shutil.copytree("scripts", root / "code", ignore=shutil.ignore_patterns("__pycache__"))
columns = ["id", "file", "source", "target", "split", "reference_id",
           "content_group_id", "sha256"] + list(predictions)
(root / "validation").mkdir(exist_ok=True)
with (root / "validation/predictions.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    for image_id in ids:
        row = canonical[image_id]
        assert row["split"] == "validation" and row["source"] != "qwen_image_2_1"
        image_root = (Path(summary["image_roots"][row["image_root"]])
                      if "image_roots" in summary else Path(summary["dataset_root"]))
        source = image_root / row["path"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["sha256"]
        relative = Path(row["source"]) / Path(row["path"]).name
        destination = root / "validation/images" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        record = {key: row[key] for key in columns[:8] if key != "file"}
        record["file"] = relative.as_posix()
        record.update({key: values[image_id]["probability"]
                       for key, values in predictions.items()})
        writer.writerow(record)
```

For DINO XAI, the local checkpoint loader also requires `LICENSE.md` and a
`MANIFEST.json` alongside the downloaded pretrained `config.json` and
`model.safetensors`. After approval/login and the encoder download in section 3,
run this Python snippet to record the local file hashes.

```python
from pathlib import Path
import hashlib, json
from huggingface_hub import hf_hub_download

folder = Path("data/models/dinov3")
repo = "facebook/dinov3-vitb16-pretrain-lvd1689m"
revision = "5931719e67bbdb9737e363e781fb0c67687896bc"
hf_hub_download(repo, "LICENSE.md", revision=revision, local_dir=folder)
files = []
for name in ("config.json", "model.safetensors", "LICENSE.md"):
    path = folder / name
    files.append({"filename": name, "bytes": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
(folder / "MANIFEST.json").write_text(json.dumps(
    {"repository": repo, "revision": revision, "files": files}, indent=2))
```

Select examples and export frozen/fine-tuned maps:

```powershell
.\.venv\Scripts\python.exe xai\select_xai_examples.py --resources data\xai_resources --output data\xai_selection\examples.json --random-groups 100 --errors-per-type 5 --seed 42
.\.venv\Scripts\python.exe xai\export_patch_scores.py --resources data\xai_resources --examples data\xai_selection\examples.json --stage frozen --local-dino data\models\dinov3 --base-cache-root . --device cpu --output data\xai_maps\frozen
.\.venv\Scripts\python.exe xai\export_patch_scores.py --resources data\xai_resources --examples data\xai_selection\examples.json --stage finetuned --local-dino data\models\dinov3 --base-cache-root . --device cpu --output data\xai_maps\finetuned
```

Use new output directories on reruns. See [xai/README.md](xai/README.md) for
comparisons and explanation checks. The JPEG config below uses these same validation resources.

### Prepare replacement and Defactify test evaluation

After assembling `data/xai_resources` above, run this Python example from the
repository root. It reuses those selected checkpoints and frozen heads, copies
the replacement test images without re-encoding, and creates `handoff.json`.

```python
from pathlib import Path
import hashlib, json, shutil
import torch

root = Path("data/evaluation-handoff")
root.mkdir(parents=True, exist_ok=False)
xai = Path("data/xai_resources")
index_root = Path("data/replacement-holdouts-2026-11-25")
manifest = json.loads((index_root / "holdout-qwen_image_2_1.json").read_text(encoding="utf-8"))
summary = json.loads((index_root / "dataset_summary.json").read_text(encoding="utf-8"))
canonical = {r["id"]: r for r in map(json.loads,
    (index_root / "index.jsonl").read_text(encoding="utf-8").splitlines())}
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
models = {}
for name in ("deit3", "siglip2", "dinov3"):
    checkpoint = f"{name}-finetuned.pt"
    head = f"{name}-frozen-head.npz"
    shutil.copy2(xai / "checkpoints" / checkpoint, root / checkpoint)
    shutil.copy2(xai / "frozen_heads" / name / "linear_head.npz", root / head)
    metadata = torch.load(root / checkpoint, map_location="cpu", weights_only=True)["metadata"]
    models[name] = {"checkpoint": checkpoint, "frozen_head": head,
        "selection": {"epoch": metadata["epoch"], "recipe": metadata["config"],
                      "validation": metadata["validation"]}}
rows = []
for image_id in manifest["splits"]["test"]:
    row = canonical[image_id]
    image_root = (Path(summary["image_roots"][row["image_root"]])
                  if "image_roots" in summary else Path(summary["dataset_root"]))
    source = image_root / row["path"]
    assert sha(source) == row["sha256"]
    relative = Path("test_images") / row["source"] / Path(row["path"]).name
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    rows.append(dict(row, image_file=relative.as_posix()))
(root / "test_rows.jsonl").write_text(
    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
base_files = []
for name in models:
    folder = Path("data/models") / name
    for filename in ("config.json", "model.safetensors", "model.safetensors.index.json",
                     "LICENSE.md", "MANIFEST.json"):
        path = folder / filename
        if path.is_file():
            base_files.append({"path": path.as_posix(), "sha256": sha(path)})
    for path in sorted(folder.glob("model-*.safetensors")):
        base_files.append({"path": path.as_posix(), "sha256": sha(path)})
files = [{"path": path.relative_to(root).as_posix(), "sha256": sha(path)}
         for path in sorted(root.iterdir()) if path.is_file()]
(root / "handoff.json").write_text(json.dumps({
    "format_version": 1, "selection_metric": "seen_validation_auroc",
    "threshold": 0.5, "held_out_generator": "qwen_image_2_1",
    "files": files, "base_files": base_files, "models": models}, indent=2))
```

Verify inputs without inference, then evaluate after model selection:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_handoff.py verify --handoff data\evaluation-handoff
.\.venv\Scripts\python.exe scripts\evaluate_handoff.py run --handoff data\evaluation-handoff --device cuda:0 --output data\evaluation-results
```

For original Defactify, first arrange the downloaded original shards under
`data/hf/hub/datasets--Rajarshi-Roy-research--Defactify_Image_Dataset/snapshots/1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0/data/`.
For example, copy `data/raw/data/*.parquet` to this directory. Set `$originalData`
to that complete shard-directory path, then run:

```powershell
$originalData = "data/hf/hub/datasets--Rajarshi-Roy-research--Defactify_Image_Dataset/snapshots/1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0/data"
.\.venv\Scripts\python.exe scripts\evaluate_handoff.py prepare-defactify --data-dir $originalData --defactify-index data\defactify-audit.json
.\.venv\Scripts\python.exe scripts\evaluate_handoff.py verify --handoff data\evaluation-handoff --data-dir $originalData --defactify-index data\defactify-audit.json
.\.venv\Scripts\python.exe scripts\evaluate_handoff.py run --handoff data\evaluation-handoff --data-dir $originalData --defactify-index data\defactify-audit.json --device cuda:0 --output data\xai_eval_results\defactify
```

The audit checks original test images against the actual replacement training
and validation images. It removes established exact overlaps/duplicate rows;
caption matches alone do not exclude an image. Neither evaluation retrains models.

### Prepare the full JPEG robustness experiment

Use the XAI validation resources assembled above. This Python example writes
`checkpoints/selected_models.json` from the selected checkpoints and a separate
experiment config with current file hashes. The resource hash list contains
only the required files. JPEG conditions, thresholds and bootstrap settings
remain unchanged.

```python
from pathlib import Path
import hashlib, json
import torch

resources = Path("data/xai_resources")
evaluation = Path("data/evaluation-handoff")
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
selected = {}
for name in ("deit3", "siglip2", "dinov3"):
    checkpoint = resources / "checkpoints" / f"{name}-finetuned.pt"
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)["metadata"]
    selected[name] = {"selection": {"epoch": metadata["epoch"],
        "recipe": metadata["config"], "validation": metadata["validation"]}}
(resources / "checkpoints/selected_models.json").write_text(json.dumps(selected, indent=2))
config = json.loads(Path("experiments/jpeg-full-validation.json").read_text(encoding="utf-8"))
config["resources"] = resources.as_posix()
needed = ["validation/predictions.csv", "checkpoints/selected_models.json"]
for name in selected:
    needed += [f"checkpoints/{name}-finetuned.pt",
               f"frozen_heads/{name}/linear_head.npz"]
config["resource_sha256"] = {name: sha(resources / name) for name in needed}
handoff = json.loads((evaluation / "handoff.json").read_text(encoding="utf-8"))
config["base_sha256"] = {item["path"]: item["sha256"] for item in handoff["base_files"]}
config["status"] = "ready"
config.pop("completion_record", None)
config.pop("completed_run", None)
config["execution"]["output"] = "data/runs/jpeg-reproduction"
config["execution"]["gpus"] = [0]  # Use [0, 1] for two GPUs.
path = Path("experiments/jpeg-reproduction.json")
if path.exists():
    raise FileExistsError(path)
path.write_text(json.dumps(config, indent=2))
```

Verify inputs without running inference, then launch the experiment:

```powershell
.\.venv\Scripts\python.exe -c "import sys; from pathlib import Path; sys.path.insert(0, 'scripts'); from jpeg_validation import inputs, read; inputs(read(Path('experiments/jpeg-reproduction.json')), verify_images=True); print('JPEG inputs verified')"
.\.venv\Scripts\python.exe scripts\run_jpeg_validation.py --config experiments\jpeg-reproduction.json
```

Outputs are written to `data/runs/jpeg-reproduction`. Keep validation predictions
and checkpoints from the same selected runs; inference checks their consistency.

### Tables and figures

After replacement and Defactify evaluation, run:

```powershell
.\.venv\Scripts\python.exe analysis\1_tables.py
.\.venv\Scripts\python.exe analysis\2_bootstrap_cis.py
.\.venv\Scripts\python.exe analysis\3_figures.py
.\.venv\Scripts\python.exe analysis\5_val_vs_test.py
.\.venv\Scripts\python.exe analysis\6_fpr_chart.py
.\.venv\Scripts\python.exe analysis\2_bootstrap_cis.py --defactify --results data\xai_eval_results\defactify --output data\xai_eval_results\defactify\intervals
New-Item -ItemType Directory -Path data/xai_eval_results/comparison -Force
Copy-Item analysis/outputs/tables/auroc.csv data/xai_eval_results/comparison/auroc.csv
.\.venv\Scripts\python.exe analysis\8_defactify_analysis.py
```

The optional grid chart (`analysis/4_validation_grid.py`) reads
`data/evaluation-handoff/validation_grid_results.json`: a list of twelve entries,
each containing `configuration` (A/B/C/D), `model`, and `best_validation` with
`auroc`. Build those entries from each run's best validation epoch in
`history.json`; do not use test metrics for selection. The duplicated
`analysis/7_roc_curves.py` is not part of this execution sequence.
