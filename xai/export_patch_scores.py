"""Export exact 14x14 patch scores for frozen or fine-tuned models, in the handoff's make_heatmaps.py layout.

Uses the existing team code shipped in xai_resources/code for preprocessing, token extraction and load_finetuned.
Two checks run per image. The 1e-9 check only confirms that the float64 decomposition adds up (mean of the patch
scores plus bias equals the logit from the same tokens), which is algebra and catches rounding or code slips. The
comparison with the team's saved P(fake) is the independent one, but it is weak where predictions saturate near 0
or 1. verify_forward.py compares with the team's own forward pass on the logit scale.
Patch scores follow the team's patch_scores formula but are computed in float64, because DINOv3's large
scores and bias push float32 rounding past the team check's 1e-5 tolerance on CPU. Writes <output>/<model>/predictions.json, raw *-scores.npy (bias not added) and panel PNGs whose
first 224x224 pixels are the processed crop, so compare_patch_scores.py can read the result directly.

Usage:
  python scripts/export_patch_scores.py --resources data/xai_resources --examples <examples.json> \
      --stage frozen|finetuned --local-dino <dinov3-base folder> --output <new folder> [--model deit3] [--device cpu]
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

MODELS = ["deit3", "siglip2", "dinov3"]
CROP_SIZE = 224
PANEL_SIZE = (3 * CROP_SIZE, CROP_SIZE + 56)
OVERLAY_ALPHA = 0.5
PANEL_SCALE_PERCENTILE = 98
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_examples(examples_path):
    document = json.loads(examples_path.read_text(encoding="utf-8"))
    image_root = (examples_path.parent / document.get("image_root", ".")).resolve()
    examples = document["examples"]
    for example in examples:
        if example.get("split") != "validation" or example["source"] == "qwen_image_2_1":
            raise ValueError(f"Only seen-generator validation images are allowed: {example['id']}")
    return examples, image_root


def load_saved_predictions(resources):
    with (resources / "validation" / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def saved_probability(example, stage, model, saved_predictions):
    if "saved_probabilities_by_stage" in example:
        return example["saved_probabilities_by_stage"][stage][model]
    if example["id"] in saved_predictions:
        return float(saved_predictions[example["id"]][f"{model}_{stage}"])
    if stage == "frozen" and "saved_probabilities" in example:
        return example["saved_probabilities"][model]
    return None


def find_frozen_head(resources, model):
    candidates = [resources / "frozen_heads" / model / "linear_head.npz",
                  resources / "frozen_heads" / f"{model}-frozen-head.npz",
                  resources / "frozen_heads" / f"{model}.npz"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No frozen head for {model} in {resources / 'frozen_heads'}")


def load_frozen(team_code, resources, model, device, local_dino):
    import torch
    encoder = team_code.train_probe.load_encoder(model, device, False, local_dino if model == "dinov3" else None)
    with np.load(find_frozen_head(resources, model), allow_pickle=False) as head:
        if str(head["pooling"]) != "mean_patch_v1":
            raise ValueError(f"{model}: frozen head does not use mean patch pooling")
        weight = torch.tensor(head["weight"], dtype=torch.float32, device=device).reshape(768)
        bias = torch.tensor(float(head["bias"]), dtype=torch.float32, device=device)
    return encoder, weight, bias


def load_finetuned_model(team_code, resources, model, device, local_dino):
    if model != "dinov3":
        base = team_code.train_probe.load_encoder(model, device, False, None)
        del base
    detector = team_code.load_finetuned(resources / "checkpoints" / f"{model}-finetuned.pt", device,
                                        local_dino if model == "dinov3" else None)
    return detector.encoder, detector.head.weight.detach().reshape(768).float(), detector.head.bias.detach()[0].float()


def colorize(patch_logits, limit):
    enlarged = Image.fromarray(patch_logits.astype("float32")).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    normalized = (np.clip(np.asarray(enlarged) / limit, -1, 1) + 1) / 2
    rgb = matplotlib.colormaps["bwr"](normalized)[:, :, :3]
    return Image.fromarray(np.round(rgb * 255).astype("uint8"))


def save_panel(path, crop, patch_logits, caption):
    limit = float(np.percentile(np.abs(patch_logits), PANEL_SCALE_PERCENTILE)) or 1.0
    heat = colorize(patch_logits, limit)
    panel = Image.new("RGB", PANEL_SIZE, "white")
    panel.paste(crop, (0, 0))
    panel.paste(Image.blend(crop, heat, OVERLAY_ALPHA), (CROP_SIZE, 0))
    panel.paste(heat, (2 * CROP_SIZE, 0))
    ImageDraw.Draw(panel).multiline_text(
        (4, CROP_SIZE + 4), f"{caption}\ncrop | patch logit overlay | patch logit map (score + bias), scale ±{limit:.1f}",
        fill="black")
    panel.save(path)


def score_image(team_code, model, encoder, weight, bias, image_path, device):
    import torch
    with Image.open(image_path) as image:
        crop = team_code.train_probe.image_crop(image)
        pixels = team_code.train_probe.image_transform(model)(image).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        tokens = team_code.train_probe.patch_tokens(encoder, model, pixels).float()
    scores, logit = exact_patch_scores(tokens[0], weight, bias)
    return crop, scores.astype("float32"), logit, float(1 / (1 + np.exp(-logit)))


def exact_patch_scores(tokens, weight, bias):
    tokens = tokens.detach().cpu().double().numpy()
    weight = weight.detach().cpu().double().numpy().reshape(768)
    bias = float(bias)
    scores = tokens @ weight
    logit = float(tokens.mean(axis=0) @ weight + bias)
    if abs(scores.mean() + bias - logit) > 1e-9:
        raise RuntimeError("Mean patch score plus bias does not reproduce the image logit")
    return scores.reshape(14, 14), logit


def export_model(team_code, args, model, examples, image_root, device, saved_predictions):
    loader = load_frozen if args.stage == "frozen" else load_finetuned_model
    encoder, weight, bias = loader(team_code, args.resources, model, device, args.local_dino)
    folder = args.output / model
    folder.mkdir()
    results = []
    for example in examples:
        image_path = image_root / example["file"]
        if "sha256" in example and file_sha256(image_path) != example["sha256"]:
            raise ValueError(f"Image hash differs from the index: {image_path}")
        crop, scores, logit, probability = score_image(team_code, model, encoder, weight, bias, image_path, device)
        stem = f"{example['source']}-{Path(example['file']).stem}"
        np.save(folder / f"{stem}-scores.npy", scores)
        save_panel(folder / f"{stem}.png", crop, scores + float(bias),
                   f"{args.stage} {model} | {example['source']}/{Path(example['file']).name} | "
                   f"label={example.get('label', example['target'])} | P(fake)={probability:.4f}")
        expected = saved_probability(example, args.stage, model, saved_predictions)
        difference = None if expected is None else abs(probability - expected)
        if difference is not None and difference > args.abort_difference:
            raise RuntimeError(f"{args.stage} {model} {example['id']}: P(fake) {probability:.4f} differs from saved "
                               f"{expected:.4f}. Check checkpoint, base weights and preprocessing before continuing.")
        results.append({"id": example["id"], "source": example["source"], "target": example["target"],
                        "stage": args.stage, "model": model, "probability": probability,
                        "saved_probability": expected, "absolute_probability_difference": difference,
                        "logit": logit, "mean_patch_score": float(scores.mean()), "bias": float(bias),
                        "selection_reasons": example.get("selection_reasons", []),
                        "panel": f"{stem}.png", "raw_scores": f"{stem}-scores.npy"})
        print(f"{args.stage} {model}: {len(results)}/{len(examples)}", end="\r", flush=True)
    (folder / "predictions.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    differences = [r["absolute_probability_difference"] for r in results if r["absolute_probability_difference"] is not None]
    print(f"\n{args.stage} {model}: exported {len(results)} images")
    return {"images": len(results), "compared_with_saved": len(differences),
            "max_probability_difference": max(differences, default=None),
            "above_report_tolerance": sum(d > args.report_tolerance for d in differences),
            "report_tolerance": args.report_tolerance}


class TeamCode:
    def __init__(self, code_folder, base_cache_root):
        sys.path.insert(0, str(code_folder.resolve()))
        if (code_folder / "extract_features.py").is_file():
            import extract_features as train_probe
        else:
            import train_probe  # Older handoff packages use this name.
        from finetune import load_finetuned
        train_probe.REPO_ROOT = base_cache_root.resolve()
        self.train_probe = train_probe
        self.load_finetuned = load_finetuned


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, required=True, help="Unpacked xai_resources folder")
    parser.add_argument("--examples", type=Path, required=True, help="examples.json (handoff or select_xai_examples.py)")
    parser.add_argument("--stage", choices=["frozen", "finetuned"], required=True)
    parser.add_argument("--model", choices=["all"] + MODELS, default="all")
    parser.add_argument("--local-dino", type=Path, help="dinov3-base folder with MANIFEST.json (needed for dinov3)")
    parser.add_argument("--base-cache-root", type=Path, default=REPOSITORY_ROOT,
                        help="Folder whose data/models/<model> holds or receives the public DeiT/SigLIP base weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report-tolerance", type=float, default=0.01)
    parser.add_argument("--abort-difference", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True, help="New output folder")
    args = parser.parse_args()
    models = MODELS if args.model == "all" else [args.model]
    if "dinov3" in models and (args.local_dino is None or not (args.local_dino / "MANIFEST.json").is_file()):
        parser.error("dinov3 needs --local-dino pointing to the dinov3-base folder with MANIFEST.json")
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")

    import torch
    team_code = TeamCode(args.resources / "code", args.base_cache_root)
    examples, image_root = load_examples(args.examples)
    saved_predictions = load_saved_predictions(args.resources)
    device = torch.device(args.device)
    args.output.mkdir(parents=True)
    report = {"stage": args.stage, "device": str(device), "examples": str(args.examples), "models": {}}
    for model in models:
        report["models"][model] = export_model(team_code, args, model, examples, image_root, device,
                                                saved_predictions)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report["status"] = "passed"
    (args.output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
