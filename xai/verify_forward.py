"""Check that the XAI pipeline reproduces the detectors' own outputs on the logit scale.

For every model and stage, a sample of validation images is scored three ways:
- team forward: the team's own Detector.forward (patch_tokens, mean, linear head) on the team's image_transform,
  with a separately loaded copy of the model
- export path: export_patch_scores.score_image, which writes the patch-logit maps (float64 decomposition)
- scorer path: the batched Scorer used by deletion_test.py and jpeg_control_test.py

All three are compared on the logit scale. They are also compared with the team's saved validation predictions,
converted back to logits, but only for images whose saved P(fake) lies between 0.001 and 0.999. Outside that band a
probability hides large logit differences. The saved predictions come from a GPU run in float16, so small
differences there are expected.

Images: up to --boundary-images per variant with a saved P(fake) inside the band, plus --random-images drawn from
all validation images. Validation only, never test or Qwen images.

Usage:
  python xai/verify_forward.py --resources data/xai_resources --local-dino data/dinov3-base --output data/forward_check
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deletion_test import Scorer
from export_patch_scores import (MODELS, REPOSITORY_ROOT, TeamCode, file_sha256, find_frozen_head,
                                 load_finetuned_model, load_frozen, score_image)
from select_xai_examples import read_predictions

STAGES = ["frozen", "finetuned"]
BAND = (0.001, 0.999)
FIELDS = ["stage", "model", "image_id", "source", "target", "in_band", "saved_probability", "saved_logit",
          "team_forward_logit", "export_logit", "scorer_logit"]


def logit_of(probability):
    return float(np.log(probability / (1 - probability)))


def choose_images(rows, column, boundary_count, random_count, seed):
    generator = random.Random(f"{seed}-{column}")
    in_band = sorted((r for r in rows if BAND[0] < r[column] < BAND[1]), key=lambda r: r["id"])
    chosen = {r["id"]: r for r in generator.sample(in_band, min(boundary_count, len(in_band)))}
    for row in generator.sample(sorted(rows, key=lambda r: r["id"]), random_count):
        chosen.setdefault(row["id"], row)
    return [chosen[i] for i in sorted(chosen)], len(in_band)


def team_detector(team_code, resources, stage, model, device, local_dino):
    import finetune
    if stage == "finetuned":
        return team_code.load_finetuned(resources / "checkpoints" / f"{model}-finetuned.pt", device,
                                        local_dino if model == "dinov3" else None)
    encoder = team_code.train_probe.load_encoder(model, device, False, local_dino if model == "dinov3" else None)
    return finetune.Detector(encoder, model, 1, find_frozen_head(resources, model)).to(device).eval()


def check_variant(team_code, args, stage, model, images, image_root, device):
    import torch
    detector = team_detector(team_code, args.resources, stage, model, device, args.local_dino)
    loader = load_frozen if stage == "frozen" else load_finetuned_model
    encoder, weight, bias = loader(team_code, args.resources, model, device, args.local_dino)
    scorer = Scorer(team_code, model, encoder, weight, bias, device, args.batch_size)
    transform = team_code.train_probe.image_transform(model)
    rows = []
    for count, row in enumerate(images, start=1):
        image_path = image_root / row["file"]
        if file_sha256(image_path) != row["sha256"]:
            raise ValueError(f"Image hash differs from the index: {image_path}")
        with Image.open(image_path) as image, torch.inference_mode():
            team_logit = float(detector(transform(image).unsqueeze(0).to(device))[0])
            crop = team_code.train_probe.image_crop(image)
        _, _, export_logit, _ = score_image(team_code, model, encoder, weight, bias, image_path, device)
        scorer_logit = float(scorer.logits([crop])[0])
        saved = row[f"{model}_{stage}"]
        in_band = BAND[0] < saved < BAND[1]
        rows.append({"stage": stage, "model": model, "image_id": row["id"], "source": row["source"],
                     "target": row["target"], "in_band": int(in_band), "saved_probability": saved,
                     "saved_logit": logit_of(saved) if in_band else "", "team_forward_logit": team_logit,
                     "export_logit": export_logit, "scorer_logit": scorer_logit})
        print(f"{stage} {model}: {count}/{len(images)}", end="\r", flush=True)
    print(f"\n{stage} {model}: done")
    del detector, encoder, scorer
    return rows


def summarize(rows, band_counts, output):
    lines = ["# Forward check on the logit scale", "",
             "Team forward = the team's Detector.forward on its own image_transform, loaded separately. Export = the "
             "float64 patch-logit decomposition behind every map. Scorer = the batched path of the deletion and JPEG "
             f"tests. Saved = the team's GPU float16 predictions converted to logits, only where "
             f"{BAND[0]} < P(fake) < {BAND[1]}.", "",
             "| Stage | Model | Images | Max \\|team - export\\| | Max \\|team - scorer\\| | Saved in band (all validation) "
             "| Compared in band | Median \\|saved - team\\| | Max \\|saved - team\\| |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for stage in STAGES:
        for model in MODELS:
            selected = [r for r in rows if r["stage"] == stage and r["model"] == model]
            if not selected:
                continue
            team = np.array([r["team_forward_logit"] for r in selected])
            export = np.array([r["export_logit"] for r in selected])
            scorer = np.array([r["scorer_logit"] for r in selected])
            banded = [r for r in selected if r["in_band"]]
            saved_gap = np.array([abs(r["saved_logit"] - r["team_forward_logit"]) for r in banded])
            values = {"images": len(selected), "max_team_vs_export": float(np.abs(team - export).max()),
                      "max_team_vs_scorer": float(np.abs(team - scorer).max()),
                      "saved_in_band": band_counts[(stage, model)], "compared_in_band": len(banded),
                      "median_saved_vs_team": float(np.median(saved_gap)) if banded else None,
                      "max_saved_vs_team": float(saved_gap.max()) if banded else None}
            summary[f"{stage}_{model}"] = values
            median = "n/a" if values["median_saved_vs_team"] is None else f"{values['median_saved_vs_team']:.4f}"
            largest = "n/a" if values["max_saved_vs_team"] is None else f"{values['max_saved_vs_team']:.4f}"
            lines.append(f"| {stage} | {model} | {values['images']} | {values['max_team_vs_export']:.2e} | "
                         f"{values['max_team_vs_scorer']:.2e} | {values['saved_in_band']} | "
                         f"{values['compared_in_band']} | {median} | {largest} |")
    (output / "forward_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "forward_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--local-dino", type=Path, help="dinov3-base folder with MANIFEST.json")
    parser.add_argument("--base-cache-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--boundary-images", type=int, default=40)
    parser.add_argument("--random-images", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.stage = args.stage or STAGES
    args.model = args.model or MODELS
    if "dinov3" in args.model and (args.local_dino is None or not (args.local_dino / "MANIFEST.json").is_file()):
        parser.error("dinov3 needs --local-dino pointing to the dinov3-base folder with MANIFEST.json")
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")

    import torch
    device = torch.device(args.device)
    team_code = TeamCode(args.resources / "code", args.base_cache_root)
    predictions = read_predictions(args.resources)
    image_root = (args.resources / "validation" / "images").resolve()
    args.output.mkdir(parents=True)
    rows, band_counts = [], {}
    for stage in args.stage:
        for model in args.model:
            images, band_counts[(stage, model)] = choose_images(predictions, f"{model}_{stage}",
                                                                args.boundary_images, args.random_images,
                                                                args.seed)
            rows += check_variant(team_code, args, stage, model, images, image_root, device)
    with (args.output / "forward_check.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, band_counts, args.output)


if __name__ == "__main__":
    main()
