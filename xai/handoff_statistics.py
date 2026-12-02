"""Statistics of a folder of frozen patch-score maps, as used for the first analysis (Experiment 2).

Reads a stage folder in the make_heatmaps.py layout (<model>/predictions.json, raw *-scores.npy, panel PNGs), for
example the verified_examples folder of the original handoff, and reports per model:
- the bias, the range, the 5th/50th/95th percentile and the positive share of the raw scores (bias not added)
- the share of patches whose raw score lies outside a fixed colour scale (make_heatmaps.py used +/-4)
- the correlation between the share of patches with patch logit > 0 and P(fake) over the images
- the top 10% patch share, next to the value pure Gaussian noise gives for the same number of patches. This
  describes the tails of the value distribution, not where the patches lie: a map with one bright block of
  neighbouring patches gives the same value as noise
- positional consistency (leave-one-out correlation with the mean map of all other images)
- the mean spatial correlation between encoders on the same image
With --example-id it also draws, per model, the patch-logit map next to the map with the positional pattern
(the leave-one-out mean map) subtracted.

Usage:
  python xai/handoff_statistics.py --stage data/handoff/verified_examples --output data/handoff_statistics \
      [--color-limit 4] [--example-id replacement:validation/real/00440.jpg]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_patch_scores import (MODELS, cross_model_correlations, leave_one_out_positional_consistency, load_stage,
                                  top_patch_share, upscale)

MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
NOISE_MAPS = 10000


def gaussian_top_share_reference(seed=0):
    maps = np.random.default_rng(seed).standard_normal((NOISE_MAPS, 14, 14))
    return float(np.mean([top_patch_share(m) for m in maps]))


def model_statistics(results, color_limit):
    raw = [r["patch_logits"] - r["prediction"]["bias"] for r in results.values()]
    fake_share = np.array([(r["patch_logits"] > 0).mean() for r in results.values()])
    probability = np.array([r["prediction"]["probability"] for r in results.values()])
    return {
        "images": len(results),
        "bias": float(next(iter(results.values()))["prediction"]["bias"]),
        "raw_score_range": [float(min(m.min() for m in raw)), float(max(m.max() for m in raw))],
        "raw_score_percentiles_5_50_95": [float(v) for v in np.percentile(np.concatenate([m.ravel() for m in raw]),
                                                                          [5, 50, 95])],
        "share_raw_scores_positive": float(np.mean(np.concatenate([m.ravel() for m in raw]) > 0)),
        "share_outside_color_scale": float(np.mean([(np.abs(m) > color_limit).mean() for m in raw])),
        "correlation_fake_patch_share_vs_probability": float(np.corrcoef(fake_share, probability)[0, 1]),
        "top_10_percent_patch_share": float(np.mean([top_patch_share(r["patch_logits"]) for r in results.values()])),
        "positional_consistency": leave_one_out_positional_consistency(results),
    }


def figure_position_corrected(stage, image_id, output):
    figure, axes = plt.subplots(len(MODELS), 3, figsize=(9, 3 * len(MODELS)), squeeze=False)
    for row, model in enumerate(MODELS):
        results = stage[model]
        centered = {i: r["patch_logits"] - r["patch_logits"].mean() for i, r in results.items()}
        others = [c for i, c in centered.items() if i != image_id]
        corrected = centered[image_id] - np.mean(others, axis=0)
        result = results[image_id]
        limit = float(np.percentile(np.abs(result["patch_logits"]), 98)) or 1.0
        corrected_limit = float(np.percentile(np.abs(corrected), 98)) or 1.0
        axes[row, 0].imshow(result["crop"])
        axes[row, 0].set_title(f"{MODEL_NAMES[model]}: P(fake) = {result['prediction']['probability']:.3f}", fontsize=9)
        for axis, values, scale, title in [(axes[row, 1], result["patch_logits"], limit, "patch logit"),
                                           (axes[row, 2], corrected, corrected_limit,
                                            "centered, minus mean map of the other images")]:
            axis.imshow(result["crop"])
            axis.imshow(upscale(values, result["crop"].size), cmap="bwr", vmin=-scale, vmax=scale, alpha=0.5)
            axis.set_title(f"{title} (±{scale:.1f})", fontsize=9)
        for axis in axes[row]:
            axis.axis("off")
    figure.suptitle(f"{image_id} | red = toward fake", fontsize=10)
    figure.tight_layout()
    name = "position_corrected_" + image_id.split("/", 1)[-1].replace("/", "-").rsplit(".", 1)[0]
    for suffix in ["png", "pdf"]:
        figure.savefig(output / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {name}.png and {name}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True, help="Folder with <model>/predictions.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--color-limit", type=float, default=4.0)
    parser.add_argument("--example-id", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")
    stage = load_stage(args.stage)
    missing = [i for i in args.example_id if any(i not in stage[m] for m in MODELS)]
    if missing:
        parser.error(f"Example ids not in all models: {missing}")
    args.output.mkdir(parents=True)

    summary = {"models": {m: model_statistics(stage[m], args.color_limit) for m in MODELS},
               "gaussian_noise_top_10_percent_patch_share": gaussian_top_share_reference(),
               "cross_model_spatial_correlation": cross_model_correlations(stage), "color_limit": args.color_limit}
    (args.output / "handoff_statistics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Statistics of the frozen patch-score maps", "",
             f"Raw score = patch logit minus bias. Outside the scale = share of patches with |raw score| > "
             f"{args.color_limit:g}. Top 10% patch share = share of the absolute deviations from the image mean that "
             "the strongest 20 of 196 patches carry. Pure Gaussian noise gives "
             f"{summary['gaussian_noise_top_10_percent_patch_share']:.2f}, a perfectly flat map 0.10. It describes "
             "the value distribution only, not whether the strong patches lie together.", "",
             "| Model | Images | Bias | Raw score range | Raw score 5th / 50th / 95th percentile | Raw scores > 0 | "
             "Outside the scale | Corr. fake-patch share vs P(fake) | Top 10% patch share | Positional consistency |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for model, values in summary["models"].items():
        low, high = values["raw_score_range"]
        p5, p50, p95 = values["raw_score_percentiles_5_50_95"]
        lines.append(f"| {model} | {values['images']} | {values['bias']:+.2f} | {low:+.1f} to {high:+.1f} | "
                     f"{p5:+.1f} / {p50:+.1f} / {p95:+.1f} | {values['share_raw_scores_positive']:.1%} | "
                     f"{values['share_outside_color_scale']:.0%} | "
                     f"{values['correlation_fake_patch_share_vs_probability']:.2f} | "
                     f"{values['top_10_percent_patch_share']:.2f} | {values['positional_consistency']:.2f} |")
    lines += ["", "| Encoder pair | Mean spatial correlation |", "|---|---|"]
    lines += [f"| {pair} | {value:+.2f} |" for pair, value in summary["cross_model_spatial_correlation"].items()]
    (args.output / "handoff_statistics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    for image_id in args.example_id:
        figure_position_corrected(stage, image_id, args.output)


if __name__ == "__main__":
    main()
