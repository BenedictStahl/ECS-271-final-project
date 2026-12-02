"""Compare 14x14 patch logit maps across encoders, training stages and same-content image groups.

Each stage folder must contain <model>/predictions.json, the raw 14x14 *-scores.npy files and the
panel PNGs whose first 224x224 pixels hold the processed crop (the layout make_heatmaps.py writes).

Usage:
  python compare_patch_scores.py --handoff <handoff_folder> --stage frozen=<folder> \
      [--stage finetuned=<folder>] --output <new_folder>
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MODELS = ["deit3", "siglip2", "dinov3"]
SOURCES = ["real", "flux3", "z_image_turbo", "sdxl_turbo", "mage_flow"]
CROP_BOX_IN_PANEL = (0, 0, 224, 224)
SCALE_PERCENTILE = 98
OVERLAY_ALPHA = 0.5
TOP_PATCH_SHARE = 0.10
LOGIT_TOLERANCE = 1e-3


def parse_stage(text):
    name, separator, folder = text.partition("=")
    if not separator or not name or not folder:
        raise argparse.ArgumentTypeError("Use name=folder, for example frozen=verified_examples")
    return name, Path(folder)


def load_stage(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Stage folder does not exist: {folder}")
    results = {}
    for model in MODELS:
        model_folder = folder / model
        if not model_folder.is_dir():
            continue
        predictions = json.loads((model_folder / "predictions.json").read_text(encoding="utf-8"))
        results[model] = {}
        for prediction in predictions:
            scores = np.load(model_folder / prediction["raw_scores"]).astype(np.float64)
            patch_logits = scores + prediction["bias"]
            if scores.shape != (14, 14):
                raise ValueError(f"{model} {prediction['id']}: expected 14x14 scores, got {scores.shape}")
            if abs(patch_logits.mean() - prediction["logit"]) > LOGIT_TOLERANCE:
                raise ValueError(f"{model} {prediction['id']}: mean patch logit does not match saved logit")
            crop = Image.open(model_folder / prediction["panel"]).convert("RGB").crop(CROP_BOX_IN_PANEL)
            results[model][prediction["id"]] = {"prediction": prediction, "patch_logits": patch_logits, "crop": crop}
    if not results:
        raise ValueError(f"No model folders found in {folder}")
    return results


def spatial_correlation(first, second):
    first = first.ravel() - first.mean()
    second = second.ravel() - second.mean()
    denominator = np.sqrt((first @ first) * (second @ second))
    return float(first @ second / denominator) if denominator > 0 else float("nan")


def top_patch_share(patch_logits):
    deviations = np.sort(np.abs(patch_logits - patch_logits.mean()).ravel())
    top_count = int(round(TOP_PATCH_SHARE * deviations.size))
    return float(deviations[-top_count:].sum() / deviations.sum())


def leave_one_out_positional_consistency(model_results):
    centered = {i: r["patch_logits"] - r["patch_logits"].mean() for i, r in model_results.items()}
    total = np.sum(list(centered.values()), axis=0)
    count = len(centered)
    return float(np.mean([spatial_correlation(c, (total - c) / (count - 1)) for c in centered.values()]))


def symmetric_limit(model_results):
    return float(np.percentile(np.abs(np.stack([r["patch_logits"] for r in model_results.values()])),
                               SCALE_PERCENTILE))


def upscale(score_map, size):
    return np.asarray(Image.fromarray(score_map.astype("float32")).resize(size, Image.Resampling.BILINEAR))


def draw_overlay(axis, result, limit, title):
    axis.imshow(result["crop"])
    axis.imshow(upscale(result["patch_logits"], result["crop"].size), cmap="bwr",
                vmin=-limit, vmax=limit, alpha=OVERLAY_ALPHA)
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def short_name(image_id):
    return image_id.split("/", 1)[-1]


def save_image_comparisons(stages, limits, output):
    folder = output / "per_image"
    folder.mkdir()
    first_stage = next(iter(stages.values()))
    image_ids = sorted(next(iter(first_stage.values())))
    stage_names = list(stages)
    for image_id in image_ids:
        figure, axes = plt.subplots(len(MODELS), len(stage_names) + 1,
                                    figsize=(3.2 * (len(stage_names) + 1), 3.3 * len(MODELS)), squeeze=False)
        for row, model in enumerate(MODELS):
            reference = first_stage[model][image_id]
            axes[row, 0].imshow(reference["crop"])
            axes[row, 0].set_title(model, fontsize=9)
            axes[row, 0].axis("off")
            for column, stage_name in enumerate(stage_names, start=1):
                result = stages[stage_name][model][image_id]
                probability = result["prediction"]["probability"]
                draw_overlay(axes[row, column], result, limits[(stage_name, model)],
                             f"{stage_name}: P(fake)={probability:.3f} (±{limits[(stage_name, model)]:.0f})")
        label = "AI-generated" if first_stage[MODELS[0]][image_id]["prediction"]["target"] == 1 else "real"
        figure.suptitle(f"{short_name(image_id)} | label: {label} | patch logit = score + bias | red = toward fake",
                        fontsize=10)
        figure.tight_layout()
        source_folder, file_name = short_name(image_id).rsplit("/", 1)
        figure.savefig(folder / f"{source_folder}-{Path(file_name).stem}.png", dpi=100)
        plt.close(figure)


def content_groups(handoff):
    examples = json.loads((handoff / "examples.json").read_text(encoding="utf-8"))["examples"]
    groups = defaultdict(dict)
    for example in examples:
        groups[example["reference_id"]][example["source"]] = example["id"]
    return {reference: members for reference, members in groups.items() if set(SOURCES) <= set(members)}


def save_group_comparisons(stages, limits, groups, output):
    folder = output / "same_content_groups"
    folder.mkdir()
    for stage_name, stage in stages.items():
        for reference, members in groups.items():
            figure, axes = plt.subplots(len(SOURCES), len(MODELS) + 1, figsize=(3.2 * (len(MODELS) + 1), 3.2 * len(SOURCES)))
            for row, source in enumerate(SOURCES):
                image_id = members[source]
                axes[row, 0].imshow(stage[MODELS[0]][image_id]["crop"])
                axes[row, 0].set_title(source, fontsize=9)
                axes[row, 0].axis("off")
                for column, model in enumerate(MODELS, start=1):
                    result = stage[model][image_id]
                    draw_overlay(axes[row, column], result, limits[(stage_name, model)],
                                 f"{model}: P(fake)={result['prediction']['probability']:.3f}")
            figure.suptitle(f"{stage_name} | same caption group {reference} | red = toward fake", fontsize=10)
            figure.tight_layout()
            safe_reference = reference.replace(":", "-").replace(".parquet", "")
            figure.savefig(folder / f"{stage_name}-{safe_reference}.png", dpi=90)
            plt.close(figure)


def model_statistics(model_results):
    by_source = defaultdict(list)
    for result in model_results.values():
        by_source[result["prediction"]["source"]].append(result)
    per_source = {}
    for source, results in sorted(by_source.items()):
        per_source[source] = {
            "images": len(results),
            "mean_probability_fake": float(np.mean([r["prediction"]["probability"] for r in results])),
            "mean_fraction_fake_patches": float(np.mean([(r["patch_logits"] > 0).mean() for r in results])),
        }
    return {
        "images": len(model_results),
        "mean_top_10_percent_patch_share": float(np.mean([top_patch_share(r["patch_logits"]) for r in model_results.values()])),
        "positional_consistency": leave_one_out_positional_consistency(model_results),
        "per_source": per_source,
    }


def cross_model_correlations(stage):
    correlations = {}
    for index, first in enumerate(MODELS):
        for second in MODELS[index + 1:]:
            shared = sorted(set(stage[first]) & set(stage[second]))
            values = [spatial_correlation(stage[first][i]["patch_logits"], stage[second][i]["patch_logits"]) for i in shared]
            correlations[f"{first}_vs_{second}"] = float(np.nanmean(values))
    return correlations


def cross_stage_correlations(stages):
    names = list(stages)
    correlations = {}
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            for model in MODELS:
                shared = sorted(set(stages[first][model]) & set(stages[second][model]))
                values = [spatial_correlation(stages[first][model][i]["patch_logits"],
                                              stages[second][model][i]["patch_logits"]) for i in shared]
                correlations[f"{model}: {first}_vs_{second}"] = float(np.nanmean(values))
    return correlations


def write_summary(stages, output):
    summary = {
        "note": ("Spatial correlations use centered patch logit maps. Top 10% patch share: pure Gaussian noise gives "
                 "about 0.26, a perfectly flat map 0.10. Few images: treat as examples, not estimates."),
        "per_stage": {name: {"models": {m: model_statistics(stage[m]) for m in MODELS},
                             "cross_model_spatial_correlation": cross_model_correlations(stage)}
                      for name, stage in stages.items()},
        "cross_stage_spatial_correlation": cross_stage_correlations(stages),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Patch logit comparison", "", summary["note"], ""]
    for name, stage_summary in summary["per_stage"].items():
        lines += [f"## Stage: {name}", "",
                  "| Model | Images | Top 10% patch share | Positional consistency |", "|---|---|---|---|"]
        for model, stats in stage_summary["models"].items():
            lines.append(f"| {model} | {stats['images']} | {stats['mean_top_10_percent_patch_share']:.2f} "
                         f"| {stats['positional_consistency']:.2f} |")
        lines += ["", "| Model | Source | Images | Mean P(fake) | Fraction of fake patches |", "|---|---|---|---|---|"]
        for model, stats in stage_summary["models"].items():
            for source, values in stats["per_source"].items():
                lines.append(f"| {model} | {source} | {values['images']} | {values['mean_probability_fake']:.3f} "
                             f"| {values['mean_fraction_fake_patches']:.2f} |")
        lines += ["", "| Encoder pair | Mean spatial correlation |", "|---|---|"]
        lines += [f"| {pair} | {value:.2f} |" for pair, value in stage_summary["cross_model_spatial_correlation"].items()]
        lines.append("")
    if summary["cross_stage_spatial_correlation"]:
        lines += ["## Same image, different stages", "", "| Comparison | Mean spatial correlation |", "|---|---|"]
        lines += [f"| {pair} | {value:.2f} |" for pair, value in summary["cross_stage_spatial_correlation"].items()]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--handoff", type=Path, required=True, help="Folder containing examples.json")
    parser.add_argument("--stage", type=parse_stage, action="append", required=True, help="name=folder, repeatable")
    parser.add_argument("--output", type=Path, required=True, help="New output folder")
    parser.add_argument("--only-random-groups", action="store_true",
                        help="Use only images from randomly sampled groups (selection_reasons in examples.json)")
    args = parser.parse_args()
    if not (args.handoff / "examples.json").is_file():
        parser.error(f"No examples.json in handoff folder: {args.handoff}")
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")
    stages = {name: load_stage(folder) for name, folder in args.stage}
    if args.only_random_groups:
        examples = json.loads((args.handoff / "examples.json").read_text(encoding="utf-8"))["examples"]
        keep = {e["id"] for e in examples if "random_same_content_group" in e.get("selection_reasons", [])}
        if not keep:
            parser.error("No image in examples.json is marked random_same_content_group")
        stages = {name: {model: {i: r for i, r in results.items() if i in keep} for model, results in stage.items()}
                  for name, stage in stages.items()}
        print(f"Using {len(keep)} images from random groups only")
    loaded = set(next(iter(stages.values()))[MODELS[0]])
    groups = {reference: members for reference, members in content_groups(args.handoff).items()
              if set(members.values()) <= loaded}
    print("Consistency check passed: every mean patch logit equals the logit stored in the same export "
          "(checks file integrity and rounding, not the model; see verify_forward.py for that)")
    args.output.mkdir(parents=True)
    limits = {(name, model): symmetric_limit(stage[model]) for name, stage in stages.items() for model in MODELS}
    save_image_comparisons(stages, limits, args.output)
    save_group_comparisons(stages, limits, groups, args.output)
    write_summary(stages, args.output)
    print(f"Saved per-image panels, same-content group panels and summary.md to {args.output}")


if __name__ == "__main__":
    main()
