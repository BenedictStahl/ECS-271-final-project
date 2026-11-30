"""Show the patches with the strongest fake and real evidence, per model and training stage.

For every image in the exported maps, each of the 196 patches has a patch logit (score + bias). This script ranks
all patches of a model and stage and shows the top ones as image crops: the patch itself (outlined) with one
patch of context on each side. Ranking "absolute" uses the patch logit itself, so patches from confidently
classified images dominate. Ranking "relative" subtracts the image's mean patch logit first, which shows what
stands out within its own image. At most --max-per-image patches come from the same image, so one image cannot
fill a whole row. Every selected patch is also written to a CSV table.

Usage:
  python xai/top_patches.py --examples data/xai_selection/examples.json \
      --stage frozen=data/xai_maps/selection_frozen --stage finetuned=data/xai_maps/selection_finetuned \
      --output data/top_patches [--only-random-groups] [--within all|real|generated] [--top 10]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_patch_scores import MODELS, load_stage, parse_stage

MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
STAGE_NAMES = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
SOURCE_NAMES = {"real": "real", "flux3": "FLUX", "z_image_turbo": "Z-Image", "sdxl_turbo": "SDXL-T",
                "mage_flow": "Mage"}
KIND_COLORS = {"most_fake": "#D6362E", "most_real": "#1F6FD1"}
KIND_LABELS = {"most_fake": "strongest fake evidence", "most_real": "strongest real evidence"}
PATCH = 16
GRID = 14


def all_patches(model_results, within):
    patches = []
    for image_id, result in model_results.items():
        target = result["prediction"]["target"]
        if within == "real" and target != 0 or within == "generated" and target != 1:
            continue
        patch_logits = result["patch_logits"]
        image_mean = float(patch_logits.mean())
        for row in range(GRID):
            for column in range(GRID):
                value = float(patch_logits[row, column])
                patches.append({"image_id": image_id, "source": result["prediction"]["source"], "target": target,
                                "row": row, "column": column, "patch_logit": value,
                                "relative": value - image_mean, "crop": result["crop"]})
    return patches


def select(patches, key, descending, top, max_per_image):
    chosen, per_image = [], {}
    for patch in sorted(patches, key=lambda p: p[key], reverse=descending):
        if per_image.get(patch["image_id"], 0) >= max_per_image:
            continue
        chosen.append(patch)
        per_image[patch["image_id"]] = per_image.get(patch["image_id"], 0) + 1
        if len(chosen) == top:
            break
    return chosen


def context_box(row, column, crop_size):
    left = min(max(column * PATCH - PATCH, 0), crop_size - 3 * PATCH)
    upper = min(max(row * PATCH - PATCH, 0), crop_size - 3 * PATCH)
    return left, upper


def draw_tile(axis, patch, key, color):
    crop = np.asarray(patch["crop"])
    left, upper = context_box(patch["row"], patch["column"], crop.shape[0])
    axis.imshow(crop[upper:upper + 3 * PATCH, left:left + 3 * PATCH], interpolation="nearest")
    axis.add_patch(Rectangle((patch["column"] * PATCH - left - 0.5, patch["row"] * PATCH - upper - 0.5),
                             PATCH, PATCH, fill=False, edgecolor=color, linewidth=1.6))
    axis.set_title(f"{SOURCE_NAMES.get(patch['source'], patch['source'])}  {patch[key]:+.1f}", fontsize=7, pad=2)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_edgecolor("#BBBBBB")
        spine.set_linewidth(0.6)


def make_figure(stage_name, stage, ranking, within, top, max_per_image, output, table_rows):
    key = "patch_logit" if ranking == "absolute" else "relative"
    figure, axes = plt.subplots(2 * len(MODELS), top, figsize=(1.05 * top + 1.6, 1.35 * 2 * len(MODELS)),
                                squeeze=False)
    for model_index, model in enumerate(MODELS):
        patches = all_patches(stage[model], within)
        for kind_index, (kind, descending) in enumerate([("most_fake", True), ("most_real", False)]):
            row = 2 * model_index + kind_index
            chosen = select(patches, key, descending, top, max_per_image)
            for rank, patch in enumerate(chosen, start=1):
                draw_tile(axes[row, rank - 1], patch, key, KIND_COLORS[kind])
                table_rows.append({"stage": stage_name, "model": model, "ranking": ranking, "within": within,
                                   "kind": kind, "rank": rank, "image_id": patch["image_id"],
                                   "source": patch["source"], "target": patch["target"], "row": patch["row"],
                                   "column": patch["column"], "patch_logit": round(patch["patch_logit"], 4),
                                   "relative_to_image_mean": round(patch["relative"], 4)})
            for empty in range(len(chosen), top):
                axes[row, empty].axis("off")
            axes[row, 0].set_ylabel(f"{MODEL_NAMES[model]}\n{KIND_LABELS[kind].replace(' evidence', '')}",
                                    fontsize=8, rotation=0, ha="right", va="center", labelpad=8,
                                    color=KIND_COLORS[kind])
    value_note = "patch logit" if ranking == "absolute" else "patch logit minus its image's mean"
    images_note = {"all": "all images", "real": "real photos only", "generated": "generated images only"}[within]
    figure.suptitle(f"{STAGE_NAMES.get(stage_name, stage_name)}: patches with the strongest evidence ({ranking} ranking, "
                    f"{images_note})\nOutlined = the patch, shown with one patch of context; number = {value_note}",
                    fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    name = f"top_patches_{stage_name}_{ranking}_{within}"
    figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {name}.png and {name}.pdf")


def write_source_summary(table_rows, output):
    counts = {}
    for row in table_rows:
        group = (row["stage"], row["model"], row["ranking"], row["kind"])
        counts.setdefault(group, {})
        counts[group][row["source"]] = counts[group].get(row["source"], 0) + 1
    lines = ["# Sources of the selected top patches", "",
             "| Stage | Model | Ranking | Kind | Sources (count) |", "|---|---|---|---|---|"]
    for (stage, model, ranking, kind), sources in counts.items():
        listed = ", ".join(f"{source} {count}" for source, count in sorted(sources.items(), key=lambda s: -s[1]))
        lines.append(f"| {stage} | {model} | {ranking} | {kind} | {listed} |")
    (output / "top_patches_sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--stage", type=parse_stage, action="append", required=True, help="name=folder, repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranking", choices=["absolute", "relative", "both"], default="both")
    parser.add_argument("--within", choices=["all", "real", "generated"], default="all")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--max-per-image", type=int, default=1)
    parser.add_argument("--only-random-groups", action="store_true",
                        help="Use only randomly sampled groups, leaving out images added for errors")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")

    stages = {name: load_stage(folder) for name, folder in args.stage}
    if args.only_random_groups:
        examples = json.loads(args.examples.read_text(encoding="utf-8"))["examples"]
        keep = {e["id"] for e in examples if "random_same_content_group" in e["selection_reasons"]}
        stages = {name: {model: {i: r for i, r in results.items() if i in keep} for model, results in stage.items()}
                  for name, stage in stages.items()}
        print(f"Using {len(keep)} images from random groups only")

    args.output.mkdir(parents=True)
    rankings = ["absolute", "relative"] if args.ranking == "both" else [args.ranking]
    table_rows = []
    for stage_name, stage in stages.items():
        for ranking in rankings:
            make_figure(stage_name, stage, ranking, args.within, args.top, args.max_per_image, args.output, table_rows)
    with (args.output / "top_patches.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)
    write_source_summary(table_rows, args.output)
    print(f"Wrote top_patches.csv and top_patches_sources.md to {args.output}")


if __name__ == "__main__":
    main()
