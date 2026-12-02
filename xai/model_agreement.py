"""Measure and show how much the three encoders agree on which patches carry the evidence.

For every image and every pair of encoders, two numbers are computed from the 14x14 patch logits
(score + bias, the CAM-style patch attribution):
- top overlap: the share of each model's top patches (default top 10% = 20 of 196) that the other model also
  has among its top patches. Two random choices would share 20/196 = 10% on average.
- Spearman rank correlation of all 196 patch logits, which ignores the very different scales of the models.
Both are also computed against a different image of the same source (model A on image i, model B on the next
image from the same source in sorted order), which shows how much agreement comes from shared position patterns
alone rather than from the image content.

Writes agreement_per_image.csv, agreement_summary.md, a matrix and a distribution figure, and consensus maps
for a few example images (PNG for slides, PDF for reports).

Usage:
  python xai/model_agreement.py --examples data/xai_selection/examples.json \
      --stage frozen=data/xai_maps/selection_frozen --stage finetuned=data/xai_maps/selection_finetuned \
      --output data/model_agreement [--only-random-groups] [--direction fake|real|label] [--example-id <id> ...]
"""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_patch_scores import MODELS, load_stage, parse_stage

MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
MODEL_COLORS = {"deit3": "#E69F00", "siglip2": "#009E73", "dinov3": "#CC79A7"}
STAGE_NAMES = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
PAIRS = list(combinations(MODELS, 2))
BOOTSTRAP_SAMPLES = 2000
GRID = 14
PATCH = 16

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def stage_label(name):
    return STAGE_NAMES.get(name, name)


def pair_label(pair):
    return f"{MODEL_NAMES[pair[0]]} vs {MODEL_NAMES[pair[1]]}"


def save(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {name}.png and {name}.pdf")


def ranks(values):
    flat = values.ravel()
    order = np.argsort(flat, kind="stable")
    result = np.empty(flat.size)
    result[order] = np.arange(flat.size)
    return result


def spearman(first, second):
    return float(np.corrcoef(ranks(first), ranks(second))[0, 1])


def evidence_direction(direction, target):
    if direction == "label":
        return "fake" if target == 1 else "real"
    return direction


def top_patch_mask(patch_logits, top_count, direction):
    order = np.argsort(patch_logits.ravel(), kind="stable")
    chosen = order[-top_count:] if direction == "fake" else order[:top_count]
    mask = np.zeros(patch_logits.size, dtype=bool)
    mask[chosen] = True
    return mask.reshape(patch_logits.shape)


def top_overlap(first, second, top_count, direction):
    shared = top_patch_mask(first, top_count, direction) & top_patch_mask(second, top_count, direction)
    return float(shared.sum() / top_count)


def per_image_rows(stage_name, stage, top_count, direction):
    image_ids = sorted(set.intersection(*(set(stage[m]) for m in MODELS)))
    by_source = {}
    for image_id in image_ids:
        by_source.setdefault(stage[MODELS[0]][image_id]["prediction"]["source"], []).append(image_id)
    rows = []
    for image_id in image_ids:
        same_source = by_source[stage[MODELS[0]][image_id]["prediction"]["source"]]
        other_id = same_source[(same_source.index(image_id) + 1) % len(same_source)]
        prediction = stage[MODELS[0]][image_id]["prediction"]
        image_direction = evidence_direction(direction, prediction["target"])
        other_direction = evidence_direction(direction, stage[MODELS[0]][other_id]["prediction"]["target"])
        for first, second in PAIRS:
            a = stage[first][image_id]["patch_logits"]
            b = stage[second][image_id]["patch_logits"]
            b_other = stage[second][other_id]["patch_logits"]
            rows.append({
                "stage": stage_name, "pair": f"{first}_vs_{second}", "image_id": image_id,
                "source": prediction["source"], "target": prediction["target"], "direction": image_direction,
                "top_overlap": round(top_overlap(a, b, top_count, image_direction), 4),
                "spearman": round(spearman(a, b), 4),
                "top_overlap_other_image": round(top_overlap(a, b_other, top_count, other_direction), 4),
                "spearman_other_image": round(spearman(a, b_other), 4),
            })
    return rows


def group_of(image_id):
    return Path(image_id.rsplit("/", 1)[-1]).stem


def grouped_mean_interval(values, groups, seed=0):
    members = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    names = sorted(members)
    generator = np.random.default_rng(seed)
    means = [values[np.concatenate([members[names[d]] for d in generator.integers(0, len(names), len(names))])].mean()
             for _ in range(BOOTSTRAP_SAMPLES)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def summarize(rows, stage_names, top_count):
    summary = {}
    for stage_name in stage_names:
        for first, second in PAIRS:
            pair = f"{first}_vs_{second}"
            selected = [r for r in rows if r["stage"] == stage_name and r["pair"] == pair]
            groups = [group_of(r["image_id"]) for r in selected]
            overlap = np.array([r["top_overlap"] for r in selected])
            difference = overlap - np.array([r["top_overlap_other_image"] for r in selected])
            summary[(stage_name, pair)] = {
                "top_overlap_interval": grouped_mean_interval(overlap, groups),
                "overlap_minus_other_image": float(difference.mean()),
                "overlap_minus_other_image_interval": grouped_mean_interval(difference, groups),
                "images": len(selected),
                "top_overlap": float(np.mean([r["top_overlap"] for r in selected])),
                "top_overlap_other_image": float(np.mean([r["top_overlap_other_image"] for r in selected])),
                "spearman": float(np.mean([r["spearman"] for r in selected])),
                "spearman_other_image": float(np.mean([r["spearman_other_image"] for r in selected])),
                "top_overlap_random": top_count / (GRID * GRID),
            }
    return summary


def write_summary(summary, output, top_count, direction):
    lines = ["# Agreement between encoders on where the evidence sits", "",
             f"Top overlap = share of each model's top {top_count} of {GRID * GRID} patches that the other model "
             f"also ranks in its top {top_count} (direction: {direction}). Random choice gives "
             f"{top_count / (GRID * GRID):.2f}. \"Other image\" pairs model A on one image with model B on a "
             "different image of the same source, so it measures agreement from shared position patterns alone. "
             "Intervals: 95% bootstrap of the mean, resampling whole same-content groups.", "",
             "| Stage | Pair | Images | Top overlap [95% CI] | Other image | Overlap minus other image [95% CI] | Random "
             "| Spearman | Other image |", "|---|---|---|---|---|---|---|---|---|"]
    for (stage_name, pair), values in summary.items():
        low, high = values["top_overlap_interval"]
        difference_low, difference_high = values["overlap_minus_other_image_interval"]
        lines.append(f"| {stage_name} | {pair} | {values['images']} | {values['top_overlap']:.2f} "
                     f"[{low:.2f}, {high:.2f}] | {values['top_overlap_other_image']:.2f} | "
                     f"{values['overlap_minus_other_image']:+.2f} [{difference_low:+.2f}, {difference_high:+.2f}] | "
                     f"{values['top_overlap_random']:.2f} | {values['spearman']:.2f} | "
                     f"{values['spearman_other_image']:.2f} |")
    (output / "agreement_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote agreement_summary.md")


def figure_matrix(summary, stage_names, output, top_count):
    figure, axes = plt.subplots(2, len(stage_names), figsize=(4.2 * len(stage_names), 7.4), squeeze=False)
    metrics = [("top_overlap", f"Top-{top_count} overlap", 0, 1), ("spearman", "Spearman rank correlation", -1, 1)]
    for column, stage_name in enumerate(stage_names):
        for row, (metric, title, low, high) in enumerate(metrics):
            matrix = np.full((len(MODELS), len(MODELS)), np.nan)
            for first, second in PAIRS:
                value = summary[(stage_name, f"{first}_vs_{second}")][metric]
                i, j = MODELS.index(first), MODELS.index(second)
                matrix[i, j] = matrix[j, i] = value
            axis = axes[row, column]
            colormap = plt.get_cmap("Blues" if metric == "top_overlap" else "RdBu_r").copy()
            colormap.set_bad("#F2F2F2")
            axis.imshow(np.ma.masked_invalid(matrix), cmap=colormap, vmin=low, vmax=high)
            for i in range(len(MODELS)):
                for j in range(len(MODELS)):
                    shown = "" if i == j else f"{matrix[i, j]:.2f}"
                    dark = i != j and (matrix[i, j] > 0.6 if metric == "top_overlap" else abs(matrix[i, j]) > 0.6)
                    axis.text(j, i, shown, ha="center", va="center", fontsize=11, color="white" if dark else "black")
            labels = [MODEL_NAMES[m] for m in MODELS]
            axis.set_xticks(range(len(MODELS)), labels, rotation=30, ha="right")
            axis.set_yticks(range(len(MODELS)), labels)
            axis.set_title(f"{stage_label(stage_name)}: {title}", fontsize=11, fontweight="bold")
            for spine in axis.spines.values():
                spine.set_visible(False)
    random_share = top_count / (GRID * GRID)
    figure.suptitle(f"Mean agreement between encoders per image (random top overlap = {random_share:.2f}, "
                    "random rank correlation = 0)", fontsize=11)
    figure.tight_layout()
    save(figure, output, "agreement_matrix")


def figure_distribution(rows, summary, stage_names, output, top_count):
    figure, axes = plt.subplots(1, len(stage_names), figsize=(5.2 * len(stage_names), 3.6), sharex=True,
                                squeeze=False)
    random_share = top_count / (GRID * GRID)
    for column, stage_name in enumerate(stage_names):
        axis = axes[0, column]
        values = [[r["top_overlap"] for r in rows if r["stage"] == stage_name and r["pair"] == f"{a}_vs_{b}"]
                  for a, b in PAIRS]
        box = axis.boxplot(values, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                           medianprops={"color": "black"})
        for patch in box["boxes"]:
            patch.set_facecolor("#C9DDF3")
        for position, (pair, pair_values) in enumerate(zip(PAIRS, values), start=1):
            jitter = np.random.default_rng(position).uniform(-0.15, 0.15, len(pair_values))
            axis.scatter(pair_values, position + jitter, s=8, color="#1F6FD1", alpha=0.45, zorder=3)
            other = summary[(stage_name, f"{pair[0]}_vs_{pair[1]}")]["top_overlap_other_image"]
            axis.scatter([other], [position], marker="D", s=40, color="#D6362E", zorder=4,
                         label="Other image (position only)" if position == 1 else None)
        axis.axvline(random_share, color="#777777", linestyle="--", linewidth=1, label="Random choice")
        axis.set_yticks(range(1, len(PAIRS) + 1), [pair_label(p) for p in PAIRS] if column == 0 else [])
        axis.invert_yaxis()
        axis.set_xlim(0, 1)
        axis.set_xlabel(f"Share of top-{top_count} patches both models share")
        axis.set_title(stage_label(stage_name), fontweight="bold")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    figure.suptitle("Do the encoders put their strongest evidence on the same patches?", fontweight="bold", y=1.03)
    figure.tight_layout()
    save(figure, output, "agreement_distribution")


def default_example_ids(examples, image_ids):
    chosen = []
    for wanted_target in [1, 0]:
        match = next((e["id"] for e in examples if e["id"] in image_ids and e["target"] == wanted_target
                      and "random_same_content_group" in e["selection_reasons"] and e["id"] not in chosen), None)
        if match:
            chosen.append(match)
    error = next((e["id"] for e in examples if e["id"] in image_ids and e["id"] not in chosen
                  and any(r.endswith(("_false_positive", "_false_negative")) for r in e["selection_reasons"])), None)
    if error:
        chosen.append(error)
    return chosen


def figure_consensus(stages, image_id, output, top_count, direction):
    stage_names = list(stages)
    figure, axes = plt.subplots(len(stage_names), 2, figsize=(8.2, 4.1 * len(stage_names)), squeeze=False)
    for row, stage_name in enumerate(stage_names):
        stage = stages[stage_name]
        reference = stage[MODELS[0]][image_id]
        image_direction = evidence_direction(direction, reference["prediction"]["target"])
        crop = np.asarray(reference["crop"])
        count = np.zeros((GRID, GRID), dtype=int)
        outline_axis, count_axis = axes[row, 0], axes[row, 1]
        outline_axis.imshow(crop)
        for offset_index, model in enumerate(MODELS):
            mask = top_patch_mask(stage[model][image_id]["patch_logits"], top_count, image_direction)
            count += mask
            inset = 1 + 2 * offset_index
            for patch_row, patch_column in zip(*np.nonzero(mask)):
                outline_axis.add_patch(Rectangle((patch_column * PATCH + inset - 0.5, patch_row * PATCH + inset - 0.5),
                                                 PATCH - 2 * inset, PATCH - 2 * inset, fill=False,
                                                 edgecolor=MODEL_COLORS[model], linewidth=1.3))
        probabilities = ", ".join(f"{MODEL_NAMES[m]} {stage[m][image_id]['prediction']['probability']:.2f}"
                                  for m in MODELS)
        outline_axis.set_title(f"{stage_label(stage_name)}: top {top_count} {image_direction} patches per model\n"
                               f"P(fake): {probabilities}", fontsize=9)
        overlay = np.zeros((GRID, GRID, 4))
        overlay[..., :3] = to_rgb("#4B2A8C")
        overlay[..., 3] = count / len(MODELS) * 0.75
        count_axis.imshow(crop)
        count_axis.imshow(np.kron(overlay, np.ones((PATCH, PATCH, 1))), interpolation="nearest")
        all_three = int((count == len(MODELS)).sum())
        count_axis.set_title(f"How many models rank the patch in their top {top_count}\n"
                             f"darker = more models; {all_three} {'patch' if all_three == 1 else 'patches'} shared by all three", fontsize=9)
        for axis in (outline_axis, count_axis):
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
    legend = [Patch(facecolor="none", edgecolor=MODEL_COLORS[m], label=MODEL_NAMES[m]) for m in MODELS]
    figure.legend(handles=legend, loc="lower center", ncol=len(MODELS), bbox_to_anchor=(0.5, -0.01))
    source = stages[stage_names[0]][MODELS[0]][image_id]["prediction"]["source"]
    label = "generated" if stages[stage_names[0]][MODELS[0]][image_id]["prediction"]["target"] == 1 else "real"
    figure.suptitle(f"{image_id.split('/', 1)[-1]} ({source}, {label})", fontsize=11)
    figure.tight_layout(rect=(0, 0.03, 1, 0.97))
    safe_name = image_id.split("/", 1)[-1].replace("/", "-").rsplit(".", 1)[0]
    save(figure, output, f"consensus_{safe_name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--stage", type=parse_stage, action="append", required=True, help="name=folder, repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-fraction", type=float, default=0.10)
    parser.add_argument("--direction", choices=["fake", "real", "label"], default="fake",
                        help="fake: strongest fake evidence; real: strongest real evidence; "
                             "label: evidence toward each image's true label")
    parser.add_argument("--only-random-groups", action="store_true")
    parser.add_argument("--example-id", action="append", default=[], help="Image id for a consensus map, repeatable")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")
    top_count = max(1, round(args.top_fraction * GRID * GRID))

    examples = json.loads(args.examples.read_text(encoding="utf-8"))["examples"]
    all_stages = {name: load_stage(folder) for name, folder in args.stage}
    stages = all_stages
    if args.only_random_groups:
        keep = {e["id"] for e in examples if "random_same_content_group" in e["selection_reasons"]}
        stages = {name: {model: {i: r for i, r in results.items() if i in keep} for model, results in stage.items()}
                  for name, stage in all_stages.items()}
        print(f"Using {len(keep)} images from random groups only for the statistics")
    image_ids = set.intersection(*(set(s[m]) for s in all_stages.values() for m in MODELS))
    example_ids = args.example_id or default_example_ids(examples, image_ids)
    missing = [i for i in example_ids if i not in image_ids]
    if missing:
        parser.error(f"Example ids not in all exported maps: {missing}")

    args.output.mkdir(parents=True)
    rows = [row for name, stage in stages.items() for row in per_image_rows(name, stage, top_count, args.direction)]
    with (args.output / "agreement_per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote agreement_per_image.csv")
    summary = summarize(rows, list(stages), top_count)
    write_summary(summary, args.output, top_count, args.direction)
    figure_matrix(summary, list(stages), args.output, top_count)
    figure_distribution(rows, summary, list(stages), args.output, top_count)
    for image_id in example_ids:
        figure_consensus(all_stages, image_id, args.output, top_count, args.direction)


if __name__ == "__main__":
    main()
