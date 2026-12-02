"""Create report and slide figures from exported frozen and fine-tuned patch-score maps.

Every number is computed from the exported maps and from xai_resources/validation/predictions.csv.
Each figure is saved as PNG (300 dpi, for slides) and PDF (vector, for reports).

Usage:
  python xai/make_report_figures.py --resources data/xai_resources --examples data/xai_selection/examples.json \
      --frozen data/xai_maps/selection_frozen --finetuned data/xai_maps/selection_finetuned \
      --output data/report_figures [--example-id <image id> ...]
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
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_patch_scores import MODELS, load_stage, spatial_correlation, upscale

MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
STAGE_NAMES = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
STAGE_COLORS = {"frozen": "#9DC3EC", "finetuned": "#1F6FD1"}
ERROR_COLORS = {"false_positive": "#1F6FD1", "false_negative": "#E8743B"}
MUTED = "#9A9A9A"
THRESHOLD = 0.5
OVERLAY_ALPHA = 0.5
SCALE_PERCENTILE = 98

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#555555", "legend.frameon": False, "figure.dpi": 100,
})


def save(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {name}.png and {name}.pdf")


def fake_patch_fraction(result):
    return float((result["patch_logits"] > 0).mean())


def is_generated(result):
    return result["prediction"]["target"] == 1


def figure_patch_vote_means(stages, output):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True, gridspec_kw={"wspace": 0.16})
    for axis, generated, title in [(axes[0], False, "Real photos"), (axes[1], True, "Generated images")]:
        for row, model in enumerate(MODELS):
            means = {stage: np.mean([fake_patch_fraction(r) for r in results[model].values()
                                     if is_generated(r) == generated])
                     for stage, results in stages.items()}
            axis.plot([means["frozen"], means["finetuned"]], [row, row], color=MUTED, linewidth=2, zorder=1)
            for stage, value in means.items():
                axis.scatter(value, row, s=90, color=STAGE_COLORS[stage], zorder=2,
                             label=STAGE_NAMES[stage] if row == 0 else None)
                axis.annotate(f"{value:.0%}", (value, row), xytext=(0, 9), textcoords="offset points",
                              ha="center", fontsize=10,
                              fontweight="bold" if stage == "finetuned" else "normal")
        axis.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
        axis.set_yticks(range(len(MODELS)), [MODEL_NAMES[m] for m in MODELS])
        axis.set_ylim(-0.6, len(MODELS) - 0.3)
        axis.invert_yaxis()
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_title(title)
    axes[1].tick_params(labelleft=False)
    figure.supxlabel("Share of patches with patch logit > 0 (mean per image)", y=-0.06, fontsize=11)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.09))
    figure.suptitle("After fine-tuning, almost every patch votes for the correct class", fontweight="bold", y=1.03)
    save(figure, output, "fig1_patch_votes_mean")


def figure_patch_vote_distribution(stages, output):
    bins = np.linspace(0, 1, 21)
    figure, axes = plt.subplots(2, len(MODELS), figsize=(11, 5.2), sharex=True, sharey="row")
    for column, model in enumerate(MODELS):
        for row, generated, label in [(0, False, "Real"), (1, True, "Generated")]:
            axis = axes[row, column]
            for stage, results in stages.items():
                values = [fake_patch_fraction(r) for r in results[model].values() if is_generated(r) == generated]
                axis.hist(values, bins=bins, color=STAGE_COLORS[stage], alpha=0.75, label=STAGE_NAMES[stage])
            axis.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
            axis.xaxis.set_major_formatter(PercentFormatter(1.0))
            if row == 0:
                axis.set_title(MODEL_NAMES[model])
            if column == 0:
                axis.set_ylabel(f"{label} images")
            if row == 1:
                axis.set_xlabel("Share of patches voting fake")
    axes[0, 0].legend(loc="upper left")
    figure.suptitle("Per-image share of patches voting fake", fontweight="bold")
    figure.tight_layout()
    save(figure, output, "fig2_patch_votes_distribution")


def figure_stage_similarity(stages, output):
    figure, axis = plt.subplots(figsize=(7, 3.4))
    correlations = []
    for model in MODELS:
        shared = sorted(set(stages["frozen"][model]) & set(stages["finetuned"][model]))
        correlations.append([spatial_correlation(stages["frozen"][model][i]["patch_logits"],
                                                 stages["finetuned"][model][i]["patch_logits"]) for i in shared])
    box = axis.boxplot(correlations, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=False,
                       medianprops={"color": "black"})
    for patch in box["boxes"]:
        patch.set_facecolor(STAGE_COLORS["frozen"])
    for row, values in enumerate(correlations, start=1):
        jitter = np.random.default_rng(row).uniform(-0.15, 0.15, len(values))
        axis.scatter(values, row + jitter, s=8, color=STAGE_COLORS["finetuned"], alpha=0.5, zorder=3)
        axis.annotate(f"median {np.median(values):.2f}", (1.02, row), xycoords=("axes fraction", "data"),
                      va="center", fontsize=10)
    axis.set_yticks(range(1, len(MODELS) + 1), [MODEL_NAMES[m] for m in MODELS])
    axis.invert_yaxis()
    axis.set_xlim(-1, 1)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.set_xlabel("Spatial correlation of the same image's map, frozen vs fine-tuned")
    axis.set_title("How much fine-tuning changes where the evidence sits")
    save(figure, output, "fig3_frozen_vs_finetuned_similarity")


def read_saved_predictions(resources):
    with (resources / "validation" / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def count_errors(rows, model, stage):
    column = f"{model}_{stage}"
    false_positives = sum(int(r["target"]) == 0 and float(r[column]) >= THRESHOLD for r in rows)
    false_negatives = sum(int(r["target"]) == 1 and float(r[column]) < THRESHOLD for r in rows)
    return false_positives, false_negatives


def figure_validation_errors(resources, output):
    rows = read_saved_predictions(resources)
    real_count = sum(int(r["target"]) == 0 for r in rows)
    generated_count = len(rows) - real_count
    figure, axis = plt.subplots(figsize=(9, 4.4))
    labels, positions, peak = [], [], 0
    for group, model in enumerate(MODELS):
        for offset, stage in enumerate(["frozen", "finetuned"]):
            position = group * 3 + offset
            false_positives, false_negatives = count_errors(rows, model, stage)
            rates = [(false_positives / real_count, false_positives, real_count, "false_positive", -0.18),
                     (false_negatives / generated_count, false_negatives, generated_count, "false_negative", 0.18)]
            for rate, count, total, kind, shift in rates:
                peak = max(peak, rate)
                axis.barh(position + shift, rate, height=0.34, color=ERROR_COLORS[kind],
                          label={"false_positive": f"Real photos called fake (of {real_count:,})",
                                 "false_negative": f"Generated images called real (of {generated_count:,})"}[kind]
                          if position == 0 else None)
                axis.annotate(f"{rate:.1%}  ({count})", (rate, position + shift), xytext=(4, 0),
                              textcoords="offset points", va="center", fontsize=9)
            labels.append(f"{MODEL_NAMES[model]}, {STAGE_NAMES[stage].lower()}")
            positions.append(position)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, peak * 1.3)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_xlabel(f"Error rate within each class on all {len(rows):,} validation images (threshold {THRESHOLD})")
    axis.set_title("Fine-tuning removes most errors, and every model errs more often on real photos")
    axis.legend(loc="lower right")
    save(figure, output, "fig4_validation_errors")


def default_example_ids(examples):
    wanted = ["_false_positive", "_false_negative", "random_same_content_group"]
    chosen = []
    for marker in wanted:
        match = next((e["id"] for e in examples if any(marker in reason for reason in e["selection_reasons"])
                      and e["id"] not in chosen), None)
        if match:
            chosen.append(match)
    return chosen


def figure_example(stages, image_id, output):
    figure = plt.figure(figsize=(8.8, 2.9 * len(MODELS)))
    grid = figure.add_gridspec(len(MODELS), 4, width_ratios=[1, 1, 1, 0.05], wspace=0.08, hspace=0.25)
    for row, model in enumerate(MODELS):
        frozen, finetuned = stages["frozen"][model][image_id], stages["finetuned"][model][image_id]
        limit = float(np.percentile(np.abs(np.concatenate([frozen["patch_logits"].ravel(),
                                                           finetuned["patch_logits"].ravel()])), SCALE_PERCENTILE))
        photo_axis = figure.add_subplot(grid[row, 0])
        photo_axis.imshow(frozen["crop"])
        photo_axis.set_ylabel(MODEL_NAMES[model], fontsize=12, fontweight="bold")
        map_axes = [figure.add_subplot(grid[row, 1]), figure.add_subplot(grid[row, 2])]
        for axis, (stage, result) in zip(map_axes, [("frozen", frozen), ("finetuned", finetuned)]):
            axis.imshow(result["crop"])
            image = axis.imshow(upscale(result["patch_logits"], result["crop"].size), cmap="bwr",
                                vmin=-limit, vmax=limit, alpha=OVERLAY_ALPHA)
            axis.set_title(f"{STAGE_NAMES[stage]}: P(fake) = {result['prediction']['probability']:.2f}",
                           fontsize=10, fontweight="normal")
        colorbar = figure.colorbar(image, cax=figure.add_subplot(grid[row, 3]))
        colorbar.set_label("patch logit", fontsize=9)
        for axis in [photo_axis] + map_axes:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        if row == 0:
            source = frozen["prediction"]["source"]
            photo_axis.set_title("real photo" if source == "real" else f"generated: {source}",
                                 fontsize=10, fontweight="normal")
    figure.suptitle("Red = toward fake, blue = toward real (score + bias per patch, shared scale per row)",
                    fontsize=11, y=0.93)
    safe_name = image_id.split("/", 1)[-1].replace("/", "-").rsplit(".", 1)[0]
    save(figure, output, f"fig5_example_{safe_name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--finetuned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--example-id", action="append", default=[], help="Image id for an example panel, repeatable")
    parser.add_argument("--only-random-groups", action="store_true",
                        help="Use only randomly sampled groups for figures 1 to 3, leaving out images added for errors")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")

    stages = {"frozen": load_stage(args.frozen), "finetuned": load_stage(args.finetuned)}
    examples = json.loads(args.examples.read_text(encoding="utf-8"))["examples"]
    example_ids = args.example_id or default_example_ids(examples)
    missing = [i for i in example_ids if i not in stages["frozen"][MODELS[0]]]
    if missing:
        parser.error(f"Example ids not in the exported maps: {missing}")

    summary_stages = stages
    if args.only_random_groups:
        random_ids = {e["id"] for e in examples if "random_same_content_group" in e["selection_reasons"]}
        summary_stages = {stage: {model: {i: r for i, r in results.items() if i in random_ids}
                                  for model, results in model_results.items()}
                          for stage, model_results in stages.items()}
        print(f"Figures 1 to 3 use {len(random_ids)} images from random groups only")

    args.output.mkdir(parents=True)
    figure_patch_vote_means(summary_stages, args.output)
    figure_patch_vote_distribution(summary_stages, args.output)
    figure_stage_similarity(summary_stages, args.output)
    figure_validation_errors(args.resources, args.output)
    for image_id in example_ids:
        figure_example(stages, image_id, args.output)


if __name__ == "__main__":
    main()
