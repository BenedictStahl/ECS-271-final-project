"""JPEG control test: do the detectors rely on the JPEG quality difference between real and generated images?

In this dataset every real photo is a JPEG of quality 75 and every generated image a JPEG of quality 92. A detector
could separate the classes from that difference alone. Every image is scored as it is ("original") and under two
kinds of re-encoding, identically for both classes:

- Full-size (--full-size-qualities, default 75): the whole image is saved as JPEG at full resolution and only then
  resized and cropped. At quality 75 this is exactly the pipeline the real photos went through, so generated images
  get the compression history 92 then 75 and real photos 75 then 75. If generated images now look real, the
  detector relied on the quality difference. If they stay fake, the quality difference alone does not explain the
  decision. The histories are still not identical (double against single compression), and generated images are
  larger and downscaled more, so remaining traces of the original compression cannot be ruled out.
- Crop (--qualities, default 75,50): the 224x224 model crop is re-encoded, so the last compression the model sees is
  identical for both classes.

The crop condition is not unfamiliar to the models: training augmented a third of the 224x224 crops of both classes
with JPEG quality 60 to 95 (and another third with Gaussian blur), for the fine-tuned encoders and for the frozen
heads alike. Quality 75 lies inside that range, quality 50 below it. The original files were compressed at full size
and then downscaled, so their own JPEG blocks are blurred at the model's resolution, and re-encoding the crop can
shift both classes toward the decision boundary. The main measure is the AUC between real and
generated logits, which does not depend on a threshold: if it stays near the original, the classes remain separable
without the quality difference. If it falls toward 0.5, the detector relied on it. Strong compression can also
destroy genuine generation artifacts, so a drop at the lowest quality alone is not proof of a shortcut.

Images come either from an examples.json (--examples, optionally --only-random-groups) or from complete
same-content groups drawn from the saved validation predictions (--validation-groups N, seed --seed). Results are
appended to jpeg_results.csv after every step, so a run can be resumed with --resume. jpeg_summary.md,
jpeg_auc.png/.pdf and jpeg_control.png/.pdf are written at the end, or from an existing CSV with --summarize-only.

Usage:
  python xai/jpeg_control_test.py --resources data/xai_resources --examples data/xai_selection/examples.json \
      --only-random-groups --local-dino data/dinov3-base --output data/jpeg_control
  python xai/jpeg_control_test.py --resources data/xai_resources --validation-groups 200 \
      --local-dino data/dinov3-base --output data/jpeg_control_200_groups
"""
import argparse
import csv
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deletion_test import Scorer
from export_patch_scores import (MODELS, REPOSITORY_ROOT, TeamCode, file_sha256, load_examples,
                                 load_finetuned_model, load_frozen, load_saved_predictions, saved_probability)
from select_xai_examples import SOURCES, complete_groups, read_predictions

STAGES = ["frozen", "finetuned"]
CLASSES = ["real", "generated"]
THRESHOLD = 0.5
BOOTSTRAP_SAMPLES = 2000
REAL_PERCENTILE = 95
RESULT_FIELDS = ["stage", "model", "condition", "image_id", "source", "target", "logit", "probability",
                 "predicted_fake", "fake_patch_share", "saved_probability", "group_id"]
MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
STAGE_NAMES = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
STAGE_COLORS = {"frozen": "#9DC3EC", "finetuned": "#1F6FD1"}
CLASS_COLORS = {"real": "#1F6FD1", "generated": "#D6362E"}
CLASS_NAMES = {"real": "real photos", "generated": "generated images"}


def parse_qualities(text):
    if not text.strip():
        return []
    qualities = sorted({int(part) for part in text.split(",")}, reverse=True)
    if any(not 1 <= quality <= 95 for quality in qualities):
        raise argparse.ArgumentTypeError("JPEG qualities must lie between 1 and 95, for example 75,50")
    return qualities


def condition_names(qualities, full_size_qualities):
    return (["original"] + [f"full_jpeg{quality}" for quality in full_size_qualities]
            + [f"jpeg{quality}" for quality in qualities])


def condition_sort_key(condition):
    if condition == "original":
        return 0, 0
    if condition.startswith("full_jpeg"):
        return 1, -int(condition.removeprefix("full_jpeg"))
    return 2, -int(condition.removeprefix("jpeg"))


def condition_label(condition):
    if condition == "original":
        return "Original"
    if condition.startswith("full_jpeg"):
        return f"Full-size JPEG {condition.removeprefix('full_jpeg')}"
    return f"Crop JPEG {condition.removeprefix('jpeg')}"


def condition_tick(condition):
    return condition_label(condition).replace(" JPEG", "\nJPEG")


def class_of(target):
    return "generated" if int(target) == 1 else "real"


def sigmoid(value):
    return float(1 / (1 + np.exp(-np.clip(value, -500, 500))))


def file_stem(image_id):
    return Path(image_id.rsplit("/", 1)[-1]).stem


def recompress(crop, quality):
    buffer = io.BytesIO()
    crop.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return image.convert("RGB")


def validation_group_examples(resources, group_count, seed):
    groups = complete_groups(read_predictions(resources))
    chosen = random.Random(seed).sample(sorted(groups), min(group_count, len(groups)))
    examples = [{"id": groups[reference][source]["id"], "file": Path(groups[reference][source]["file"]).as_posix(),
                 "source": source, "target": groups[reference][source]["target"],
                 "sha256": groups[reference][source]["sha256"], "split": "validation", "reference_id": reference}
                for reference in sorted(chosen) for source in SOURCES]
    return examples, (resources / "validation" / "images").resolve()


def condition_crops(team_code, image_root, example, qualities, full_size_qualities):
    image_path = image_root / example["file"]
    if "sha256" in example and file_sha256(image_path) != example["sha256"]:
        raise ValueError(f"Image hash differs from the index: {image_path}")
    with Image.open(image_path) as image:
        crop = team_code.train_probe.image_crop(image)
        upright = ImageOps.exif_transpose(image).convert("RGB") if full_size_qualities else None
    full_size_crops = [team_code.train_probe.image_crop(recompress(upright, quality))
                       for quality in full_size_qualities]
    return [crop] + full_size_crops + [recompress(crop, quality) for quality in qualities]


def completed_keys(results_path, conditions):
    if not results_path.is_file():
        return set()
    found = defaultdict(set)
    with results_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            found[(row["stage"], row["model"], row["image_id"])].add(row["condition"])
    return {key for key, present in found.items() if set(conditions) <= present}


def score_step(scorer, team_code, image_root, batch, qualities, full_size_qualities, stage, saved_predictions,
               abort_difference):
    conditions = condition_names(qualities, full_size_qualities)
    crops = [crop for example in batch
             for crop in condition_crops(team_code, image_root, example, qualities, full_size_qualities)]
    patch_logits = scorer.tokens(crops) @ scorer.weight + scorer.bias
    rows = []
    for image_index, example in enumerate(batch):
        expected = saved_probability(example, stage, scorer.model, saved_predictions)
        for condition_index, condition in enumerate(conditions):
            values = patch_logits[image_index * len(conditions) + condition_index]
            logit = float(values.mean())
            probability = sigmoid(logit)
            if condition == "original" and expected is not None and abs(probability - expected) > abort_difference:
                raise RuntimeError(f"{stage} {scorer.model} {example['id']}: P(fake) {probability:.4f} differs from "
                                   f"saved {expected:.4f}. Check checkpoint, base weights and preprocessing.")
            rows.append({"stage": stage, "model": scorer.model, "condition": condition, "image_id": example["id"],
                         "source": example["source"], "target": int(example["target"]), "logit": logit,
                         "probability": probability, "predicted_fake": int(probability >= THRESHOLD),
                         "fake_patch_share": float((values > 0).mean()),
                         "saved_probability": expected if condition == "original" and expected is not None else "",
                         "group_id": example.get("reference_id") or file_stem(example["id"])})
    return rows


def run(args, examples, image_root):
    import torch
    device = torch.device(args.device)
    team_code = TeamCode(args.resources / "code", args.base_cache_root)
    saved_predictions = load_saved_predictions(args.resources)
    results_path = args.output / "jpeg_results.csv"
    done = completed_keys(results_path, condition_names(args.qualities, args.full_size_qualities))
    new_file = not results_path.is_file()
    with results_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        for stage in args.stage:
            loader = load_frozen if stage == "frozen" else load_finetuned_model
            for model in args.model:
                todo = [e for e in examples if (stage, model, e["id"]) not in done]
                if not todo:
                    print(f"{stage} {model}: already complete")
                    continue
                encoder, weight, bias = loader(team_code, args.resources, model, device, args.local_dino)
                scorer = Scorer(team_code, model, encoder, weight, bias, device, args.batch_size)
                for start in range(0, len(todo), args.images_per_step):
                    batch = todo[start:start + args.images_per_step]
                    writer.writerows(score_step(scorer, team_code, image_root, batch, args.qualities,
                                                args.full_size_qualities, stage, saved_predictions,
                                                args.abort_difference))
                    handle.flush()
                    print(f"{stage} {model}: {start + len(batch)}/{len(todo)}", end="\r", flush=True)
                print(f"\n{stage} {model}: done")
                del encoder, scorer
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def read_results(results_path):
    latest = {}
    with results_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row["target"] = int(row["target"])
            row["logit"] = float(row["logit"])
            row["probability"] = float(row["probability"])
            row["predicted_fake"] = int(row["predicted_fake"])
            row["fake_patch_share"] = float(row["fake_patch_share"])
            row["saved_probability"] = float(row["saved_probability"]) if row["saved_probability"] else None
            row["group_id"] = row.get("group_id") or file_stem(row["image_id"])
            latest[(row["stage"], row["model"], row["condition"], row["image_id"])] = row
    return list(latest.values())


def group_resamples(group_ids, seed):
    members = defaultdict(list)
    for index, group in enumerate(group_ids):
        members[group].append(index)
    groups = sorted(members)
    generator = np.random.default_rng(seed)
    for _ in range(BOOTSTRAP_SAMPLES):
        drawn = generator.integers(0, len(groups), len(groups))
        yield np.concatenate([members[groups[d]] for d in drawn])


def bootstrap_interval(values, group_ids, seed):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    means = [values[indices].mean() for indices in group_resamples(group_ids, seed)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def auc(real_logits, generated_logits):
    values = np.concatenate([real_logits, generated_logits])
    ranks = np.empty(values.size)
    ranks[np.argsort(values, kind="stable")] = np.arange(1, values.size + 1)
    generated_rank_sum = ranks[real_logits.size:].sum()
    return float((generated_rank_sum - generated_logits.size * (generated_logits.size + 1) / 2)
                 / (real_logits.size * generated_logits.size))


def auc_interval(logits, generated, group_ids, seed):
    samples = []
    for indices in group_resamples(group_ids, seed):
        drawn_logits, drawn_generated = logits[indices], generated[indices]
        if drawn_generated.all() or not drawn_generated.any():
            continue
        samples.append(auc(drawn_logits[~drawn_generated], drawn_logits[drawn_generated]))
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def separability(rows):
    original = {(r["stage"], r["model"], r["image_id"]): r["logit"] for r in rows if r["condition"] == "original"}
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["stage"], row["model"], row["condition"])].append(row)
    result = {}
    for key, items in grouped.items():
        logits = np.array([r["logit"] for r in items])
        generated = np.array([class_of(r["target"]) == "generated" for r in items])
        if generated.all() or not generated.any():
            continue
        starts = np.array([original.get((r["stage"], r["model"], r["image_id"]), np.nan) for r in items])
        changes = logits - starts
        positive_start = generated & (starts > 0)
        real, fake = logits[~generated], logits[generated]
        result[key] = {
            "auc": auc(real, fake),
            "auc_interval": auc_interval(logits, generated, [r["group_id"] for r in items], seed=0),
            "median_real": float(np.median(real)), "median_generated": float(np.median(fake)),
            "median_change_real": float(np.nanmedian(changes[~generated])),
            "median_change_generated": float(np.nanmedian(changes[generated])),
            "median_generated_logit_loss": float(np.nanmedian(-changes[positive_start] / starts[positive_start])),
            "generated_above_real_percentile": float(np.mean(fake > np.percentile(real, REAL_PERCENTILE))),
        }
    return result


def auc_per_source(rows):
    logits = defaultdict(list)
    for row in rows:
        logits[(row["stage"], row["model"], row["condition"], row["source"])].append(row["logit"])
    return {(stage, model, condition, source): auc(np.array(logits[(stage, model, condition, "real")]),
                                                   np.array(values))
            for (stage, model, condition, source), values in logits.items()
            if source != "real" and logits.get((stage, model, condition, "real"))}


def statistics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["stage"], row["model"], row["condition"], class_of(row["target"]))].append(row)
    result = {}
    for (stage, model, condition, image_class), items in grouped.items():
        called_fake = [r["predicted_fake"] for r in items]
        result[(stage, model, condition, image_class)] = {
            "images": len(items),
            "called_fake": float(np.mean(called_fake)),
            "called_fake_interval": bootstrap_interval(called_fake, [r["group_id"] for r in items], seed=0),
            "mean_probability": float(np.mean([r["probability"] for r in items])),
            "fake_patch_share": float(np.mean([r["fake_patch_share"] for r in items])),
        }
    return result


def flips(rows):
    original = {(r["stage"], r["model"], r["image_id"]): r["predicted_fake"] for r in rows
                if r["condition"] == "original"}
    counts = defaultdict(lambda: {"to_fake": 0, "to_real": 0, "images": 0})
    for row in rows:
        if row["condition"] == "original":
            continue
        before = original.get((row["stage"], row["model"], row["image_id"]))
        if before is None:
            continue
        entry = counts[(row["stage"], row["model"], row["condition"], class_of(row["target"]))]
        entry["images"] += 1
        entry["to_fake"] += int(before == 0 and row["predicted_fake"] == 1)
        entry["to_real"] += int(before == 1 and row["predicted_fake"] == 0)
    return counts


def percent_with_interval(values):
    low, high = values["called_fake_interval"]
    return f"{values['called_fake']:.1%} [{low:.1%}, {high:.1%}]"


def flip_text(entry):
    if not entry["images"]:
        return "n/a"
    return (f"{entry['to_real']} to real, {entry['to_fake']} to fake "
            f"({(entry['to_real'] + entry['to_fake']) / entry['images']:.1%} changed)")


def write_summary(rows, output):
    stats = statistics(rows)
    separation = separability(rows)
    flip_counts = flips(rows)
    conditions = sorted({r["condition"] for r in rows}, key=condition_sort_key)
    differences = [abs(r["probability"] - r["saved_probability"]) for r in rows
                   if r["condition"] == "original" and r["saved_probability"] is not None]
    lines = ["# JPEG control test", "",
             "Every real photo in the dataset is a JPEG of quality 75, every generated image a JPEG of quality 92. "
             "Each image was scored as it is and under two kinds of re-encoding, identically for both classes.", "",
             "- Full-size: the whole image is saved as JPEG at full resolution, then resized and cropped as usual. "
             "At quality 75 this is the pipeline the real photos went through, so generated images get the history "
             "92 then 75. If generated images now look real, the detector relied on the quality difference.",
             "- Crop: the 224x224 model crop is re-encoded, so the last compression the model sees is identical. "
             "Training augmented a third of the 224x224 crops of both classes with JPEG quality 60 to 95, so quality "
             "75 is inside the training range and quality 50 below it. Re-encoding the crop can shift both classes "
             "toward the decision boundary.", "",
             "The AUC between real and generated logits is the main measure: it shows whether the classes stay "
             "separable, independent of any threshold. All intervals are 95% bootstrap intervals that resample "
             "whole same-content groups (one real photo and the generated images from its caption), because "
             "images of one group are not independent.", "",
             "If generated images stay fake under the full-size condition, the quality difference alone does not "
             "explain the decision. It does not prove that compression plays no part: the histories still differ "
             "(double against single compression), and generated images are larger and downscaled more.", "",
             f"Check: largest difference between the recomputed and the saved P(fake) on original images: "
             f"{max(differences, default=float('nan')):.4f} over {len(differences)} comparisons.", "",
             "## Separability of real and generated images (threshold-free)", "",
             "| Stage | Model | Condition | AUC real vs generated | Median logit real / generated | "
             "Median logit change vs original real / generated | Median share of the generated logit lost | "
             f"Generated above the {REAL_PERCENTILE}th percentile of real |", "|---|---|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for condition in conditions:
                values = separation.get((stage, model, condition))
                if not values:
                    continue
                low, high = values["auc_interval"]
                lines.append(f"| {stage} | {model} | {condition_label(condition)} | {values['auc']:.3f} "
                             f"[{low:.3f}, {high:.3f}] | {values['median_real']:+.1f} / "
                             f"{values['median_generated']:+.1f} | {values['median_change_real']:+.1f} / "
                             f"{values['median_change_generated']:+.1f} | "
                             f"{values['median_generated_logit_loss']:.0%} | "
                             f"{values['generated_above_real_percentile']:.1%} |")
    lines += ["", "Share of the generated logit lost = median over generated images with a positive original logit "
              "of (original logit minus condition logit) divided by the original logit.", "",
              "## AUC per generator (real photos vs one generator)", "",
              "| Stage | Model | Source | " + " | ".join(condition_label(c) for c in conditions) + " |",
              "|---|---|---|" + "---|" * len(conditions)]
    per_source_auc = auc_per_source(rows)
    for stage in STAGES:
        for model in MODELS:
            for source in SOURCES[1:]:
                values = [per_source_auc.get((stage, model, c, source)) for c in conditions]
                if all(v is not None for v in values):
                    lines.append(f"| {stage} | {model} | {source} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines += ["", "## Share of images called fake (threshold 0.5)", "",
              "\"Called fake\" = P(fake) >= 0.5. Balanced accuracy = mean of the correct rates on real and generated "
              "images.", "",
             "| Stage | Model | Condition | Real called fake (false positives) | Generated called fake (detected) | "
             "Balanced accuracy | Mean P(fake) real / generated | Fake-voting patches real / generated |",
             "|---|---|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for condition in conditions:
                real = stats.get((stage, model, condition, "real"))
                generated = stats.get((stage, model, condition, "generated"))
                if not real or not generated:
                    continue
                balanced = ((1 - real["called_fake"]) + generated["called_fake"]) / 2
                lines.append(f"| {stage} | {model} | {condition_label(condition)} | {percent_with_interval(real)} | "
                             f"{percent_with_interval(generated)} | {balanced:.1%} | "
                             f"{real['mean_probability']:.3f} / {generated['mean_probability']:.3f} | "
                             f"{real['fake_patch_share']:.0%} / {generated['fake_patch_share']:.0%} |")
    lines += ["", "## Decisions that changed compared with the original image", "",
              "| Stage | Model | Condition | Real photos | Generated images |", "|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for condition in conditions[1:]:
                real = flip_counts.get((stage, model, condition, "real"))
                generated = flip_counts.get((stage, model, condition, "generated"))
                if real and generated:
                    lines.append(f"| {stage} | {model} | {condition_label(condition)} | {flip_text(real)} | "
                                 f"{flip_text(generated)} |")
    lines += ["", "## Share called fake per source", "",
              "| Stage | Model | Source | Images | " + " | ".join(condition_label(c) for c in conditions) + " |",
              "|---|---|---|---|" + "---|" * len(conditions)]
    per_source = defaultdict(list)
    for row in rows:
        per_source[(row["stage"], row["model"], row["source"], row["condition"])].append(row["predicted_fake"])
    for stage in STAGES:
        for model in MODELS:
            for source in SOURCES:
                shares = [per_source.get((stage, model, source, c)) for c in conditions]
                if not all(shares):
                    continue
                lines.append(f"| {stage} | {model} | {source} | {len(shares[0])} | "
                             + " | ".join(f"{np.mean(s):.1%}" for s in shares) + " |")
    (output / "jpeg_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote jpeg_summary.md")
    return stats, separation, conditions


def figure_called_fake(stats, conditions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    stages = [s for s in STAGES if any(k[0] == s for k in stats)]
    figure, axes = plt.subplots(len(stages), len(MODELS), figsize=(11, 3.3 * len(stages)), sharex=True, sharey=True,
                                squeeze=False)
    positions = np.arange(len(conditions))
    for row, stage in enumerate(stages):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            for image_class in CLASSES:
                values = [stats.get((stage, model, c, image_class)) for c in conditions]
                if not all(values):
                    continue
                shares = np.array([v["called_fake"] for v in values])
                lows = np.array([v["called_fake_interval"][0] for v in values])
                highs = np.array([v["called_fake_interval"][1] for v in values])
                axis.errorbar(positions, shares, yerr=[shares - lows, highs - shares], color=CLASS_COLORS[image_class],
                              marker="o", markersize=5, linewidth=2, capsize=3)
            axis.axhline(THRESHOLD, color="#999999", linestyle="--", linewidth=1)
            axis.set_title(f"{MODEL_NAMES[model]}, {STAGE_NAMES[stage].lower()}", fontsize=11)
            axis.set_ylim(-0.03, 1.03)
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
            axis.set_xticks(positions, [condition_tick(c) for c in conditions], fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
            if column == 0:
                axis.set_ylabel("Share called fake")
    handles = [Line2D([], [], color=CLASS_COLORS[c], marker="o", linewidth=2, label=CLASS_NAMES[c]) for c in CLASSES]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    figure.suptitle("JPEG control: share of images called fake after re-encoding (95% bootstrap intervals)",
                    fontsize=11, fontweight="bold")
    figure.tight_layout(rect=(0, 0.03, 1, 0.97))
    for suffix in ["png", "pdf"]:
        figure.savefig(output / f"jpeg_control.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("Saved jpeg_control.png and jpeg_control.pdf")


def figure_auc(separation, conditions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(1, len(MODELS), figsize=(11, 3.4), sharey=True, squeeze=False)
    positions = np.arange(len(conditions))
    lowest = 0.5
    for column, model in enumerate(MODELS):
        axis = axes[0, column]
        for stage in STAGES:
            values = [separation.get((stage, model, c)) for c in conditions]
            if not all(values):
                continue
            aucs = np.array([v["auc"] for v in values])
            lows = np.array([v["auc_interval"][0] for v in values])
            highs = np.array([v["auc_interval"][1] for v in values])
            lowest = min(lowest, float(lows.min()))
            axis.errorbar(positions, aucs, yerr=[aucs - lows, highs - aucs], color=STAGE_COLORS[stage], marker="o",
                          markersize=5, linewidth=2, capsize=3)
        axis.axhline(0.5, color="#999999", linestyle="--", linewidth=1)
        axis.set_title(MODEL_NAMES[model], fontsize=11)
        axis.set_xticks(positions, [condition_tick(c) for c in conditions], fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        if column == 0:
            axis.set_ylabel("AUC real vs generated")
    axes[0, 0].set_ylim(lowest - 0.05, 1.01)
    handles = [Line2D([], [], color=STAGE_COLORS[s], marker="o", linewidth=2, label=STAGE_NAMES[s]) for s in STAGES]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    figure.suptitle("JPEG control: can the detectors still separate real and generated images after re-encoding? "
                    "(0.5 = chance)", fontsize=11, fontweight="bold")
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    for suffix in ["png", "pdf"]:
        figure.savefig(output / f"jpeg_auc.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("Saved jpeg_auc.png and jpeg_auc.pdf")


def summarize(output):
    rows = read_results(output / "jpeg_results.csv")
    stats, separation, conditions = write_summary(rows, output)
    figure_auc(separation, conditions, output)
    figure_called_fake(stats, conditions, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, help="Unpacked xai_resources folder")
    parser.add_argument("--examples", type=Path, help="examples.json from select_xai_examples.py")
    parser.add_argument("--validation-groups", type=int,
                        help="Instead of --examples: this many random same-content groups from the validation set")
    parser.add_argument("--only-random-groups", action="store_true", help="With --examples: random groups only")
    parser.add_argument("--max-images", type=int, help="Use only the first N selected images")
    parser.add_argument("--stage", choices=STAGES, action="append", help="Repeatable; default: both")
    parser.add_argument("--model", choices=MODELS, action="append", help="Repeatable; default: all three")
    parser.add_argument("--qualities", type=parse_qualities, default=parse_qualities("75,50"),
                        help="JPEG qualities for re-encoding the 224x224 crop, comma separated, empty to skip")
    parser.add_argument("--full-size-qualities", type=parse_qualities, default=parse_qualities("75"),
                        help="JPEG qualities for re-encoding the full-size image before resizing, empty to skip")
    parser.add_argument("--local-dino", type=Path, help="dinov3-base folder with MANIFEST.json")
    parser.add_argument("--base-cache-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--images-per-step", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--abort-difference", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run in the same folder")
    parser.add_argument("--summarize-only", action="store_true", help="Only rebuild summary and figure from the CSV")
    args = parser.parse_args()

    if args.summarize_only:
        summarize(args.output)
        return
    if args.resources is None or (args.examples is None) == (args.validation_groups is None):
        parser.error("Give --resources and exactly one of --examples or --validation-groups")
    if args.only_random_groups and args.examples is None:
        parser.error("--only-random-groups only works with --examples")
    args.stage = args.stage or STAGES
    args.model = args.model or MODELS
    if "dinov3" in args.model and (args.local_dino is None or not (args.local_dino / "MANIFEST.json").is_file()):
        parser.error("dinov3 needs --local-dino pointing to the dinov3-base folder with MANIFEST.json")
    if args.output.exists() and not args.resume:
        parser.error(f"Output folder already exists: {args.output} (add --resume to continue it)")

    if args.examples:
        examples, image_root = load_examples(args.examples)
        if args.only_random_groups:
            examples = [e for e in examples if "random_same_content_group" in e.get("selection_reasons", [])]
    else:
        examples, image_root = validation_group_examples(args.resources, args.validation_groups, args.seed)
    if args.max_images:
        examples = examples[:args.max_images]
    if not examples:
        parser.error("No images selected")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output / "settings.json").write_text(json.dumps(dict(settings, images=len(examples)), indent=2),
                                               encoding="utf-8")
    counts = defaultdict(int)
    for example in examples:
        counts[class_of(example["target"])] += 1
    print(f"{len(examples)} images ({counts['real']} real, {counts['generated']} generated), "
          f"stages {args.stage}, models {args.model}, "
          f"conditions {condition_names(args.qualities, args.full_size_qualities)}")
    run(args, examples, image_root)
    summarize(args.output)


if __name__ == "__main__":
    main()
