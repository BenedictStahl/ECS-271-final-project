"""Select validation images for XAI from the saved predictions in xai_resources.

Picks random same-content groups (real + four generators) plus misclassified images of every model variant,
always together with their whole same-content group. Writes an examples.json that export_patch_scores.py and
compare_patch_scores.py read. Selection uses saved validation predictions only, never test data.

Usage:
  python scripts/select_xai_examples.py --resources data/xai_resources --output data/xai_selection/examples.json \
      [--random-groups 100] [--errors-per-type 5] [--seed 42]
"""
import argparse
import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

SOURCES = ["real", "flux3", "z_image_turbo", "sdxl_turbo", "mage_flow"]
MODELS = ["deit3", "siglip2", "dinov3"]
STAGES = ["frozen", "finetuned"]
THRESHOLD = 0.5


def read_predictions(resources):
    with (resources / "validation" / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["split"] != "validation" or row["source"] not in SOURCES:
            raise ValueError(f"Unexpected row outside the validation sources: {row['id']}")
        row["target"] = int(row["target"])
        for model in MODELS:
            for stage in STAGES:
                row[f"{model}_{stage}"] = float(row[f"{model}_{stage}"])
    return rows


def complete_groups(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["reference_id"]][row["source"]] = row
    return {reference: members for reference, members in sorted(groups.items()) if set(SOURCES) <= set(members)}


def error_type(row, column):
    predicted_fake = row[column] >= THRESHOLD
    if row["target"] == 0 and predicted_fake:
        return "false_positive"
    if row["target"] == 1 and not predicted_fake:
        return "false_negative"
    return None


def select(rows, random_group_count, errors_per_type, seed):
    groups = complete_groups(rows)
    generator = random.Random(seed)
    reasons = defaultdict(set)

    for reference in generator.sample(sorted(groups), min(random_group_count, len(groups))):
        for row in groups[reference].values():
            reasons[row["id"]].add("random_same_content_group")

    error_counts = {}
    for model in MODELS:
        for stage in STAGES:
            column = f"{model}_{stage}"
            for kind in ["false_positive", "false_negative"]:
                errors = sorted((r for r in rows if error_type(r, column) == kind and r["reference_id"] in groups),
                                key=lambda r: r["id"])
                error_counts[f"{column}_{kind}"] = len(errors)
                for error in generator.sample(errors, min(errors_per_type, len(errors))):
                    reasons[error["id"]].add(f"{column}_{kind}")
                    for member in groups[error["reference_id"]].values():
                        reasons[member["id"]].add("group_of_selected_error")
    return reasons, error_counts


def to_example(row, reasons):
    return {
        "id": row["id"],
        "file": Path(row["file"]).as_posix(),
        "source": row["source"],
        "target": row["target"],
        "label": "AI-generated" if row["target"] == 1 else "real",
        "split": row["split"],
        "sha256": row["sha256"],
        "reference_id": row["reference_id"],
        "content_group_id": row["content_group_id"],
        "selection_reasons": sorted(reasons),
        "saved_probabilities_by_stage": {stage: {model: row[f"{model}_{stage}"] for model in MODELS}
                                         for stage in STAGES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path of the examples.json to write")
    parser.add_argument("--random-groups", type=int, default=100)
    parser.add_argument("--errors-per-type", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    rows = read_predictions(args.resources)
    reasons, error_counts = select(rows, args.random_groups, args.errors_per_type, args.seed)
    image_root = (args.resources / "validation" / "images").resolve()
    selected = [to_example(row, reasons[row["id"]])
                for row in sorted(rows, key=lambda r: (r["reference_id"], SOURCES.index(r["source"])))
                if row["id"] in reasons]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    relative_root = os.path.relpath(image_root, args.output.parent.resolve())
    document = {
        "selection": (f"{args.random_groups} random same-content groups (seed {args.seed}) plus up to "
                      f"{args.errors_per_type} random false positives and false negatives per model variant, "
                      "each with its whole same-content group. Validation only. Error images are chosen by "
                      "outcome and are not a representative sample."),
        "image_root": Path(relative_root).as_posix(),
        "validation_error_counts": error_counts,
        "examples": selected,
    }
    args.output.write_text(json.dumps(document, indent=2), encoding="utf-8")
    counts = defaultdict(int)
    for example in selected:
        counts[example["source"]] += 1
    print(f"Selected {len(selected)} images: " + ", ".join(f"{s} {counts[s]}" for s in SOURCES))
    print("Validation errors per variant: " + ", ".join(f"{k} {v}" for k, v in error_counts.items()))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
