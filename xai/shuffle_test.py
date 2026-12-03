"""Patch shuffle test: does the decision need the image layout, or does each 16x16 patch carry the evidence alone?

Every image is scored as it is and after the 196 patches of its 224x224 crop are put in a random order (on the
model's own 16x16 grid, --repeats different orders per image). Shuffling keeps the content of every patch but
destroys objects, scene layout and every structure larger than one patch. Because the shuffle uses exactly the grid
of the patch embedding (a 16x16 convolution with stride 16), every token receives the same pixels as before. Only
its position and its neighbours change, so the model sees known patch contents in an unusual arrangement.

Reading the result: if real and generated images stay separable (AUC near the original), the information that
separates the classes sits in the content of single patches. If the AUC falls toward 0.5, the detectors need
structure across patches. Compression traces are local as well, so the plain test cannot tell generator traces from
the JPEG difference between the classes. --full-size-quality Q adds the same test after the full-size JPEG Q
condition of jpeg_control_test.py (generated images get the compression of the real photos first, then the crop is
shuffled). If separability survives both steps, the local evidence is not just the quality difference.

Images come from an examples.json (--examples, optionally --only-random-groups) or from complete same-content groups
of the validation set (--validation-groups N). Results go to shuffle_results.csv (resumable with --resume) and
shuffle_summary.md, with 95% bootstrap intervals that resample whole same-content groups.

Usage:
  python xai/shuffle_test.py --resources data/xai_resources --validation-groups 300 \
      --local-dino data/dinov3-base --output data/shuffle_test
  python xai/shuffle_test.py --resources data/xai_resources --validation-groups 1500 --full-size-quality 75 \
      --local-dino data/dinov3-base --output data/shuffle_test_full
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deletion_test import Scorer
from export_patch_scores import (MODELS, REPOSITORY_ROOT, TeamCode, file_sha256, load_examples,
                                 load_finetuned_model, load_frozen, load_saved_predictions, saved_probability)
from jpeg_control_test import (RESULT_FIELDS, SOURCES, auc_per_source, class_of, completed_keys, file_stem,
                               read_results, recompress, separability, sigmoid, statistics,
                               validation_group_examples)

STAGES = ["frozen", "finetuned"]
GRID = 14
PATCH = 16
THRESHOLD = 0.5


def base_conditions(full_size_quality):
    return ["original"] + ([f"full_jpeg{full_size_quality}"] if full_size_quality else [])


def shuffled_name(base, repeat):
    return f"shuffled_{repeat}" if base == "original" else f"{base}_shuffled_{repeat}"


def condition_names(repeats, full_size_quality=None):
    return [name for base in base_conditions(full_size_quality)
            for name in [base] + [shuffled_name(base, repeat) for repeat in range(1, repeats + 1)]]


def base_of(condition):
    if condition.startswith("shuffled_"):
        return "original"
    return condition.split("_shuffled_")[0]


def condition_sort_key(condition):
    base = base_of(condition)
    return base != "original", base, condition != base, condition


def shuffle_patches(crop, order):
    pixels = np.asarray(crop)
    tiles = pixels.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(GRID * GRID, PATCH, PATCH, 3)
    shuffled = tiles[order].reshape(GRID, GRID, PATCH, PATCH, 3).transpose(0, 2, 1, 3, 4)
    return Image.fromarray(shuffled.reshape(GRID * PATCH, GRID * PATCH, 3))


def condition_crops(team_code, image_root, example, image_index, repeats, seed, full_size_quality):
    image_path = image_root / example["file"]
    if "sha256" in example and file_sha256(image_path) != example["sha256"]:
        raise ValueError(f"Image hash differs from the index: {image_path}")
    with Image.open(image_path) as image:
        base_crops = [team_code.train_probe.image_crop(image)]
        if full_size_quality:
            upright = ImageOps.exif_transpose(image).convert("RGB")
            base_crops.append(team_code.train_probe.image_crop(recompress(upright, full_size_quality)))
    orders = [np.random.default_rng([seed, image_index, repeat]).permutation(GRID * GRID)
              for repeat in range(1, repeats + 1)]
    return [crop for base in base_crops for crop in [base] + [shuffle_patches(base, order) for order in orders]]


def score_step(scorer, team_code, image_root, batch, args, stage, saved_predictions):
    conditions = condition_names(args.repeats, args.full_size_quality)
    crops = [crop for index, example in batch
             for crop in condition_crops(team_code, image_root, example, index, args.repeats, args.seed,
                                         args.full_size_quality)]
    patch_logits = scorer.tokens(crops) @ scorer.weight + scorer.bias
    rows = []
    for position, (_, example) in enumerate(batch):
        expected = saved_probability(example, stage, scorer.model, saved_predictions)
        for offset, condition in enumerate(conditions):
            values = patch_logits[position * len(conditions) + offset]
            logit = float(values.mean())
            probability = sigmoid(logit)
            if condition == "original" and expected is not None and abs(probability - expected) > args.abort_difference:
                raise RuntimeError(f"{stage} {scorer.model} {example['id']}: P(fake) {probability:.4f} differs from "
                                   f"saved {expected:.4f}.")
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
    results_path = args.output / "shuffle_results.csv"
    done = completed_keys(results_path, condition_names(args.repeats, args.full_size_quality))
    new_file = not results_path.is_file()
    with results_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        for stage in args.stage:
            loader = load_frozen if stage == "frozen" else load_finetuned_model
            for model in args.model:
                todo = [(i, e) for i, e in enumerate(examples) if (stage, model, e["id"]) not in done]
                if not todo:
                    print(f"{stage} {model}: already complete")
                    continue
                encoder, weight, bias = loader(team_code, args.resources, model, device, args.local_dino)
                scorer = Scorer(team_code, model, encoder, weight, bias, device, args.batch_size)
                for start in range(0, len(todo), args.images_per_step):
                    batch = todo[start:start + args.images_per_step]
                    writer.writerows(score_step(scorer, team_code, image_root, batch, args, stage, saved_predictions))
                    handle.flush()
                    print(f"{stage} {model}: {start + len(batch)}/{len(todo)}", end="\r", flush=True)
                print(f"\n{stage} {model}: done")
                del encoder, scorer


def summarize(output):
    rows = read_results(output / "shuffle_results.csv")
    separation = separability(rows)
    stats = statistics(rows)
    conditions = sorted({r["condition"] for r in rows}, key=condition_sort_key)
    bases = [c for c in conditions if base_of(c) == c]
    lines = ["# Patch shuffle test", "",
             "Each image scored as it is and with the 196 patches of its 224x224 crop in random order. AUC = "
             "separability of real and generated logits. Intervals: 95% bootstrap resampling whole same-content "
             "groups.", "",
             "| Stage | Model | Condition | AUC [95% CI] | Median logit real / generated | Called fake: real / generated "
             "| Fake-voting patches real / generated |", "|---|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for condition in conditions:
                values = separation.get((stage, model, condition))
                real = stats.get((stage, model, condition, "real"))
                generated = stats.get((stage, model, condition, "generated"))
                if not values or not real or not generated:
                    continue
                low, high = values["auc_interval"]
                lines.append(f"| {stage} | {model} | {condition} | {values['auc']:.3f} [{low:.3f}, {high:.3f}] | "
                             f"{values['median_real']:+.1f} / {values['median_generated']:+.1f} | "
                             f"{real['called_fake']:.1%} / {generated['called_fake']:.1%} | "
                             f"{real['fake_patch_share']:.0%} / {generated['fake_patch_share']:.0%} |")
    lines += ["", "## Mean over shuffle orders", "",
              "| Stage | Model | Before shuffling | AUC before / shuffled | Median logit generated before / shuffled "
              "| Called fake, generated: before / shuffled |", "|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for base in bases:
                shuffled = [c for c in conditions if base_of(c) == base and c != base]
                before = separation.get((stage, model, base))
                before_generated = stats.get((stage, model, base, "generated"))
                after = [separation.get((stage, model, c)) for c in shuffled]
                after_generated = [stats.get((stage, model, c, "generated")) for c in shuffled]
                if not before or not before_generated or not shuffled or not all(after) or not all(after_generated):
                    continue
                lines.append(f"| {stage} | {model} | {base} | {before['auc']:.3f} / "
                             f"{np.mean([v['auc'] for v in after]):.3f} | {before['median_generated']:+.1f} / "
                             f"{np.mean([v['median_generated'] for v in after]):+.1f} | "
                             f"{before_generated['called_fake']:.1%} / "
                             f"{np.mean([v['called_fake'] for v in after_generated]):.1%} |")
    per_source = auc_per_source(rows)
    lines += ["", "## AUC per generator (real photos vs one generator)", "",
              "| Stage | Model | Source | " + " | ".join(conditions) + " |", "|---|---|---|" + "---|" * len(conditions)]
    for stage in STAGES:
        for model in MODELS:
            for source in SOURCES[1:]:
                values = [per_source.get((stage, model, c, source)) for c in conditions]
                if all(v is not None for v in values):
                    lines.append(f"| {stage} | {model} | {source} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    (output / "shuffle_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--validation-groups", type=int)
    parser.add_argument("--only-random-groups", action="store_true")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full-size-quality", type=int)
    parser.add_argument("--local-dino", type=Path)
    parser.add_argument("--base-cache-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--images-per-step", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--abort-difference", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    if args.summarize_only:
        summarize(args.output)
        return
    if args.resources is None or (args.examples is None) == (args.validation_groups is None):
        parser.error("Give --resources and exactly one of --examples or --validation-groups")
    if args.full_size_quality is not None and not 1 <= args.full_size_quality <= 95:
        parser.error("--full-size-quality must lie between 1 and 95")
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
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output / "settings.json").write_text(json.dumps(dict(settings, images=len(examples)), indent=2),
                                               encoding="utf-8")
    counts = defaultdict(int)
    for example in examples:
        counts[class_of(example["target"])] += 1
    print(f"{len(examples)} images ({counts['real']} real, {counts['generated']} generated), "
          f"conditions {condition_names(args.repeats, args.full_size_quality)}")
    run(args, examples, image_root)
    summarize(args.output)


if __name__ == "__main__":
    main()
