"""Deletion test: do the patch-logit maps point to image regions the model actually relies on?

For every image, model and stage, the patches are ordered by their patch logit toward the predicted class
(reddest first for a "fake" prediction, bluest first for a "real" one). The top 5%, 10%, ... of patches are
covered in the 224x224 crop on the model's own 16x16 grid, the image is run through the model again, and the
logit is recorded. The same is done with random patch orders as a baseline. If covering the "important" patches
lowers the logit much faster than covering random ones, the maps point to real image evidence. If both fall
alike, the evidence is spread over the whole image.

Covering itself can look artificial to a fake detector, so two fills are used: the image's mean colour and a
blurred copy of the patch. Results are appended to deletion_results.csv after every image, so a run can be
resumed with --resume. deletion_curves.png/.pdf and deletion_summary.md are written at the end, or from an
existing CSV with --summarize-only.

Usage:
  python xai/deletion_test.py --resources data/xai_resources --examples data/xai_selection/examples.json \
      --local-dino data/dinov3-base --output data/deletion_test --only-random-groups --max-images 20
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_patch_scores import (MODELS, REPOSITORY_ROOT, TeamCode, file_sha256, load_examples,
                                 load_finetuned_model, load_frozen)

STAGES = ["frozen", "finetuned"]
FILLS = ["mean", "blur"]
GRID = 14
PATCH = 16
BLUR_RADIUS = 8
MINIMUM_START_LOGIT = 0.5
BOOTSTRAP_SAMPLES = 2000
DEFAULT_FRACTIONS = "0,0.05,0.1,0.2,0.3,0.5,0.75"
RESULT_FIELDS = ["stage", "model", "fill", "order", "fraction", "patches_removed", "image_id", "source", "target",
                 "predicted", "logit", "signed_logit", "probability"]
MODEL_NAMES = {"deit3": "DeiT III", "siglip2": "SigLIP 2", "dinov3": "DINOv3"}
STAGE_NAMES = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
FILL_COLORS = {"mean": "#1F6FD1", "blur": "#E8743B"}
FILL_NAMES = {"mean": "mean colour", "blur": "blur"}


def parse_fractions(text):
    fractions = sorted({float(part) for part in text.split(",")})
    if fractions[0] != 0 or any(not 0 <= f < 1 for f in fractions):
        raise argparse.ArgumentTypeError("Fractions must start with 0 and stay below 1, for example 0,0.1,0.5")
    return fractions


def fill_source(crop, fill):
    if fill == "mean":
        pixels = np.asarray(crop, dtype=np.float32)
        return np.broadcast_to(pixels.reshape(-1, 3).mean(axis=0), pixels.shape).astype(np.uint8)
    return np.asarray(crop.filter(ImageFilter.GaussianBlur(BLUR_RADIUS)), dtype=np.uint8)


def cover(crop_pixels, filler, patch_indices):
    covered = crop_pixels.copy()
    for index in patch_indices:
        row, column = divmod(int(index), GRID)
        area = (slice(row * PATCH, (row + 1) * PATCH), slice(column * PATCH, (column + 1) * PATCH))
        covered[area] = filler[area]
    return Image.fromarray(covered)


class Scorer:
    def __init__(self, team_code, model, encoder, weight, bias, device, batch_size):
        import torch
        from torchvision import transforms
        self.torch = torch
        self.team_code = team_code
        self.model = model
        self.encoder = encoder
        self.weight = weight.detach().cpu().double().numpy().reshape(768)
        self.bias = float(bias)
        self.device = device
        self.batch_size = batch_size
        self.to_tensor = transforms.Compose([transforms.ToTensor(), team_code.train_probe.image_normalization(model)])

    def tokens(self, crops):
        torch = self.torch
        outputs = []
        for start in range(0, len(crops), self.batch_size):
            pixels = torch.stack([self.to_tensor(c) for c in crops[start:start + self.batch_size]]).to(self.device)
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16,
                                                         enabled=self.device.type == "cuda"):
                batch_tokens = self.team_code.train_probe.patch_tokens(self.encoder, self.model, pixels).float()
            outputs.append(batch_tokens.cpu().double().numpy())
        return np.concatenate(outputs)

    def logits(self, crops):
        return self.tokens(crops).mean(axis=1) @ self.weight + self.bias

    def patch_logits(self, crop):
        return self.tokens([crop])[0] @ self.weight + self.bias


def image_rows(scorer, stage, example, crop, fractions, repeats, seed, image_index):
    patch_logits = scorer.patch_logits(crop)
    original_logit = float(patch_logits.mean())
    predicted_fake = original_logit >= 0
    direction = 1.0 if predicted_fake else -1.0
    orders = {"targeted": np.argsort(-direction * patch_logits, kind="stable")}
    for repeat in range(repeats):
        orders[f"random_{repeat}"] = np.random.default_rng([seed, image_index, repeat]).permutation(GRID * GRID)

    crop_pixels = np.asarray(crop, dtype=np.uint8)
    jobs = []
    for fill in FILLS:
        filler = fill_source(crop, fill)
        for order_name, order in orders.items():
            for fraction in fractions[1:]:
                removed = int(round(fraction * GRID * GRID))
                jobs.append((fill, order_name, fraction, removed, cover(crop_pixels, filler, order[:removed])))
    logits = scorer.logits([job[4] for job in jobs])

    base = {"stage": stage, "model": scorer.model, "image_id": example["id"], "source": example["source"],
            "target": example["target"], "predicted": "fake" if predicted_fake else "real"}
    rows = []
    for fill in FILLS:
        for order_name in orders:
            rows.append(dict(base, fill=fill, order=order_name, fraction=0.0, patches_removed=0,
                             logit=original_logit, signed_logit=direction * original_logit,
                             probability=float(1 / (1 + np.exp(-original_logit)))))
    for (fill, order_name, fraction, removed, _), logit in zip(jobs, logits):
        rows.append(dict(base, fill=fill, order=order_name, fraction=fraction, patches_removed=removed,
                         logit=float(logit), signed_logit=float(direction * logit),
                         probability=float(1 / (1 + np.exp(-logit)))))
    return rows


def completed_keys(results_path):
    if not results_path.is_file():
        return set()
    with results_path.open(encoding="utf-8", newline="") as handle:
        return {(r["stage"], r["model"], r["image_id"]) for r in csv.DictReader(handle)}


def run(args, examples, image_root):
    import torch
    device = torch.device(args.device)
    team_code = TeamCode(args.resources / "code", args.base_cache_root)
    results_path = args.output / "deletion_results.csv"
    done = completed_keys(results_path)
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
                for count, (image_index, example) in enumerate(todo, start=1):
                    image_path = image_root / example["file"]
                    if "sha256" in example and file_sha256(image_path) != example["sha256"]:
                        raise ValueError(f"Image hash differs from the index: {image_path}")
                    with Image.open(image_path) as image:
                        crop = team_code.train_probe.image_crop(image)
                    rows = image_rows(scorer, stage, example, crop, args.fractions, args.random_repeats,
                                      args.seed, image_index)
                    writer.writerows(rows)
                    handle.flush()
                    print(f"{stage} {model}: {count}/{len(todo)}", end="\r", flush=True)
                print(f"\n{stage} {model}: done")
                del encoder, scorer
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def read_results(results_path):
    with results_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["fraction"] = float(row["fraction"])
        row["signed_logit"] = float(row["signed_logit"])
    return rows


def normalized_curves(rows):
    original = {}
    for row in rows:
        if row["fraction"] == 0 and row["order"] == "targeted":
            original[(row["stage"], row["model"], row["fill"], row["image_id"])] = row["signed_logit"]
    values = defaultdict(list)
    flips = defaultdict(list)
    for row in rows:
        start = original[(row["stage"], row["model"], row["fill"], row["image_id"])]
        kind = "targeted" if row["order"] == "targeted" else "random"
        key = (row["stage"], row["model"], row["fill"], kind, row["fraction"])
        values[key].append(row["signed_logit"] / start if start > 0 else np.nan)
        flips[key].append(row["signed_logit"] < 0)
    curves = {}
    for (stage, model, fill, kind, fraction), items in values.items():
        curve = curves.setdefault((stage, model, fill, kind), {"fractions": [], "median": [], "flip": []})
        curve["fractions"].append(fraction)
        curve["median"].append(float(np.nanmedian(items)))
        curve["flip"].append(float(np.mean(flips[(stage, model, fill, kind, fraction)])))
    for curve in curves.values():
        order = np.argsort(curve["fractions"])
        for name in ["fractions", "median", "flip"]:
            curve[name] = [curve[name][i] for i in order]
    return curves


def area(curve):
    return float(np.trapezoid(curve["median"], curve["fractions"]) / (curve["fractions"][-1] - curve["fractions"][0]))


def group_of(image_id):
    return Path(image_id.rsplit("/", 1)[-1]).stem


def grouped_median_interval(values, groups, seed=0):
    members = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    names = sorted(members)
    generator = np.random.default_rng(seed)
    medians = []
    for _ in range(BOOTSTRAP_SAMPLES):
        drawn = generator.integers(0, len(names), len(names))
        medians.append(np.median(values[np.concatenate([members[names[d]] for d in drawn])]))
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(low), float(high)


def per_image_gaps(rows):
    start, relative = {}, defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["fraction"] == 0 and row["order"] == "targeted":
            start[(row["stage"], row["model"], row["fill"], row["image_id"])] = row["signed_logit"]
    for row in rows:
        key = (row["stage"], row["model"], row["fill"], row["image_id"])
        kind = "targeted" if row["order"] == "targeted" else "random"
        if start[key] > MINIMUM_START_LOGIT:
            relative[key + (kind,)][row["fraction"]].append(row["signed_logit"] / start[key])
    gaps = {}
    for key in start:
        if start[key] <= MINIMUM_START_LOGIT:
            continue
        heights = {}
        for kind in ["targeted", "random"]:
            fractions = sorted(relative[key + (kind,)])
            curve = [np.mean(relative[key + (kind,)][f]) for f in fractions]
            heights[kind] = np.trapezoid(curve, fractions) / (fractions[-1] - fractions[0])
        gaps[key] = float(heights["random"] - heights["targeted"])
    return gaps


def flip_shares(rows, fraction):
    flipped = defaultdict(list)
    for row in rows:
        if row["fraction"] == fraction:
            kind = "targeted" if row["order"] == "targeted" else "random"
            flipped[(row["stage"], row["model"], row["fill"], int(row["target"]), kind)].append(row["signed_logit"] < 0)
    return {key: float(np.mean(values)) for key, values in flipped.items()}


def targeted_flip_counts(rows, fraction):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["fraction"] == fraction and row["order"] == "targeted":
            entry = counts[(row["stage"], row["model"], row["fill"], int(row["target"]))]
            entry[0] += int(row["signed_logit"] < 0)
            entry[1] += 1
    return counts


def clopper_pearson(successes, trials):
    from scipy.stats import beta
    low = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    high = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return low, high


def write_summary(rows, curves, output):
    images = defaultdict(set)
    for row in rows:
        images[(row["stage"], row["model"])].add(row["image_id"])
    lines = ["# Deletion test", "",
             "Curves use the logit toward the originally predicted class, divided by its value on the uncovered "
             "image (1 = unchanged, 0 = undecided, below 0 = decision flipped); median over images, with the three "
             "random orders pooled. Images whose original logit is exactly 0 are left out of these curves. Area = "
             "mean height of the median curve between 0 and the largest covered share (trapezoid rule). A clearly "
             "lower area for targeted than for random removal means the maps point to regions the model relies on.",
             "",
             "| Stage | Model | Fill | Images | Area targeted | Area random | Random minus targeted | "
             "Flipped at 20% targeted / random | Flipped at 50% targeted / random |",
             "|---|---|---|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for fill in FILLS:
                targeted, random = curves.get((stage, model, fill, "targeted")), curves.get((stage, model, fill, "random"))
                if not targeted or not random:
                    continue

                def flip_at(curve, fraction):
                    if fraction not in curve["fractions"]:
                        return "n/a"
                    return f"{curve['flip'][curve['fractions'].index(fraction)]:.0%}"

                lines.append(f"| {stage} | {model} | {fill} | {len(images[(stage, model)])} | {area(targeted):.2f} | "
                             f"{area(random):.2f} | {area(random) - area(targeted):+.2f} | "
                             f"{flip_at(targeted, 0.2)} / {flip_at(random, 0.2)} | "
                             f"{flip_at(targeted, 0.5)} / {flip_at(random, 0.5)} |")
    lines += per_image_section(rows)
    (output / "deletion_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote deletion_summary.md")


def per_image_section(rows):
    gaps = per_image_gaps(rows)
    targets = {row["image_id"]: int(row["target"]) for row in rows}
    lines = ["", "## Gap per image, by class", "",
             "Per image: the relative curve (random orders averaged) is reduced to its mean height as above, and the "
             "gap is random minus targeted. Positive = covering the marked patches hurts more than covering random "
             f"ones. Only images whose original logit toward the prediction is above {MINIMUM_START_LOGIT} are used, "
             "because the curves divide by it. Intervals: 95% bootstrap of the median, resampling whole "
             f"same-content groups ({BOOTSTRAP_SAMPLES} draws). With only about 20 groups such intervals tend to be "
             "too narrow, and there are 36 of them without correction for multiple comparisons.", "",
             "| Stage | Model | Fill | Images | Median gap | 95% interval | Share with gap > 0 |", "|---|---|---|---|---|---|---|"]
    for stage in STAGES:
        for model in MODELS:
            for fill in FILLS:
                for label, wanted in [("all", None), ("real", 0), ("generated", 1)]:
                    keys = [k for k in gaps if k[:3] == (stage, model, fill)
                            and (wanted is None or targets[k[3]] == wanted)]
                    if not keys:
                        continue
                    values = np.array([gaps[k] for k in keys])
                    low, high = grouped_median_interval(values, [group_of(k[3]) for k in keys])
                    lines.append(f"| {stage} | {model} | {fill}, {label} | {len(keys)} | {np.median(values):+.2f} | "
                                 f"{low:+.2f} to {high:+.2f} | {np.mean(values > 0):.0%} |")
    lines += ["", "## Decisions flipped at 50% covered, by true class", "",
              "Targeted share with its count and an exact 95% Clopper-Pearson interval (images treated as independent), "
              "then the share for random covering. These are many comparisons on few images, so single intervals "
              "should not be read as tests.", "",
              "| Stage | Model | Fill | Real photos flipped: targeted [95% CI] / random | "
              "Generated flipped: targeted [95% CI] / random |", "|---|---|---|---|---|"]
    shares = flip_shares(rows, 0.5)
    counts = targeted_flip_counts(rows, 0.5)
    for stage in STAGES:
        for model in MODELS:
            for fill in FILLS:
                cells = []
                for target in [0, 1]:
                    key = (stage, model, fill, target)
                    if key not in counts:
                        cells.append("n/a")
                        continue
                    flipped, total = counts[key]
                    low, high = clopper_pearson(flipped, total)
                    random = shares.get((stage, model, fill, target, "random"))
                    cells.append(f"{flipped}/{total} = {flipped / total:.0%} [{low:.0%}, {high:.0%}] / {random:.0%}")
                if cells != ["n/a", "n/a"]:
                    lines.append(f"| {stage} | {model} | {fill} | {cells[0]} | {cells[1]} |")
    return lines


def figure_curves(curves, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    stages = [s for s in STAGES if any(k[0] == s for k in curves)]
    figure, axes = plt.subplots(len(stages), len(MODELS), figsize=(11, 3.4 * len(stages)), sharex=True, sharey=True,
                                squeeze=False)
    for row, stage in enumerate(stages):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            for fill in FILLS:
                for kind, style in [("targeted", "-"), ("random", "--")]:
                    curve = curves.get((stage, model, fill, kind))
                    if curve:
                        axis.plot(curve["fractions"], curve["median"], style, color=FILL_COLORS[fill], linewidth=2,
                                  marker="o", markersize=3)
            axis.axhline(0, color="#999999", linewidth=1)
            axis.set_title(f"{MODEL_NAMES[model]}, {STAGE_NAMES[stage].lower()}", fontsize=11)
            axis.xaxis.set_major_formatter(PercentFormatter(1.0))
            axis.spines[["top", "right"]].set_visible(False)
            if column == 0:
                axis.set_ylabel("Logit toward prediction\n(relative to uncovered)")
            if row == len(stages) - 1:
                axis.set_xlabel("Share of patches covered")
    handles = [Line2D([], [], color=FILL_COLORS[f], linewidth=2, label=f"fill: {FILL_NAMES[f]}") for f in FILLS]
    handles += [Line2D([], [], color="#555555", linestyle="-", label="most important patches first"),
                Line2D([], [], color="#555555", linestyle="--", label="random patches")]
    figure.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    figure.suptitle("Deletion test: does covering the patches the map marks as important hurt the model more "
                    "than covering random patches?", fontsize=11, fontweight="bold")
    figure.tight_layout(rect=(0, 0.03, 1, 0.97))
    for suffix in ["png", "pdf"]:
        figure.savefig(output / f"deletion_curves.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print("Saved deletion_curves.png and deletion_curves.pdf")


def summarize(output):
    rows = read_results(output / "deletion_results.csv")
    curves = normalized_curves(rows)
    write_summary(rows, curves, output)
    figure_curves(curves, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, help="Unpacked xai_resources folder")
    parser.add_argument("--examples", type=Path, help="examples.json (handoff or select_xai_examples.py)")
    parser.add_argument("--stage", choices=STAGES, action="append", help="Repeatable; default: both")
    parser.add_argument("--model", choices=MODELS, action="append", help="Repeatable; default: all three")
    parser.add_argument("--local-dino", type=Path, help="dinov3-base folder with MANIFEST.json")
    parser.add_argument("--base-cache-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda:0")
    parser.add_argument("--fractions", type=parse_fractions, default=parse_fractions(DEFAULT_FRACTIONS))
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, help="Use only the first N selected images")
    parser.add_argument("--only-random-groups", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run in the same folder")
    parser.add_argument("--summarize-only", action="store_true", help="Only rebuild summary and figure from the CSV")
    args = parser.parse_args()

    if args.summarize_only:
        summarize(args.output)
        return
    if args.resources is None or args.examples is None:
        parser.error("--resources and --examples are required unless --summarize-only is given")
    args.stage = args.stage or STAGES
    args.model = args.model or MODELS
    if "dinov3" in args.model and (args.local_dino is None or not (args.local_dino / "MANIFEST.json").is_file()):
        parser.error("dinov3 needs --local-dino pointing to the dinov3-base folder with MANIFEST.json")
    if args.output.exists() and not args.resume:
        parser.error(f"Output folder already exists: {args.output} (add --resume to continue it)")

    examples, image_root = load_examples(args.examples)
    if args.only_random_groups:
        examples = [e for e in examples if "random_same_content_group" in e.get("selection_reasons", [])]
    if args.max_images:
        examples = examples[:args.max_images]
    if not examples:
        parser.error("No images selected")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output / "settings.json").write_text(json.dumps(dict(settings, images=len(examples)), indent=2),
                                               encoding="utf-8")
    print(f"{len(examples)} images, stages {args.stage}, models {args.model}, fills {FILLS}")
    run(args, examples, image_root)
    summarize(args.output)


if __name__ == "__main__":
    main()
