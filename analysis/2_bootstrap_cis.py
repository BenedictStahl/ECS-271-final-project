
from pathlib import Path
import json
import time
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "data" / "evaluation-results"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "bootstrap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
KINDS = ["frozen", "finetuned"]
THRESHOLD = 0.5
N_ITERATIONS = 1000
SEED = 42

COHORTS = {
    "all_generators": {"flux3", "sdxl_turbo", "z_image_turbo", "mage_flow", "qwen_image_2_1"},
    "seen_generators": {"flux3", "sdxl_turbo", "z_image_turbo", "mage_flow"},
    "held_out_qwen": {"qwen_image_2_1"},
}


def load_predictions(model, kind):
    path = RESULTS_DIR / f"{model}-{kind}" / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def select_cohort(rows, fake_sources):
    return [r for r in rows if r["source"] == "real" or r["source"] in fake_sources]


def group_indices(rows, group_order=None):
    groups = {}
    for i, r in enumerate(rows):
        group = r.get("content_group_id") or r.get("reference_id") or r["id"]
        groups.setdefault(group, []).append(i)

    if group_order is None:
        return list(groups.values())

    return [groups.get(group, []) for group in group_order]


def bootstrap_metrics(rows, n_iterations, seed, group_order=None):
    y = np.array([r["target"] for r in rows])
    p = np.array([r["probability"] for r in rows])
    groups = group_indices(rows, group_order)
    rng = np.random.default_rng(seed)
    n_groups = len(groups)

    aurocs = np.empty(n_iterations)
    baccs = np.empty(n_iterations)

    for i in range(n_iterations):
        picks = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[k] for k in picks]).astype(int)
        yr = y[idx]
        pr = p[idx]

        if len(np.unique(yr)) < 2:
            aurocs[i] = np.nan
            baccs[i] = np.nan
            continue

        aurocs[i] = roc_auc_score(yr, pr)
        baccs[i] = balanced_accuracy_score(yr, (pr >= THRESHOLD).astype(int))

    return aurocs, baccs


def summarize(values):
    values = values[~np.isnan(values)]
    return {
        "mean": float(np.mean(values)),
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Grouped bootstrap of saved predictions; no inference"
    )
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--defactify", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.defactify and args.output is None:
        parser.error("--defactify requires a new --output directory")

    destination = args.output or OUTPUT_DIR
    if args.output:
        destination.mkdir(parents=True, exist_ok=False)

    cohorts = COHORTS
    groups = None
    expected = None
    identities = None
    samples = {}

    if args.defactify:
        sources = ["sd21", "sdxl", "sd3", "dalle3", "midjourney"]
        cohorts = {"all_generators": set(sources), **{s: {s} for s in sources}}

        first = load_predictions(MODELS[0], KINDS[0])
        expected = {r["id"] for r in first}
        identities = {
            r["id"]: (r["source"], r["target"], r["content_group_id"])
            for r in first
        }
        groups = sorted({r["content_group_id"] for r in first})

    out = {}

    for model in MODELS:
        for kind in KINDS:
            key = f"{model}-{kind}"
            print(f"{key}: loading predictions", flush=True)
            rows = load_predictions(model, kind)

            if args.defactify:
                rows = sorted(rows, key=lambda r: r["id"])

                if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
                    raise ValueError("Models have different prediction cohorts")

                if any(
                    (r["source"], r["target"], r["content_group_id"]) != identities[r["id"]]
                    for r in rows
                ):
                    raise ValueError("Models have different labels/family assignments")

            out[key] = {}

            for cohort, fakes in cohorts.items():
                subset = select_cohort(rows, fakes)
                started = time.perf_counter()

                aurocs, baccs = bootstrap_metrics(
                    subset,
                    2000 if args.defactify else N_ITERATIONS,
                    SEED,
                    groups,
                )

                samples[model, kind, cohort] = (aurocs, baccs)
                dur = time.perf_counter() - started

                out[key][cohort] = {
                    "n_rows": len(subset),
                    "n_groups": len({
                        r.get("content_group_id") or r.get("reference_id") or r["id"]
                        for r in subset
                    }),
                    "auroc": summarize(aurocs),
                    "balanced_accuracy": summarize(baccs),
                }

                if args.defactify:
                    target = np.array([r["target"] for r in subset])
                    prob = np.array([r["probability"] for r in subset])

                    out[key][cohort]["point"] = {
                        "auroc": float(roc_auc_score(target, prob)),
                        "balanced_accuracy": float(
                            balanced_accuracy_score(target, prob >= THRESHOLD)
                        ),
                    }

                a = out[key][cohort]["auroc"]
                print(
                    f"  {cohort}: AUROC {a['mean']:.4f} "
                    f"[{a['lo']:.4f}, {a['hi']:.4f}] ({dur:.1f}s)",
                    flush=True,
                )

    if args.defactify:
        out["paired_finetuned_minus_frozen"] = {
            f"{m}/{c}": {
                metric: dict(
                    summarize(
                        samples[m, "finetuned", c][i] - samples[m, "frozen", c][i]
                    ),
                    point=(
                        out[m + "-finetuned"][c]["point"][metric]
                        - out[m + "-frozen"][c]["point"][metric]
                    ),
                )
                for i, metric in enumerate(["auroc", "balanced_accuracy"])
            }
            for m in MODELS
            for c in cohorts
        }

        out["protocol"] = {
            "draws": 2000,
            "seed": SEED,
            "grouping": "conservative audited content families",
            "paired": True,
            "note": "Probability AUROC for compatibility; intervals conditional on fixed models/cohort",
        }

    (destination / "cis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {destination / 'cis.json'}")


if __name__ == "__main__":
    main()