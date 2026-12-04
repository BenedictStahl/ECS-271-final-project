
from pathlib import Path
import json
import time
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


def group_indices(rows):
    groups = {}
    for i, r in enumerate(rows):
        g = r.get("content_group_id") or r.get("reference_id") or r["id"]
        groups.setdefault(g, []).append(i)
    return list(groups.values())


def bootstrap_metrics(rows, n_iterations, seed):
    y = np.array([r["target"] for r in rows])
    p = np.array([r["probability"] for r in rows])
    groups = group_indices(rows)
    rng = np.random.default_rng(seed)
    n_groups = len(groups)

    aurocs = np.empty(n_iterations)
    baccs = np.empty(n_iterations)

    for i in range(n_iterations):
        picks = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([groups[k] for k in picks])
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
    out = {}

    for model in MODELS:
        for kind in KINDS:
            key = f"{model}-{kind}"
            print(f"{key}: loading predictions", flush=True)
            rows = load_predictions(model, kind)
            out[key] = {}

            for cohort, fakes in COHORTS.items():
                subset = select_cohort(rows, fakes)
                started = time.perf_counter()
                aurocs, baccs = bootstrap_metrics(subset, N_ITERATIONS, SEED)
                dur = time.perf_counter() - started

                out[key][cohort] = {
                    "n_rows": len(subset),
                    "n_groups": len({r.get("content_group_id") or r.get("reference_id") or r["id"] for r in subset}),
                    "auroc": summarize(aurocs),
                    "balanced_accuracy": summarize(baccs),
                }

                a = out[key][cohort]["auroc"]
                print(f"  {cohort}: AUROC {a['mean']:.4f} [{a['lo']:.4f}, {a['hi']:.4f}] ({dur:.1f}s)", flush=True)

    (OUTPUT_DIR / "cis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUTPUT_DIR / 'cis.json'}")


if __name__ == "__main__":
    main()
