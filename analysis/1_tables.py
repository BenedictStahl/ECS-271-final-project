
from pathlib import Path
import json
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "data" / "evaluation-results"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
KINDS = ["frozen", "finetuned"]
COHORTS = ["all_generators", "seen_generators", "held_out_qwen"]
GENERATORS = ["flux3", "sdxl_turbo", "z_image_turbo", "mage_flow", "qwen_image_2_1"]


def load_metrics():
    metrics = {}

    for model in MODELS:
        for kind in KINDS:
            file_path = RESULTS_DIR / f"{model}-{kind}" / "metrics.json"

            if not file_path.exists():
                raise FileNotFoundError(f"missing {file_path}")

            with open(file_path, "r") as f:
                metrics[(model, kind)] = json.load(f)

    return metrics


def make_table(data, metric, groups):
    rows = []

    for model in MODELS:
        for kind in KINDS:
            values = data[(model, kind)]["metrics"]
            row = {"model": model, "kind": kind}

            for group in groups:
                row[group] = values[group][metric]

            rows.append(row)

    return pd.DataFrame(rows)


def save_table(df, name):
    file_path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(file_path, index=False)
    return file_path


def main():
    data = load_metrics()

    auroc = make_table(data, "auroc", COHORTS)
    bacc = make_table(data, "balanced_accuracy", COHORTS)
    fpr = make_table(data, "real_false_positive_rate", COHORTS)
    per_gen = make_table(data, "auroc", GENERATORS)

    save_table(auroc, "auroc")
    save_table(bacc, "balanced_accuracy")
    save_table(fpr, "fpr")
    save_table(per_gen, "per_generator_auroc")

    print("AUROC")
    print(auroc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    print("Balanced accuracy")
    print(bacc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    print("Real false positive rate")
    print(fpr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    print(f"4 CSV tables written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()