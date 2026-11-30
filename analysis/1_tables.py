from pathlib import Path
import json
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "data" / "evaluation-results"
OUT = REPO / "analysis" / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
KINDS = ["frozen", "finetuned"]
COHORTS = ["all_generators", "seen_generators", "held_out_qwen"]
GENERATORS = ["flux3", "sdxl_turbo", "z_image_turbo", "mage_flow", "qwen_image_2_1"]


def load_all_metrics():
    data = {}
    for model in MODELS:
        for kind in KINDS:
            path = RESULTS / f"{model}-{kind}" / "metrics.json"
            if not path.exists():
                raise FileNotFoundError(f"missing {path}")
            data[(model, kind)] = json.loads(path.read_text())
    return data


def build_metric_table(data, metric_name, cohorts):
    rows = []
    for model in MODELS:
        for kind in KINDS:
            m = data[(model, kind)]["metrics"]
            row = {"model": model, "kind": kind}
            for cohort in cohorts:
                row[cohort] = m[cohort][metric_name]
            rows.append(row)
    return pd.DataFrame(rows)


def save_table(df, name):
    csv_path = OUT / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def main():
    data = load_all_metrics()

    auroc = build_metric_table(data, "auroc", COHORTS)
    bacc = build_metric_table(data, "balanced_accuracy", COHORTS)
    fpr = build_metric_table(data, "real_false_positive_rate", COHORTS)
    per_gen = build_metric_table(data, "auroc", GENERATORS)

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
    print(f"4 CSV tables written to {OUT}")


if __name__ == "__main__":
    main()
