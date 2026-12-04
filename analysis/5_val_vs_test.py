
from pathlib import Path
import json
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "data" / "evaluation-results"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]


def main():
    rows = []

    for model in MODELS:
        path = RESULTS_DIR / f"{model}-finetuned" / "metrics.json"
        m = json.loads(path.read_text())

        val = m["checkpoint_selection"]["validation"]
        test = m["metrics"]["seen_generators"]

        rows.append({
            "model": model,
            "selected_epoch": m["checkpoint_selection"]["epoch"],
            "val_auroc": val["auroc"],
            "test_seen_auroc": test["auroc"],
            "gap": test["auroc"] - val["auroc"],
            "val_bacc": val["balanced_accuracy"],
            "test_seen_bacc": test["balanced_accuracy"],
            "bacc_gap": test["balanced_accuracy"] - val["balanced_accuracy"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "val_vs_test.csv", index=False)

    print("Validation vs test (seen generators) for fine-tuned models")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(f"Written to {OUTPUT_DIR / 'val_vs_test.csv'}")


if __name__ == "__main__":
    main()