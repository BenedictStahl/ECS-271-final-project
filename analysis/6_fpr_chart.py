
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "data" / "evaluation-results"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
MODEL_LABELS = {"deit3": "DeiT3", "siglip2": "SigLIP2", "dinov3": "DINOv3"}
MODEL_COLORS = {"deit3": "#d95f02", "siglip2": "#1b9e77", "dinov3": "#7570b3"}
KINDS = ["frozen", "finetuned"]
KIND_LABELS = {"frozen": "Frozen", "finetuned": "Fine-tuned"}

mpl.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def main():
    data = {}

    for model in MODELS:
        for kind in KINDS:
            path = RESULTS_DIR / f"{model}-{kind}" / "metrics.json"
            data[(model, kind)] = json.loads(path.read_text())

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(MODELS))
    width = 0.35

    for j, kind in enumerate(KINDS):
        vals = [data[(m, kind)]["metrics"]["all_generators"]["real_false_positive_rate"] for m in MODELS]
        offset = -width / 2 if kind == "frozen" else width / 2
        colors = [MODEL_COLORS[m] for m in MODELS]
        alpha = 0.55 if kind == "frozen" else 1.0
        hatch = "//" if kind == "frozen" else ""

        bars = ax.bar(x + offset, vals, width, color=colors, alpha=alpha, hatch=hatch,
                      edgecolor="white", linewidth=0.5, label=KIND_LABELS[kind])

        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v*100:.2f}%",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylabel("Real false positive rate (threshold 0.5)")
    ax.set_title("How often each model flags a real image as AI-generated")
    ax.set_ylim(0, max(data[(m, "frozen")]["metrics"]["all_generators"]["real_false_positive_rate"] for m in MODELS) * 1.2)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=0.55, hatch="//", edgecolor="white"),
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=1.0, edgecolor="white")
    ]
    ax.legend(handles, ["Frozen", "Fine-tuned"], loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    fig.savefig(OUTPUT_DIR / "fpr_chart.png")
    plt.close(fig)
    print(f"Wrote {OUTPUT_DIR / 'fpr_chart.png'}")


if __name__ == "__main__":
    main()