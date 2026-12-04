
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

REPO = Path(__file__).resolve().parents[1]
HANDOFF_DIR = REPO / "data" / "evaluation-handoff"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
MODEL_LABELS = {"deit3": "DeiT3", "siglip2": "SigLIP2", "dinov3": "DINOv3"}
MODEL_COLORS = {"deit3": "#d95f02", "siglip2": "#1b9e77", "dinov3": "#7570b3"}
CONFIGS = ["A", "B", "C", "D"]
CONFIG_LABELS = {
    "A": "A\nlast 2, lr 1e-5",
    "B": "B\nlast 2, lr 3e-6",
    "C": "C\nlast 4, lr 1e-5",
    "D": "D\nlast 4, lr 3e-6",
}

mpl.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load_grid():
    path = HANDOFF_DIR / "validation_grid_results.json"
    runs = json.loads(path.read_text())
    best = {}

    for run in runs:
        best[(run["configuration"], run["model"])] = run["best_validation"]["auroc"]

    return best


def save(fig, name):
    fig.savefig(OUTPUT_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  wrote {name}.png")


def plot_grid(best):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(CONFIGS))
    width = 0.27
    offsets = [-width, 0, width]

    for i, model in enumerate(MODELS):
        vals = [best[(c, model)] for c in CONFIGS]
        best_idx = int(np.argmax(vals))

        colors = [MODEL_COLORS[model] if j != best_idx else MODEL_COLORS[model] for j in range(len(CONFIGS))]
        edges = ["white" if j != best_idx else "black" for j in range(len(CONFIGS))]
        widths_e = [0.5 if j != best_idx else 2.0 for j in range(len(CONFIGS))]

        for j in range(len(CONFIGS)):
            ax.bar(x[j] + offsets[i], vals[j], width, color=colors[j],
                   edgecolor=edges[j], linewidth=widths_e[j])

    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in CONFIGS])
    ax.set_ylabel("Best validation AUROC (seen generators)")
    ax.set_title("Hyperparameter sweep across 4 configurations and 3 encoders")
    ax.set_ylim(0.98, 1.001)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODELS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", linewidth=2.0))
    labels = [MODEL_LABELS[m] for m in MODELS] + ["best per model"]

    ax.legend(handles, labels, loc="lower left")
    ax.grid(True, axis="y", alpha=0.3)

    save(fig, "validation_grid")


def main():
    best = load_grid()
    print("Best validation AUROC per (config, model):")

    for c in CONFIGS:
        row = "  " + c + ": " + "  ".join(f"{m}={best[(c, m)]:.4f}" for m in MODELS)
        print(row)

    print("\nMaking figure:")
    plot_grid(best)
    print(f"\nFigure written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()