
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "data" / "evaluation-results"
BOOT_FILE = REPO / "analysis" / "outputs" / "bootstrap" / "cis.json"
OUTPUT_DIR = REPO / "analysis" / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["deit3", "siglip2", "dinov3"]
MODEL_LABELS = {"deit3": "DeiT3", "siglip2": "SigLIP2", "dinov3": "DINOv3"}
KINDS = ["frozen", "finetuned"]
KIND_LABELS = {"frozen": "Frozen", "finetuned": "Fine-tuned"}
GENERATORS = ["flux3", "sdxl_turbo", "z_image_turbo", "mage_flow", "qwen_image_2_1"]
GEN_LABELS = {
    "flux3": "FLUX.3",
    "sdxl_turbo": "SDXL-Turbo",
    "z_image_turbo": "Z-Image-Turbo",
    "mage_flow": "MageFlow",
    "qwen_image_2_1": "Qwen (held out)",
}

COLORS = {"frozen": "#999999", "finetuned": "#2b7bba"}
MODEL_COLORS = {"deit3": "#d95f02", "siglip2": "#1b9e77", "dinov3": "#7570b3"}

mpl.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load_metrics():
    data = {}

    for model in MODELS:
        for kind in KINDS:
            path = RESULTS_DIR / f"{model}-{kind}" / "metrics.json"
            data[(model, kind)] = json.loads(path.read_text())

    return data


def save(fig, name):
    fig.savefig(OUTPUT_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  wrote {name}.png")


def plot_per_generator_auroc(data):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(GENERATORS))
    width = 0.13
    offsets = np.linspace(-2.5 * width, 2.5 * width, 6)

    labels = []
    for i, model in enumerate(MODELS):
        for j, kind in enumerate(KINDS):
            vals = [data[(model, kind)]["metrics"][g]["auroc"] for g in GENERATORS]
            k = 2 * i + j
            color = MODEL_COLORS[model]
            hatch = "" if kind == "finetuned" else "//"
            alpha = 1.0 if kind == "finetuned" else 0.55

            ax.bar(x + offsets[k], vals, width, color=color, alpha=alpha, hatch=hatch,
                   edgecolor="white", linewidth=0.5)
            labels.append(f"{MODEL_LABELS[model]} ({KIND_LABELS[kind]})")

    ax.set_xticks(x)
    ax.set_xticklabels([GEN_LABELS[g] for g in GENERATORS], rotation=15)
    ax.set_ylabel("AUROC")
    ax.set_title("Per-generator test AUROC")
    ax.set_ylim(0.9, 1.005)
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(3.5, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.text(3.5, 0.903, "  held out", fontsize=9, style="italic", color="gray")

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODELS]
    handles += [
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=1.0, edgecolor="white"),
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=0.55, hatch="//", edgecolor="white"),
    ]
    model_labels = [MODEL_LABELS[m] for m in MODELS] + ["Fine-tuned", "Frozen"]
    ax.legend(handles, model_labels, loc="lower left", ncol=3)

    save(fig, "per_generator_auroc")


def plot_qwen_vs_seen(data):
    fig, ax = plt.subplots(figsize=(6, 6))

    for model in MODELS:
        for kind in KINDS:
            m = data[(model, kind)]["metrics"]
            seen = m["seen_generators"]["auroc"]
            qwen = m["held_out_qwen"]["auroc"]
            marker = "o" if kind == "finetuned" else "s"

            ax.scatter([seen], [qwen], s=140, color=MODEL_COLORS[model], marker=marker,
                       edgecolor="black", linewidth=0.8, zorder=3)

            offset = (0.0005, -0.004) if kind == "finetuned" else (0.0005, 0.002)
            ax.annotate(f"{MODEL_LABELS[model]} ({KIND_LABELS[kind].lower()})",
                        (seen, qwen), xytext=(seen + offset[0], qwen + offset[1]), fontsize=9)

    lo, hi = 0.92, 1.002
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", alpha=0.6, label="perfect transfer")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Seen generators AUROC")
    ax.set_ylabel("Held-out Qwen AUROC")
    ax.set_title("Transfer to the held-out generator")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    save(fig, "qwen_vs_seen")


def plot_confusion_matrix(data, model, kind="finetuned"):
    m = data[(model, kind)]["metrics"]
    cohorts = ["seen_generators", "held_out_qwen"]
    titles = ["Seen generators", "Held-out Qwen"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, cohort, title in zip(axes, cohorts, titles):
        cm = np.array(m[cohort]["confusion_matrix_real_fake"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Real", "Pred Fake"])
        ax.set_yticklabels(["True Real", "True Fake"])
        ax.set_title(f"{title} (n={m[cohort]['n']})")

        total = cm.sum()
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = val / total * 100
                color = "white" if val > total * 0.3 else "black"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                        color=color, fontsize=11)

    fig.suptitle(f"{MODEL_LABELS[model]} {KIND_LABELS[kind]}, threshold 0.5")
    save(fig, f"confusion_matrix_{model}_{kind}")


def plot_finetuned_vs_frozen(data):
    fig, ax = plt.subplots(figsize=(8, 5))
    cohorts = ["all_generators", "seen_generators", "held_out_qwen"]
    cohort_labels = ["All", "Seen", "Qwen"]
    x = np.arange(len(cohorts))
    width = 0.13
    offsets = np.linspace(-2.5 * width, 2.5 * width, 6)

    for i, model in enumerate(MODELS):
        for j, kind in enumerate(KINDS):
            vals = [data[(model, kind)]["metrics"][c]["balanced_accuracy"] for c in cohorts]
            k = 2 * i + j
            color = MODEL_COLORS[model]
            alpha = 1.0 if kind == "finetuned" else 0.55
            hatch = "" if kind == "finetuned" else "//"

            ax.bar(x + offsets[k], vals, width, color=color, alpha=alpha, hatch=hatch,
                   edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(cohort_labels)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Fine-tuning effect on balanced accuracy (threshold 0.5)")
    ax.set_ylim(0.8, 1.0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m]) for m in MODELS]
    handles += [
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=1.0, edgecolor="white"),
        plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=0.55, hatch="//", edgecolor="white"),
    ]
    legend_labels = [MODEL_LABELS[m] for m in MODELS] + ["Fine-tuned", "Frozen"]
    ax.legend(handles, legend_labels, loc="lower left", ncol=3)

    save(fig, "finetuned_vs_frozen_bacc")


def plot_auroc_with_cis():
    cis = json.loads(BOOT_FILE.read_text())
    cohorts = ["all_generators", "seen_generators", "held_out_qwen"]
    cohort_labels = ["All generators", "Seen generators", "Held-out Qwen"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    x = np.arange(len(MODELS))
    width = 0.35

    for ax, cohort, label in zip(axes, cohorts, cohort_labels):
        for j, kind in enumerate(KINDS):
            means = [cis[f"{m}-{kind}"][cohort]["auroc"]["mean"] for m in MODELS]
            los = [cis[f"{m}-{kind}"][cohort]["auroc"]["lo"] for m in MODELS]
            his = [cis[f"{m}-{kind}"][cohort]["auroc"]["hi"] for m in MODELS]
            errs = np.array([
                [m - lo for m, lo in zip(means, los)],
                [hi - m for m, hi in zip(means, his)]
            ])

            offset = -width / 2 if kind == "frozen" else width / 2
            color = COLORS[kind]
            ax.bar(x + offset, means, width, yerr=errs, capsize=4, color=color,
                   label=KIND_LABELS[kind], edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
        ax.set_title(label)
        ax.set_ylim(0.9, 1.005)
        ax.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("AUROC (95% CI, grouped bootstrap)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Test AUROC with 95% confidence intervals")

    save(fig, "auroc_with_cis")


def main():
    data = load_metrics()
    print("Making figures:")

    plot_per_generator_auroc(data)
    plot_qwen_vs_seen(data)
    plot_finetuned_vs_frozen(data)

    for model in MODELS:
        plot_confusion_matrix(data, model, "finetuned")

    plot_auroc_with_cis()
    print(f"\nAll figures written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()