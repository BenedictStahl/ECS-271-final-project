
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
ROOT_DIR = os.path.join(PROJECT_DIR, "data", "xai_eval_results")
DEF_DIR = os.path.join(ROOT_DIR, "defactify")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

cis = json.load(open(os.path.join(DEF_DIR, "intervals", "cis.json")))

MODELS = [("deit3", "DeiT III"), ("siglip2", "SigLIP 2"), ("dinov3", "DINOv3")]
GENS = [("sd21", "SD2.1"), ("sdxl", "SDXL"), ("sd3", "SD3"), ("dalle3", "DALL-E 3"), ("midjourney", "Midjourney")]
FROZEN_C, FT_C = "#9ab7d3", "#1f4e79"
MODEL_COLORS = ["#1f4e79", "#c0504d", "#6a994e"]

seen, qwen = {}, {}
with open(os.path.join(ROOT_DIR, "comparison", "auroc.csv")) as f:
    for row in csv.DictReader(f):
        key = (row["model"], row["kind"])
        seen[key] = float(row["seen_generators"])
        qwen[key] = float(row["held_out_qwen"])

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def point_and_ci(model, kind, group="all_generators"):
    entry = cis[f"{model}-{kind}"][group]
    return entry["point"]["auroc"], entry["auroc"]["lo"], entry["auroc"]["hi"]


fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(len(MODELS))
w = 0.36

for j, (kind, color, label) in enumerate([("frozen", FROZEN_C, "Frozen"), ("finetuned", FT_C, "Fine-tuned")]):
    vals = [point_and_ci(m, kind) for m, _ in MODELS]
    y = [v[0] for v in vals]
    err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]

    ax.bar(x + (j - 0.5) * w, y, w, yerr=err, capsize=3, color=color, label=label)

    for xi, yi in zip(x + (j - 0.5) * w, y):
        ax.text(xi, 0.805, f"{yi:.3f}", ha="center",
                color="white" if kind == "finetuned" else "black", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels([n for _, n in MODELS])
ax.set_ylim(0.8, 1.0)
ax.set_ylabel("AUROC")
ax.set_title("AUROC on the original Defactify test set (95% CI)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "defactify_auroc_with_cis.png"), dpi=200)
plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)

for ax, (kind, title) in zip(axes, [("frozen", "Frozen"), ("finetuned", "Fine-tuned")]):
    for m, name in MODELS:
        ys = [seen[(m, kind)], qwen[(m, kind)], point_and_ci(m, kind)[0]]
        ax.plot(["Seen\ngenerators", "Held-out\nQwen", "Original\nDefactify"], ys, marker="o", label=name)

    ax.set_title(title)
    ax.set_ylim(0.86, 1.005)

axes[0].set_ylabel("AUROC")
axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(-0.1, -0.22), ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "auroc_seen_qwen_defactify.png"), dpi=200)
plt.close(fig)


fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(GENS))
w = 0.26

for j, (m, name) in enumerate(MODELS):
    vals = [point_and_ci(m, "finetuned", g) for g, _ in GENS]
    y = [v[0] for v in vals]
    err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]

    ax.bar(x + (j - 1) * w, y, w, yerr=err, capsize=2, color=MODEL_COLORS[j], label=name)

ax.set_xticks(x)
ax.set_xticklabels([n for _, n in GENS])
ax.set_ylim(0.9, 1.0)
ax.set_ylabel("AUROC")
ax.set_title("Fine-tuned AUROC by Defactify generator (95% CI)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "defactify_per_generator_auroc.png"), dpi=200)
plt.close(fig)


fig, ax = plt.subplots(figsize=(7, 3.4))

for j, (m, name) in enumerate(MODELS):
    metrics = json.load(open(os.path.join(DEF_DIR, f"{m}-finetuned", "metrics.json")))["metrics"]
    y = []

    for g, _ in GENS:
        cm = metrics[g]["confusion_matrix_real_fake"]
        y.append(100 * cm[1][1] / sum(cm[1]))

    ax.bar(x + (j - 1) * w, y, w, color=MODEL_COLORS[j], label=name)

ax.set_xticks(x)
ax.set_xticklabels([n for _, n in GENS])
ax.set_ylim(0, 100)
ax.set_ylabel("Fakes detected (%) at threshold 0.5")
ax.set_title("Fine-tuned fake detection rate by Defactify generator")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "defactify_detection_rate.png"), dpi=200)
plt.close(fig)

print("Saved 4 figures to", OUTPUT_DIR)