# Transfer and JPEG robustness results — 30 November 2026

All six variants completed original-Defactify evaluation on 44,996 audited test
images (269,976 predictions). Four redundant Midjourney rows were excluded.
No byte-identical or oriented-RGB-pixel-identical test images overlapped the
42,500 replacement training/validation inputs. Caption matches are informational,
not automatic exclusions; unknown synthetic parent relationships remain a limitation.

| Encoder | Variant | Defactify AUROC | Balanced accuracy | Real FPR | Fake detection |
|---|---|---:|---:|---:|---:|
| DeiT III | Frozen | 0.8794 | 77.25% | 6.52% | 61.01% |
| DeiT III | Fine-tuned | 0.9605 | 84.48% | 2.07% | 71.03% |
| SigLIP 2 | Frozen | 0.9495 | 86.55% | 4.67% | 77.76% |
| SigLIP 2 | Fine-tuned | 0.9838 | 88.47% | 0.52% | 77.45% |
| DINOv3 | Frozen | 0.9400 | 84.43% | 3.95% | 72.81% |
| DINOv3 | Fine-tuned | 0.9829 | 87.45% | 0.55% | 75.46% |

Headline AUROC uses saved probabilities for consistency with the replacement test
tables; supplementary logit AUROC is also retained. Classification uses the fixed
P(fake) >= 0.5 threshold. Fine-tuning improves pooled AUROC and balanced accuracy,
but not every generator's detection rate. For example, fine-tuned SigLIP detects
57.54% of Midjourney and 57.59% of SD2.1; fine-tuned DINO detects 49% of SD2.1.
No thresholds/checkpoints were selected using these results.

The four-condition JPEG experiment scored all 7,500 seen-generator validation
images with all six variants (180,000 predictions). Fine-tuned balanced accuracy:

| Encoder | Original | Full-size JPEG75 | Crop JPEG75 | Crop JPEG50 |
|---|---:|---:|---:|---:|
| DeiT III | 97.30% | 96.45% | 93.19% | 91.65% |
| SigLIP 2 | 99.86% | 99.33% | 98.50% | 97.19% |
| DINOv3 | 99.68% | 98.95% | 97.56% | 96.64% |

Paired content-family uncertainty estimates use 2,000 draws. Recompression does
not erase previous JPEG history or distinguish shortcut reliance from removal of
genuine forensic information. This validation experiment did not include Qwen.

Read-only header inspection found JPEG75-equivalent tables/4:2:0 in every one of
the 45,000 original Defactify test images, and JPEG92-equivalent tables/4:2:0 in all
7,500 replacement Qwen test images (768x768). Training real/fake JPEG75/JPEG92
history therefore remains a concrete class-correlated confound, not a proven
causal explanation of the generalization gap. The model reads decoded pixels,
not headers. Different resolutions, resizing effects and prompting can also matter.

Qwen is excluded from primary training/validation, including augmented training
views. Strong held-out-Qwen performance does not establish broad generator/domain
generalization. Original/replacement test data share real photographs; SDXL and
SDXL-Turbo share a generator family. Human realism was not independently measured.

Compact metrics, audit summary and intervals are in results/defactify-transfer-2026-11-30/
and results/jpeg-validation-2026-11-30/. Raw predictions, logs, environment and
source snapshots remain in the corresponding data/runs/ directories and private
handoff. The XAI follow-up uses completed results to investigate failure modes,
without making new checkpoint/threshold choices on test performance.
