# Four-condition validation JPEG robustness

Secondary analysis informed by the prior subset. Recompression does not erase JPEG history or identify causal shortcut reliance.

| Variant | Condition | Logit AUROC | Balanced accuracy | Real FPR | Fake TPR |
|---|---|---:|---:|---:|---:|
| deit3-frozen | original | 0.963956 | 90.7500% | 10.8000% | 92.3000% |
| deit3-frozen | full_jpeg75 | 0.939874 | 86.8667% | 10.5333% | 84.2667% |
| deit3-frozen | crop_jpeg75 | 0.902955 | 82.9250% | 15.4667% | 81.3167% |
| deit3-frozen | crop_jpeg50 | 0.885044 | 81.0000% | 20.0667% | 82.0667% |
| deit3-finetuned | original | 0.998647 | 97.3000% | 4.8000% | 99.4000% |
| deit3-finetuned | full_jpeg75 | 0.995202 | 96.4500% | 4.4000% | 97.3000% |
| deit3-finetuned | crop_jpeg75 | 0.986319 | 93.1917% | 10.7333% | 97.1167% |
| deit3-finetuned | crop_jpeg50 | 0.980119 | 91.6500% | 12.8667% | 96.1667% |
| siglip2-frozen | original | 0.995343 | 96.9833% | 3.6000% | 97.5667% |
| siglip2-frozen | full_jpeg75 | 0.993419 | 96.2917% | 3.6000% | 96.1833% |
| siglip2-frozen | crop_jpeg75 | 0.981614 | 92.9583% | 5.4667% | 91.3833% |
| siglip2-frozen | crop_jpeg50 | 0.976074 | 91.3750% | 4.6667% | 87.4167% |
| siglip2-finetuned | original | 0.999994 | 99.8583% | 0.2000% | 99.9167% |
| siglip2-finetuned | full_jpeg75 | 0.999819 | 99.3333% | 0.2000% | 98.8667% |
| siglip2-finetuned | crop_jpeg75 | 0.998806 | 98.5000% | 2.4667% | 99.4667% |
| siglip2-finetuned | crop_jpeg50 | 0.996721 | 97.1917% | 4.4667% | 98.8500% |
| dinov3-frozen | original | 0.995945 | 97.0500% | 4.1333% | 98.2333% |
| dinov3-frozen | full_jpeg75 | 0.988972 | 94.7917% | 4.0667% | 93.6500% |
| dinov3-frozen | crop_jpeg75 | 0.972787 | 90.0667% | 4.8667% | 85.0000% |
| dinov3-frozen | crop_jpeg50 | 0.962932 | 88.7500% | 6.2667% | 83.7667% |
| dinov3-finetuned | original | 0.999985 | 99.6833% | 0.5333% | 99.9000% |
| dinov3-finetuned | full_jpeg75 | 0.999620 | 98.9500% | 0.5333% | 98.4333% |
| dinov3-finetuned | crop_jpeg75 | 0.997842 | 97.5583% | 3.6000% | 98.7167% |
| dinov3-finetuned | crop_jpeg50 | 0.995188 | 96.6417% | 4.2667% | 97.5500% |

All per-source estimates and paired intervals are in metrics.json. No models or thresholds were tuned. No Qwen/test images were scored.
