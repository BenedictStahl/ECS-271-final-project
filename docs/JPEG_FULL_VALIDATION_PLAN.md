# Full-validation JPEG robustness experiment

Status: **completed successfully**, launched 30 November 2026 at approximately 18:35 PST.
Four conditions retained; no JPEG95 added. Branch: `cam-jpeg-validation`, based on main commit
`89c25c37ef5c60886bdd72e4da04882984224d42`.

## Question and limits

How much do the six locked detectors' ranking and fixed-threshold decisions change
under identical JPEG interventions on real and generated validation images?

This expands Ben's 300-reference-group experiment to the complete approved
validation cohort. It is a follow-up informed by his subset results, not an
independently preregistered confirmation. His subset is included in this cohort.
The primary intervention was already used in our earlier frozen-model diagnostic.

Surviving recompression shows discrimination under that condition; it does not
prove the model ignores compression history. A performance decrease does not
separate shortcut reliance from removal of genuine generation artifacts. Repeated
JPEG encoding does not undo earlier compression, and equal quality parameters do
not imply equal effective information loss. No causal/debiased-detector claim.

## Locked data and models

- Exactly the 7,500 IDs in the approved Qwen-holdout validation manifest.
- Exactly 1,500 images each: real, flux3, sdxl_turbo, z_image_turbo, mage_flow.
- No sampled groups, exclusions based on errors, training images, test images, or
  Qwen images. No source files are overwritten or re-encoded on disk.
- Preserve reference_id and reviewed content_group_id; the latter is the unit for
  uncertainty estimation, including families that span more than one reference.
- All six variants: DeiT III, SigLIP 2, DINOv3, each frozen and fine-tuned.
- Reuse existing frozen heads and selected inference deltas. Fine-tuned selection
  remains configuration C: four final blocks, encoder LR 1e-5; epochs 5/3/5.
- No fitting, new checkpoint selection, calibration or threshold search. The
  classification rule is fixed at logit >= 0 (P(fake) >= 0.5).

Use the existing validation-only XAI handoff at
`../XAI_handoff_2026-11-29/xai_resources`. Its canonical index and predictions
provide portable image paths, labels, family IDs, hashes and saved probabilities.
The JSON specification binds input files, heads and checkpoints by SHA-256.
The original approved manifest is also checked independently so a modified
handoff cannot redefine which images count as validation.

## Four conditions, applied independently from the original image

| Name | Exact operation | Role |
|---|---|---|
| original | EXIF-orient/RGB, common resize/crop, native encoder normalization | Paired reference |
| full_jpeg75 | EXIF-orient/RGB at original dimensions; JPEG encode/decode at quality 75; common resize/crop; native normalization | Primary robustness comparison |
| crop_jpeg75 | EXIF-orient/RGB; common resize/crop to 224x224; JPEG encode/decode at quality 75; native normalization | Secondary, compression at the model input scale |
| crop_jpeg50 | Same crop intervention, quality 50 | Secondary, stronger degradation |

For every JPEG intervention explicitly set Pillow `subsampling=2` (4:2:0),
`optimize=False`, `progressive=False`; encode in memory and decode to RGB. Never
chain quality 50 after quality 75 or crop interventions after full-size ones.
No augmentation, denoising, sharpening, additional resize after crop JPEG, or
metadata-dependent model input. Common geometry is short-edge 224 bicubic
antialias then center crop 224, exactly as in extract_features.image_crop.

Record Pillow/torch/torchvision/transformers/timm/numpy/sklearn versions and the
JPEG codec version, GPU identities, precision, batch size, source commit and dirty
source hashes. Verify the actual encoded quantization tables/subsampling rather
than relying only on the quality number. Explicit settings should reproduce Ben's
Pillow-default conditions; check this without inference before claiming equivalence.

## Preflight and execution, once authorized

1. Use a fresh output root. Snapshot this plan, JSON configuration, code and
   environment before scoring. Verify the approved manifest/index/review bindings,
   package hashes, six model variants and all 7,500 original image hashes.
2. Assert unique validation IDs, exact labels/source counts, complete reference
   groups, finite saved probabilities, and no held-out/test/train rows. Validate
   selected checkpoint metadata against selected_models.json and package hashes.
3. Do an explicitly authorized GPU technical check on a small fixed set covering
   all five sources before the full execution. Check token shapes, finite logits,
   patch-score mean plus bias reconstruction, JPEG settings and original predictions.
   This has **not** been run as part of designing the experiment.
4. For fresh-original predictions use the existing encoder CUDA FP16 path and
   FP32 head/logit computation, consistent with training evaluation. Do not move
   every patch tensor to CPU merely to calculate image-level scores. Raw patch
   maps and fake-patch voting fractions are not necessary for this experiment.
5. Maximum one process per GPU. Start DeiT frozen on GPU0 and SigLIP frozen on
   GPU1. Queue DINO frozen, DeiT fine-tuned, SigLIP fine-tuned, DINO fine-tuned on
   the first free GPU. Each job scores all 7,500 images in all four conditions
   and writes its own directory. Never let concurrent jobs append to one CSV.
6. Start at batch size 32 with four CPU threads per process. All conditions for
   an image should use the same preprocessing implementation and be evaluated
   in stable order. Confirm memory use and measure throughput during the
   authorized technical check before estimating the total runtime. On OOM,
   stop and record the failure; do not silently change settings or drop rows.
7. Compare all 45,000 fresh-original model probabilities with the corresponding
   saved validation values. CUDA maximum absolute difference <= 0.002 is the
   expected tolerance. A larger difference stops expansion until investigated;
   it does not authorize adjusting weights or thresholds. Report all threshold
   decision changes and the full error distribution even within tolerance.
8. Every result cell must contain exactly the same 7,500 IDs: 24 cells and
   **180,000 prediction rows/forward image views** overall. Reject duplicate,
   missing, nonfinite or mislabelled rows. Keep partial failures explicitly
   incomplete. Use completed shards; no unvalidated resume of Ben's subset CSV.

Inference outputs retain FP32 logits and numerically stable P(fake). AUROC on
logits is primary because probabilities can saturate at 0/1; additionally report
probability-based AUROC to connect with previous validation tables. Do not compare
logit-based AUROC directly with stored probability-based AUROC as if they were
identical. Use sklearn's tie-aware roc_auc_score, not the existing custom rank
function. Original scores are recomputed in the same path as intervention scores.

## Statistics and reporting

Report overall seen-generator results and each of the four fake sources versus
the same real images. Do not treat those four comparisons as independent because
they reuse real images. For each model and condition provide:

- AUROC on logits, probability AUROC, balanced accuracy, real FPR and fake TPR.
- Confusion counts and flips versus original, separately for real and fake images.
- Median logit and paired logit changes by source; avoid comparing raw logit
  magnitudes across encoders as if their calibration were identical.
- Absolute changes versus original, with paired uncertainty. Primary endpoint:
  full_jpeg75 minus original logit-AUROC for each of the six variants. Report the
  corresponding BA/FPR/TPR changes rather than relying on AUROC alone.

Use 2,000 bootstrap draws with seed 42. Sort content_group_ids, sample whole
families with replacement, and carry every member of each sampled family together.
Reuse the exact same draw across conditions and all six model variants. For each
draw recompute the metrics and paired differences, then take the 2.5th/97.5th
percentiles. For per-generator comparisons retain real + that generator from the
same family draws. Record family counts and any invalid single-class draws.

Also estimate the paired difference in robustness change between fine-tuned and
frozen variants of the same encoder, with the same family draws. All intervals
are exploratory marginal intervals, not multiplicity-adjusted significance tests.
Zero observed errors and a degenerate bootstrap interval do not establish zero
population error. Do not turn the highest robustness score into a new model choice.

### Output contract

Suggested root: `data/runs/jpeg-full-validation-2026-11-30/` (new directory).

- `plan.json`, immutable source snapshot, environment and input-hash records.
- Six job directories: logs, progress, original-reproduction checks and prediction
  shards. Records include ID/source/target/reference/family, model/stage/condition,
  logit/probability, original image hash, and condition/protocol identity.
- Canonical combined prediction table only after strict completeness validation.
- `metrics.json` and `paired_intervals.json` with all cohort sizes, draws, seed,
  metric definitions, estimates and changes; machine-readable stored-vs-fresh checks.
- `REPORT.md`: full tables and limitations, comparison with Ben's subset and our
  previous frozen full-validation quality-75 diagnostic. Optional paired plots.
- `COMPLETE.json` only after all six jobs and analysis checks succeed.

Do not merge the old CPU/subset predictions into this run. Preserve them as a
historical comparison. Do not reuse its image-wise uncertainty intervals.

## Implementation gate (now implemented)

The implementation is scripts/jpeg_validation.py and scripts/run_jpeg_validation.py.
The following design requirements are implemented and checked with synthetic tests:

1. Explicit JPEG encoder parameters and a strict full-cohort input validator.
2. A lightweight image-logit scorer with parity checks against the existing head.
3. A six-job/two-GPU launcher with immutable provenance and isolated outputs.
4. Tie-aware metrics and paired content-family bootstrap analysis.
5. Synthetic/unit tests for ties, family pairing, split/coverage rejection and
   independent JPEG branches; no real image inference required for these tests.
6. Replace categorical shortcut claims in generated summaries with the limitations
   stated above. Ben's existing small-run tool stays historical until updated.

Do not execute the unchanged jpeg_control_test.py as if it already implemented
this stricter design. No Qwen robustness evaluation or new training is included.

## Execution entry point

Run from the repository root using the pinned Windows training environment:

```powershell
.\.venv\Scripts\python.exe scripts/run_jpeg_validation.py
```

The launcher verifies all inputs, snapshots the plan/environment/source, starts one
job per GPU, then runs the paired analysis after all six inference jobs succeed.
The scorer uses eight images x four conditions = 32 views per GPU batch. Each
job's technical parity check runs before its full inference. Base encoder files
are hash-bound in the JSON specification. JPEG tables and subsampling are checked
on every intervention. Results use the existing production FP32 head path,
checked against higher precision on the fixed technical samples.

AUROC and balanced-accuracy changes are the main descriptive outcomes, with FPR
and detection rate always reported alongside them. No additional model choice is
made from any robustness outcome. The weighted bootstrap AUROC implementation is
tie-aware and tested against sklearn, including tied scores and repeated-family
weights; it reuses fixed score orderings to avoid repeatedly sorting each draw.

Execution root: data/runs/jpeg-full-validation-2026-11-30/. Both initial GPU
jobs passed technical parity checks. The source snapshot and launch-time plan
are immutable records; live status/progress and runtime estimates are in that root.

Completion: 30 November 2026, 18:40 PST. All six jobs and 2,000-draw paired
family analysis passed; 180,000 predictions. Compact results are tracked under
results/jpeg-validation-2026-11-30/. Original run snapshots remain unchanged.
