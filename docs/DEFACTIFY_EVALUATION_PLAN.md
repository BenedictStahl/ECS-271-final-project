# Original Defactify transfer evaluation — design only

Status: **audit, six evaluations and paired analysis completed successfully**. This document records the protocol and reproduction commands; immutable run
snapshots record the actual execution. No new training or threshold selection occurred.
The JPEG code/results remain unchanged; consolidation is deferred.

## Question

How do the six detectors trained on the replacement dataset perform on the
original Defactify synthetic images, with the models and decisions locked?

This is a secondary transfer experiment. It is not a Defactify-trained baseline,
a fully independent benchmark, or a direct measurement of image realism.
Original and replacement data share real photographs and reference content.
Original SDXL and replacement SDXL-Turbo also share a generator family; do not
describe all five original generators as entirely unseen families.

## Fixed inputs

- Dataset: Rajarshi-Roy-research/Defactify_Image_Dataset at revision
  `1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0`.
- Retained Parquet directory:
  `data/hf/hub/datasets--Rajarshi-Roy-research--Defactify_Image_Dataset/snapshots/1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0/data`.
- Published test split: eight shards, 45,000 rows. Nominal source counts are
  7,500 each for real, sd21, sdxl, sd3, dalle3 and midjourney. These are counts
  before the eligibility audit, not guaranteed final primary-cohort counts.
- Read Parquet directly; no new download, Arrow copy or 45,000-file extraction
  is needed. Retain encoded image bytes exactly.
- Label mapping: Label_A is binary (0 real, 1 generated). Label_B maps
  0 real, 1 sd21, 2 sdxl, 3 sd3, 4 dalle3, 5 midjourney. Assert agreement rather
  than inferring source from filenames or assuming replacement numeric labels.
- Image identity: pinned revision + shard filename + zero-based row offset.
  Original rows are shuffled. Adjacent rows or matching row numbers across sources
  do **not** establish shared reference content.

## Eligibility audit before inference

This is the only potentially substantial preparation step. It must produce a
frozen manifest and exclusion ledger before any detector scores are calculated.
The existing data/training_split_audit.json found 19 byte-duplicate groups and
55 cross-split caption flags across the original data; it is not itself a final
eligibility manifest for this experiment.

1. Verify shard set, hashes, schema, counts, source labels and revision. Fully
   decode every candidate test row, EXIF-orient and RGB-convert it; record native
   dimensions, encoded SHA-256 and canonical RGB pixel hash including dimensions.
   Record header/JPEG quality-table summaries without changing image processing.
2. Compare byte and decoded-pixel hashes against the actual replacement training
   and validation inputs used for fitting/selection, not all original train rows.
   Original synthetic images duplicated into original train were not necessarily
   ever used by our models. Do not mislabel that alone as training leakage.
3. Map original test real rows through the existing reference_map.jsonl and the
   reviewed replacement index. Verify identical bytes and preserved published
   test split. Use existing review decisions only where the exact identity/hash
   binding applies.
4. Audit original synthetic references using source captions and any available
   reliable reference information. Caption equality alone is not proof of image
   identity. Distinct real photos previously cleared by review do not automatically
   disambiguate an original synthetic image's parent. Do not assign an arbitrary
   parent when captions match multiple candidates.
5. Build the primary eligible cohort: exclude actual training/validation byte or
   pixel matches; exclude established related families crossing into fitting or
   selection data. Caption equality alone creates a review flag, not an automatic exclusion.
   Caption flags are informational, not mandatory new review tasks. Record any
   later evidence-based exclusions separately; the evaluator does not infer leakage
   from text equality. Do not silently transfer a reviewed real-photo exception to an
   unverified synthetic row. Exact overlap exclusions cannot be overridden.
6. For within-test exact byte/pixel duplicates with consistent class/source,
   retain one deterministic representative (smallest stable ID) for primary
   metrics. Duplicate components with conflicting class or generator labels are
   quarantined rather than arbitrarily relabelled. Keep all membership mappings.
7. Inspect and report counts, source balance, ambiguities and exclusions before
   launching. Unresolved issues must not be resolved using detector predictions.
   No image repair or silent substitution is permitted.

Keep a separate published-row cohort definition as an optional sensitivity view,
including repeated rows and disclosed overlap/ambiguity flags. If scored, label
its metrics clearly; it must not replace or be pooled with the cleaned primary
cohort. Known conflicted labels are never treated as valid ground truth.
Predictions on shared rows can be reused for this view without another forward
pass. If auditing materially changes a source, report that limitation explicitly.

This is not an exhaustive perceptual near-duplicate audit. A fully independent
content benchmark would require different data, outside the present scope.

## Locked models and inference

Evaluate all six existing variants: frozen and fine-tuned DeiT III, SigLIP 2 and
DINOv3. Use original pretrained bases, frozen heads, and the already-selected
configuration-C fine-tuned deltas (epochs 5, 3, 5). Bind all artifacts/configs to
their existing SHA-256 records. Do not retrain or choose checkpoints on Defactify.

One original-image condition only. No new JPEG recompression, crop perturbation,
augmentation, calibration or quality sweep. Decode original bytes, EXIF/RGB,
short-edge 224 bicubic antialias, center crop 224, native encoder normalization,
all encoder blocks, final normalized patch tokens, mean pooling, matched head.
Frozen heads already contain folded feature scaling; never standardize again.

Use the same production scoring behavior as our recent validation experiment:
CUDA FP16 encoder and the unchanged fine-tuned model forward path. Frozen heads
retain their existing float64 NumPy coefficients, applied to extracted features,
followed by float64 sigmoid, exactly as in evaluate_handoff.py. Fixed reporting
rule: P(fake) >= 0.5. Retain finite logits as an additional field. Probability
AUROC is the comparable headline metric; logit_auroc is supplementary.

Start one process per GPU, at most two concurrent jobs. Use a simple six-job
queue and isolated outputs. Batch 32 views, fixed ordering, two data-loader
workers per process. Stable Parquet row IDs are carried through decoding and
batching. Do not replace the JPEG experiment or introduce a general-purpose
experiment framework just to support this dataset.

The implementation reused the already-verified model loaders/scoring path and
passed synthetic adapter tests. Input/checkpoint hashes were checked; per-image
hashes/labels, finite scores and exact output ID coverage were checked during
evaluation. The separately proposed validation-subset parity run was not repeated
specifically for Defactify; do not report it as an additional completed check.

Work is at most 45,000 x six = 270,000 image views before any savings from
deduplication. Benchmark actual Parquet/decode throughput before giving a runtime
estimate; previous JPEG inference speed is not a guaranteed benchmark here.

## Metrics and uncertainty

For every variant, report all five synthetic sources versus the eligible real
cohort, plus pooled-synthetic versus real. Publish cohort sizes and distinct
families, byte/pixel duplicate exclusions and source balance. Main metrics:

- Logit AUROC and probability AUROC, clearly distinguished.
- Balanced accuracy at the existing threshold; real false-positive rate and fake
  detection rate. Confusion counts and per-source fake false-negative rates.
- Paired frozen-to-fine-tuned changes for each encoder.

All five source comparisons reuse real images; they are correlated, not five
independent benchmarks. Real FPR is therefore common to those source comparisons.
Do not compare ordinary accuracy between datasets with different class mixtures.
Pooled AUROC is affected by generator composition; foreground per-source results.

Use 2,000 paired family-bootstrap draws, seed 42, 95% percentile intervals.
Resample the same complete families across all six model variants and source
comparisons. Family identity must come from the audit; where exact parents cannot
be recovered, conservative caption/duplicate connected components may be used
for uncertainty only, with explicit documentation. Never call each synthetic row
an independent reference merely because it has a unique row ID. If family mapping
cannot be supported, report point estimates and the limitation rather than
presenting unjustified family-level intervals.

These are exploratory marginal intervals conditional on the selected models and
dataset, not training-seed variance or population-wide generator uncertainty.
Report every variant; do not select a new winner, threshold or recipe from this
secondary test. Later adaptation based on these scores would need fresh evaluation.

## Comparisons and report framing

Place original-Defactify transfer results alongside replacement seen-generator
and Qwen results, with explicit cohort labels. The existing committed replacement
test tables were produced on Mac MPS; record that backend difference. Do not
quietly recompute the replacement test or claim exact cross-backend reproducibility.
Obtain raw replacement evaluation outputs separately if a paired cross-dataset
analysis is desired; aggregate committed tables do not permit that calculation.

Where the exact same real test IDs/bytes are used, describe that shared component:
it is not another independent real-image sample. Differences in fake-image scores
do not establish that one dataset is objectively more realistic, higher quality,
or intrinsically harder. Generator variants, content and processing all differ.

Permitted conclusion: a locked replacement-trained detector transfers to these
original generators at the reported performance. Not permitted: all generators
are novel families, the datasets are independent, or processing confounds have
been eliminated. JPEG/history concerns remain even if transfer is strong.

## Deliverables and implementation scope

- Audit manifest and deterministic exclusion/duplicate/family ledgers, frozen
  before inference, plus shard/model/code/environment hashes.
- Six isolated prediction files with ID, source, target, family IDs, original
  hashes, logit, probability and eligibility/cohort role.
- Per-source/pooled metrics, paired intervals and frozen-vs-fine-tuned comparisons.
- A concise report, run logs, reproduction checks, source snapshot and COMPLETE
  marker after full completeness verification.

Suggested new output: data/runs/defactify-transfer-<launch-date>/.
The existing evaluate_handoff.py hardcodes replacement source names and a Qwen
cohort; do not feed Defactify rows into it unchanged. Implement a small Parquet
adapter and dataset-specific cohort definitions while retaining the established
loader/preprocessing/scoring semantics. Keep tests focused on labels, row identity,
split exclusions, duplicates, cohort construction and unchanged model inference.

Implementation, audit and scoring are complete. The commands below reproduce
them into new output locations; original run artifacts are retained unchanged.

## Implemented commands (not executed)

The existing evaluate_handoff.py now accepts an original-dataset adapter. Default
replacement evaluation commands, scoring math and cohort names are retained.
The new audit has no encoder loading. It reads source bytes/pixels and writes a
new metadata manifest, excluding exact fitting-image overlap and duplicate conflicts, while flagging
fitting-caption matches for review without using detector scores. Original synthetic parents
are not invented: reference_id is null unless established; content_group_id is
an explicitly conservative caption cluster for uncertainty, not a recovered parent.

```powershell
# In the repository root; retained immutable original snapshot:
$defactifyData = "data/hf/hub/datasets--Rajarshi-Roy-research--Defactify_Image_Dataset/snapshots/1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0/data"
.\.venv\Scripts\python.exe scripts/evaluate_handoff.py prepare-defactify --data-dir $defactifyData --defactify-index data/defactify-transfer-audit.json
```

**Stop and review the audit counts/exclusions before scoring.** Both audit and scoring commands have now been run; commands below document reproduction. Final
eligible count is 44,996. The optional published-split sensitivity view is deferred; the
implemented evaluator scores only the audit-eligible primary cohort.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_handoff.py verify --data-dir $defactifyData --defactify-index data/defactify-transfer-audit.json
# New output directory; --model/--kind can partition work across GPUs if desired:
.\.venv\Scripts\python.exe scripts/evaluate_handoff.py run --data-dir $defactifyData --defactify-index data/defactify-transfer-audit.json --device cuda:0 --batch-size 32 --workers 2 --output data/defactify-transfer-results
# Existing analysis script extended to accept these sources and pair family draws:
.\.venv\Scripts\python.exe analysis/2_bootstrap_cis.py --defactify --results data/defactify-transfer-results --output data/defactify-transfer-intervals
```

The last command expects all six variants in one result root. It computes
probability-AUROC and balanced-accuracy intervals and paired fine-tuned-minus-frozen
changes, 2,000 draws. FPR/TPR/confusion counts are point estimates in metrics.json;
no extra statistical engine was added. Existing replacement analysis defaults
remain unchanged. Family uncertainty is conditional on the conservative caption
cluster assumption, not proof of recovered synthetic parent relationships.

Additional output fields (logit and logit_auroc) do not change the original
probability scoring, 0.5 decision rule or existing metric values. Source names
are original Defactify names; no fictitious Qwen/seen-generator cohorts are created.

## Caption policy — simplified

Exact byte/pixel fitting overlap and duplicate conflicts remain excluded. Caption
matches are informational flags only, with their caption text recorded. They do
not trigger automatic exclusion or a mandatory review workflow. Existing reviewed
real-photo identities are noted where available; do not re-review already-cleared
photos solely because the same caption appears again. Original synthetic parent
identity may remain unknown and is disclosed as a limitation.

The audit reports eligible_counts after exact exclusions and the number of
informational_caption_flags. It does not claim to eliminate every near duplicate,
recompression or unknown family link. No caption_review state or manual gate is
required. Shared images between test cohorts are not fitting leakage, but the
test results are not independent. Scoring/comparison conventions are unchanged.

## Completed exact audit

All 42,500 actual fitting/selection images and 45,000 original test rows were
fully decoded and hashed. No original test row matched a fitting/selection image
by encoded bytes or oriented RGB pixels. All 7,500 original real test rows matched
the reviewed replacement test identities/bytes. Four redundant Midjourney rows
were excluded as within-test duplicates; eligible counts are 7,496 Midjourney and
7,500 for each other source (44,996 total). No conflicting duplicate labels found.

There are 1,050 informational caption matches across 35 caption groups (175 rows
per source). Of the 175 flagged real rows, 171 have explicit review overrides
recorded in this audit. Caption equality does not establish leakage or trigger a
mandatory review. Unknown synthetic parent relationships remain a limitation.
Audit: data/defactify-transfer-audit.json. Its consumer/hash validation passed.
No detector inference, training, commit or push was performed for this audit.

Completion: 30 November 2026, 20:24 PST. Six variants, 44,996 images, 269,976
predictions; 2,000-draw paired family analysis complete. Compact results are
tracked under results/defactify-transfer-2026-11-30/. Original run snapshots and
raw outputs remain preserved locally. Earlier not-run statements describe the
design/implementation stages, not current execution status.
