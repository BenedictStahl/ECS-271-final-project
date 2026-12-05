# XAI: where do the fake-image detectors look?

This folder holds the explainability part of the project. It explains the decisions of the three detectors (DeiT III, SigLIP 2 and DINOv3, each a ViT-B/16 encoder with mean pooling and a linear head) and compares the frozen linear probes with the fine-tuned models.

All scripts run on a laptop CPU (tested on a MacBook Air M4 with 16 GB). They only use validation images of the four seen generators. Test images and the held-out generator (Qwen) are never used.

## Method in short

Every detector turns a 224x224 crop into 196 patch tokens (a 14x14 grid of 16x16 pixel patches, 768 numbers each). The head averages the tokens and applies one linear layer:

```
logit = w · mean(h_1, ..., h_196) + b
```

Because the mean and the linear layer can be swapped, the image logit is exactly the mean of 196 per-patch values:

```
patch_logit_i = w · h_i + b
logit = mean(patch_logit_i)
P(fake) = sigmoid(logit)
```

This is CAM-style patch attribution (Zhou et al., 2016, Class Activation Mapping). It needs no gradients and no approximation. In all maps, red means the patch pushes toward "fake" and blue toward "real". Every export checks that the mean patch logit plus bias reproduces the logit computed from the same tokens. That check only confirms the arithmetic. Whether the tokens are the ones the trained head sees is checked by `verify_forward.py` against the team's own forward pass.

Token extraction follows the team code: DeiT III without the CLS token, DINOv3 without the CLS token and the 4 register tokens, SigLIP 2 before its attention pooling.

## Setup

Install the training requirements from the repository root:

```
pip install -r requirements-training-mac.txt
```

The scripts need numpy 2.0 or newer and matplotlib 3.10 or newer.

Expected data layout (everything under `data/` is gitignored and must stay out of the public repository):

```
data/
  xai_resources/                  shared by the team, not public
    code/                         team code (extract_features.py, finetune.py; older packages use train_probe.py)
    checkpoints/<model>-finetuned.pt
    frozen_heads/<model>/linear_head.npz
    validation/predictions.csv    saved P(fake) for every model and stage
    validation/images/
  models/dinov3/                  local DINOv3 base weights with MANIFEST.json
```

Do not commit the DINOv3 weights, the checkpoints or any images. The DINOv3 license does not allow redistributing the weights.

## Scripts

| Script | What it does |
|---|---|
| `select_xai_examples.py` | Picks the validation images: random same-content groups plus misclassified images of every model variant |
| `export_patch_scores.py` | Runs a frozen or fine-tuned model and saves the exact 14x14 patch logits for every selected image |
| `compare_patch_scores.py` | Per-image and same-content comparisons across encoders and stages, with summary statistics |
| `make_report_figures.py` | Report and slide figures (PNG at 300 dpi and vector PDF) |
| `top_patches.py` | The single patches with the strongest fake and real evidence, shown with context |
| `model_agreement.py` | How much the three encoders agree on which patches carry the evidence |
| `deletion_test.py` | Covers the most important patches and checks whether the prediction drops faster than with random patches |
| `jpeg_control_test.py` | Gives every image the same last JPEG compression and checks whether the detectors rely on the quality difference |
| `verify_forward.py` | Checks on the logit scale that the XAI pipeline reproduces the team's own forward pass and saved predictions |
| `check_jpeg_quality.py` | Estimates the JPEG quality and chroma subsampling of every validation image from its quantization tables |
| `shuffle_test.py` | Shuffles the 196 patches of each crop and checks whether real and generated images stay separable |
| `handoff_statistics.py` | Statistics of the first frozen maps (Experiment 2): colour-scale clipping, fake-patch share vs P(fake), concentration with a noise reference, position-corrected example maps |

## Usage

Run all commands from the repository root. Every script refuses to overwrite an existing output folder, so choose a new folder for each run.

### 1. Select images

```
python xai/select_xai_examples.py --resources data/xai_resources \
    --output data/xai_selection/examples.json
```

Options: `--random-groups` (default 100), `--errors-per-type` (default 5), `--seed` (default 42). A same-content group is one real photo and the four generated images made from its caption. `--random-groups 20` gives 100 random images and makes the CPU exports much faster. Error images are chosen by outcome, so they are not a representative sample. The later scripts can leave them out with `--only-random-groups`.

The script prints how many validation errors each variant makes.

### 2. Export patch logits

```
python xai/export_patch_scores.py --resources data/xai_resources \
    --examples data/xai_selection/examples.json --stage frozen \
    --local-dino data/models/dinov3 --output data/xai_maps/selection_frozen

python xai/export_patch_scores.py --resources data/xai_resources \
    --examples data/xai_selection/examples.json --stage finetuned \
    --local-dino data/models/dinov3 --output data/xai_maps/selection_finetuned
```

Options: `--model deit3|siglip2|dinov3` for a single model, `--device cpu|mps|cuda:0`. Each recomputed P(fake) is compared with the saved prediction. The run stops if a difference exceeds `--abort-difference` (default 0.1), and `verification.json` reports the largest difference. Patch logits are computed in float64, because DINOv3's large values push float32 rounding past the team code's own check.

Output per model: `predictions.json`, raw `*-scores.npy` (bias not added) and a panel PNG per image (crop, overlay, map).

### 3. Compare stages and encoders

```
python xai/compare_patch_scores.py --handoff data/xai_selection \
    --stage frozen=data/xai_maps/selection_frozen \
    --stage finetuned=data/xai_maps/selection_finetuned \
    --output data/comparison_selection
```

`--handoff` is the folder that contains `examples.json`. The script also accepts the original handoff folder and its `make_heatmaps.py` output.

`--only-random-groups` restricts everything to the randomly sampled groups. Output: `per_image/` (all models and stages for one image), `same_content_groups/` (one caption, five sources, three models) and `summary.md` / `summary.json` with:

- share of patches voting fake, per source
- top 10% patch share: how concentrated the evidence is
- positional consistency: how similar each map is to the mean map of all other images (leave-one-out), which reveals fixed position patterns
- spatial correlation between encoders and between frozen and fine-tuned maps of the same image

### 4. Report figures

```
python xai/make_report_figures.py --resources data/xai_resources \
    --examples data/xai_selection/examples.json \
    --frozen data/xai_maps/selection_frozen \
    --finetuned data/xai_maps/selection_finetuned \
    --output data/report_figures --only-random-groups
```

| Figure | Content |
|---|---|
| `fig1_patch_votes_mean` | Mean share of fake-voting patches, real photos left, generated images right |
| `fig2_patch_votes_distribution` | The same per image, as histograms |
| `fig3_frozen_vs_finetuned_similarity` | Spatial correlation of each image's frozen and fine-tuned map |
| `fig4_validation_errors` | False positives and false negatives on the whole validation set |
| `fig5_example_<image>` | Image, frozen map and fine-tuned map for all three models |

`--only-random-groups` affects figures 1 to 3. Figure 4 shows error rates within each class on all validation images. Without `--example-id`, figure 5 shows one false positive, one false negative and one random image. Add `--example-id <id>` (repeatable) for specific images.

### 5. Strongest patches

```
python xai/top_patches.py --examples data/xai_selection/examples.json \
    --stage frozen=data/xai_maps/selection_frozen \
    --stage finetuned=data/xai_maps/selection_finetuned \
    --output data/top_patches --only-random-groups
```

Shows the top 10 fake and real patches per model and stage, each with one patch of context. `absolute` ranking uses the patch logit itself, `relative` subtracts the image's mean and shows what stands out within its own image. Options: `--ranking absolute|relative|both`, `--within all|real|generated`, `--top`, `--max-per-image` (default 1). Also writes `top_patches.csv` and `top_patches_sources.md` (which sources the top patches come from).

### 6. Agreement between encoders

```
python xai/model_agreement.py --examples data/xai_selection/examples.json \
    --stage frozen=data/xai_maps/selection_frozen \
    --stage finetuned=data/xai_maps/selection_finetuned \
    --output data/model_agreement --only-random-groups
```

For every image and encoder pair:

- top overlap: share of the top 10% patches (20 of 196) that both models pick. Random choice gives 0.10.
- Spearman rank correlation of all 196 patch logits, independent of the very different scales.
- the same two numbers against a different image, which measures agreement from position patterns alone.

Options: `--direction fake|real|label`, `--top-fraction`, `--example-id`. Output: `agreement_per_image.csv`, `agreement_summary.md`, `agreement_matrix`, `agreement_distribution` and `consensus_<image>` maps.

### 7. Deletion test

```
python xai/deletion_test.py --resources data/xai_resources \
    --examples data/xai_selection/examples.json --local-dino data/models/dinov3 \
    --output data/deletion_test --only-random-groups
```

For each image, the patches are sorted by their evidence toward the predicted class. The top 5, 10, 20, 30, 50 and 75% are covered and the image is scored again. Three random patch orders serve as the baseline. Two fills are used, because covering itself can look artificial to a fake detector: the image's mean colour and a Gaussian blur (radius 8).

If covering the important patches lowers the logit clearly faster than covering random ones, the maps point to regions the model relies on. If both curves fall alike, the evidence is spread over the image.

Options: `--stage`, `--model` (both repeatable), `--max-images` for a quick check, `--fractions`, `--random-repeats`, `--batch-size`, `--device`. Results are appended to `deletion_results.csv` after every image, so an interrupted run continues with `--resume`. `--summarize-only` rebuilds `deletion_summary.md` and `deletion_curves.png/.pdf` from the CSV.

`deletion_summary.md` holds the overall table (area under the median curve, flip shares) and, per image, the gap between random and targeted covering by class, with 95% bootstrap intervals that resample whole same-content groups, and the share of flipped decisions by true class. The per-image gaps leave out images whose original logit toward the prediction is 0.5 or less, because the curves divide by it.

### 8. JPEG control test

Every real photo in the dataset is a JPEG of quality 75, every generated image a JPEG of quality 92. This test checks whether the detectors use that difference. Each image is scored as it is and under two kinds of re-encoding, identically for both classes:

- Full-size (`--full-size-qualities`, default 75): the whole image is saved as JPEG at full resolution and only then resized and cropped. At quality 75 this is exactly the pipeline of the real photos, so generated images get the compression history 92 then 75. If they now look real, the detector relied on the quality difference. This is the most direct test.
- Crop (`--qualities`, default 75 and 50): the 224x224 model crop is re-encoded, so the last compression the model sees is identical. Training augmented a third of the crops with JPEG quality 60 to 95, so quality 75 is inside the training range and quality 50 below it. Both classes can move toward the decision boundary.

```
python xai/jpeg_control_test.py --resources data/xai_resources \
    --examples data/xai_selection/examples.json --only-random-groups \
    --local-dino data/models/dinov3 --output data/jpeg_control
```

Instead of `--examples`, `--validation-groups N` draws N random same-content groups directly from the validation set, which allows more real photos (`--validation-groups 300` gives 300 real and 1,200 generated images).

Run it on all 1,500 groups (`--validation-groups 1500`) for the headline numbers: a 300-group sample can be noticeably easier or harder than the full validation set. The main measure is the AUC between real and generated logits, which needs no threshold. If it stays close to the original, the classes remain separable without the quality difference. If it falls toward 0.5, the detector relied on it. Strong compression also destroys genuine generation artifacts, so a drop at crop quality 50 alone is no proof.

Options: `--qualities`, `--full-size-qualities` (an empty string skips a kind), `--stage`, `--model`, `--max-images`, `--device`, `--resume`, `--summarize-only`. Output: `jpeg_results.csv`, `jpeg_summary.md` (AUC with bootstrap intervals, median logits and their change, share called fake per class, changed decisions, results per source), `jpeg_auc.png/.pdf` and `jpeg_control.png/.pdf`.

### 9. Forward check

```
python xai/verify_forward.py --resources data/xai_resources --local-dino data/models/dinov3 --output data/forward_check
```

Per model and stage it takes up to 40 images whose saved P(fake) lies between 0.001 and 0.999 plus 10 random ones, and compares on the logit scale: the team's own `Detector.forward`, the export path behind every map, and the batched scorer of the deletion and JPEG tests, and all three with the saved predictions. Probabilities near 0 or 1 hide large logit differences, so this is the meaningful check for the fine-tuned models.

### 10. JPEG quality of the validation images

```
python xai/check_jpeg_quality.py --resources data/xai_resources --output data/jpeg_quality
```

### 11. Statistics of the first frozen maps

```
python xai/handoff_statistics.py --stage <handoff>/verified_examples --output data/handoff_statistics \
    --example-id replacement:validation/real/00440.jpg
```

### 12. Patch shuffle test

```
python xai/shuffle_test.py --resources data/xai_resources --validation-groups 300 \
    --local-dino data/models/dinov3 --output data/shuffle_test
```

Every image is scored as it is and with the 196 patches of its crop in three random orders. Shuffling keeps each patch's content but destroys objects and layout. The shuffle uses the grid of the patch embedding, so every token gets exactly the same pixels as before and only its position and neighbours change. If the AUC stays near the original, the information that separates the classes sits in single patches.

Compression traces are local too. To separate them from generator traces, add the full-size JPEG condition, which gives generated images the compression of the real photos before shuffling. On the full validation set (about twice the run time of the full JPEG test):

```
python xai/shuffle_test.py --resources data/xai_resources --validation-groups 1500 --full-size-quality 75 \
    --local-dino data/models/dinov3 --output data/shuffle_test_full
```

`shuffle_summary.md` then has a table "Mean over shuffle orders" with AUC, median generated logit and fake rate before and after shuffling, once for the originals and once for full-size JPEG 75.

## Reading the results

- A patch logit belongs to one model and one stage. Its scale differs a lot between models (DINOv3 values are much larger), so compare shares, ranks and correlations, not raw values across models.
- The maps show where the linear head finds evidence in the final tokens. Each token has already mixed information from the whole image through attention, so a red patch is not proof that the pixels in that patch alone caused the decision. The deletion test checks this directly.
- The top 10% patch share describes the value distribution of a map, not where the strong patches lie. Pure Gaussian noise gives about 0.26, but so does a map with one bright block of neighbouring patches. It says nothing about local against global evidence. The patch shuffle test gets closer.
- The share of fake-voting patches follows the confidence: with image logits around ±30 almost every token has the same sign, partly because attention spreads information over the image.
- Error counts depend on the class ratio (1,500 real, 6,000 generated). Compare error rates within each class.
- Training augmented a third of the crops with JPEG quality 60 to 95 and another third with blur, for both classes, for the fine-tuned encoders and the frozen heads alike.
- Configuration and epoch of the fine-tuned models were chosen on validation AUROC, so validation results slightly favour them.
- The number of selected images is small. Treat single images as examples and the summaries as estimates with uncertainty.
- Real photos are saved with JPEG quality 75 and generated images with quality 92. Part of what the detectors use may be this compression difference rather than generation artifacts.
