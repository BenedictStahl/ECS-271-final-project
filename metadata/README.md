# Reviewed dataset metadata

Required inputs for the Qwen-held-out training workflow. No images, model weights,
feature caches, or evaluation predictions are included.

From the repository root, extract:

```powershell
Expand-Archive -LiteralPath metadata/reviewed-qwen-metadata.zip -DestinationPath .
```

This creates `data/replacement-holdouts-2026-11-25/` containing:

- `index.jsonl`: 96,000 image identities, hashes, reference/content groups.
- `holdout-qwen_image_2_1.json`: 35,000 training, 7,500 validation and 45,000 test IDs.
- `review_decisions.json`: reviewed caption ambiguities and family assignments.
- `dataset_summary.json`: inventory and portable image-root paths.

Extract the replacement dataset's embedded image bytes to
`data/replacement-images/<split>/<source>/<index:05d>.jpg`. Run all commands from
the repository root. All original delivery roots in the portable summary point
to that one combined image tree. If images are elsewhere, change `dataset_root`
and every entry in `image_roots` in the extracted summary to that location.
Do not change the other three metadata files: `training_protocol.json` and the
holdout manifest verify their SHA-256 checksums.

The index, holdout manifest and review decisions are byte-identical to the
experiment inputs. Only the summary's local paths were made portable; its
obsolete local metadata-file path was removed. The original local files remain
unchanged. `SHA256SUMS.txt` records the archive SHA-256; on Windows compare with:

```powershell
Get-FileHash -LiteralPath metadata/reviewed-qwen-metadata.zip -Algorithm SHA256
```

The public replacement images are at:
https://huggingface.co/datasets/joshualawson/ICBIN-COCO/tree/f5230a34c68ffa1cd99667553664786250cfdae7

Image bytes in that upload have not yet been checked against every indexed
image; extraction must preserve embedded bytes. The training code rejects any
image whose hash differs from this index. Full metadata preparation and training
commands are in the root README.
