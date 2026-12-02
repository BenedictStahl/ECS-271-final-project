"""Estimate the JPEG quality of every validation image from its quantization tables.

Each file's luminance table is compared with the standard libjpeg table scaled to every quality from 1 to 100
(the scaling Pillow and libjpeg use). A file matches a quality when its table holds the same 64 values. Files whose
table matches no standard quality are counted as "nonstandard". The chroma subsampling is read as well. Only the
file headers are read, so this is fast.

Usage:
  python xai/check_jpeg_quality.py --resources data/xai_resources --output data/jpeg_quality
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, JpegImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_xai_examples import SOURCES, read_predictions

STANDARD_LUMINANCE = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                      14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                      18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                      49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
SUBSAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "unknown"}


def scaled_table(quality):
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return sorted(min(max(int((value * scale + 50) // 100), 1), 255) for value in STANDARD_LUMINANCE)


TABLES = {quality: scaled_table(quality) for quality in range(1, 101)}


def inspect(path):
    with Image.open(path) as image:
        if image.format != "JPEG":
            return image.format, "not JPEG", "n/a"
        luminance = sorted(image.quantization[0])
        quality = next((q for q, table in TABLES.items() if table == luminance), "nonstandard")
        return "JPEG", quality, SUBSAMPLING_NAMES.get(JpegImagePlugin.get_sampling(image), "unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output folder already exists, choose a new one: {args.output}")
    rows = read_predictions(args.resources)
    image_root = args.resources / "validation" / "images"
    results = []
    for count, row in enumerate(rows, start=1):
        file_format, quality, subsampling = inspect(image_root / row["file"])
        results.append({"id": row["id"], "source": row["source"], "format": file_format, "quality": quality,
                        "subsampling": subsampling})
        print(f"{count}/{len(rows)}", end="\r", flush=True)
    args.output.mkdir(parents=True)
    with (args.output / "jpeg_quality.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    lines = ["# JPEG quality of the validation images", "",
             f"{len(results)} files. Quality estimated by matching the luminance quantization table with the "
             "standard libjpeg table scaled to qualities 1 to 100.", "",
             "| Source | Files | Estimated quality (files) | Chroma subsampling (files) |", "|---|---|---|---|"]
    for source in SOURCES:
        selected = [r for r in results if r["source"] == source]
        qualities = Counter(str(r["quality"]) for r in selected)
        subsampling = Counter(r["subsampling"] for r in selected)
        lines.append(f"| {source} | {len(selected)} | "
                     + ", ".join(f"{q}: {n}" for q, n in qualities.most_common()) + " | "
                     + ", ".join(f"{s}: {n}" for s, n in subsampling.most_common()) + " |")
    (args.output / "jpeg_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
