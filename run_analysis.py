"""
CLI entry point for hepatic macrosteatosis analysis.

Usage:
    python run_analysis.py image.png
    python run_analysis.py image.png --output results/ --pixel-size 0.25
    python run_analysis.py *.png --output results/ --batch-csv summary.csv
"""

import argparse
import csv
import glob
import json
import logging
import sys
from pathlib import Path

from steatosis_analyzer import (
    DEFAULT_PIXEL_SIZE_UM,
    MacrosteatosisAnalyzer,
    analyze_batch,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def _print_result_table(result) -> None:
    width = 52
    print("\n" + "─" * width)
    print(f"  Image : {Path(result.image_path).name}")
    print("─" * width)
    print(f"  Total droplets    : {result.total_droplets}")
    print(f"  Small droplets    : {result.small_droplets}")
    print(f"  ld-MaS droplets   : {result.large_droplet_count}")
    print(f"  Tissue area       : {result.tissue_area_um2:,.0f} µm²")
    print(f"  ld-MaS area       : {result.ld_mas_area_um2:,.0f} µm²")
    print(f"  Steatosis         : {result.steatosis_pct:.1f}%")
    print(f"  Grade             : {result.steatosis_grade} (Grade {result.steatosis_grade_num})")
    print(f"  Transplant risk   : {result.transplant_risk}")
    print("─" * width + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Hepatic macrosteatosis (ld-MaS) quantification from H&E images"
    )
    parser.add_argument("images", nargs="+", help="Path(s) to H&E image file(s)")
    parser.add_argument(
        "--output", "-o", default="output",
        help="Output directory for annotated images and reports (default: output/)"
    )
    parser.add_argument(
        "--pixel-size", type=float, default=DEFAULT_PIXEL_SIZE_UM,
        help=f"µm per pixel (default: {DEFAULT_PIXEL_SIZE_UM} for 40x scanners)"
    )
    parser.add_argument(
        "--batch-csv", default=None,
        help="Write a batch summary CSV to this path"
    )
    parser.add_argument(
        "--no-annotated", action="store_true",
        help="Skip saving annotated overlay images"
    )
    args = parser.parse_args()

    # Expand globs
    paths = []
    for pattern in args.images:
        expanded = glob.glob(pattern)
        paths.extend(expanded if expanded else [pattern])

    if not paths:
        print("No image files found.", file=sys.stderr)
        sys.exit(1)

    analyzer = MacrosteatosisAnalyzer(pixel_size_um=args.pixel_size)
    results = []

    for path in paths:
        try:
            result = analyzer.analyze(path)
            _print_result_table(result)
            if not args.no_annotated:
                out = analyzer.save_annotated(path, result, output_dir=args.output)
                print(f"  Saved: {out.get('annotated','')}")
                if "report" in out:
                    print(f"  Saved: {out['report']}")
            results.append(result)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"ERROR processing {path}: {exc}", file=sys.stderr)
            import traceback; traceback.print_exc()

    # Batch CSV summary
    if args.batch_csv and results:
        csv_path = Path(args.batch_csv)
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "image", "steatosis_pct", "steatosis_grade", "grade_num",
                "total_droplets", "ld_mas_count", "small_count",
                "tissue_area_um2", "ld_mas_area_um2", "transplant_risk",
            ])
            writer.writeheader()
            for r in results:
                writer.writerow({
                    "image": Path(r.image_path).name,
                    "steatosis_pct": r.steatosis_pct,
                    "steatosis_grade": r.steatosis_grade,
                    "grade_num": r.steatosis_grade_num,
                    "total_droplets": r.total_droplets,
                    "ld_mas_count": r.large_droplet_count,
                    "small_count": r.small_droplets,
                    "tissue_area_um2": r.tissue_area_um2,
                    "ld_mas_area_um2": r.ld_mas_area_um2,
                    "transplant_risk": r.transplant_risk,
                })
        print(f"\nBatch summary written to: {csv_path}")

    if len(results) > 1:
        avg = sum(r.steatosis_pct for r in results) / len(results)
        high_risk = sum(1 for r in results if r.steatosis_pct >= 30)
        print(f"\nBatch summary: {len(results)} images analyzed")
        print(f"  Average steatosis  : {avg:.1f}%")
        print(f"  High-risk images   : {high_risk}/{len(results)} (≥30% ld-MaS)")


if __name__ == "__main__":
    main()
