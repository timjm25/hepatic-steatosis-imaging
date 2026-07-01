# hepatic-steatosis-imaging

Automated quantification of **large-droplet macrovesicular steatosis (ld-MaS)** in H&E-stained liver histology images using Python.

Implements the image analysis methodology from:

> Vandenberghe S et al. (2014). *Automated image analysis of large-droplet macrovesicular steatosis, the main risk factor of primary non-function following liver transplantation.* PLoS One. [PMID: 24339411](https://pubmed.ncbi.nlm.nih.gov/24339411/)

---

## Clinical Background

Large-droplet macrovesicular steatosis (ld-MaS) in more than **30% of donor liver hepatocytes** is a major risk factor for primary non-function following liver transplantation. Standard pathologist grading is subjective and time-consuming. This tool automates the measurement using the same discriminating features a pathologist uses: **lipid vacuole size** and **nuclear displacement**.

When a large fat droplet accumulates in a hepatocyte, it pushes the nucleus to the cell membrane — this **nuclear displacement** is the hallmark of ld-MaS and the paper's key innovation for distinguishing large-droplet from small-droplet steatosis.

---

## Algorithm

Replicating the paper's methodology:

```
H&E Image
    │
    ├── Color deconvolution (Ruifrok-Johnston 2001)
    │       ├── Hematoxylin channel → nucleus mask
    │       └── Vacuolar channel   → lipid droplet candidates
    │
    ├── Vacuole segmentation (HSV thresholding)
    │       └── Morphological cleanup (closing + hole-filling)
    │           approximates Active Contour Model (ACM) boundary refinement
    │
    ├── Two-level decision tree
    │       Level 1 — Lipid droplet vs background
    │         • Area ≥ 30 µm²
    │         • Circularity ≥ 0.55 (round shape)
    │
    │       Level 2 — Large-droplet ld-MaS vs small droplet
    │         • Area ≥ 150 µm²  (≈10 µm diameter)
    │         • OR nuclear displacement in perilesional annular zone
    │
    └── Steatosis score = ld-MaS area / tissue area × 100%
```

**Steatosis grading (Brunt/Kleiner criteria):**

| Grade | Range | Clinical meaning |
|---|---|---|
| 0 — None | < 5% | Normal |
| 1 — Mild | 5–33% | Acceptable for transplant |
| 2 — Moderate | 33–66% | Borderline |
| 3 — Severe | > 66% | Contraindicated |

**Transplant threshold:** ≥ 30% ld-MaS = significant risk for primary non-function.

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Analyze a single H&E image
python run_analysis.py liver_biopsy.png

# With custom pixel size (default 0.25 µm/px for 40× scanners)
python run_analysis.py liver_biopsy.png --pixel-size 0.5

# Batch analysis with CSV summary
python run_analysis.py *.png --output results/ --batch-csv summary.csv
```

Example output:

```
────────────────────────────────────────────────────
  Image : liver_biopsy.png
────────────────────────────────────────────────────
  Total droplets    : 47
  Small droplets    : 31
  ld-MaS droplets   : 16
  Tissue area       : 1,248,000 µm²
  ld-MaS area       : 78,920 µm²
  Steatosis         : 6.3%
  Grade             : Mild (Grade 1)
  Transplant risk   : Low — below 30% ld-MaS threshold
────────────────────────────────────────────────────
```

---

## Python API

```python
from steatosis_analyzer import MacrosteatosisAnalyzer

analyzer = MacrosteatosisAnalyzer(pixel_size_um=0.25)

# Analyze and get structured result
result = analyzer.analyze("liver_biopsy.png")
print(f"Steatosis: {result.steatosis_pct:.1f}% — {result.steatosis_grade}")
print(f"ld-MaS droplets: {result.large_droplet_count}")
print(result.transplant_risk)

# Save annotated overlay + JSON report
out = analyzer.save_annotated("liver_biopsy.png", result, output_dir="results/")
# → results/liver_biopsy_annotated.png
# → results/liver_biopsy_report.json

# Access individual droplet data
for dp in result.droplets:
    if dp.is_ld_mas:
        print(f"ld-MaS at ({dp.centroid_col:.0f}, {dp.centroid_row:.0f}) "
              f"— {dp.area_um2:.0f} µm² "
              f"— nuclear displacement: {dp.nuclear_displacement}")
```

---

## Output Files

**Annotated image** (`*_annotated.png`):
- Red circles = ld-MaS (large-droplet steatosis)
- Green circles = small lipid droplets (not ld-MaS)
- Gold ring = nuclear displacement detected

**JSON report** (`*_report.json`):
```json
{
  "image_path": "liver_biopsy.png",
  "steatosis_pct": 6.3,
  "steatosis_grade": "Mild",
  "steatosis_grade_num": 1,
  "large_droplet_count": 16,
  "total_droplets": 47,
  "transplant_risk": "Low — below 30% ld-MaS threshold",
  "tissue_area_um2": 1248000.0,
  "ld_mas_area_um2": 78920.0,
  "droplets": [
    {
      "area_um2": 312.5,
      "circularity": 0.91,
      "is_large": true,
      "nuclear_displacement": true,
      "is_ld_mas": true,
      "centroid_row": 142.3,
      "centroid_col": 88.7
    }
  ]
}
```

---

## Architecture

```
hepatic-steatosis-imaging/
├── steatosis_analyzer.py   — core analysis module
│     deconvolve_he()       — Ruifrok-Johnston H&E color deconvolution
│     detect_vacuoles()     — HSV thresholding + morphological cleanup
│     detect_nuclei()       — hematoxylin channel thresholding
│     classify_droplets()   — two-level decision tree
│     MacrosteatosisAnalyzer — end-to-end analyzer class
│     AnalysisResult        — typed result dataclass
│     LipidDroplet          — per-droplet dataclass
├── run_analysis.py         — CLI entry point
├── tests/
│   └── test_steatosis_analyzer.py  — 33 unit tests
└── requirements.txt
```

---

## Configurable Parameters

| Parameter | Default | Description |
|---|---|---|
| `pixel_size_um` | `0.25` | µm/pixel (0.25 = 40× scanner; 0.5 = 20× scanner) |
| `MIN_DROPLET_AREA_UM2` | `30.0` | Minimum area (µm²) to consider as a lipid droplet |
| `LARGE_DROPLET_AREA_UM2` | `150.0` | Area threshold (µm²) for large-droplet classification |
| `MIN_CIRCULARITY` | `0.55` | Circularity filter (0–1; 1 = perfect circle) |
| `NUCLEAR_ANNULUS_SCALE` | `1.8` | Expansion factor for nuclear displacement search zone |

---

## Input Requirements

- **Staining:** Hematoxylin & eosin (H&E) — standard liver biopsy preparation
- **Format:** PNG, JPG, TIFF (any format supported by OpenCV)
- **Resolution:** 20× or 40× whole-slide scanner images work best
- **Magnification:** Set `--pixel-size` to match your scanner (0.25 µm/px at 40×, 0.5 µm/px at 20×)

---

## Tests

33 tests covering color deconvolution, vacuole detection, nucleus detection, nuclear displacement logic, circularity, steatosis grading, tissue area estimation, full analysis pipeline, JSON serialization, and annotated output.

```bash
python3 -m pytest tests/ -v
# 33 passed in ~3s
```

---

## Reference

Vandenberghe S, Timmerman P, Mesotten L, Fret T, Libbrecht L, Laukens D, Geerts A, Peleman C, Geboes K, Moreels T, Ghijs I, et al. (2014). Automated image analysis of large-droplet macrovesicular steatosis, the main risk factor of primary non-function following liver transplantation. *PLoS One*. PMID: 24339411.

Key paper metrics: sensitivity 99.3%, specificity 93.7%, R² = 0.97 vs pathologist grading, across 52,000 lipid droplets in 54 digital H&E images from 9 patients.
