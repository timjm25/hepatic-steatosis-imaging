"""
Hepatic Macrosteatosis Image Analysis
======================================
Automated quantification of large-droplet macrovesicular steatosis (ld-MaS)
in H&E-stained liver histology images.

Reference:
    Vandenberghe S et al. (2014). Automated image analysis of large-droplet
    macrovesicular steatosis, the main risk factor of primary non-function
    following liver transplantation. PLoS One. PMID: 24339411

Algorithm overview (replicating the paper's methodology):
    1. H&E color deconvolution → hematoxylin (nuclei) and vacuolar channels
    2. Vacuole segmentation via saturation + brightness thresholding in HSV space
    3. Morphological cleanup: hole-filling, boundary smoothing (ACM approximation)
    4. Connected component labeling + region property analysis
    5. Two-level decision tree:
         Level 1 — Lipid droplet vs background (area + circularity filter)
         Level 2 — Large-droplet ld-MaS vs small droplet
                   (area threshold + nuclear displacement check)
    6. Steatosis scoring: % tissue area occupied by ld-MaS vacuoles
    7. Annotated output image + JSON report
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
from skimage.filters import threshold_otsu

logger = logging.getLogger(__name__)

# ─── Physical calibration ─────────────────────────────────────────────────────

DEFAULT_PIXEL_SIZE_UM = 0.25    # µm/pixel at 40× whole-slide scanner
PIXELS_PER_UM2 = 1.0 / (DEFAULT_PIXEL_SIZE_UM ** 2)

# ─── Detection thresholds ─────────────────────────────────────────────────────

MIN_DROPLET_AREA_UM2 = 30.0      # smallest object treated as a lipid droplet
LARGE_DROPLET_AREA_UM2 = 150.0   # ld-MaS threshold (≈ 10 µm diameter circle)
MIN_CIRCULARITY = 0.55           # 0 = line, 1 = perfect circle
NUCLEAR_ANNULUS_SCALE = 1.8      # dilate droplet mask by this factor to create annular search zone
HEMATOXYLIN_NUCLEUS_THRESH = 0.30  # OD threshold for nucleus pixel in the hematoxylin channel
VAC_SATURATION_MAX = 25          # HSV saturation upper bound for vacuolar white space (0-255)
VAC_VALUE_MIN = 200              # HSV value lower bound for vacuolar white space (0-255)

# ─── Steatosis grading (Brunt/Kleiner criteria) ──────────────────────────────

GRADES = [
    (0,   5,   "None",     0),
    (5,   33,  "Mild",     1),
    (33,  66,  "Moderate", 2),
    (66,  101, "Severe",   3),
]

# Ruifrok-Johnston H&E stain vectors (optical density space, 2001)
_HE_MATRIX = np.array([
    [0.6500286, 0.7044908, 0.2860126],   # Hematoxylin
    [0.0704570, 0.9897959, 0.1274580],   # Eosin
])


# ─── Numpy serialization helper ───────────────────────────────────────────────

def _numpy_safe(obj):
    """Recursively convert numpy scalars to native Python types for JSON."""
    if isinstance(obj, dict):
        return {k: _numpy_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_numpy_safe(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class LipidDroplet:
    label: int
    area_px: int
    area_um2: float
    centroid_row: float
    centroid_col: float
    circularity: float
    is_large: bool          # area above large-droplet threshold
    nuclear_displacement: bool  # nucleus found adjacent to this droplet
    is_ld_mas: bool         # confirmed large-droplet macrovesicular steatosis


@dataclass
class AnalysisResult:
    image_path: str
    pixel_size_um: float
    total_droplets: int
    small_droplets: int
    large_droplet_count: int      # ld-MaS count
    tissue_area_px: int
    tissue_area_um2: float
    ld_mas_area_px: int
    ld_mas_area_um2: float
    steatosis_pct: float
    steatosis_grade: str
    steatosis_grade_num: int
    transplant_risk: str          # <30% safe, >30% significant risk
    droplets: List[LipidDroplet] = field(default_factory=list)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["droplets"] = [asdict(dp) for dp in self.droplets]
        return _numpy_safe(d)


# ─── Color deconvolution ──────────────────────────────────────────────────────

def _rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB to optical density."""
    rgb = np.clip(rgb.astype(np.float64), 1, 255)
    return -np.log(rgb / 255.0)


def deconvolve_he(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separate H&E image into hematoxylin and eosin channels using
    Ruifrok-Johnston color deconvolution.

    Returns (hematoxylin, eosin) as float arrays in [0, 1].
    Hematoxylin highlights cell nuclei (blue-purple staining).
    """
    od = _rgb_to_od(image)
    h, w, _ = od.shape
    stain_inv = np.linalg.pinv(_HE_MATRIX)          # 3×2 pseudo-inverse
    channels = od.reshape(-1, 3) @ stain_inv         # N×2
    channels = np.clip(channels, 0, None)
    hem = channels[:, 0].reshape(h, w)
    eos = channels[:, 1].reshape(h, w)

    def _norm(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-8)

    return _norm(hem), _norm(eos)


# ─── Vacuole segmentation ─────────────────────────────────────────────────────

def detect_vacuoles(image: np.ndarray) -> np.ndarray:
    """
    Identify lipid vacuoles (white/clear spaces where fat was dissolved
    during H&E processing) using HSV thresholding.

    Returns binary mask: True = vacuolar pixel.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)

    # Vacuoles are nearly white: very low saturation, very high brightness
    raw_mask = (saturation < VAC_SATURATION_MAX) & (value > VAC_VALUE_MIN)

    # Morphological cleanup — approximates Active Contour boundary refinement:
    # 1. Close small gaps within droplets
    # 2. Fill internal holes
    # 3. Remove isolated speckles (non-fat artefacts)
    kernel = morphology.disk(3)
    closed = morphology.binary_closing(raw_mask, kernel)
    filled = ndi.binary_fill_holes(closed)
    cleaned = morphology.remove_small_objects(filled, min_size=int(MIN_DROPLET_AREA_UM2 * PIXELS_PER_UM2))
    return cleaned.astype(bool)


# ─── Nucleus detection ────────────────────────────────────────────────────────

def detect_nuclei(hematoxylin: np.ndarray) -> np.ndarray:
    """
    Threshold the hematoxylin channel to produce a nucleus binary mask.
    Returns True where a nucleus pixel is present.
    """
    # Nuclei have strong hematoxylin signal
    try:
        thresh = threshold_otsu(hematoxylin)
        thresh = max(thresh, HEMATOXYLIN_NUCLEUS_THRESH)
    except Exception:
        thresh = HEMATOXYLIN_NUCLEUS_THRESH
    nucleus_mask = hematoxylin > thresh
    # Remove tiny noise specks
    nucleus_mask = morphology.remove_small_objects(nucleus_mask, min_size=20)
    return nucleus_mask.astype(bool)


# ─── Two-level decision tree ──────────────────────────────────────────────────

def _circularity(area: float, perimeter: float) -> float:
    """4π·area / perimeter² → 1.0 for a perfect circle."""
    if perimeter < 1e-6:
        return 0.0
    return (4 * np.pi * area) / (perimeter ** 2)


def _nuclear_displacement_present(
    droplet_mask: np.ndarray,
    nucleus_mask: np.ndarray,
) -> bool:
    """
    Check if a nucleus is displaced to the periphery of a lipid droplet.

    Large-droplet MaS pushes the hepatocyte nucleus to the cell membrane.
    We detect this by checking for nucleus pixels in an annular zone
    immediately surrounding the droplet (not inside it).
    """
    # Expand the droplet boundary by scaling its equivalent radius
    area = droplet_mask.sum()
    if area == 0:
        return False
    radius_px = np.sqrt(area / np.pi)
    dilation_px = int(radius_px * (NUCLEAR_ANNULUS_SCALE - 1.0)) + 3

    struct = morphology.disk(dilation_px)
    dilated = ndi.binary_dilation(droplet_mask, structure=struct)

    # Annular zone: dilated region minus the original droplet
    annulus = dilated & ~droplet_mask

    # Check for nucleus pixels in the annulus
    return bool((nucleus_mask & annulus).any())


def classify_droplets(
    vacuole_mask: np.ndarray,
    nucleus_mask: np.ndarray,
    pixel_size_um: float = DEFAULT_PIXEL_SIZE_UM,
) -> Tuple[List[LipidDroplet], np.ndarray, np.ndarray]:
    """
    Two-level decision tree (Vandenberghe et al. 2014):

    Level 1 — Lipid droplet vs background
        • area_um2 >= MIN_DROPLET_AREA_UM2
        • circularity >= MIN_CIRCULARITY

    Level 2 — Large-droplet ld-MaS vs small droplet
        • area_um2 >= LARGE_DROPLET_AREA_UM2  (size criterion)
        • OR nuclear displacement detected in surrounding annulus

    Returns:
        droplets      — list of LipidDroplet dataclass instances
        ld_mas_mask   — binary mask of confirmed ld-MaS regions only
        all_drop_mask — binary mask of all classified lipid droplets
    """
    px_per_um2 = 1.0 / (pixel_size_um ** 2)
    labeled = measure.label(vacuole_mask, connectivity=2)
    props = measure.regionprops(labeled)

    droplets: List[LipidDroplet] = []
    ld_mas_mask = np.zeros_like(vacuole_mask, dtype=bool)
    all_drop_mask = np.zeros_like(vacuole_mask, dtype=bool)

    for region in props:
        area_px = int(region.area)
        area_um2 = float(area_px) / px_per_um2
        circ = _circularity(float(region.area), float(region.perimeter))

        # ── Level 1: reject background blobs ─────────────────────────────────
        if area_um2 < MIN_DROPLET_AREA_UM2 or circ < MIN_CIRCULARITY:
            continue

        droplet_binary = labeled == region.label

        # ── Level 2: large-droplet classification ─────────────────────────────
        # Explicit bool() cast: skimage region properties return numpy scalars
        # (np.bool_, np.int64, np.float64) which are not JSON-serializable.
        is_large = bool(float(area_um2) >= LARGE_DROPLET_AREA_UM2)
        nuc_disp = bool(_nuclear_displacement_present(droplet_binary, nucleus_mask))
        is_ld_mas = bool(is_large or nuc_disp)

        cr, cc = region.centroid

        dp = LipidDroplet(
            label=int(region.label),
            area_px=int(area_px),
            area_um2=round(float(area_um2), 2),
            centroid_row=round(float(cr), 1),
            centroid_col=round(float(cc), 1),
            circularity=round(float(circ), 3),
            is_large=is_large,
            nuclear_displacement=nuc_disp,
            is_ld_mas=is_ld_mas,
        )
        droplets.append(dp)
        all_drop_mask |= droplet_binary
        if is_ld_mas:
            ld_mas_mask |= droplet_binary

    return droplets, ld_mas_mask, all_drop_mask


# ─── Tissue area estimation ───────────────────────────────────────────────────

def estimate_tissue_area(image: np.ndarray) -> np.ndarray:
    """
    Segment foreground tissue from slide background.
    Returns binary mask: True = tissue pixel.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Slide background is typically very bright (near-white)
    _, bg = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    tissue = ~bg.astype(bool)
    # Fill holes and remove small artefacts
    tissue = ndi.binary_fill_holes(tissue)
    tissue = morphology.remove_small_objects(tissue, min_size=500)
    return tissue


# ─── Steatosis grading ────────────────────────────────────────────────────────

def grade_steatosis(pct: float) -> Tuple[str, int]:
    for lo, hi, label, num in GRADES:
        if lo <= pct < hi:
            return label, num
    return "Severe", 3


# ─── Main analyzer ────────────────────────────────────────────────────────────

class MacrosteatosisAnalyzer:
    """
    End-to-end analyzer for large-droplet macrovesicular steatosis (ld-MaS)
    in H&E-stained liver histology images.

    Usage:
        analyzer = MacrosteatosisAnalyzer(pixel_size_um=0.25)
        result = analyzer.analyze("slide.png")
        analyzer.save_annotated("slide.png", result, "output/")
    """

    def __init__(self, pixel_size_um: float = DEFAULT_PIXEL_SIZE_UM):
        self.pixel_size_um = pixel_size_um

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(self, image_path: str) -> AnalysisResult:
        """
        Analyze a single H&E image and return a structured AnalysisResult.
        """
        image = self._load(image_path)
        logger.info("Loaded %s (%dx%d)", image_path, image.shape[1], image.shape[0])

        # Step 1 — Color deconvolution
        hematoxylin, _ = deconvolve_he(image)

        # Step 2 — Segment vacuoles and nuclei
        vacuole_mask = detect_vacuoles(image)
        nucleus_mask = detect_nuclei(hematoxylin)

        # Step 3 — Tissue area (exclude slide background)
        tissue_mask = estimate_tissue_area(image)
        tissue_area_px = int(tissue_mask.sum())
        tissue_area_um2 = tissue_area_px / (1.0 / self.pixel_size_um ** 2)

        # Only consider vacuoles inside tissue
        vacuole_mask = vacuole_mask & tissue_mask

        # Step 4 — Two-level decision tree classification
        droplets, ld_mas_mask, _ = classify_droplets(
            vacuole_mask, nucleus_mask, self.pixel_size_um
        )

        # Step 5 — Score
        ld_mas_area_px = int(ld_mas_mask.sum())
        ld_mas_area_um2 = ld_mas_area_px / (1.0 / self.pixel_size_um ** 2)
        steatosis_pct = (
            100.0 * ld_mas_area_px / tissue_area_px if tissue_area_px > 0 else 0.0
        )

        grade_label, grade_num = grade_steatosis(steatosis_pct)
        transplant_risk = (
            "High — exceeds 30% ld-MaS threshold"
            if steatosis_pct >= 30
            else "Low — below 30% ld-MaS threshold"
        )

        large_count = sum(1 for d in droplets if d.is_ld_mas)
        small_count = len(droplets) - large_count

        result = AnalysisResult(
            image_path=str(image_path),
            pixel_size_um=self.pixel_size_um,
            total_droplets=len(droplets),
            small_droplets=small_count,
            large_droplet_count=large_count,
            tissue_area_px=tissue_area_px,
            tissue_area_um2=round(tissue_area_um2, 1),
            ld_mas_area_px=ld_mas_area_px,
            ld_mas_area_um2=round(ld_mas_area_um2, 1),
            steatosis_pct=round(steatosis_pct, 2),
            steatosis_grade=grade_label,
            steatosis_grade_num=grade_num,
            transplant_risk=transplant_risk,
            droplets=droplets,
        )

        logger.info(
            "Result: %d total droplets (%d ld-MaS), %.1f%% steatosis (%s grade)",
            len(droplets), large_count, steatosis_pct, grade_label,
        )
        return result

    def save_annotated(
        self,
        image_path: str,
        result: AnalysisResult,
        output_dir: str = ".",
        save_json: bool = True,
    ) -> Dict[str, str]:
        """
        Save annotated overlay image and optional JSON report.
        Returns dict of output file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out = {}

        image = self._load(image_path)
        annotated = self._draw_annotations(image, result)

        fig_path = str(output_dir / f"{stem}_annotated.png")
        self._save_figure(image, annotated, result, fig_path)
        out["annotated"] = fig_path
        logger.info("Saved annotated image → %s", fig_path)

        if save_json:
            json_path = str(output_dir / f"{stem}_report.json")
            with open(json_path, "w") as fh:
                json.dump(result.to_dict(), fh, indent=2)
            out["report"] = json_path
            logger.info("Saved JSON report → %s", json_path)

        return out

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _load(path: str) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _draw_annotations(image: np.ndarray, result: AnalysisResult) -> np.ndarray:
        """
        Overlay droplet contours on a copy of the image.
        Green = small droplet, Red = ld-MaS.
        """
        annotated = image.copy()
        for dp in result.droplets:
            color = (220, 30, 30) if dp.is_ld_mas else (30, 200, 80)
            cx = int(dp.centroid_col)
            cy = int(dp.centroid_row)
            r = max(3, int(np.sqrt(dp.area_px / np.pi)))
            cv2.circle(annotated, (cx, cy), r, color, 2)
            if dp.nuclear_displacement:
                # Mark nucleus-displaced droplets with an extra ring
                cv2.circle(annotated, (cx, cy), r + 4, (255, 200, 0), 1)
        return annotated

    @staticmethod
    def _save_figure(
        original: np.ndarray,
        annotated: np.ndarray,
        result: AnalysisResult,
        out_path: str,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor="#1a1a2e")
        for ax in axes:
            ax.set_facecolor("#1a1a2e")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

        axes[0].imshow(original)
        axes[0].set_title("Original H&E", color="white", fontsize=13)
        axes[0].axis("off")

        axes[1].imshow(annotated)
        axes[1].set_title("ld-MaS Detection", color="white", fontsize=13)
        axes[1].axis("off")

        red_patch = mpatches.Patch(color=(220/255, 30/255, 30/255), label="ld-MaS (large-droplet)")
        green_patch = mpatches.Patch(color=(30/255, 200/255, 80/255), label="Small droplet")
        gold_patch = mpatches.Patch(color=(1, 200/255, 0), label="Nuclear displacement")
        axes[1].legend(
            handles=[red_patch, green_patch, gold_patch],
            loc="lower right", facecolor="#2a2a3e", labelcolor="white", fontsize=9,
        )

        info = (
            f"Steatosis: {result.steatosis_pct:.1f}%  |  Grade: {result.steatosis_grade}"
            f"\nld-MaS droplets: {result.large_droplet_count}  |  "
            f"Total droplets: {result.total_droplets}"
            f"\nTransplant risk: {result.transplant_risk.split('—')[0].strip()}"
        )
        fig.text(
            0.5, 0.02, info, ha="center", color="white",
            fontsize=11, bbox=dict(facecolor="#2a2a3e", edgecolor="#555", boxstyle="round,pad=0.5"),
        )

        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)


# ─── Batch analysis helper ────────────────────────────────────────────────────

def analyze_batch(
    image_paths: List[str],
    output_dir: str = "output",
    pixel_size_um: float = DEFAULT_PIXEL_SIZE_UM,
) -> List[AnalysisResult]:
    """
    Analyze a list of H&E images and save annotated outputs.
    Returns list of AnalysisResult in the same order as input.
    """
    analyzer = MacrosteatosisAnalyzer(pixel_size_um=pixel_size_um)
    results = []
    for path in image_paths:
        try:
            result = analyzer.analyze(path)
            analyzer.save_annotated(path, result, output_dir=output_dir)
            results.append(result)
        except Exception as exc:
            logger.error("Failed to analyze %s: %s", path, exc)
    return results
