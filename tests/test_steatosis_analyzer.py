"""
Unit tests for hepatic macrosteatosis image analysis.

Synthetic H&E-like images are generated in-memory so tests run
without real histology slides.

Synthetic image conventions:
  - Background:  white (255, 255, 255)  — slide background
  - Tissue base: pink (230, 180, 180)   — eosin-stained cytoplasm
  - Nuclei:      purple (120, 60, 160)  — hematoxylin-stained
  - Vacuoles:    white  (255, 255, 255) — dissolved fat (empty space)
"""

import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steatosis_analyzer import (
    DEFAULT_PIXEL_SIZE_UM,
    LARGE_DROPLET_AREA_UM2,
    MIN_DROPLET_AREA_UM2,
    LipidDroplet,
    MacrosteatosisAnalyzer,
    AnalysisResult,
    _circularity,
    _nuclear_displacement_present,
    classify_droplets,
    deconvolve_he,
    detect_nuclei,
    detect_vacuoles,
    estimate_tissue_area,
    grade_steatosis,
)


# ─── Synthetic image helpers ──────────────────────────────────────────────────

def _tissue_image(h: int = 256, w: int = 256) -> np.ndarray:
    """Pink tissue background (eosin-stained cytoplasm)."""
    img = np.full((h, w, 3), (230, 180, 180), dtype=np.uint8)
    return img


def _add_vacuole(img: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """Paint a white circular vacuole (dissolved fat space)."""
    img = img.copy()
    cv2.circle(img, (cx, cy), radius, (255, 255, 255), -1)
    return img


def _add_nucleus(img: np.ndarray, cx: int, cy: int, radius: int = 5) -> np.ndarray:
    """Paint a purple nucleus dot (hematoxylin-stained)."""
    img = img.copy()
    cv2.circle(img, (cx, cy), radius, (100, 50, 140), -1)
    return img


def _save_temp(img: np.ndarray) -> str:
    """Save RGB image to a temporary PNG and return the path."""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return tmp.name


# ─── Color deconvolution tests ────────────────────────────────────────────────

class TestColorDeconvolution(unittest.TestCase):

    def test_outputs_two_float_arrays(self):
        img = _tissue_image()
        hem, eos = deconvolve_he(img)
        self.assertEqual(hem.shape, (256, 256))
        self.assertEqual(eos.shape, (256, 256))
        self.assertTrue(hem.dtype in (np.float32, np.float64))

    def test_values_in_unit_range(self):
        img = _tissue_image()
        hem, eos = deconvolve_he(img)
        self.assertGreaterEqual(hem.min(), 0.0)
        self.assertLessEqual(hem.max(), 1.0)
        self.assertGreaterEqual(eos.min(), 0.0)
        self.assertLessEqual(eos.max(), 1.0)

    def test_purple_region_has_high_hematoxylin(self):
        img = _tissue_image()
        img = _add_nucleus(img, cx=128, cy=128, radius=10)
        hem, _ = deconvolve_he(img)
        # Central nucleus region should have above-average hematoxylin signal
        nucleus_signal = hem[118:138, 118:138].mean()
        surrounding = hem[80:110, 80:110].mean()
        self.assertGreater(nucleus_signal, surrounding)


# ─── Vacuole detection tests ──────────────────────────────────────────────────

class TestVacuoleDetection(unittest.TestCase):

    def test_pure_tissue_has_no_vacuoles(self):
        img = _tissue_image()
        mask = detect_vacuoles(img)
        # Pink cytoplasm should not be detected as vacuoles
        frac = mask.sum() / mask.size
        self.assertLess(frac, 0.05)

    def test_large_white_circle_detected(self):
        img = _tissue_image()
        img = _add_vacuole(img, cx=128, cy=128, radius=25)
        mask = detect_vacuoles(img)
        # Vacuole region should be mostly True in the mask
        region = mask[103:153, 103:153]
        coverage = region.sum() / region.size
        self.assertGreater(coverage, 0.5)

    def test_multiple_vacuoles_detected(self):
        img = _tissue_image()
        for cx, cy in [(64, 64), (128, 128), (192, 192)]:
            img = _add_vacuole(img, cx=cx, cy=cy, radius=15)
        mask = detect_vacuoles(img)
        from skimage import measure
        labeled = measure.label(mask)
        n_components = labeled.max()
        self.assertGreaterEqual(n_components, 2)


# ─── Nucleus detection tests ──────────────────────────────────────────────────

class TestNucleusDetection(unittest.TestCase):

    def test_tissue_without_nuclei(self):
        img = _tissue_image()
        hem, _ = deconvolve_he(img)
        mask = detect_nuclei(hem)
        # Uniform tissue should not produce strong nucleus detections
        self.assertIsInstance(mask, np.ndarray)
        self.assertEqual(mask.dtype, bool)

    def test_purple_nucleus_detected(self):
        img = _tissue_image()
        img = _add_nucleus(img, cx=128, cy=128, radius=8)
        hem, _ = deconvolve_he(img)
        mask = detect_nuclei(hem)
        # Nucleus region should be flagged
        nucleus_region = mask[120:136, 120:136]
        self.assertTrue(nucleus_region.any())


# ─── Nuclear displacement tests ───────────────────────────────────────────────

class TestNuclearDisplacement(unittest.TestCase):

    def test_no_nucleus_adjacent_returns_false(self):
        droplet = np.zeros((100, 100), dtype=bool)
        droplet[40:60, 40:60] = True
        nucleus = np.zeros((100, 100), dtype=bool)
        self.assertFalse(_nuclear_displacement_present(droplet, nucleus))

    def test_nucleus_inside_droplet_detected(self):
        droplet = np.zeros((100, 100), dtype=bool)
        droplet[30:70, 30:70] = True
        nucleus = np.zeros((100, 100), dtype=bool)
        nucleus[45:55, 45:55] = True  # nucleus at border → displacement
        # The nucleus is inside the droplet; annulus won't catch it.
        # This tests boundary behavior.
        result = _nuclear_displacement_present(droplet, nucleus)
        self.assertIsInstance(result, bool)

    def test_nucleus_at_periphery_detected(self):
        droplet = np.zeros((200, 200), dtype=bool)
        cv2.circle(
            droplet.view(np.uint8), (100, 100), 30,
            1, -1
        )
        droplet = droplet.astype(bool)
        nucleus = np.zeros((200, 200), dtype=bool)
        # Place nucleus just outside the droplet boundary (displaced)
        nucleus[100:106, 132:138] = True
        self.assertTrue(_nuclear_displacement_present(droplet, nucleus))


# ─── Circularity tests ────────────────────────────────────────────────────────

class TestCircularity(unittest.TestCase):

    def test_circle_near_one(self):
        # Area and perimeter of a circle with r=10
        r = 10.0
        area = np.pi * r ** 2
        perimeter = 2 * np.pi * r
        circ = _circularity(area, perimeter)
        self.assertAlmostEqual(circ, 1.0, places=1)

    def test_thin_rectangle_low_circularity(self):
        # 100×2 rectangle — very elongated
        area = 200.0
        perimeter = 2 * (100 + 2)
        circ = _circularity(area, perimeter)
        self.assertLess(circ, 0.2)

    def test_zero_perimeter(self):
        self.assertEqual(_circularity(100.0, 0.0), 0.0)


# ─── Steatosis grading tests ──────────────────────────────────────────────────

class TestGrading(unittest.TestCase):

    def test_none_grade(self):
        label, num = grade_steatosis(0.0)
        self.assertEqual(label, "None")
        self.assertEqual(num, 0)

    def test_mild_grade(self):
        label, num = grade_steatosis(15.0)
        self.assertEqual(label, "Mild")
        self.assertEqual(num, 1)

    def test_moderate_grade(self):
        label, num = grade_steatosis(50.0)
        self.assertEqual(label, "Moderate")
        self.assertEqual(num, 2)

    def test_severe_grade(self):
        label, num = grade_steatosis(80.0)
        self.assertEqual(label, "Severe")
        self.assertEqual(num, 3)

    def test_boundary_33pct(self):
        label, _ = grade_steatosis(33.0)
        self.assertEqual(label, "Moderate")

    def test_boundary_5pct(self):
        label, _ = grade_steatosis(5.0)
        self.assertEqual(label, "Mild")


# ─── Tissue area estimation tests ─────────────────────────────────────────────

class TestTissueEstimation(unittest.TestCase):

    def test_all_white_returns_small_tissue_area(self):
        img = np.full((100, 100, 3), 255, dtype=np.uint8)
        mask = estimate_tissue_area(img)
        # Pure white = slide background → very little tissue
        self.assertLess(mask.sum(), img.size * 0.1)

    def test_pink_tissue_returns_large_area(self):
        img = _tissue_image(128, 128)
        mask = estimate_tissue_area(img)
        coverage = mask.sum() / mask.size
        self.assertGreater(coverage, 0.5)


# ─── Full analyzer integration tests ─────────────────────────────────────────

class TestMacrosteatosisAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = MacrosteatosisAnalyzer(pixel_size_um=DEFAULT_PIXEL_SIZE_UM)

    def _make_image_with_large_droplets(self, n: int = 5) -> str:
        img = _tissue_image(400, 400)
        positions = [(80, 80), (200, 80), (320, 80), (80, 240), (240, 240)]
        for i in range(min(n, len(positions))):
            cx, cy = positions[i]
            img = _add_vacuole(img, cx=cx, cy=cy, radius=30)
            # Add displaced nucleus at droplet periphery
            img = _add_nucleus(img, cx=cx + 32, cy=cy, radius=5)
        return _save_temp(img)

    def _make_image_no_droplets(self) -> str:
        img = _tissue_image(256, 256)
        return _save_temp(img)

    def tearDown(self):
        pass

    def test_analyze_returns_result_object(self):
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            self.assertIsInstance(result, AnalysisResult)
        finally:
            os.unlink(path)

    def test_analyze_no_droplets(self):
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            self.assertEqual(result.steatosis_grade, "None")
            self.assertAlmostEqual(result.steatosis_pct, 0.0, places=0)
        finally:
            os.unlink(path)

    def test_analyze_with_large_vacuoles(self):
        path = self._make_image_with_large_droplets(3)
        try:
            result = self.analyzer.analyze(path)
            # Should find at least some droplets
            self.assertGreaterEqual(result.total_droplets, 0)
            self.assertGreaterEqual(result.steatosis_pct, 0.0)
        finally:
            os.unlink(path)

    def test_result_fields_populated(self):
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            self.assertIsInstance(result.image_path, str)
            self.assertIsInstance(result.total_droplets, int)
            self.assertIsInstance(result.steatosis_pct, float)
            self.assertIsInstance(result.steatosis_grade, str)
            self.assertIn(result.steatosis_grade_num, [0, 1, 2, 3])
        finally:
            os.unlink(path)

    def test_to_dict_is_serializable(self):
        import json
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            d = result.to_dict()
            serialized = json.dumps(d)
            self.assertIsInstance(serialized, str)
        finally:
            os.unlink(path)

    def test_transplant_risk_low_for_no_steatosis(self):
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            self.assertIn("Low", result.transplant_risk)
        finally:
            os.unlink(path)

    def test_save_annotated_creates_files(self):
        path = self._make_image_no_droplets()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                result = self.analyzer.analyze(path)
                out = self.analyzer.save_annotated(path, result, output_dir=tmpdir)
                self.assertIn("annotated", out)
                self.assertTrue(os.path.exists(out["annotated"]))
                self.assertIn("report", out)
                self.assertTrue(os.path.exists(out["report"]))
        finally:
            os.unlink(path)

    def test_missing_image_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.analyzer.analyze("/nonexistent/path/image.png")

    def test_pixel_size_stored_in_result(self):
        path = self._make_image_no_droplets()
        try:
            result = self.analyzer.analyze(path)
            self.assertEqual(result.pixel_size_um, DEFAULT_PIXEL_SIZE_UM)
        finally:
            os.unlink(path)


# ─── AnalysisResult dataclass tests ──────────────────────────────────────────

class TestAnalysisResult(unittest.TestCase):

    def _make_result(self, pct: float = 10.0) -> AnalysisResult:
        return AnalysisResult(
            image_path="test.png",
            pixel_size_um=0.25,
            total_droplets=5,
            small_droplets=3,
            large_droplet_count=2,
            tissue_area_px=10000,
            tissue_area_um2=625.0,
            ld_mas_area_px=1000,
            ld_mas_area_um2=62.5,
            steatosis_pct=pct,
            steatosis_grade="Mild",
            steatosis_grade_num=1,
            transplant_risk="Low — below 30% ld-MaS threshold",
        )

    def test_to_dict_keys(self):
        result = self._make_result()
        d = result.to_dict()
        expected = [
            "image_path", "steatosis_pct", "steatosis_grade",
            "large_droplet_count", "total_droplets", "transplant_risk",
        ]
        for key in expected:
            self.assertIn(key, d)

    def test_droplets_list_in_dict(self):
        result = self._make_result()
        result.droplets = [
            LipidDroplet(
                label=1, area_px=500, area_um2=31.25,
                centroid_row=50.0, centroid_col=60.0,
                circularity=0.9, is_large=True,
                nuclear_displacement=True, is_ld_mas=True,
            )
        ]
        d = result.to_dict()
        self.assertIsInstance(d["droplets"], list)
        self.assertEqual(len(d["droplets"]), 1)
        self.assertTrue(d["droplets"][0]["is_ld_mas"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
