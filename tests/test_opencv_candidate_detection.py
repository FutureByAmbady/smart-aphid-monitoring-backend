import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import opencv_candidate_detection as candidate_detection


class CandidateDetectionTests(unittest.TestCase):
    def test_feature_flag_is_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(candidate_detection.opencv_candidate_detection_enabled())
        with patch.dict(os.environ, {'OPENCV_CANDIDATE_DETECTION': 'TRUE'}):
            self.assertTrue(candidate_detection.opencv_candidate_detection_enabled())

    def test_candidate_duplicate_is_suppressed_but_baseline_is_kept(self):
        baseline = [{
            'xyxy': [10.0, 10.0, 30.0, 30.0],
            'confidence': 0.8,
            'class_id': 0,
        }]
        crops = [
            {'xyxy': [11.0, 11.0, 29.0, 29.0], 'confidence': 0.7, 'class_id': 0},
            {'xyxy': [100.0, 100.0, 120.0, 120.0], 'confidence': 0.6, 'class_id': 0},
            {'xyxy': [11.0, 11.0, 29.0, 29.0], 'confidence': 0.5, 'class_id': 0},
        ]

        final, additions = candidate_detection._merge_candidate_detections(
            baseline,
            crops,
        )

        self.assertEqual(final, [baseline[0], crops[1]])
        self.assertEqual(additions, [crops[1]])

    def test_crop_box_maps_to_sheet_coordinates(self):
        mapped = candidate_detection._map_crop_box_to_sheet(
            [20.0, 40.0, 40.0, 60.0],
            (10, 20, 110, 120),
            2.0,
            2.0,
            (200, 300, 3),
        )

        np.testing.assert_allclose(mapped, [20.0, 40.0, 30.0, 50.0])

    def test_result_image_contains_only_the_sticky_sheet_crop(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / 'source.png'
        output = Path(temporary_directory.name) / 'result.png'
        original = np.zeros((90, 160, 3), dtype=np.uint8)
        sheet = np.full((80, 120, 3), (0, 220, 220), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(source), original))

        detector = SimpleNamespace(
            REFERENCE_WIDTH=16,
            REFERENCE_HEIGHT=9,
            crop_sticky_sheet=lambda image: sheet,
            find_candidates=lambda image, classifier, image_name: [],
        )
        model = SimpleNamespace(
            names={},
            predict=lambda **kwargs: [SimpleNamespace(boxes=[])],
        )

        with patch.object(
            candidate_detection,
            '_load_detector_modules',
            return_value=(detector, object()),
        ):
            detection = candidate_detection.run_opencv_candidate_detection(
                source,
                output,
                model,
                0.13,
            )

        result_image = cv2.imread(str(output))
        self.assertEqual(result_image.shape, sheet.shape)
        np.testing.assert_array_equal(result_image, sheet)
        self.assertEqual(detection['count'], 0)
        self.assertEqual(cv2.imread(str(source)).shape, original.shape)

    def test_invalid_non_yellow_crop_is_rejected(self):
        image = np.zeros((40, 60, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, 'yellow-sheet coverage'):
            candidate_detection._validate_sheet_crop(image)

    def test_side_background_is_trimmed_to_yellow_sheet(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[:, 3:97] = (0, 220, 220)

        cropped = candidate_detection._trim_sheet_side_background(image)

        self.assertEqual(cropped.shape, (100, 94, 3))
        self.assertTrue(np.all(cropped[:, :, 1] == 220))

    def test_classical_mode_counts_only_large_and_small_as_confirmed(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "field.png"
        output = Path(temporary_directory.name) / "annotated.jpg"
        image = np.zeros((700, 900, 3), dtype=np.uint8)
        cv2.rectangle(image, (100, 10), (850, 690), (0, 255, 255), -1)
        cv2.rectangle(image, (180, 160), (203, 183), (0, 0, 0), -1)
        cv2.rectangle(image, (380, 300), (391, 311), (0, 0, 0), -1)
        cv2.rectangle(image, (620, 500), (624, 504), (0, 0, 0), -1)
        self.assertTrue(cv2.imwrite(str(source), image))
        original_bytes = source.read_bytes()

        with patch.dict(os.environ, {"OPENCV_CROP_CLASSIFIER": "false"}):
            result = candidate_detection.run_classical_opencv_detection(source, output)

        self.assertEqual(result["large_count"], 1)
        self.assertEqual(result["small_count"], 1)
        self.assertEqual(result["unverified_candidate_count"], 1)
        self.assertEqual(result["debris_count"], 0)
        # Only blue (small aphid) boxes count toward aphid total, while large red boxes remain drawn
        self.assertEqual(result["count"], 1)
        self.assertEqual(source.read_bytes(), original_bytes)
        annotated = cv2.imread(str(output))
        self.assertLess(annotated.shape[1], image.shape[1])
        self.assertLess(annotated.shape[0], image.shape[0])
        # Verify red large-insect bounding box pixels exist on the annotated image
        red_mask = (annotated[:, :, 2] > 200) & (annotated[:, :, 0] < 60) & (annotated[:, :, 1] < 60)
        self.assertGreater(int(np.count_nonzero(red_mask)), 20)

    def test_classical_mode_rejects_faint_shadows_and_horizontal_glue_creases(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / "sheet.png"
        output = Path(temporary_directory.name) / "annotated.jpg"

        image = np.full((700, 900, 3), (0, 235, 245), dtype=np.uint8)
        # Faint shadow (diff ~30 < min_peak_difference=42): should be ignored
        cv2.rectangle(image, (180, 180), (205, 200), (0, 205, 215), -1)
        # Hollow wide horizontal glue crease (width > 50, aspect >= 2, sparse fill): should be debris
        cv2.rectangle(image, (350, 300), (470, 324), (20, 40, 40), 2)
        # Real ~1.5 mm dark aphid (~12x12 px solid blob): should be confirmed small
        cv2.rectangle(image, (600, 420), (610, 430), (20, 25, 30), -1)
        self.assertTrue(cv2.imwrite(str(source), image))

        with patch.dict(os.environ, {"OPENCV_CROP_CLASSIFIER": "false"}):
            result = candidate_detection.run_classical_opencv_detection(source, output)
        self.assertEqual(result["small_count"], 1)
        self.assertEqual(result["large_count"], 0)
        self.assertEqual(result["debris_count"], 1)
        self.assertEqual(result["count"], 1)

    def test_crop_classifier_pipeline_scores_real_image_when_available(self):
        sample_path = Path(
            r"C:\SmartInsectDetector\backend\uploads\PI5-001\2026-12-04\04-05-00-716441-PM_ATTEMPT-1.jpg"
        )
        if not sample_path.is_file() or not candidate_detection.crop_classifier_enabled():
            self.skipTest("Real sample image or trained crop classifier weights not present")
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        output = Path(temporary_directory.name) / "classified.jpg"

        result = candidate_detection.run_classical_opencv_detection(sample_path, output)
        self.assertGreater(result["count"], 15)
        self.assertGreater(result["confidence"], 0.4)
        self.assertTrue(output.is_file())

    def test_onnx_classifier_matches_pytorch_and_works_without_torch(self):
        import insect_crop_classifier as icc

        sample_path = Path(
            r"C:\SmartInsectDetector\backend\uploads\PI5-001\2026-12-04\04-05-00-716441-PM_ATTEMPT-1.jpg"
        )
        if not sample_path.is_file() or not icc.DEFAULT_ONNX_PATH.is_file() or not icc.DEFAULT_MODEL_PATH.is_file():
            self.skipTest("Sample image or classifier weights (.pt/.onnx) not present")

        image = cv2.imread(str(sample_path))
        sheet = candidate_detection.crop_yellow_sheet(image)
        detections, mask = candidate_detection.detect_candidates(
            sheet, candidate_detection._CLASSICAL_CONFIG
        )
        detections = candidate_detection.classify(
            detections, candidate_detection._CLASSICAL_CONFIG, sheet.shape[1]
        )
        confirmed = [d for d in detections if d["category"] in ("large", "small")][:8]
        gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
        bg = cv2.medianBlur(gray, candidate_detection._CLASSICAL_CONFIG["median_blur_kernel"])
        diff_map = cv2.subtract(bg, gray)

        onnx_probs = icc.score_candidate_crops(
            sheet, diff_map, mask, confirmed, model_path=icc.DEFAULT_ONNX_PATH
        )
        self.assertIsNotNone(onnx_probs)
        self.assertEqual(len(onnx_probs), len(confirmed))

        with patch.object(icc, "ort", None):
            pt_probs = icc.score_candidate_crops(
                sheet, diff_map, mask, confirmed, model_path=icc.DEFAULT_MODEL_PATH
            )
        self.assertIsNotNone(pt_probs)
        for p_onnx, p_pt in zip(onnx_probs, pt_probs):
            self.assertAlmostEqual(p_onnx, p_pt, places=4)

        with patch.object(icc, "torch", None):
            self.assertTrue(icc.crop_classifier_enabled())
            cloud_probs = icc.score_candidate_crops(sheet, diff_map, mask, confirmed)
        self.assertEqual(cloud_probs, onnx_probs)

    def test_classical_mode_normalizes_dim_uneven_lighting(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        source = Path(temporary_directory.name) / 'dim_sheet.png'
        output = Path(temporary_directory.name) / 'dim_result.png'

        # Bright top half, dim shadowed bottom half (~50% brightness) with an insect
        sheet = np.full((300, 300, 3), (0, 210, 210), dtype=np.uint8)
        sheet[150:, :] = (0, 100, 100)
        # Raw bg-gray in bottom half would be ~35 (< min_peak_difference=42),
        # but normalized sheet brings it above threshold.
        cv2.circle(sheet, (150, 220), 6, (0, 62, 62), -1)
        self.assertTrue(cv2.imwrite(str(source), sheet))

        with patch.object(candidate_detection, 'crop_classifier_enabled', return_value=False):
            result = candidate_detection.run_classical_opencv_detection(source, output)

        self.assertEqual(result['small_count'], 1)
        self.assertEqual(result['count'], 1)
        self.assertTrue(output.is_file())


if __name__ == '__main__':
    unittest.main()
