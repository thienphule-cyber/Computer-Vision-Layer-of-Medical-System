import numpy as np
import pytest

from face.face_detector import FaceBoundingBox
from face.roi_extractor import extract_roi, _safe_crop
from config import settings

class TestFaceBoundingBox:
    def test_basic_properties(self):
        box = FaceBoundingBox(x=100, y=50, width=200, height=250, confidence=0.95)
        assert box.x == 100
        assert box.y == 50
        assert box.width == 200
        assert box.height == 250
        assert box.confidence == 0.95

    def test_x2_y2_computed_correctly(self):
        box = FaceBoundingBox(x=100, y=50, width=200, height=250, confidence=0.9)
        assert box.x2 == 300
        assert box.y2 == 300

    def test_repr_contains_key_fields(self):
        box = FaceBoundingBox(x=10, y=20, width=30, height=40, confidence=0.8)
        text = repr(box)
        assert "x=10" in text
        assert "y=20" in text
        assert "confidence=0.80" in text

class TestSafeCrop:
    def test_crop_within_bounds(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cropped = _safe_crop(frame, left=100, top=100, right=200, bottom=200)
        assert cropped is not None
        assert cropped.shape == (100, 100, 3)

    def test_crop_clamped_to_frame_edges(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Request a region that extends beyond the frame boundaries
        cropped = _safe_crop(frame, left=-50, top=-50, right=700, bottom=500)
        assert cropped is not None
        assert cropped.shape == (480, 640, 3)  # Clamped to full frame size

    def test_invalid_region_returns_none(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # right <= left -> invalid
        cropped = _safe_crop(frame, left=300, top=100, right=200, bottom=200)
        assert cropped is None

    def test_region_entirely_outside_frame_returns_none(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cropped = _safe_crop(frame, left=700, top=100, right=800, bottom=200)
        assert cropped is None

class TestExtractRoiForehead:
    def setup_method(self):
        settings.ROI_REGION = "forehead"

    def test_forehead_roi_extracted_for_centered_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceBoundingBox(x=200, y=100, width=200, height=250, confidence=0.9)

        roi = extract_roi(frame, face)

        assert roi is not None
        assert roi.shape[0] > 0
        assert roi.shape[1] > 0

    def test_forehead_roi_is_narrower_than_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceBoundingBox(x=200, y=100, width=200, height=250, confidence=0.9)

        roi = extract_roi(frame, face)

        # Forehead ROI width should be a fraction of face width, per settings
        expected_width = int(face.width * settings.ROI_FOREHEAD_WIDTH_RATIO)
        assert roi.shape[1] == expected_width

    def test_forehead_roi_returns_none_for_degenerate_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Zero-sized face box -> ROI should be empty/invalid
        face = FaceBoundingBox(x=100, y=100, width=0, height=0, confidence=0.9)

        roi = extract_roi(frame, face)
        assert roi is None

class TestExtractRoiCheeks:
    def setup_method(self):
        settings.ROI_REGION = "cheeks"

    def teardown_method(self):
        settings.ROI_REGION = "forehead"
    
    def test_cheeks_roi_extracted_and_combined(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceBoundingBox(x=150, y=100, width=250, height=300, confidence=0.9)

        roi = extract_roi(frame, face)

        assert roi is not None
        assert roi.shape[0] > 0
        assert roi.shape[1] > 0

    def test_cheeks_roi_returns_none_for_degenerate_face(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceBoundingBox(x=100, y=100, width=0, height=0, confidence=0.9)

        roi = extract_roi(frame, face)
        assert roi is None

class TestExtractRoiInvalidMode:
    def test_unknown_roi_region_raises(self):
        original = settings.ROI_REGION
        try:
            settings.ROI_REGION = "not_a_real_mode"
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            face = FaceBoundingBox(x=100, y=100, width=200, height=200, confidence=0.9)

            with pytest.raises(ValueError):
                extract_roi(frame, face)
        finally:
            settings.ROI_REGION = original