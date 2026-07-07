import logging
import numpy as np

from config import settings
logger = logging.getLogger(__name__)

def assess_lighting(roi: np.ndarray) -> tuple:
    if roi is None or roi.size == 0:
        return False, "No ROI available"

    gray = np.mean(roi, axis=2) if roi.ndim == 3 else roi
    mean_brightness = float(np.mean(gray))

    if mean_brightness < settings.LIGHTING_MIN_BRIGHTNESS:
        return False, f"Lighting too low (brightness={mean_brightness:.1f})"

    if mean_brightness > settings.LIGHTING_MAX_BRIGHTNESS:
        return False, f"Lighting too bright/overexposed (brightness={mean_brightness:.1f})"

    return True, "OK"