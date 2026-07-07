import logging
from config import settings
logger = logging.getLogger(__name__)

class MotionDetector:
    def __init__(self):
        self._last_position = None
        self._still_frame_count = 0
    
    def check_motion(self, face) -> tuple:
        current_position = (face.x, face.y)

        if self._last_position is None:
            self._last_position = current_position
            self._still_frame_count = 0
            return False, "Establishing baseline position"

        dx = abs(current_position[0] - self._last_position[0])
        dy = abs(current_position[1] - self._last_position[1])
        displacement = (dx ** 2 + dy ** 2) ** 0.5

        self._last_position = current_position

        if displacement > settings.MOTION_MAX_DISPLACEMENT:
            self._still_frame_count = 0
            return False, f"Please keep still (displacement={displacement:.1f}px)"

        self._still_frame_count += 1

        if self._still_frame_count < settings.MOTION_CONSECUTIVE_STILL_REQUIRED:
            return False, f"Stabilizing ({self._still_frame_count}/{settings.MOTION_CONSECUTIVE_STILL_REQUIRED})"

        return True, "OK"
    
    def reset(self):
        self._last_position = None
        self._still_frame_count = 0