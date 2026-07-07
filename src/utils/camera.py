import logging
import time

import cv2
from config import settings

logger = logging.getLogger(__name__)

class CameraError(Exception):
    pass

class Camera:
    def __init__(self, camera_index: int = None, width: int = None, height: int = None, fps: int = None):
        self.camera_index = camera_index if camera_index is not None else settings.CAMERA_INDEX
        self.width = width if width is not None else settings.CAMERA_WIDTH
        self.height = height if height is not None else settings.CAMERA_HEIGHT
        self.fps = fps if fps is not None else settings.TARGET_FPS

        self._cap = None
        self._is_open = False

    def open(self) -> None:
        logger.info(f"Opening camera (index={self.camera_index})...")
        for attempt in range(1, settings.CAMERA_MAX_RETRIES + 1):
            self._cap = cv2.VideoCapture(self.camera_index)

            if self._cap.isOpened():
                self._configure_capture()
                self._is_open = True
                logger.info(
                    f"Camera opened successfully on attempt {attempt} "
                    f"(requested {self.width}x{self.height} @ {self.fps}fps)."
                )
                return

            logger.warning(
                f"Failed to open camera on attempt {attempt}/{settings.CAMERA_MAX_RETRIES}. "
                f"Retrying in {settings.CAMERA_RETRY_DELAY}s..."
            )
            self._cap.release()
            time.sleep(settings.CAMERA_RETRY_DELAY)

        raise CameraError(
            f"Could not open camera (index={self.camera_index}) after "
            f"{settings.CAMERA_MAX_RETRIES} attempts. Check that no other application "
            f"is using the camera and that camera permissions are granted."
        )
    
    def _configure_capture(self) -> None:
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        if (actual_width, actual_height) != (self.width, self.height):
            logger.warning(
                f"Camera does not support requested resolution "
                f"{self.width}x{self.height}. Using {actual_width}x{actual_height} instead."
            )

        logger.debug(f"Actual camera settings: {actual_width}x{actual_height} @ {actual_fps}fps")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._is_open = False
            logger.info("Camera released.")

    def read_frame(self):
        if not self._is_open or self._cap is None:
            raise CameraError("Camera is not open. Call open() before read_frame().")

        success, frame = self._cap.read()

        if not success or frame is None:
            logger.warning("Failed to read frame from camera.")
            return None

        return frame
    
    @property
    def is_open(self) -> bool:
        return self._is_open
    
    def __enter__(self):
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
    
if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print("Opening camera. Press 'q' to quit.")

    with Camera() as cam:
        frame_count = 0
        start_time = time.time()

        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            frame_count += 1

            cv2.imshow("Camera Test - Press 'q' to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        elapsed = time.time() - start_time
        actual_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"Captured {frame_count} frames in {elapsed:.1f}s (~{actual_fps:.1f} fps)")

    cv2.destroyAllWindows()
