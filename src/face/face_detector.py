import logging
import os

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import settings

logger = logging.getLogger(__name__)


class FaceBoundingBox:
    """Simple container for a detected face's bounding box, in pixel coordinates."""

    def __init__(self, x: int, y: int, width: int, height: int, confidence: float):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.confidence = confidence

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    def __repr__(self):
        return (f"FaceBoundingBox(x={self.x}, y={self.y}, w={self.width}, h={self.height}, "
                f"confidence={self.confidence:.2f})")


class FaceDetector:
    def __init__(self):
        model_path = getattr(settings, "FACE_MODEL_PATH", None)
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Face detection model not found at '{model_path}'. "
                f"Download it first, e.g.:\n"
                f"  curl -L -o models/blaze_face_short_range.tflite "
                f"https://storage.googleapis.com/mediapipe-models/face_detector/"
                f"blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=settings.FACE_DETECTION_MIN_CONFIDENCE,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(options)

        self._consecutive_lost_frames = 0
        logger.info(
            f"FaceDetector initialized (Tasks API, model={model_path}, "
            f"min_confidence={settings.FACE_DETECTION_MIN_CONFIDENCE})"
        )

    def detect(self, frame) -> FaceBoundingBox:
        """
        Detects the most confident face in the frame.
        Returns a FaceBoundingBox in pixel coordinates, or None if no face is detected.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._detector.detect(mp_image)

        if not result.detections:
            self._consecutive_lost_frames += 1
            if self._consecutive_lost_frames == settings.FACE_LOST_FRAME_THRESHOLD:
                logger.warning(
                    f"No face detected for {settings.FACE_LOST_FRAME_THRESHOLD} consecutive frames."
                )
            return None

        self._consecutive_lost_frames = 0

        # Pick the detection with the highest confidence score
        best_detection = max(result.detections, key=lambda d: d.categories[0].score)
        bbox = best_detection.bounding_box  # Already in pixel coordinates for Tasks API

        x = max(0, bbox.origin_x)
        y = max(0, bbox.origin_y)
        width = bbox.width
        height = bbox.height

        frame_height, frame_width = frame.shape[:2]
        width = min(width, frame_width - x)
        height = min(height, frame_height - y)

        confidence = best_detection.categories[0].score

        return FaceBoundingBox(x, y, width, height, confidence=confidence)

    @property
    def is_face_currently_lost(self) -> bool:
        return self._consecutive_lost_frames >= settings.FACE_LOST_FRAME_THRESHOLD

    def close(self):
        self._detector.close()
        logger.info("FaceDetector closed.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


# ------------------------------------------------------------
# Standalone test: shows live camera feed with face bounding box overlay
# ------------------------------------------------------------
if __name__ == "__main__":
    import logging as _logging
    from utils.camera import Camera

    _logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print("Opening camera with face detection. Press 'q' to quit.")

    with Camera() as cam, FaceDetector() as detector:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            face = detector.detect(frame)

            if face is not None:
                cv2.rectangle(frame, (face.x, face.y), (face.x2, face.y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"{face.confidence:.2f}", (face.x, face.y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
            else:
                cv2.putText(
                    frame, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )

            cv2.imshow("Face Detection Test - Press 'q' to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()
