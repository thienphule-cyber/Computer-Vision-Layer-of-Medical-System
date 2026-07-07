import logging

import numpy as np

from config import settings
from face.face_detector import FaceBoundingBox

logger = logging.getLogger(__name__)

def extract_roi(frame, face: FaceBoundingBox):
    if settings.ROI_REGION == "forehead":
        return _extract_forehead_roi(frame, face)
    elif settings.ROI_REGION == "cheeks":
        return _extract_cheeks_roi(frame, face)
    else:
        raise ValueError(f"Unknown ROI_REGION setting: {settings.ROI_REGION}")
    
def _extract_forehead_roi(frame, face: FaceBoundingBox):
    roi_top = face.y + int(face.height * settings.ROI_FOREHEAD_TOP_RATIO)
    roi_height = int(face.height * settings.ROI_FOREHEAD_HEIGHT_RATIO)
    roi_bottom = roi_top + roi_height

    roi_width = int(face.width * settings.ROI_FOREHEAD_WIDTH_RATIO)
    roi_left = face.x + (face.width - roi_width) // 2
    roi_right = roi_left + roi_width

    roi = _safe_crop(frame, roi_left, roi_top, roi_right, roi_bottom)

    if roi is None:
        logger.debug("Forehead ROI extraction resulted in an empty region.")

    return roi

def _extract_cheeks_roi(frame, face: FaceBoundingBox):
    cheek_width = int(face.width * settings.ROI_CHEEK_WIDTH_RATIO)
    cheek_height = int(face.height * settings.ROI_CHEEK_HEIGHT_RATIO)

    # Vertical position: roughly mid-face (below eyes, above mouth)
    cheek_top = face.y + int(face.height * 0.55)
    cheek_bottom = cheek_top + cheek_height

    # Left cheek (on the viewer's left side of the face, i.e. the subject's right cheek)
    left_cheek_left = face.x + int(face.width * 0.10)
    left_cheek_right = left_cheek_left + cheek_width

    # Right cheek
    right_cheek_right = face.x2 - int(face.width * 0.10)
    right_cheek_left = right_cheek_right - cheek_width

    left_roi = _safe_crop(frame, left_cheek_left, cheek_top, left_cheek_right, cheek_bottom)
    right_roi = _safe_crop(frame, right_cheek_left, cheek_top, right_cheek_right, cheek_bottom)

    if left_roi is None or right_roi is None:
        logger.debug("Cheeks ROI extraction resulted in an empty region.")
        return None

    # Combine both cheek regions into a single array for uniform downstream processing
    if left_roi.shape[0] != right_roi.shape[0]:
        min_height = min(left_roi.shape[0], right_roi.shape[0])
        left_roi = left_roi[:min_height, :, :]
        right_roi = right_roi[:min_height, :, :]

    combined_roi = np.concatenate([left_roi, right_roi], axis=1)
    return combined_roi

def _safe_crop(frame, left: int, top: int, right: int, bottom: int):
    frame_height, frame_width = frame.shape[:2]

    left = max(0, left)
    top = max(0, top)
    right = min(frame_width, right)
    bottom = min(frame_height, bottom)

    if right <= left or bottom <= top:
        return None

    return frame[top:bottom, left:right]

if __name__ == "__main__":
    import logging as _logging
    import cv2

    from utils.camera import Camera
    from face.face_detector import FaceDetector

    _logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    print(f"Testing ROI extraction (mode: {settings.ROI_REGION}). Press 'q' to quit.")

    with Camera() as cam, FaceDetector() as detector:
        while True:
            frame = cam.read_frame()
            if frame is None:
                continue

            face = detector.detect(frame)

            if face is not None:
                cv2.rectangle(frame, (face.x, face.y), (face.x2, face.y2), (0, 255, 0), 1)

                roi = extract_roi(frame, face)
                if roi is not None:
                    mean_color = roi.mean(axis=(0, 1))
                    cv2.putText(
                        frame, f"ROI mean BGR: {mean_color.astype(int)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
                    )
                    cv2.imshow("ROI Preview", roi)
            else:
                cv2.putText(
                    frame, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )

            cv2.imshow("ROI Extraction Test - Press 'q' to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()
