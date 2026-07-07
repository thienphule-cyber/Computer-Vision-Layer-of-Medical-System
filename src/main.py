import logging
import signal
import sys
import time

import cv2

from config import settings
from utils.logger import setup_logging
from utils.camera import Camera, CameraError
from face.face_detector import FaceDetector
from face.roi_extractor import extract_roi
from rppg.signal_extraction import SignalBuffer, extract_signal_value
from rppg.heart_rate_estimator import HeartRateEstimator
from rppg.lighting_assessment import assess_lighting
from rppg.motion_detection import MotionDetector
from mqtt.mqtt_publisher import MQTTPublisher
from voice.voice_recognizer import VoiceRecognizer, VoiceRecognizerError
from serial_comm.serial_sender import SerialSender, SerialSenderError


setup_logging()
logger = logging.getLogger(__name__)

_shutdown_requested = False


def handle_shutdown(signum, frame):
    global _shutdown_requested
    logger.info("Shutdown signal received. Stopping Computer Vision Layer...")
    _shutdown_requested = True


def run_startup_checks(serial_sender: SerialSender, publisher: MQTTPublisher) -> bool:
    """
    Giai doan 1: System Boot self-check.
    Returns True if all components are ready, False otherwise.
    """
    logger.info("Running startup self-check...")

    # Camera check
    try:
        with Camera() as cam:
            frame = cam.read_frame()
            if frame is None:
                logger.error("Startup check failed: camera opened but returned no frame.")
                return False
        logger.info("Camera check: OK")
    except CameraError as e:
        logger.error(f"Startup check failed: camera unavailable ({e})")
        return False

    # MQTT check (already connected before this is called)
    if not publisher.is_connected:
        logger.error("Startup check failed: MQTT not connected.")
        return False
    logger.info("MQTT check: OK")

    # Serial check (already opened before this is called)
    if not serial_sender.is_open:
        logger.error("Startup check failed: serial port not open.")
        return False
    logger.info("Serial check: OK")

    logger.info("All startup checks passed. System Ready.")
    return True


def run():
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    logger.info("=" * 60)
    logger.info("Starting Computer Vision Layer (Voice-Controlled)")
    logger.info("=" * 60)

    publisher = MQTTPublisher()

    try:
        publisher.connect()
        time.sleep(1)

        with SerialSender() as serial_sender, VoiceRecognizer() as voice:
            if not run_startup_checks(serial_sender, publisher):
                logger.error("Startup checks failed. Exiting.")
                return

            while not _shutdown_requested:
                command = voice.listen_for_command(should_abort=lambda: _shutdown_requested)

                if command is None:
                    break  # Shutdown requested while listening

                if command == "start":
                    serial_sender.send_start()
                    _run_monitoring_session(voice, serial_sender, publisher)
                # "stop" heard while not monitoring is simply ignored

    except (VoiceRecognizerError, SerialSenderError) as e:
        logger.error(f"Startup error, shutting down: {e}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
    finally:
        publisher.stop()
        if settings.SHOW_PREVIEW_WINDOW:
            cv2.destroyAllWindows()
        logger.info("Computer Vision Layer stopped cleanly.")


def _run_monitoring_session(voice: VoiceRecognizer, serial_sender: SerialSender, publisher: MQTTPublisher) -> None:
    """
    Runs one monitoring session until a "stop" voice command is heard
    (checked once per frame, non-blocking) or shutdown is requested.
    """
    signal_buffer = SignalBuffer()
    estimator = HeartRateEstimator()
    motion_detector = MotionDetector()

    last_estimation_time = 0.0
    face_was_lost = False

    logger.info("Monitoring session started.")

    try:
        with Camera() as cam, FaceDetector() as detector:
            while not _shutdown_requested:
                frame = cam.read_frame()
                if frame is None:
                    continue

                face = detector.detect(frame)

                if detector.is_face_currently_lost:
                    if not face_was_lost:
                        signal_buffer.clear()
                        estimator.reset()
                        motion_detector.reset()
                        face_was_lost = True
                    _render_preview(frame, face=None, estimate=None, status_text="Face Not Found")
                    if _check_quit_key():
                        break
                    continue
                else:
                    face_was_lost = False

                if face is None:
                    _render_preview(frame, face=None, estimate=None, status_text="Face Not Found")
                    if _check_quit_key():
                        break
                    continue

                roi = extract_roi(frame, face)
                if roi is None:
                    if _check_quit_key():
                        break
                    continue

                lighting_ok, lighting_reason = assess_lighting(roi)
                if not lighting_ok:
                    _render_preview(frame, face=face, estimate=None, status_text=lighting_reason)
                    if _check_quit_key():
                        break
                    continue

                motion_ok, motion_reason = motion_detector.check_motion(face)
                if not motion_ok:
                    _render_preview(frame, face=face, estimate=None, status_text=motion_reason)
                    if _check_quit_key():
                        break
                    continue

                try:
                    signal_value = extract_signal_value(roi)
                    signal_buffer.add(signal_value)
                except ValueError:
                    pass

                current_time = time.time()
                latest_estimate = None

                if (current_time - last_estimation_time >= settings.ESTIMATION_INTERVAL
                        and signal_buffer.is_ready_for_estimate):

                    last_estimation_time = current_time
                    raw_values = signal_buffer.get_values()
                    sampling_rate = signal_buffer.get_sampling_rate()
                    latest_estimate = estimator.estimate(raw_values, sampling_rate)

                    if latest_estimate.is_reliable:
                        confidence_score = latest_estimate.quality_ratio * 100
                        publisher.publish_heart_rate(
                            heart_rate=latest_estimate.bpm,
                            confidence=confidence_score,
                        )

                _render_preview(frame, face=face, estimate=latest_estimate, status_text=None)
                if _check_quit_key():
                    break

    finally:
        # Always notify Arduino that the session has ended, even on error
        serial_sender.send_stop()
        logger.info("Monitoring session stopped. Returning to voice command listening.")


def _render_preview(frame, face, estimate, status_text=None) -> None:
    if not settings.SHOW_PREVIEW_WINDOW:
        return

    display_frame = frame.copy()

    if face is not None:
        cv2.rectangle(display_frame, (face.x, face.y), (face.x2, face.y2), (0, 255, 0), 2)

    if status_text:
        cv2.putText(display_frame, status_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    elif estimate is not None and estimate.is_reliable:
        cv2.putText(display_frame, f"HR: {estimate.bpm} BPM ({estimate.quality_ratio*100:.0f}%)", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Computer Vision Layer - Press 'q' to quit", display_frame)


def _check_quit_key() -> bool:
    if not settings.SHOW_PREVIEW_WINDOW:
        return False
    return cv2.waitKey(1) & 0xFF == ord('q')


if __name__ == "__main__":
    run()
    sys.exit(0)