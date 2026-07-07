import json
import logging
import os
import queue
import time

import sounddevice as sd
from vosk import Model, KaldiRecognizer

from config import settings

logger = logging.getLogger(__name__)

class VoiceRecognizerError(Exception):
    pass

class VoiceRecognizer:
    def __init__(self):
        if not os.path.exists(settings.VOICE_MODEL_PATH):
            raise VoiceRecognizerError(
                f"Voice model not found at '{settings.VOICE_MODEL_PATH}'. "
                f"Download it from https://alphacephei.com/vosk/models "
                f"and extract it to that path."
            )

        self._model = Model(settings.VOICE_MODEL_PATH)
        self._recognizer = KaldiRecognizer(self._model, settings.VOICE_SAMPLE_RATE)
        self._audio_queue = queue.Queue()
        self._stream = None
        self._last_command_time = 0.0

        logger.info(f"VoiceRecognizer initialized with model at {settings.VOICE_MODEL_PATH}")

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logger.debug(f"Audio stream status: {status}")
        self._audio_queue.put(bytes(indata))

    def start(self):
        try:
            self._stream = sd.RawInputStream(
                samplerate=settings.VOICE_SAMPLE_RATE,
                blocksize=8000,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            )
            self._stream.start()
            logger.info("Microphone stream started.")
        except Exception as e:
            raise VoiceRecognizerError(f"Could not open microphone: {e}")
    
    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            logger.info("Microphone stream stopped.")

    def listen_for_command(self, should_abort=None):
        logger.info("Listening for voice commands ('start monitoring' / 'stop monitoring')...")

        while True:
            if should_abort is not None and should_abort():
                return None

            try:
                data = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if self._recognizer.AcceptWaveform(data):
                result = json.loads(self._recognizer.Result())
                text = result.get("text", "").strip().lower()

                if not text:
                    continue

                logger.debug(f"Heard: '{text}'")

                if self._is_cooldown_active():
                    continue

                if any(phrase in text for phrase in settings.VOICE_START_PHRASES):
                    logger.info(f"Start command recognized: '{text}'")
                    self._last_command_time = time.time()
                    return "start"

                if any(phrase in text for phrase in settings.VOICE_STOP_PHRASES):
                    logger.info(f"Stop command recognized: '{text}'")
                    self._last_command_time = time.time()
                    return "stop"
                
    def _is_cooldown_active(self) -> bool:
        return (time.time() - self._last_command_time) < settings.VOICE_COMMAND_COOLDOWN

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False

if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    with VoiceRecognizer() as recognizer:
        print("Say 'start monitoring' or 'stop monitoring'. Ctrl+C to quit.")
        try:
            while True:
                command = recognizer.listen_for_command()
                print(f"Command detected: {command}")
        except KeyboardInterrupt:
            print("\nStopped.")