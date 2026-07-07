import logging
import time

import serial
from config import settings

logger = logging.getLogger(__name__)

class SerialListenerError(Exception):
    pass

class SerialListener:
    def __init__(self, port: str = None, baud_rate: int = None):
        self.port = port if port is not None else settings.SERIAL_PORT
        self.baud_rate = baud_rate if baud_rate is not None else settings.SERIAL_BAUD_RATE
        self._connection = None
        self._is_open = False

    def open(self) -> None:
        logger.info(f"Opening serial port {self.port} at {self.baud_rate} baud...")

        for attempt in range(1, settings.SERIAL_MAX_RETRIES + 1):
            try:
                self._connection = serial.Serial(self.port, self.baud_rate, timeout=settings.SERIAL_TIMEOUT)
                time.sleep(2)  # Give the Arduino a moment to reset after the port opens
                self._is_open = True
                logger.info(f"Serial port {self.port} opened successfully on attempt {attempt}.")
                return
            except serial.SerialException as e:
                logger.warning(
                    f"Failed to open serial port on attempt {attempt}/{settings.SERIAL_MAX_RETRIES}: {e}. "
                    f"Retrying in {settings.SERIAL_RETRY_DELAY}s..."
                )
                time.sleep(settings.SERIAL_RETRY_DELAY)

        raise SerialListenerError(
            f"Could not open serial port {self.port} after {settings.SERIAL_MAX_RETRIES} attempts."
        )
    
    def close(self) -> None:
        if self._connection is not None and self._connection.is_open:
            self._connection.close()
        self._is_open = False
        logger.info("Serial port closed.")
    
    def wait_for_authorization(self, poll_interval: float = 0.2, should_abort=None) -> bool:
        if not self._is_open:
            raise SerialListenerError("Serial port is not open. Call open() first.")

        logger.info(f"Waiting for authorization signal ('{settings.SERIAL_START_SIGNAL}') from Arduino...")

        while True:
            if should_abort is not None and should_abort():
                logger.info("Wait for authorization aborted.")
                return False
            
            try:
                if self._connection.in_waiting > 0:
                    line = self._connection.readline().decode("utf-8", errors="replace").strip()
                    if line == settings.SERIAL_START_SIGNAL:
                        logger.info("Authorization signal received. Activating Computer Vision Layer.")
                        return True
                    elif line:
                        logger.debug(f"Ignoring unrelated serial line: '{line}'")
            except (serial.SerialException, OSError) as e:
                logger.error(f"Error reading from serial port: {e}")

            time.sleep(poll_interval)
    
    def check_for_revocation(self) -> bool:
        if not self._is_open:
            return False

        try:
            if self._connection.in_waiting > 0:
                line = self._connection.readline().decode("utf-8", errors="replace").strip()
                if line == settings.SERIAL_STOP_SIGNAL:
                    logger.info("Revocation signal received. Ending monitoring session.")
                    return True
                elif line:
                    logger.debug(f"Ignoring unrelated serial line during monitoring: '{line}'")
        except (serial.SerialException, OSError) as e:
            logger.error(f"Error reading from serial port (device may have disconnected): {e}")

        return False
    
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

    print(f"Listening on {settings.SERIAL_PORT}. Waiting for '{settings.SERIAL_START_SIGNAL}'...")

    with SerialListener() as listener:
        try:
            authorized = listener.wait_for_authorization()
            print(f"Authorization result: {authorized}")
        except KeyboardInterrupt:
            print("\nStopped by user.")