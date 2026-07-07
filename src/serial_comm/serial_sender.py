import logging
import time

import serial

from config import settings

logger = logging.getLogger(__name__)

class SerialSenderError(Exception):
    pass

class SerialSender:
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

        raise SerialSenderError(
            f"Could not open serial port {self.port} after {settings.SERIAL_MAX_RETRIES} attempts."
        )
    
    def close(self) -> None:
        if self._connection is not None and self._connection.is_open:
            self._connection.close()
        self._is_open = False
        logger.info("Serial port closed.")

    def send_start(self) -> bool:
        return self._send_command(settings.SERIAL_START_COMMAND)

    def send_stop(self) -> bool:
        return self._send_command(settings.SERIAL_STOP_COMMAND)

    def _send_command(self, command: str) -> bool:
        if not self._is_open:
            logger.error("Cannot send command, serial port is not open.")
            return False

        try:
            self._connection.write((command + "\n").encode("utf-8"))
            logger.info(f"Sent command to Arduino: {command}")
            return True
        except (serial.SerialException, OSError) as e:
            logger.error(f"Failed to send command '{command}': {e}")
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

    with SerialSender() as sender:
        sender.send_start()
        time.sleep(3)
        sender.send_stop()