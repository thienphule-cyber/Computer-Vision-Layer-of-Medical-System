import json
import logging
import time

import paho.mqtt.client as mqtt
from config import settings

logger = logging.getLogger(__name__)

class MQTTPublisher:
    def __init__(self):
        self.client = mqtt.Client(client_id=settings.MQTT_CLIENT_ID)
        self._connected = False
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

    def connect(self) -> None:
        logger.info(f"Connecting to MQTT broker {settings.MQTT_BROKER}:{settings.MQTT_PORT} ...")
        try:
            self.client.connect(settings.MQTT_BROKER, settings.MQTT_PORT, keepalive=settings.MQTT_KEEPALIVE)
            self.client.loop_start()  # Non-blocking network loop, runs in background thread
        except Exception as e:
            logger.error(f"MQTT connection failed: {e}")
            raise

    def stop(self) -> None:
        logger.info("Stopping MQTT publisher...")
        self.client.loop_stop()
        self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            logger.info("MQTT Connected successfully.")
        else:
            self._connected = False
            logger.error(f"MQTT Connect failed with return code {rc}")

    def _on_disconnect(self, client, userdata, rc):
        self._connected = False
        if rc != 0:
            logger.warning(f"Unexpected MQTT disconnect (rc={rc}). paho-mqtt will attempt to reconnect.")
        else:
            logger.info("MQTT disconnected cleanly.")

    def publish_heart_rate(self, heart_rate: float, confidence: float, respiratory_rate: float = None) -> bool:
        if not self._connected:
            logger.warning("Attempted to publish while not connected to MQTT broker. Skipping.")
            return False

        payload = {
            "heartRate": round(heart_rate, 1),
            "confidence": round(confidence, 0),
        }

        if respiratory_rate is not None:
            payload["respiratoryRate"] = round(respiratory_rate, 1)

        try:
            result = self.client.publish(settings.MQTT_TOPIC_PUBLISH, json.dumps(payload), qos=0)
            result.wait_for_publish(timeout=1.0)
            logger.debug(f"Published to {settings.MQTT_TOPIC_PUBLISH}: {payload}")
            return True
        except Exception as e:
            logger.error(f"Failed to publish heart rate: {e}")
            return False
        
    @property
    def is_connected(self) -> bool:
        return self._connected
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False
    
if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    with MQTTPublisher() as publisher:
        time.sleep(1)

        for fake_bpm in [72, 75, 118]:
            success = publisher.publish_heart_rate(heart_rate=fake_bpm)
            print(f"Published {fake_bpm} BPM -> success={success}")
            time.sleep(1)