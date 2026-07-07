import logging
import time
from collections import deque

import numpy as np

from config import settings
logger = logging.getLogger(__name__)

class SignalBuffer:
    def __init__(self, max_size: int = None):
        self.max_size = max_size if max_size is not None else settings.SIGNAL_BUFFER_SIZE
        self._values = deque(maxlen=self.max_size)
        self._timestamps = deque(maxlen=self.max_size)

    def add(self, value: float, timestamp: float = None) -> None:
        if timestamp is None:
            timestamp = time.time()
        self._values.append(value)
        self._timestamps.append(timestamp)

    def clear(self) -> None:
        self._values.clear()
        self._timestamps.clear()

    def get_values(self) -> np.ndarray:
        return np.array(self._values, dtype=np.float64)

    def get_timestamps(self) -> np.ndarray:
        return np.array(self._timestamps, dtype=np.float64)
    
    def get_sampling_rate(self) -> float:
        if len(self._timestamps) < 2:
            return settings.TARGET_FPS
        
        timestamps = self.get_timestamps()
        elapsed = timestamps[-1] - timestamps[0]
        if elapsed <= 0:
            return settings.TARGET_FPS

        return (len(timestamps) - 1) / elapsed
    
    def __len__(self) -> int:
        return len(self._values)

    @property
    def is_ready_for_estimate(self) -> bool:
        return len(self._values) >= settings.SIGNAL_MIN_FRAMES_FOR_ESTIMATE
    
def extract_signal_value(roi: np.ndarray) -> float:
    if roi is None or roi.size == 0:
        raise ValueError("Cannot extract signal from an empty ROI.")
    
    if settings.SIGNAL_CHANNEL == "green":
        return float(np.mean(roi[:, :, 1]))
    
    elif settings.SIGNAL_CHANNEL == "rgb_mean":
        return float(np.mean(roi))
    
    elif settings.SIGNAL_CHANNEL == "chrom":
        mean_r = np.mean(roi[:, :, 2])
        mean_g = np.mean(roi[:, :, 1])
        mean_b = np.mean(roi[:, :, 0])

        if mean_r == 0 or mean_g == 0 or mean_b == 0:
            return float(mean_g)
        
        x = 3 * (mean_r / mean_r) - 2 * (mean_g / mean_g)
        return float(mean_g)
    
    else:
        raise ValueError(f"Unknown SIGNAL_CHANNEL setting: {settings.SIGNAL_CHANNEL}")
    
if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    buffer = SignalBuffer(max_size=100)
    for i in range(100):
        fake_value = 128 + 10 * np.sin(2 * np.pi * 1.2 * (i / 30))
        buffer.add(fake_value, timestamp=time.time() + i / 30)

    print(f"Buffer length: {len(buffer)}")
    print(f"Estimated sampling rate: {buffer.get_sampling_rate():.2f} fps")
    print(f"Ready for estimate: {buffer.is_ready_for_estimate}")