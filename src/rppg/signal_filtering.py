import logging

import numpy as np
from scipy import signal as scipy_signal

from config import settings

logger = logging.getLogger(__name__)

def detrend_signal(raw_signal: np.ndarray) -> np.ndarray:
    if len(raw_signal) < 2:
        return raw_signal
    return scipy_signal.detrend(raw_signal, type="linear")

def bandpass_filter(raw_signal: np.ndarray, sampling_rate: float) -> np.ndarray:
    if len(raw_signal) < 10:
        logger.debug("Signal too short to filter reliably, returning as-is.")
        return raw_signal

    nyquist = sampling_rate / 2.0

    low = settings.HEART_RATE_MIN_HZ / nyquist
    high = settings.HEART_RATE_MAX_HZ / nyquist

    low = max(0.001, min(low, 0.999))
    high = max(low + 0.001, min(high, 0.999))

    try:
        b, a = scipy_signal.butter(settings.BANDPASS_FILTER_ORDER, [low, high], btype="band")
        filtered = scipy_signal.filtfilt(b, a, raw_signal)
        return filtered
    except Exception as e:
        logger.error(f"Bandpass filtering failed: {e}. Returning unfiltered signal.")
        return raw_signal
    
def normalize_signal(sig: np.ndarray) -> np.ndarray:
    std = np.std(sig)
    if std == 0:
        return sig - np.mean(sig)
    return (sig - np.mean(sig)) / std

def preprocess_signal(raw_signal: np.ndarray, sampling_rate: float) -> np.ndarray:
    detrended = detrend_signal(raw_signal)
    filtered = bandpass_filter(detrended, sampling_rate)
    normalized = normalize_signal(filtered)
    return normalized

if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    fps = 30
    duration_s = 10
    t = np.arange(0, duration_s, 1 / fps)

    heart_signal = np.sin(2 * np.pi * 1.2 * t) 
    drift = 0.5 * t
    noise = 0.3 * np.random.randn(2 * np.pi * 1.2 * t)

    raw = heart_signal + drift + noise

    processed = preprocess_signal(raw, sampling_rate=fps)

    print(f"Raw signal std: {np.std(raw):.3f}")
    print(f"Processed signal std: {np.std(processed):.3f}")
    print(f"Processed signal mean (should be ~0): {np.mean(processed):.5f}")