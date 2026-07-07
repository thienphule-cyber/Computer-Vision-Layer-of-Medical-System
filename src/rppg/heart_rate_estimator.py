import logging
from collections import deque

import numpy as np

from config import settings
from rppg.signal_filtering import preprocess_signal

logger = logging.getLogger(__name__)

class HeartRateEstimate:
    def __init__(self, bpm: float, quality_ratio: float, is_reliable: bool):
        self.bpm = bpm
        self.quality_ratio = quality_ratio
        self.is_reliable = is_reliable

    def __repr__(self):
        return (f"HeartRateEstimate(bpm={self.bpm}, quality_ratio={self.quality_ratio:.2f}, "
                f"is_reliable={self.is_reliable})")
    
class HeartRateEstimator:
    def __init__(self):
        self._recent_estimates = deque(maxlen=settings.ESTIMATE_SMOOTHING_WINDOW)

    def estimate(self, raw_signal: np.ndarray, sampling_rate: float) -> HeartRateEstimate:
        if len(raw_signal) < settings.SIGNAL_MIN_FRAMES_FOR_ESTIMATE:
            logger.debug(
                f"Not enough samples for estimation ({len(raw_signal)} < "
                f"{settings.SIGNAL_MIN_FRAMES_FOR_ESTIMATE})."
            )
            return HeartRateEstimate(bpm=0.0, quality_ratio=0.0, is_reliable=False)

        processed = preprocess_signal(raw_signal, sampling_rate)

        freqs, power_spectrum = self._compute_power_spectrum(processed, sampling_rate)

        valid_mask = (freqs >= settings.HEART_RATE_MIN_HZ) & (freqs <= settings.HEART_RATE_MAX_HZ)

        if not np.any(valid_mask):
            logger.warning("No frequency bins found within the valid heart rate range.")
            return HeartRateEstimate(bpm=0.0, quality_ratio=0.0, is_reliable=False)

        valid_freqs = freqs[valid_mask]
        valid_power = power_spectrum[valid_mask]

        peak_index = np.argmax(valid_power)
        peak_freq = valid_freqs[peak_index]
        peak_power = valid_power[peak_index]

        total_power = np.sum(valid_power)
        quality_ratio = float(peak_power / total_power) if total_power > 0 else 0.0

        raw_bpm = peak_freq * 60.0
        is_reliable = quality_ratio >= settings.MIN_SIGNAL_QUALITY_RATIO

        smoothed_bpm = self._smooth(raw_bpm) if is_reliable else raw_bpm

        result = HeartRateEstimate(
            bpm=round(smoothed_bpm, 1),
            quality_ratio=quality_ratio,
            is_reliable=is_reliable,
        )

        if is_reliable:
            logger.info(f"Heart rate estimated: {result.bpm} BPM (quality={quality_ratio:.2f})")
        else:
            logger.debug(f"Estimate rejected due to low signal quality: {result}")

        return result
    
    def _compute_power_spectrum(self, sig: np.ndarray, sampling_rate: float):
        n = len(sig)
        windowed = sig * np.hanning(n)

        fft_result = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(n, d=1.0 / sampling_rate)
        power = np.abs(fft_result) ** 2

        return freqs, power
    
    def _smooth(self, bpm: float) -> float:
        self._recent_estimates.append(bpm)
        return float(np.mean(self._recent_estimates))
    
    def reset(self):
        self._recent_estimates.clear()

if __name__ == "__main__":
    logging.basicConfig(level="DEBUG", format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    fps = 30
    duration_s = 10
    t = np.arange(0, duration_s, 1 / fps)
    true_bpm = 75
    true_hz = true_bpm / 60.0

    clean_signal = np.sin(2 * np.pi * true_hz * t) + 0.1 * np.random.randn(len(t))

    estimator = HeartRateEstimator()
    result = estimator.estimate(clean_signal, sampling_rate=fps)

    print(f"True BPM: {true_bpm}")
    print(f"Estimated: {result}")
    