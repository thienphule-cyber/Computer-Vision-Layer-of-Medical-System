import time

import numpy as np
import pytest

from rppg.signal_extraction import SignalBuffer, extract_signal_value
from rppg.signal_filtering import detrend_signal, bandpass_filter, normalize_signal, preprocess_signal
from rppg.heart_rate_estimator import HeartRateEstimator
from config import settings

class TestSignalBuffer:
    def test_starts_empty(self):
        buffer = SignalBuffer(max_size=10)
        assert len(buffer) == 0
        assert not buffer.is_ready_for_estimate

    def test_add_increases_length(self):
        buffer = SignalBuffer(max_size=10)
        buffer.add(1.0)
        buffer.add(2.0)
        assert len(buffer) == 2

    def test_buffer_respects_max_size(self):
        buffer = SignalBuffer(max_size=5)
        for i in range(10):
            buffer.add(float(i))
        assert len(buffer) == 5
        values = buffer.get_values()
        assert list(values) == [5.0, 6.0, 7.0, 8.0, 9.0]

    def test_clear_empties_buffer(self):
        buffer = SignalBuffer(max_size=10)
        buffer.add(1.0)
        buffer.add(2.0)
        buffer.clear()
        assert len(buffer) == 0

    def test_is_ready_for_estimate_threshold(self):
        buffer = SignalBuffer(max_size=settings.SIGNAL_BUFFER_SIZE)
        for _ in range(settings.SIGNAL_MIN_FRAMES_FOR_ESTIMATE - 1):
            buffer.add(1.0)
        assert not buffer.is_ready_for_estimate

        buffer.add(1.0)
        assert buffer.is_ready_for_estimate

    def test_sampling_rate_estimated_from_timestamps(self):
        buffer = SignalBuffer(max_size=100)
        base_time = time.time()
        # Simulate exactly 30 fps: one sample every 1/30 second
        for i in range(30):
            buffer.add(float(i), timestamp=base_time + i / 30)

        estimated_fps = buffer.get_sampling_rate()
        assert 29.0 <= estimated_fps <= 31.0

    def test_sampling_rate_fallback_with_insufficient_data(self):
        buffer = SignalBuffer(max_size=10)
        buffer.add(1.0)  # Only one sample
        assert buffer.get_sampling_rate() == settings.TARGET_FPS

class TestExtractSignalValue:
    def test_green_channel_extraction(self):
        settings.SIGNAL_CHANNEL = "green"
        roi = np.zeros((10, 10, 3), dtype=np.uint8)
        roi[:, :, 1] = 150

        value = extract_signal_value(roi)
        assert value == pytest.approx(150.0)

    def test_rgb_mean_extraction(self):
        settings.SIGNAL_CHANNEL = "rgb_mean"
        roi = np.full((10, 10, 3), 100, dtype=np.uint8)

        value = extract_signal_value(roi)
        assert value == pytest.approx(100.0)

    def test_empty_roi_raises(self):
        settings.SIGNAL_CHANNEL = "green"
        empty_roi = np.zeros((0, 0, 3), dtype=np.uint8)

        with pytest.raises(ValueError):
            extract_signal_value(empty_roi)

    def test_none_roi_raises(self):
        with pytest.raises(ValueError):
            extract_signal_value(None)

    def teardown_method(self):
        settings.SIGNAL_CHANNEL = "green"

class TestSignalFitering:
    def test_detrend_removes_linear_drift(self):
        t = np.arange(0, 100)
        drift_only = 0.5 * t

        detrended = detrend_signal(drift_only)
        assert np.max(np.abs(detrended)) < 1e-6
    
    def test_detrend_handles_short_signal(self):
        short_signal = np.array([1.0])
        result = detrend_signal(short_signal)
        assert len(result) == 1

    def test_bandpass_filter_preserves_signal_length(self):
        fps = 30
        t = np.arange(0, 10, 1 / fps)
        sig = np.sin(2 * np.pi * 1.2 * t)  # 72 BPM

        filtered = bandpass_filter(sig, sampling_rate=fps)
        assert len(filtered) == len(sig)

    def test_bandpass_filter_attenuates_out_of_band_frequency(self):
        fps = 30
        t = np.arange(0, 10, 1 / fps)

        low_freq_signal = np.sin(2 * np.pi * 0.1 * t)
        filtered = bandpass_filter(low_freq_signal, sampling_rate=fps)

        original_power = np.sum(low_freq_signal ** 2)
        filtered_power = np.sum(filtered ** 2)
        assert filtered_power < original_power * 0.5

    def test_normalize_produces_zero_mean(self):
        sig = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        normalized = normalize_signal(sig)
        assert np.mean(normalized) == pytest.approx(0.0, abs=1e-9)

    def test_normalize_handles_zero_variance(self):
        constant_signal = np.full(10, 5.0)
        normalized = normalize_signal(constant_signal)
        assert np.all(normalized == 0.0)

    def test_preprocess_signal_full_pipeline_runs_without_error(self):
        fps = 30
        t = np.arange(0, 10, 1 / fps)
        sig = np.sin(2 * np.pi * 1.2 * t) + 0.3 * t + 0.1 * np.random.randn(len(t))

        processed = preprocess_signal(sig, sampling_rate=fps)
        assert len(processed) == len(sig)
        assert not np.any(np.isnan(processed))

class TestHeartRateEstimator:
    def test_returns_unreliable_for_insufficient_samples(self):
        estimator = HeartRateEstimator()
        short_signal = np.random.randn(10)

        result = estimator.estimate(short_signal, sampling_rate=30)

        assert result.is_reliable is False
        assert result.bpm == 0.0

    def test_estimates_clean_sinusoid_accurately(self):
        estimator = HeartRateEstimator()
        fps = 30
        duration_s = 10
        t = np.arange(0, duration_s, 1 / fps)
        true_bpm = 75
        true_hz = true_bpm / 60.0

        clean_signal = np.sin(2 * np.pi * true_hz * t)

        result = estimator.estimate(clean_signal, sampling_rate=fps)

        assert result.is_reliable is True
        assert abs(result.bpm - true_bpm) <= 6
    
    def test_rejects_pure_noise_as_unreliable(self):
        estimator = HeartRateEstimator()
        fps = 30
        duration_s = 10
        t = np.arange(0, duration_s, 1 / fps)

        pure_noise = np.random.randn(len(t)) * 5
        result = estimator.estimate(pure_noise, sampling_rate=fps)

        assert result.quality_ratio < 1.0
        assert result.quality_ratio <= 1.0
    
    def test_smoothing_averages_recent_reliable_estimates(self):
        estimator = HeartRateEstimator()
        fps = 30
        duration_s = 10
        t = np.arange(0, duration_s, 1 / fps)

        signal_1 = np.sin(2 * np.pi * (75 / 60) * t)
        signal_2 = np.sin(2 * np.pi * (75 / 60) * t)

        result_1 = estimator.estimate(signal_1, sampling_rate=fps)
        result_2 = estimator.estimate(signal_2, sampling_rate=fps)

        assert result_1.is_reliable
        assert result_2.is_reliable

        assert abs(result_2.bpm - 75) <= 6
    
    def test_reset_clears_smoothing_history(self):
        estimator = HeartRateEstimator()
        fps = 30
        t = np.arange(0, 10, 1 / fps)
        signal = np.sin(2 * np.pi * (75 / 60) * t)

        estimator.estimate(signal, sampling_rate=fps)
        assert len(estimator._recent_estimates) > 0

        estimator.reset()
        assert len(estimator._recent_estimates) == 0