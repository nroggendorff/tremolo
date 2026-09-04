import numpy as np
from scipy import signal


def blend(audio, effect, strength):
    return (audio + (effect - audio) * strength).astype(np.float32)


def apply_dropout(audio, rng, strength, max_fraction):
    max_length = max(int(max_fraction * len(audio)), 1)
    start = rng.integers(0, max(len(audio) - max_length, 1))
    length = int(max_length * strength)
    if length <= 0:
        return audio
    audio = audio.copy()
    audio[start : start + length] = 0.0
    return audio


def apply_bitcrush(audio, rng, strength, bit_depth_range):
    levels = np.float32(2 ** rng.uniform(*bit_depth_range))
    return blend(audio, np.round(audio * levels) / levels, strength)


def apply_saturation(audio, rng, strength, drive_range):
    drive = np.float32(rng.uniform(*drive_range))
    return blend(audio, np.tanh(audio * drive) / np.tanh(drive), strength)


def apply_noise(audio, rng, strength, snr_db_range):
    snr_db = rng.uniform(*snr_db_range)
    signal_power = float(np.mean(audio**2, dtype=np.float64)) + 1e-12
    amplitude = np.float32(np.sqrt(signal_power / 10 ** (snr_db / 10)) * strength)
    return audio + rng.standard_normal(audio.shape, dtype=np.float32) * amplitude


def apply_lowpass(audio, rng, strength, sample_rate, cutoff_hz_range):
    cutoff = min(rng.uniform(*cutoff_hz_range), sample_rate / 2 - 1)
    sos = signal.butter(4, cutoff, btype="low", fs=sample_rate, output="sos")
    return blend(audio, signal.sosfilt(sos.astype(np.float32), audio), strength)


def apply_compression(audio, rng, strength, threshold_db_range, ratio_range):
    threshold = np.float32(10 ** (rng.uniform(*threshold_db_range) / 20))
    inverse_ratio = np.float32(1.0 / rng.uniform(*ratio_range))
    magnitude = np.abs(audio)
    over = magnitude > threshold
    compressed = audio.copy()
    compressed[over] = (
        np.sign(audio[over])
        * threshold
        * (magnitude[over] / threshold) ** inverse_ratio
    )
    return blend(audio, compressed, strength)


def apply_resample_artifact(audio, rng, strength, factor_range):
    down = max(int(round(1.0 / rng.uniform(*factor_range))), 2)
    resampled = signal.resample_poly(signal.resample_poly(audio, 1, down), down, 1)
    return blend(audio, resampled[: len(audio)].astype(np.float32), strength)


def apply_glitch(audio, rng, strength, sample_rate, max_events, max_duration_seconds):
    audio = audio.copy()
    for _ in range(int(round(max_events * strength))):
        duration = int(rng.uniform(0.0, max_duration_seconds) * sample_rate)
        if duration <= 0 or duration >= len(audio):
            continue
        start = rng.integers(0, len(audio) - duration)
        if rng.random() < 0.5:
            audio[start : start + duration] = 0.0
        else:
            source = rng.integers(0, len(audio) - duration)
            audio[start : start + duration] = audio[source : source + duration]
    return audio


class DegradationPipeline:
    def __init__(self, config):
        self.config = config

    def __call__(self, audio, sample_rate, strength, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        strength = np.float32(strength)
        cfg = self.config
        audio = apply_dropout(audio, rng, strength, cfg.dropout_max_fraction)
        audio = apply_bitcrush(audio, rng, strength, cfg.bitcrush_bit_depth_range)
        audio = apply_saturation(audio, rng, strength, cfg.saturation_drive_range)
        audio = apply_lowpass(
            audio, rng, strength, sample_rate, cfg.lowpass_cutoff_hz_range
        )
        audio = apply_compression(
            audio,
            rng,
            strength,
            cfg.compression_threshold_db_range,
            cfg.compression_ratio_range,
        )
        audio = apply_resample_artifact(audio, rng, strength, cfg.resample_factor_range)
        audio = apply_glitch(
            audio,
            rng,
            strength,
            sample_rate,
            cfg.glitch_max_events,
            cfg.glitch_max_duration_seconds,
        )
        audio = apply_noise(audio, rng, strength, cfg.noise_snr_db_range)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)
