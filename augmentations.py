import numpy as np
from scipy import signal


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
    levels = 2 ** rng.uniform(*bit_depth_range)
    crushed = np.round(audio * levels) / levels
    return audio * (1.0 - strength) + crushed * strength


def apply_saturation(audio, rng, strength, drive_range):
    drive = rng.uniform(*drive_range)
    saturated = np.tanh(audio * drive) / np.tanh(drive)
    return audio * (1.0 - strength) + saturated * strength


def apply_noise(audio, rng, strength, snr_db_range):
    snr_db = rng.uniform(*snr_db_range)
    signal_power = np.mean(audio**2) + 1e-12
    noise_power = signal_power / (10 ** (snr_db / 10))
    return audio + rng.normal(0.0, np.sqrt(noise_power), size=audio.shape) * strength


def apply_lowpass(audio, rng, strength, sample_rate, cutoff_hz_range):
    cutoff = min(rng.uniform(*cutoff_hz_range), sample_rate / 2 - 1)
    sos = signal.butter(4, cutoff, btype="low", fs=sample_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, audio).astype(np.float32)
    return audio * (1.0 - strength) + filtered * strength


def apply_compression(audio, rng, strength, threshold_db_range, ratio_range):
    threshold_db = rng.uniform(*threshold_db_range)
    ratio = rng.uniform(*ratio_range)
    magnitude = np.abs(audio) + 1e-12
    audio_db = 20 * np.log10(magnitude)
    over = audio_db > threshold_db
    compressed_db = np.where(
        over, threshold_db + (audio_db - threshold_db) / ratio, audio_db
    )
    compressed = np.sign(audio) * (10 ** (compressed_db / 20))
    return (audio * (1.0 - strength) + compressed * strength).astype(np.float32)


def apply_resample_artifact(audio, rng, strength, factor_range):
    factor = rng.uniform(*factor_range)
    target_length = max(int(len(audio) * factor), 8)
    resampled = signal.resample(
        signal.resample(audio, target_length), len(audio)
    ).astype(np.float32)
    return audio * (1.0 - strength) + resampled * strength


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
