import glob
import json
import os

import datasets
import numpy as np
import soundfile as sf
from scipy import signal
import torch
from torch.utils.data import get_worker_info


def discover_flac_files(config):
    audio_root = os.path.join(
        config.data_dir, config.dataset_dir_name, config.audio_subdir_name
    )

    composers = config.composers or sorted(
        name
        for name in os.listdir(audio_root)
        if os.path.isdir(os.path.join(audio_root, name))
    )

    return [
        {"audio": path, "composer": composer, "section": section}
        for composer in composers
        for section in (
            config.sections
            or sorted(
                name
                for name in os.listdir(os.path.join(audio_root, composer))
                if os.path.isdir(os.path.join(audio_root, composer, name))
            )
        )
        for path in sorted(
            glob.glob(os.path.join(audio_root, composer, section, "Violin_*.flac"))
        )
    ]


def find_metadata(path, config):
    sidecar = os.path.splitext(path)[0] + ".json"
    if os.path.exists(sidecar):
        return json.loads(open(sidecar).read())
    top_level = os.path.join(
        config.data_dir,
        config.dataset_dir_name,
        os.path.splitext(os.path.basename(path))[0] + ".json",
    )
    if os.path.exists(top_level):
        return json.loads(open(top_level).read())
    return None


def build_dataset(
    config, sample_rate, audio_channels, alignment, degrade, noise_scheduler
):
    records = discover_flac_files(config)
    if not records:
        raise FileNotFoundError(f"No flac files found under {config.data_dir}")
    records = [
        {**record, "metadata": json.dumps(find_metadata(record["audio"], config) or {})}
        for record in records
    ] * max(config.crops_per_file, 1)

    return with_crop_transform(
        datasets.Dataset.from_list(records),
        config,
        sample_rate,
        audio_channels,
        alignment,
        degrade,
        noise_scheduler,
    )


def reduce_channels(array, audio_channels):
    if array.shape[0] == audio_channels:
        return array
    return array.mean(axis=0, keepdims=True)


def tile_channels(array, audio_channels):
    if array.shape[0] == audio_channels:
        return array
    return np.repeat(array, audio_channels, axis=0)


def match_channels(array, audio_channels):
    return tile_channels(reduce_channels(array, audio_channels), audio_channels)


def load_audio_efficient(
    path, target_sample_rate, segment_seconds, audio_channels, alignment, rng
):
    info = sf.info(path)
    native_sample_rate = info.samplerate
    total_frames = info.frames

    base_length = int(segment_seconds * target_sample_rate)
    target_length = max((base_length // alignment) * alignment, alignment)

    required_frames = int(segment_seconds * native_sample_rate)

    if total_frames > required_frames:
        start_frame = rng.integers(0, total_frames - required_frames + 1)
        array, _ = sf.read(
            path, start=start_frame, frames=required_frames, always_2d=True
        )
    else:
        array, _ = sf.read(path, always_2d=True)

    array = reduce_channels(array.T, audio_channels)

    if native_sample_rate != target_sample_rate:
        array = signal.resample_poly(
            array, target_sample_rate, native_sample_rate, axis=-1
        )

    valid_length = min(array.shape[-1], target_length)

    if array.shape[-1] < target_length:
        array = np.pad(array, ((0, 0), (0, target_length - array.shape[-1])))
    else:
        array = array[:, :target_length]

    return array.astype(np.float32), valid_length


def with_crop_transform(
    dataset, config, sample_rate, audio_channels, alignment, degrade, noise_scheduler
):
    rngs = {}

    def worker_rng():
        info = get_worker_info()
        worker_id = 0 if info is None else info.id + 1
        if worker_id not in rngs:
            rngs[worker_id] = np.random.default_rng([config.seed, worker_id])
        return rngs[worker_id]

    def transform(batch):
        rng = worker_rng()
        clean, degraded, lengths, timesteps = [], [], [], []
        for path in batch["audio"]:
            array, valid = load_audio_efficient(
                path,
                sample_rate,
                config.max_clip_seconds,
                audio_channels,
                alignment,
                rng,
            )
            timestep = int(rng.integers(0, config.num_train_timesteps))
            strength = float(noise_scheduler.strength(torch.tensor(timestep)))
            damaged = np.zeros_like(array)
            for channel in range(array.shape[0]):
                damaged[channel, :valid] = degrade(
                    array[channel, :valid], sample_rate, strength, rng
                )
            clean.append(tile_channels(array, audio_channels))
            degraded.append(tile_channels(damaged, audio_channels))
            lengths.append(valid)
            timesteps.append(timestep)
        return {
            "clean": clean,
            "degraded": degraded,
            "length": lengths,
            "timestep": timesteps,
        }

    return dataset.with_transform(transform)
