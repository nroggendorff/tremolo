import glob
import json
import os

import datasets
import numpy as np
import soundfile as sf
from scipy import signal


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


def build_dataset(config):
    records = discover_flac_files(config)
    if not records:
        raise FileNotFoundError(f"No flac files found under {config.data_dir}")
    records = [
        {**record, "metadata": json.dumps(find_metadata(record["audio"], config) or {})}
        for record in records
    ]
    return with_crop_transform(datasets.Dataset.from_list(records), config)


def load_audio(path, sample_rate, mono):
    array, native_sample_rate = sf.read(path, always_2d=True)
    array = array.T.mean(axis=0) if mono else array.T[0]
    if native_sample_rate != sample_rate:
        array = signal.resample(
            array, int(len(array) * sample_rate / native_sample_rate)
        )
    return array.astype(np.float32)


def crop_or_pad(array, num_samples, rng):
    if len(array) >= num_samples:
        start = rng.integers(0, len(array) - num_samples + 1)
        return array[start : start + num_samples]
    return np.pad(array, (0, num_samples - len(array)))


def with_crop_transform(dataset, config):
    num_samples = int(config.segment_seconds * config.sample_rate)
    rng = np.random.default_rng(config.seed)

    def transform(batch):
        return {
            "clean": [
                crop_or_pad(
                    load_audio(path, config.sample_rate, config.mono), num_samples, rng
                )
                for path in batch["audio"]
            ]
        }

    return dataset.with_transform(transform)
