import dataclasses
import json
import os


@dataclasses.dataclass
class DegradationConfig:
    dropout_max_fraction: float = 0.1
    bitcrush_bit_depth_range: tuple = (3.0, 8.0)
    saturation_drive_range: tuple = (2.0, 10.0)
    noise_snr_db_range: tuple = (0.0, 20.0)
    lowpass_cutoff_hz_range: tuple = (800.0, 4000.0)
    compression_threshold_db_range: tuple = (-35.0, -15.0)
    compression_ratio_range: tuple = (3.0, 10.0)
    resample_factor_range: tuple = (0.15, 0.5)
    glitch_max_events: int = 5
    glitch_max_duration_seconds: float = 0.05


@dataclasses.dataclass
class Config:
    data_dir: str = "/app/"
    dataset_dir_name: str = "TheSpheresDataset-Multichannel"
    audio_subdir_name: str = "TheSpheres_data"
    composers: tuple = ()
    sections: tuple = ()

    sample_rate: int = 22050
    segment_seconds: float = 4.0
    mono: bool = True

    num_train_timesteps: int = 1000
    degradation_schedule: str = "linear"

    base_channels: int = 64
    channel_multipliers: tuple = (1, 2, 4, 8)
    layers_per_block: int = 2

    batch_size: int = 8
    num_workers: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    num_epochs: int = 100
    max_train_steps: int = -1
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "fp16"

    seed: int = 42
    output_dir: str = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    save_every_n_steps: int = 1000
    log_every_n_steps: int = 50

    degradation: DegradationConfig = dataclasses.field(
        default_factory=DegradationConfig
    )

    @classmethod
    def from_sagemaker(cls, path=None):
        path = path or os.environ.get(
            "SM_HPS_PATH", "/opt/ml/input/config/hyperparameters.json"
        )
        if not os.path.exists(path):
            return cls()
        raw = json.loads(open(path).read())
        field_names = {f.name for f in dataclasses.fields(cls)}
        overrides = {}
        for key, value in raw.items():
            if key not in field_names:
                continue
            if key == "degradation":
                overrides[key] = DegradationConfig(**json.loads(value))
                continue
            try:
                overrides[key] = json.loads(value)
            except json.JSONDecodeError:
                overrides[key] = value
        return cls(**overrides)
