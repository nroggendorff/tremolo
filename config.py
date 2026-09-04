import dataclasses
import json
import os


@dataclasses.dataclass
class DegradationConfig:
    dropout_max_fraction: float = 0.20
    bitcrush_bit_depth_range: tuple = (2.0, 6.0)
    saturation_drive_range: tuple = (3.0, 12.0)
    noise_snr_db_range: tuple = (-5.0, 15.0)
    lowpass_cutoff_hz_range: tuple = (200.0, 3000.0)
    compression_threshold_db_range: tuple = (-25.0, -5.0)
    compression_ratio_range: tuple = (4.0, 16.0)
    resample_factor_range: tuple = (0.05, 0.30)
    glitch_max_events: int = 8
    glitch_max_duration_seconds: float = 0.12


@dataclasses.dataclass
class Config:
    data_dir: str = "/app/"
    dataset_dir_name: str = "TheSpheresDataset-Multichannel"
    audio_subdir_name: str = "TheSpheres_data"
    composers: tuple = ()
    sections: tuple = (
        "AmbL",
        "AmbR",
        "CloseSpot",
        "MainC",
        "MainL",
        "MainR",
        "StereoMix",
        "Violin_1",
        "Violin_2",
    )

    vae_pretrained_repo: str = "nroggendorff/blech"
    vae_pretrained_subfolder: str = ""

    vae_dtype: str = "bf16"

    vae_slicing: bool = False

    max_clip_seconds: float = 5.0
    crops_per_file: int = 16

    num_train_timesteps: int = 1000
    degradation_schedule: str = "linear"

    max_degradation_strength: float = 0.7

    unet_base_channels: int = 192
    unet_channel_multipliers: tuple = (1, 2)

    batch_size: int = 8
    num_workers: int = 8
    prefetch_factor: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    lr_warmup_steps: int = 500
    lr_schedule: str = "cosine"
    lr_min_ratio: float = 0.05
    max_grad_norm: float = 1.0
    num_epochs: int = 100000
    max_train_steps: int = 20000
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "bf16"
    ema_decay: float = 0.999
    latent_scale_batches: int = 8
    compile_unet: bool = True

    seed: int = 42
    output_dir: str = os.environ.get("OUTPUT_DIR", "/app/outputs")
    save_every_n_steps: int = 2000

    test_input_path: str = "test.flac"
    test_output_dir: str = "test_outputs"
    test_checkpoint_name: str = "final"
    num_inference_steps: int = 1

    reconstruction_start_strength: float = 1.0
    degrade_input: bool = True

    degradation: DegradationConfig = dataclasses.field(
        default_factory=DegradationConfig
    )

    @classmethod
    def load(cls, path=None):
        path = path or os.environ.get("CONFIG_PATH", "config.json")
        if not os.path.exists(path):
            return cls()
        raw = json.loads(open(path).read())
        field_names = {f.name for f in dataclasses.fields(cls)}
        overrides = {}
        for key, value in raw.items():
            if key not in field_names:
                continue
            if key == "degradation":
                value = DegradationConfig(**value)
            overrides[key] = value
        return cls(**overrides)
