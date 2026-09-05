import dataclasses
import json
import os


@dataclasses.dataclass
class DegradationConfig:
    dropout_max_seconds: float = 0.05
    dropout_probability: float = 0.25

    bitcrush_bit_depth_range: tuple = (5.0, 10.0)
    bitcrush_probability: float = 0.35

    saturation_drive_range: tuple = (1.0, 2.5)
    saturation_probability: float = 0.35

    lowpass_cutoff_hz_range: tuple = (2000.0, 16000.0)
    lowpass_probability: float = 0.4

    compression_threshold_db_range: tuple = (-25.0, -5.0)
    compression_ratio_range: tuple = (2.0, 8.0)
    compression_probability: float = 0.35

    resample_factor_range: tuple = (0.15, 0.5)
    resample_probability: float = 0.25

    glitch_max_events: int = 3
    glitch_max_duration_seconds: float = 0.03
    glitch_probability: float = 0.2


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

    vae_dtype: str = "fp32"

    vae_slicing: bool = False
    vae_tiling: bool = False

    max_clip_seconds: float = 5.0
    crops_per_file: int = 16

    num_train_timesteps: int = 1000
    diffusion_schedule: str = "cosine"

    unet_base_channels: int = 192
    unet_channel_multipliers: tuple = (1, 2, 4)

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
    max_train_steps: int = 30000
    gradient_accumulation_steps: int = 2
    mixed_precision: str = "bf16"
    ema_decay: float = 0.999
    latent_scale_batches: int = 8
    compile_unet: bool = True
    loss_log_every_n_steps: int = 500
    loss_log_buckets: int = 10

    seed: int = 42
    output_dir: str = os.environ.get("OUTPUT_DIR", "/app/outputs")
    save_every_n_steps: int = 2000

    test_input_path: str = "test.flac"
    test_output_dir: str = os.environ.get("TEST_OUTPUT_DIR", "test_outputs")
    test_checkpoint_name: str = "final"

    num_inference_steps: int = 8
    sampler_start_ratio: float = 0.5
    sampler_eta: float = 0.0

    degrade_input: bool = True
    test_degradation_strength: float = 0.4
    test_noise_snr_db: float = -8.0

    degradation: DegradationConfig = dataclasses.field(
        default_factory=DegradationConfig
    )

    @classmethod
    def load(cls, path=None):
        requested = path or os.environ.get("CONFIG_PATH")
        path = requested or "config.json"
        if not os.path.exists(path):
            if requested:
                raise FileNotFoundError(
                    f"config path {path!r} was requested explicitly but does not exist"
                )
            return cls()
        raw = json.loads(open(path).read())
        field_names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - field_names)
        if unknown:
            print(
                f"warning: ignoring unknown config keys in {path}: {', '.join(unknown)}"
            )
        overrides = {}
        for key, value in raw.items():
            if key not in field_names:
                continue
            if key == "degradation":
                value = DegradationConfig(**value)
            overrides[key] = value
        return cls(**overrides)
