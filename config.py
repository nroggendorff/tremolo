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
    sections: tuple = ()

    vae_encoder_hidden_size: int = 64
    vae_downsampling_ratios: tuple = (2, 4, 4, 8)
    vae_channel_multiples: tuple = (1, 2, 4, 8)
    vae_decoder_channels: int = 64
    vae_latent_channels: int = 32
    vae_dtype: str = "fp32"
    vae_pretrained_repo: str = "nroggendorff/blech"
    vae_pretrained_subfolder: str = ""

    vae_learning_rate: float = 1e-5
    vae_num_epochs: int = 300
    vae_max_train_steps: int = 250
    vae_l1_weight: float = 1.0
    vae_stft_weight: float = 1.0
    vae_stft_fft_sizes: tuple = (512, 1024, 2048)
    vae_kl_weight: float = 1e-5
    vae_deterministic_warmup_fraction: float = 0.1
    vae_kl_warmup_fraction: float = 0.05

    sample_rate: int = 44100
    mono: bool = True

    min_clip_seconds: float = 1.0
    max_clip_seconds: float = 10.0
    silence_threshold_db: float = -50.0
    silence_min_duration_seconds: float = 0.5

    num_train_timesteps: int = 1000
    degradation_schedule: str = "linear"

    unet_base_channels: int = 128
    unet_channel_multipliers: tuple = (1, 2, 4)
    layers_per_block: int = 2

    batch_size: int = 2
    length_grouped_batches: bool = True
    num_workers: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 1000
    max_train_steps: int = 250
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "fp16"

    seed: int = 42
    output_dir: str = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    save_every_n_steps: int = 200
    val_fraction: float = 0.1
    eval_every_n_steps: int = 200
    early_stopping_patience: int = 5

    test_input_path: str = "test.flac"
    test_output_dir: str = "test_outputs"
    test_checkpoint_name: str = "final"
    num_inference_steps: int = 80
    reconstruction_start_strength: float = 1.0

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
