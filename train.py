from augmentations import DegradationPipeline
from config import Config
from dataset import build_dataset
from model import build_model
from scheduler import build_noise_scheduler
from training import Trainer


def main():
    config = Config.load()
    model = build_model(config)
    noise_scheduler = build_noise_scheduler(config)
    dataset = build_dataset(
        config,
        model.vae_sample_rate,
        model.vae_audio_channels,
        model.audio_alignment,
        DegradationPipeline(config.degradation),
        noise_scheduler,
    )
    Trainer(model, dataset, config).train()


if __name__ == "__main__":
    main()
