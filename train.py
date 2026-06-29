from config import Config
from dataset import build_dataset
from model import build_model
from scheduler import build_noise_scheduler
from training import Trainer


def main():
    config = Config.from_sagemaker()
    dataset = build_dataset(config)
    model = build_model(config, int(config.segment_seconds * config.sample_rate))
    noise_scheduler = build_noise_scheduler(config)
    Trainer(model, noise_scheduler, dataset, config).train()


if __name__ == "__main__":
    main()
