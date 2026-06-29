from config import Config
from dataset import build_dataset
from model import build_model
from pretrain_vae import ensure_vae_pretrained
from scheduler import build_noise_scheduler
from training import Trainer


def main():
    config = Config.from_sagemaker()
    dataset = build_dataset(config)
    ensure_vae_pretrained(config)
    Trainer(build_model(config), build_noise_scheduler(config), dataset, config).train()


if __name__ == "__main__":
    main()
