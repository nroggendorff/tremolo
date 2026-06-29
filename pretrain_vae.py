import os

import vae_model
from config import Config
from dataset import build_dataset
from vae_training import VAETrainer


def ensure_vae_pretrained(config):
    checkpoint_dir = vae_model.vae_checkpoint_dir(config)
    if os.path.exists(os.path.join(checkpoint_dir, "vae.safetensors")):
        return
    VAETrainer(vae_model.build_vae(config), build_dataset(config), config).train()


def main():
    ensure_vae_pretrained(Config.from_sagemaker())


if __name__ == "__main__":
    main()
