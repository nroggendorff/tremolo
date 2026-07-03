import os

import safetensors.torch
import torch
from diffusers import AutoencoderOobleck


def vae_audio_channels(config):
    return 1 if config.mono else 2


def vae_checkpoint_dir(config):
    return os.path.join(config.output_dir, "vae")


def build_vae(config):
    if config.vae_pretrained_repo:
        return AutoencoderOobleck.from_pretrained(
            config.vae_pretrained_repo,
            **(
                {"subfolder": config.vae_pretrained_subfolder}
                if config.vae_pretrained_subfolder
                else {}
            ),
        )
    return AutoencoderOobleck(
        encoder_hidden_size=config.vae_encoder_hidden_size,
        downsampling_ratios=list(config.vae_downsampling_ratios),
        channel_multiples=list(config.vae_channel_multiples),
        decoder_channels=config.vae_decoder_channels,
        decoder_input_channels=config.vae_latent_channels,
        audio_channels=vae_audio_channels(config),
        sampling_rate=config.sample_rate,
    )


def save_vae(vae, save_directory):
    os.makedirs(save_directory, exist_ok=True)
    safetensors.torch.save_file(
        vae.state_dict(), os.path.join(save_directory, "vae.safetensors")
    )


def load_vae_weights(vae, load_directory):
    vae.load_state_dict(
        safetensors.torch.load_file(os.path.join(load_directory, "vae.safetensors"))
    )
    return vae


def load_trained_vae(config, dtype):
    checkpoint_dir = vae_checkpoint_dir(config)
    if not os.path.exists(os.path.join(checkpoint_dir, "vae.safetensors")):
        raise FileNotFoundError(
            f"No trained VAE checkpoint found at {checkpoint_dir}. Run "
            "pretrain_vae.py (or let train.py do it automatically) first."
        )
    vae = load_vae_weights(build_vae(config), checkpoint_dir)
    vae.requires_grad_(False)
    vae.eval()
    vae.enable_tiling()
    return vae.to(dtype)
