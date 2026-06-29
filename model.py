import dataclasses
import json
import os

import safetensors.torch
import torch
from diffusers import UNet1DModel

import vae_model


@dataclasses.dataclass
class ModelConfig:
    base_channels: int = 128
    channel_multipliers: tuple = (1, 2, 4)
    layers_per_block: int = 2


def build_block_types(num_levels):
    down = (
        ["DownBlock1D"] + ["DownBlock1D"] * max(num_levels - 2, 0) + ["AttnDownBlock1D"]
    )
    up = ["AttnUpBlock1D"] + ["UpBlock1D"] * max(num_levels - 2, 0) + ["UpBlock1D"]
    return tuple(down[:num_levels]), tuple(up[:num_levels])


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


class LatentAudioDiffusionModel(torch.nn.Module):
    def __init__(self, model_config, vae):
        super().__init__()
        self.model_config = model_config
        self.vae = vae
        latent_channels = self.vae.config.decoder_input_channels
        block_out_channels = tuple(
            model_config.base_channels * m for m in model_config.channel_multipliers
        )
        down_block_types, up_block_types = build_block_types(len(block_out_channels))
        self.unet = UNet1DModel(
            in_channels=latent_channels,
            out_channels=latent_channels,
            block_out_channels=block_out_channels,
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            mid_block_type="UNetMidBlock1D",
            layers_per_block=model_config.layers_per_block,
            time_embedding_type="positional",
            use_timestep_embedding=True,
            flip_sin_to_cos=True,
            act_fn="mish",
            norm_num_groups=8,
        )

    @property
    def hop_length(self):
        return self.vae.hop_length

    @property
    def vae_sample_rate(self):
        return self.vae.config.sampling_rate

    @property
    def vae_audio_channels(self):
        return self.vae.config.audio_channels

    @torch.no_grad()
    def encode(self, audio):
        return self.vae.encode(audio.to(self.vae.dtype)).latent_dist.mode()

    @torch.no_grad()
    def decode(self, latent):
        return self.vae.decode(latent.to(self.vae.dtype)).sample

    def forward(self, latent, timesteps):
        return self.unet(latent, timesteps).sample

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        safetensors.torch.save_file(
            self.unet.state_dict(), os.path.join(save_directory, "unet.safetensors")
        )
        open(os.path.join(save_directory, "model_config.json"), "w").write(
            json.dumps(dataclasses.asdict(self.model_config))
        )

    @classmethod
    def from_pretrained(cls, load_directory, config):
        model_config = ModelConfig(
            **json.loads(open(os.path.join(load_directory, "model_config.json")).read())
        )
        model = cls(
            model_config,
            vae_model.load_trained_vae(config, DTYPES[config.vae_dtype]),
        )
        model.unet.load_state_dict(
            safetensors.torch.load_file(
                os.path.join(load_directory, "unet.safetensors")
            )
        )
        return model


def build_model(config):
    vae = vae_model.load_trained_vae(config, DTYPES[config.vae_dtype])
    return LatentAudioDiffusionModel(
        ModelConfig(
            base_channels=config.unet_base_channels,
            channel_multipliers=config.unet_channel_multipliers,
            layers_per_block=config.layers_per_block,
        ),
        vae,
    )
