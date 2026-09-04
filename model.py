import dataclasses
import json
import os

import safetensors.torch
import torch
from diffusers import UNet1DModel

import vae_model


@dataclasses.dataclass
class ModelConfig:
    base_channels: int = 192
    channel_multipliers: tuple = (1, 2)
    latent_scale: float = 1.0


def build_block_types(num_levels):
    down = (
        ["DownBlock1DNoSkip"]
        + ["DownBlock1D"] * max(num_levels - 2, 0)
        + ["AttnDownBlock1D"]
    )
    up = (
        ["AttnUpBlock1D"] + ["UpBlock1D"] * max(num_levels - 2, 0) + ["UpBlock1DNoSkip"]
    )
    return tuple(down[:num_levels]), tuple(up[:num_levels])


def zero_init_output(unet):
    block = unet.up_blocks[-1].resnets[-1]
    torch.nn.init.zeros_(block.conv_2.weight)
    torch.nn.init.zeros_(block.conv_2.bias)
    if block.has_conv_skip:
        torch.nn.init.zeros_(block.conv_skip.weight)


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
            in_channels=latent_channels * 2 + 1,
            out_channels=latent_channels,
            extra_in_channels=block_out_channels[0],
            block_out_channels=block_out_channels,
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            mid_block_type="UNetMidBlock1D",
            time_embedding_type="positional",
            use_timestep_embedding=False,
            flip_sin_to_cos=True,
        )
        zero_init_output(self.unet)

    @property
    def hop_length(self):
        return self.vae.hop_length

    @property
    def audio_alignment(self):
        return self.hop_length * 2 ** len(self.model_config.channel_multipliers)

    @property
    def vae_sample_rate(self):
        return self.vae.config.sampling_rate

    @property
    def vae_audio_channels(self):
        return self.vae.config.audio_channels

    @torch.no_grad()
    def encode(self, audio):
        latent = self.vae.encode(audio.to(self.vae.dtype)).latent_dist.mode()
        return latent.float() / self.model_config.latent_scale

    @torch.no_grad()
    def decode(self, latent):
        scaled = latent.float() * self.model_config.latent_scale
        return self.vae.decode(scaled.to(self.vae.dtype)).sample

    def forward(self, latent, timesteps, conditioning, strengths):
        strength_channel = strengths.to(latent.dtype)[:, None, None].expand(
            -1, 1, latent.shape[-1]
        )
        stacked = torch.cat([latent, conditioning, strength_channel], dim=1)
        return self.unet(stacked.to(self.unet.dtype), timesteps).sample

    def save_pretrained(self, save_directory, state_dict=None):
        os.makedirs(save_directory, exist_ok=True)
        safetensors.torch.save_file(
            self.unet.state_dict() if state_dict is None else state_dict,
            os.path.join(save_directory, "unet.safetensors"),
        )
        open(os.path.join(save_directory, "model_config.json"), "w").write(
            json.dumps(dataclasses.asdict(self.model_config))
        )

    @classmethod
    def from_pretrained(cls, load_directory, config):
        model_config = ModelConfig(
            **json.loads(open(os.path.join(load_directory, "model_config.json")).read())
        )
        model = cls(model_config, vae_model.load_vae(config, DTYPES[config.vae_dtype]))
        model.unet.load_state_dict(
            safetensors.torch.load_file(
                os.path.join(load_directory, "unet.safetensors")
            )
        )
        return model


def build_model(config):
    return LatentAudioDiffusionModel(
        ModelConfig(
            base_channels=config.unet_base_channels,
            channel_multipliers=config.unet_channel_multipliers,
        ),
        vae_model.load_vae(config, DTYPES[config.vae_dtype]),
    )
