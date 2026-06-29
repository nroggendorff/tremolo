import dataclasses
import json
import os

import safetensors.torch
import torch
from diffusers import UNet1DModel


@dataclasses.dataclass
class ModelConfig:
    sample_size: int
    base_channels: int = 64
    channel_multipliers: tuple = (1, 2, 4, 8)
    layers_per_block: int = 2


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


class ViolinDiffusionModel(torch.nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        block_out_channels = tuple(
            model_config.base_channels * m for m in model_config.channel_multipliers
        )
        down_block_types, up_block_types = build_block_types(len(block_out_channels))
        self.unet = UNet1DModel(
            sample_size=model_config.sample_size,
            in_channels=1,
            out_channels=1,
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

    def forward(self, sample, timesteps):
        return self.unet(sample, timesteps).sample

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        safetensors.torch.save_file(
            self.state_dict(), os.path.join(save_directory, "model.safetensors")
        )
        open(os.path.join(save_directory, "model_config.json"), "w").write(
            json.dumps(dataclasses.asdict(self.model_config))
        )

    @classmethod
    def from_pretrained(cls, load_directory):
        model_config = ModelConfig(
            **json.loads(open(os.path.join(load_directory, "model_config.json")).read())
        )
        model = cls(model_config)
        model.load_state_dict(
            safetensors.torch.load_file(
                os.path.join(load_directory, "model.safetensors")
            )
        )
        return model


def build_model(config, sample_size):
    model_config = ModelConfig(
        sample_size=sample_size,
        base_channels=config.base_channels,
        channel_multipliers=config.channel_multipliers,
        layers_per_block=config.layers_per_block,
    )
    return ViolinDiffusionModel(model_config)
