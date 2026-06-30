import os

import numpy as np
import torch
from tqdm.auto import tqdm

from augmentations import DegradationPipeline
from collation import build_dataloader


def latent_mask(lengths, hop_length, max_latent_length, device):
    valid_lengths = (lengths // hop_length).clamp(min=1, max=max_latent_length)
    arange = torch.arange(max_latent_length, device=device)
    return (arange[None, :] < valid_lengths.to(device)[:, None]).float()[:, None, :]


class Trainer:
    def __init__(self, model, noise_scheduler, dataset, config):
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.config = config
        self.degrade = DegradationPipeline(config.degradation)
        self.rng = np.random.default_rng(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        assert config.sample_rate == self.model.vae_sample_rate, (
            f"config.sample_rate ({config.sample_rate}) must match the VAE's "
            f"sampling_rate ({self.model.vae_sample_rate})"
        )
        self.dataloader = build_dataloader(dataset, config)
        self.optimizer = torch.optim.AdamW(
            self.model.unet.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
            config.mixed_precision
        )
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            device=self.device.type,
            enabled=self.use_amp and self.amp_dtype == torch.float16,
        )
        self.global_step = 0

    def train(self):
        os.makedirs(self.config.output_dir, exist_ok=True)
        steps_per_epoch = (
            len(self.dataloader) // self.config.gradient_accumulation_steps
        )
        total_steps = (
            self.config.max_train_steps
            if self.config.max_train_steps > 0
            else steps_per_epoch * self.config.num_epochs
        )
        progress = tqdm(total=total_steps, desc="training")
        for _ in range(self.config.num_epochs):
            for batch in self.dataloader:
                loss = self.training_step(batch)
                progress.set_postfix(loss=loss)
                if (
                    self.global_step % self.config.save_every_n_steps == 0
                    and self.global_step > 0
                ):
                    self.model.save_pretrained(
                        os.path.join(
                            self.config.output_dir, f"checkpoint-{self.global_step}"
                        )
                    )
                self.global_step += 1
                progress.update(1)
                if self.global_step >= total_steps:
                    break
            if self.global_step >= total_steps:
                break
        self.model.save_pretrained(os.path.join(self.config.output_dir, "final"))

    def degrade_batch(self, clean, lengths, strengths):
        degraded = np.zeros_like(clean)
        for i in range(len(clean)):
            valid = lengths[i]
            for c in range(clean.shape[1]):
                degraded[i, c, :valid] = self.degrade(
                    clean[i, c, :valid],
                    self.config.sample_rate,
                    strengths[i],
                    self.rng,
                )
        return torch.from_numpy(degraded).float()

    def to_vae_channels(self, audio):
        if audio.shape[1] == self.model.vae_audio_channels:
            return audio
        return audio.repeat(1, self.model.vae_audio_channels, 1)

    def training_step(self, batch):
        clean = batch["clean"].to(self.device)
        lengths = batch["lengths"]
        timesteps = torch.randint(
            0, self.config.num_train_timesteps, (clean.shape[0],), device=self.device
        )
        strengths = self.noise_scheduler.strength(timesteps).cpu().numpy()
        degraded = self.degrade_batch(
            clean.cpu().numpy(), lengths.numpy(), strengths
        ).to(self.device)

        clean_latent = self.model.encode(self.to_vae_channels(clean))
        degraded_latent = self.model.encode(self.to_vae_channels(degraded))
        mask = latent_mask(
            lengths, self.model.hop_length, clean_latent.shape[-1], self.device
        )

        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            prediction = self.model(degraded_latent.float(), timesteps)
            squared_error = (prediction - clean_latent.float()) ** 2 * mask
            loss = squared_error.sum() / (
                mask.sum()
                * prediction.shape[1]
                * self.config.gradient_accumulation_steps
            )
        self.scaler.scale(loss).backward()
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        return loss.item() * self.config.gradient_accumulation_steps
