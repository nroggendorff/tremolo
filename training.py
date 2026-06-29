import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from augmentations import DegradationPipeline


def collate_clean_batch(batch):
    return {
        "clean": torch.from_numpy(np.stack([example["clean"] for example in batch]))
        .unsqueeze(1)
        .float()
    }


class Trainer:
    def __init__(self, model, noise_scheduler, dataset, config):
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.config = config
        self.degrade = DegradationPipeline(config.degradation)
        self.rng = np.random.default_rng(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.dataloader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=collate_clean_batch,
            drop_last=True,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.use_amp = config.mixed_precision == "fp16" and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            device=self.device.type, enabled=self.use_amp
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
                if self.global_step % self.config.log_every_n_steps == 0:
                    progress.write(f"step {self.global_step} loss {loss:.4f}")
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

    def degrade_batch(self, clean, strengths):
        return torch.from_numpy(
            np.stack(
                [
                    self.degrade(
                        clean[i], self.config.sample_rate, strengths[i], self.rng
                    )
                    for i in range(len(clean))
                ]
            )
        ).float()

    def training_step(self, batch):
        clean = batch["clean"].to(self.device)
        timesteps = torch.randint(
            0, self.config.num_train_timesteps, (clean.shape[0],), device=self.device
        )
        strengths = self.noise_scheduler.strength(timesteps).cpu().numpy()
        degraded = (
            self.degrade_batch(clean.squeeze(1).cpu().numpy(), strengths)
            .unsqueeze(1)
            .to(self.device)
        )
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            prediction = self.model(degraded, timesteps)
            loss = (
                torch.nn.functional.mse_loss(prediction, clean)
                / self.config.gradient_accumulation_steps
            )
        self.scaler.scale(loss).backward()
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        return loss.item() * self.config.gradient_accumulation_steps
