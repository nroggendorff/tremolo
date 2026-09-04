import os

import torch
from tqdm.auto import tqdm

from collation import build_dataloader


def latent_mask(lengths, hop_length, max_latent_length, device):
    valid_lengths = (lengths // hop_length).clamp(min=1, max=max_latent_length)
    arange = torch.arange(max_latent_length, device=device)
    return (arange[None, :] < valid_lengths.to(device)[:, None]).float()[:, None, :]


class Trainer:
    def __init__(self, model, dataset, config):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.dataloader = build_dataloader(dataset, config)
        self.optimizer = torch.optim.AdamW(
            self.model.unet.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.lr_schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: min((step + 1) / max(config.lr_warmup_steps, 1), 1.0),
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
        self.micro_step = 0

    def train(self):
        os.makedirs(self.config.output_dir, exist_ok=True)
        total_updates = (
            self.config.max_train_steps
            if self.config.max_train_steps > 0
            else (len(self.dataloader) * self.config.num_epochs)
            // self.config.gradient_accumulation_steps
        )
        progress = tqdm(total=total_updates, desc="training")
        for _ in range(self.config.num_epochs):
            for batch in self.dataloader:
                loss = self.training_step(batch)
                if self.micro_step % self.config.gradient_accumulation_steps == 0:
                    self.global_step += 1
                    progress.update(1)
                    progress.set_postfix(
                        loss=loss, lr=self.lr_schedule.get_last_lr()[0]
                    )
                    if self.global_step % self.config.save_every_n_steps == 0:
                        self.model.save_pretrained(
                            os.path.join(
                                self.config.output_dir, f"checkpoint-{self.global_step}"
                            )
                        )
                if self.global_step >= total_updates:
                    break
            if self.global_step >= total_updates:
                break
        self.model.save_pretrained(os.path.join(self.config.output_dir, "final"))

    def training_step(self, batch):
        clean = batch["clean"].to(self.device, non_blocking=True)
        degraded = batch["degraded"].to(self.device, non_blocking=True)
        lengths = batch["lengths"]
        timesteps = batch["timesteps"].to(self.device, non_blocking=True)

        clean_latent = self.model.encode(clean)
        degraded_latent = self.model.encode(degraded)
        mask = latent_mask(
            lengths, self.model.hop_length, clean_latent.shape[-1], self.device
        )

        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            prediction = self.model(degraded_latent, timesteps)
            squared_error = (prediction - clean_latent.float()) ** 2 * mask
            loss = squared_error.sum() / (
                mask.sum()
                * prediction.shape[1]
                * self.config.gradient_accumulation_steps
            )
        self.scaler.scale(loss).backward()
        self.micro_step += 1
        if self.micro_step % self.config.gradient_accumulation_steps == 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.unet.parameters(), self.config.max_grad_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.lr_schedule.step()
            self.optimizer.zero_grad(set_to_none=True)
        return loss.item() * self.config.gradient_accumulation_steps
