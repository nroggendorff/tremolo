import os

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import vae_model
from training import LengthGroupedBatchSampler, collate_clean_batch


def time_mask(lengths, max_length, device):
    arange = torch.arange(max_length, device=device)
    return (arange[None, :] < lengths.to(device)[:, None]).float()[:, None, :]


def stft_magnitude(audio, fft_size):
    window = torch.hann_window(fft_size, device=audio.device)
    spec = torch.stft(
        audio,
        n_fft=fft_size,
        hop_length=fft_size // 4,
        win_length=fft_size,
        window=window,
        return_complex=True,
    )
    return spec.abs()


def multi_resolution_stft_loss(recon, target, fft_sizes):
    recon_flat = recon.reshape(-1, recon.shape[-1])
    target_flat = target.reshape(-1, target.shape[-1])
    return sum(
        (stft_magnitude(recon_flat, n) - stft_magnitude(target_flat, n)).abs().mean()
        for n in fft_sizes
    ) / len(fft_sizes)


class VAETrainer:
    def __init__(self, vae, dataset, config):
        self.vae = vae
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vae.to(self.device)

        if config.length_grouped_batches:
            sampler = LengthGroupedBatchSampler(
                dataset.segment_lengths, config.batch_size, seed=config.seed
            )
            self.dataloader = DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=config.num_workers,
                collate_fn=collate_clean_batch,
            )
        else:
            self.dataloader = DataLoader(
                dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                collate_fn=collate_clean_batch,
                drop_last=True,
            )

        self.optimizer = torch.optim.AdamW(
            self.vae.parameters(), lr=config.vae_learning_rate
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
        checkpoint_dir = vae_model.vae_checkpoint_dir(self.config)
        os.makedirs(checkpoint_dir, exist_ok=True)
        steps_per_epoch = (
            len(self.dataloader) // self.config.gradient_accumulation_steps
        )
        total_steps = (
            self.config.vae_max_train_steps
            if self.config.vae_max_train_steps > 0
            else steps_per_epoch * self.config.vae_num_epochs
        )
        progress = tqdm(total=total_steps, desc="vae pretraining")
        for _ in range(self.config.vae_num_epochs):
            for batch in self.dataloader:
                loss = self.training_step(batch)
                progress.set_postfix(loss=loss)
                self.global_step += 1
                progress.update(1)
                if self.global_step >= total_steps:
                    break
            if self.global_step >= total_steps:
                break
        vae_model.save_vae(self.vae, checkpoint_dir)

    def training_step(self, batch):
        clean = batch["clean"].to(self.device)
        lengths = batch["lengths"].to(self.device)
        mask = time_mask(lengths, clean.shape[-1], self.device)

        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            posterior = self.vae.encode(clean).latent_dist
            reconstruction = self.vae.decode(posterior.sample()).sample

            l1 = (reconstruction - clean).abs() * mask
            l1_loss = l1.sum() / (mask.sum() * clean.shape[1])
            stft_loss = multi_resolution_stft_loss(
                reconstruction * mask, clean * mask, self.config.vae_stft_fft_sizes
            )
            kl_loss = posterior.kl()

            loss = (
                self.config.vae_l1_weight * l1_loss
                + self.config.vae_stft_weight * stft_loss
                + self.config.vae_kl_weight * kl_loss
            ) / self.config.gradient_accumulation_steps

        self.scaler.scale(loss).backward()
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        return loss.item() * self.config.gradient_accumulation_steps
