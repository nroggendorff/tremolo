import math
import os

import torch
from tqdm.auto import tqdm

from collation import build_dataloader
from scheduler import build_diffusion_scheduler


def latent_mask(lengths, hop_length, max_latent_length, device):
    valid_lengths = (lengths // hop_length).clamp(min=1, max=max_latent_length)
    arange = torch.arange(max_latent_length, device=device)
    return (arange[None, :] < valid_lengths.to(device)[:, None]).float()[:, None, :]


def build_lr_lambda(config):
    warmup = max(config.lr_warmup_steps, 1)
    decay_steps = max(config.max_train_steps - warmup, 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        if config.lr_schedule != "cosine" or config.max_train_steps <= 0:
            return 1.0
        progress = min((step - warmup) / decay_steps, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.lr_min_ratio + (1.0 - config.lr_min_ratio) * cosine

    return lr_lambda


class TimestepLossBuckets:
    def __init__(self, num_train_timesteps, num_buckets, device):
        self.num_buckets = max(num_buckets, 1)
        self.width = max(num_train_timesteps / self.num_buckets, 1.0)
        self.device = device
        self.reset()

    def reset(self):
        self.total = torch.zeros(
            self.num_buckets, dtype=torch.float64, device=self.device
        )
        self.count = torch.zeros(
            self.num_buckets, dtype=torch.float64, device=self.device
        )

    @torch.no_grad()
    def update(self, timesteps, losses):
        index = (timesteps.float() / self.width).long().clamp(max=self.num_buckets - 1)
        self.total.index_add_(0, index, losses.detach().double())
        self.count.index_add_(0, index, torch.ones_like(index, dtype=torch.float64))

    def summary(self):
        mean = (self.total / self.count.clamp(min=1.0)).tolist()
        return " ".join(
            f"{int(i * self.width)}:{value:.3f}" for i, value in enumerate(mean)
        )


class ExponentialMovingAverage:
    def __init__(self, module, decay):
        self.decay = decay
        self.shadow = {
            name: tensor.detach().clone().float()
            for name, tensor in module.state_dict().items()
        }

    @torch.no_grad()
    def update(self, module, step):
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, tensor in module.state_dict().items():
            if tensor.is_floating_point():
                self.shadow[name].lerp_(tensor.detach().float(), 1.0 - decay)
            else:
                self.shadow[name].copy_(tensor)

    def state_dict(self, module):
        reference = module.state_dict()
        return {
            name: tensor.to(reference[name].dtype).cpu()
            for name, tensor in self.shadow.items()
        }


class Trainer:
    def __init__(self, model, dataset, config):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.model.to(self.device)
        self.scheduler = build_diffusion_scheduler(config)
        self.dataloader = build_dataloader(dataset, config)
        self.calibrate_latent_scale()
        self.optimizer = torch.optim.AdamW(
            self.model.unet.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            weight_decay=config.weight_decay,
            fused=self.device.type == "cuda",
        )
        self.lr_schedule = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, build_lr_lambda(config)
        )
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
            config.mixed_precision
        )
        self.use_amp = self.amp_dtype is not None and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            device=self.device.type,
            enabled=self.use_amp and self.amp_dtype == torch.float16,
        )
        self.ema = ExponentialMovingAverage(self.model.unet, config.ema_decay)
        self.loss_buckets = TimestepLossBuckets(
            config.num_train_timesteps, config.loss_log_buckets, self.device
        )
        if config.compile_unet and self.device.type == "cuda":
            self.model.unet.compile()

        self.global_step = 0
        self.micro_step = 0

    @torch.no_grad()
    def calibrate_latent_scale(self):
        if self.config.latent_scale_batches <= 0:
            return
        total, count = 0.0, 0
        for index, batch in enumerate(self.dataloader):
            if index >= self.config.latent_scale_batches:
                break
            latent = self.model.encode(batch["clean"].to(self.device))
            total += latent.double().pow(2).sum().item()
            count += latent.numel()
        self.model.model_config.latent_scale = math.sqrt(total / max(count, 1))
        print(f"latent_scale={self.model.model_config.latent_scale:.4f}")

    def save(self, name):
        self.model.save_pretrained(
            os.path.join(self.config.output_dir, name),
            self.ema.state_dict(self.model.unet),
        )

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
                        loss=loss.item(), lr=self.lr_schedule.get_last_lr()[0]
                    )
                    if self.global_step % self.config.save_every_n_steps == 0:
                        self.save(f"checkpoint-{self.global_step}")
                    if (
                        self.config.loss_log_every_n_steps > 0
                        and self.global_step % self.config.loss_log_every_n_steps == 0
                    ):
                        progress.write(
                            f"step {self.global_step} v-loss by timestep "
                            f"{self.loss_buckets.summary()}"
                        )
                        self.loss_buckets.reset()
                if self.global_step >= total_updates:
                    break
            if self.global_step >= total_updates:
                break
        progress.close()
        self.save("final")

    def training_step(self, batch):
        clean = batch["clean"].to(self.device, non_blocking=True)
        lengths = batch["lengths"]

        clean_latent = self.model.encode(clean)
        mask = latent_mask(
            lengths, self.model.hop_length, clean_latent.shape[-1], self.device
        )

        timesteps = torch.randint(
            0,
            self.config.num_train_timesteps,
            (clean_latent.shape[0],),
            device=self.device,
        )
        noise = torch.randn_like(clean_latent)
        noisy_latent = self.scheduler.add_noise(clean_latent, noise, timesteps)
        target = self.scheduler.velocity(clean_latent, noise, timesteps)

        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            prediction = self.model(noisy_latent, timesteps)
            squared_error = (prediction.float() - target) ** 2 * mask
            valid_elements = mask.sum(dim=(1, 2)) * prediction.shape[1]
            self.loss_buckets.update(
                timesteps, squared_error.sum(dim=(1, 2)) / valid_elements
            )
            loss = squared_error.sum() / (
                valid_elements.sum() * self.config.gradient_accumulation_steps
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
            self.ema.update(self.model.unet, self.global_step)
        return loss.detach() * self.config.gradient_accumulation_steps
