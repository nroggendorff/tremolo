import math

import torch


def broadcast(value, reference):
    return value.to(reference.device).float().view(-1, *([1] * (reference.dim() - 1)))


class DiffusionScheduler:
    def __init__(self, num_train_timesteps=1000, schedule="cosine"):
        self.num_train_timesteps = num_train_timesteps
        self.schedule = schedule

    def fraction(self, timesteps):
        return timesteps.float() / max(self.num_train_timesteps - 1, 1)

    def alpha_sigma(self, timesteps):
        fraction = self.fraction(timesteps)
        if self.schedule == "linear":
            alpha, sigma = 1.0 - fraction, fraction
            norm = torch.sqrt(alpha**2 + sigma**2)
            return alpha / norm, sigma / norm
        angle = fraction * (math.pi / 2)
        return torch.cos(angle), torch.sin(angle)

    def sampling_timesteps(self, num_inference_steps, start_ratio=1.0):
        start = round(start_ratio * (self.num_train_timesteps - 1))
        return torch.linspace(start, 0, num_inference_steps + 1).long()

    def add_noise(self, latent, noise, timesteps):
        alpha, sigma = self.alpha_sigma(timesteps)
        return broadcast(alpha, latent) * latent + broadcast(sigma, noise) * noise

    def velocity(self, latent, noise, timesteps):
        alpha, sigma = self.alpha_sigma(timesteps)
        return broadcast(alpha, noise) * noise - broadcast(sigma, latent) * latent

    def to_clean(self, noisy, velocity, timesteps):
        alpha, sigma = self.alpha_sigma(timesteps)
        return broadcast(alpha, noisy) * noisy - broadcast(sigma, velocity) * velocity

    def to_noise(self, noisy, velocity, timesteps):
        alpha, sigma = self.alpha_sigma(timesteps)
        return broadcast(sigma, noisy) * noisy + broadcast(alpha, velocity) * velocity

    def step(self, noisy, velocity, timestep, prev_timestep, eta=0.0, generator=None):
        clean = self.to_clean(noisy, velocity, timestep)
        noise = self.to_noise(noisy, velocity, timestep)

        alpha, sigma = self.alpha_sigma(timestep)
        alpha_prev, sigma_prev = self.alpha_sigma(prev_timestep)
        alpha = broadcast(alpha, noisy).clamp(min=1e-8)
        sigma = broadcast(sigma, noisy).clamp(min=1e-8)
        alpha_prev = broadcast(alpha_prev, noisy)
        sigma_prev = broadcast(sigma_prev, noisy)

        churn = (
            eta
            * (sigma_prev / sigma)
            * torch.sqrt((1.0 - (alpha / alpha_prev.clamp(min=1e-8)) ** 2).clamp(min=0))
        )
        direction = torch.sqrt((sigma_prev**2 - churn**2).clamp(min=0)) * noise
        stepped = alpha_prev * clean + direction
        if eta > 0:
            stepped = stepped + churn * torch.randn(
                noisy.shape, generator=generator, device=noisy.device
            )
        return stepped


def build_diffusion_scheduler(config):
    return DiffusionScheduler(
        num_train_timesteps=config.num_train_timesteps,
        schedule=config.diffusion_schedule,
    )
