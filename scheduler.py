import math

import torch


class DegradationScheduler:
    def __init__(self, num_train_timesteps=1000, schedule="linear"):
        self.num_train_timesteps = num_train_timesteps
        self.schedule = schedule

    def sampling_timesteps(self, num_inference_steps):
        return torch.linspace(
            self.num_train_timesteps - 1, 0, num_inference_steps
        ).long()

    def strength(self, timesteps):
        fraction = timesteps.float() / max(self.num_train_timesteps - 1, 1)
        if self.schedule == "cosine":
            return 1.0 - torch.cos(fraction * (math.pi / 2))
        return fraction

    def step(self, predicted_clean, timestep, prev_timestep, sample, degrade_fn):
        strength_now = self.strength(timestep).item()
        strength_prev = self.strength(prev_timestep).item()
        degraded_now, degraded_prev = degrade_fn(
            predicted_clean, strength_now, strength_prev
        )
        return sample - degraded_now + degraded_prev


def build_noise_scheduler(config):
    return DegradationScheduler(
        num_train_timesteps=config.num_train_timesteps,
        schedule=config.degradation_schedule,
    )
