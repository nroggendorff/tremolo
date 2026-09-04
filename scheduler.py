import math

import torch


class DegradationScheduler:
    def __init__(self, num_train_timesteps=1000, schedule="linear", max_strength=1.0):
        self.num_train_timesteps = num_train_timesteps
        self.schedule = schedule
        self.max_strength = max_strength

    def sampling_timesteps(self, num_inference_steps, start_strength=1.0):
        start = round(start_strength * (self.num_train_timesteps - 1))
        return torch.linspace(start, 0, num_inference_steps).long()

    def strength(self, timesteps):
        fraction = timesteps.float() / max(self.num_train_timesteps - 1, 1)
        if self.schedule == "cosine":
            fraction = 1.0 - torch.cos(fraction * (math.pi / 2))
        return fraction * self.max_strength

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
        max_strength=config.max_degradation_strength,
    )
