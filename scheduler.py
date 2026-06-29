import math

import torch


class DegradationScheduler:
    def __init__(self, num_train_timesteps=1000, schedule="linear"):
        self.num_train_timesteps = num_train_timesteps
        self.schedule = schedule

    def strength(self, timesteps):
        fraction = timesteps.float() / max(self.num_train_timesteps - 1, 1)
        if self.schedule == "cosine":
            return 1.0 - torch.cos(fraction * (math.pi / 2))
        return fraction

    def step(self, predicted_clean, timestep, sample, degrade_fn):
        strength_now = self.strength(torch.tensor([timestep])).item()
        strength_prev = self.strength(torch.tensor([max(timestep - 1, 0)])).item()
        return (
            sample
            - degrade_fn(predicted_clean, strength_now)
            + degrade_fn(predicted_clean, strength_prev)
        )


def build_noise_scheduler(config):
    return DegradationScheduler(
        num_train_timesteps=config.num_train_timesteps,
        schedule=config.degradation_schedule,
    )
