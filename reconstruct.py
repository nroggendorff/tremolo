import os

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from tqdm.auto import tqdm

from augmentations import DegradationPipeline
from config import Config
from dataset import match_channels
from model import LatentAudioDiffusionModel
from scheduler import build_diffusion_scheduler


def load_audio(path, target_sample_rate, audio_channels):
    array, native_sample_rate = sf.read(path, always_2d=True)
    array = match_channels(array.T, audio_channels)

    if native_sample_rate != target_sample_rate:
        array = signal.resample_poly(
            array, target_sample_rate, native_sample_rate, axis=-1
        )

    return array.astype(np.float32)


def save_audio(path, audio, sample_rate):
    sf.write(path, np.clip(audio, -1.0, 1.0).T, sample_rate)


def degrade_channels(degrade, audio, sample_rate, strength, rng):
    return np.stack([degrade(channel, sample_rate, strength, rng) for channel in audio])


def predict_velocity(model, sample, timestep, conditioning, strengths, guidance_scale):
    if guidance_scale == 1.0:
        return model(sample, timestep, conditioning, strengths)
    prediction = model(
        torch.cat([sample, sample]),
        torch.cat([timestep, timestep]),
        torch.cat([conditioning, torch.zeros_like(conditioning)]),
        torch.cat([strengths, torch.full_like(strengths, -1.0)]),
    )
    conditional, unconditional = prediction.chunk(2)
    return unconditional + guidance_scale * (conditional - unconditional)


def reconstruct(model, scheduler, degrade, audio, config, device):
    strength = config.test_degradation_strength if config.degrade_input else 0.0
    starting_sample = (
        degrade_channels(
            degrade,
            audio,
            model.vae_sample_rate,
            strength,
            np.random.default_rng(config.seed),
        )
        if config.degrade_input
        else audio
    )

    generator = torch.Generator(device=device).manual_seed(config.seed)
    timesteps = scheduler.sampling_timesteps(
        config.num_inference_steps, config.sampler_start_ratio
    )
    strengths = torch.full((1,), strength, device=device)

    with torch.no_grad():
        conditioning = model.encode(
            torch.from_numpy(starting_sample).float().unsqueeze(0).to(device)
        )
        alpha, sigma = scheduler.alpha_sigma(timesteps[:1].to(device))
        sample = alpha.to(device) * conditioning + sigma.to(device) * torch.randn(
            conditioning.shape, generator=generator, device=device
        )

        for i in tqdm(range(len(timesteps) - 1), desc="sampling"):
            timestep = timesteps[i : i + 1].to(device)
            prev_timestep = timesteps[i + 1 : i + 2].to(device)
            velocity = predict_velocity(
                model, sample, timestep, conditioning, strengths, config.guidance_scale
            )
            sample = scheduler.step(
                sample,
                velocity.float(),
                timestep,
                prev_timestep,
                config.sampler_eta,
                generator,
            )

        restored = model.decode(sample).float().cpu().numpy()[0]

    return restored, starting_sample


def main():
    config = Config.load()
    os.makedirs(config.test_output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LatentAudioDiffusionModel.from_pretrained(
        os.path.join(config.output_dir, config.test_checkpoint_name), config
    )
    model.to(device)
    model.eval()

    scheduler = build_diffusion_scheduler(config)
    degrade = DegradationPipeline(config.degradation, config.test_noise_snr_db)

    audio = load_audio(
        config.test_input_path, model.vae_sample_rate, model.vae_audio_channels
    )

    original_length = audio.shape[-1]
    align = model.audio_alignment
    pad_amount = (-original_length) % align
    if pad_amount:
        audio = np.pad(audio, ((0, 0), (0, pad_amount)), mode="constant")

    reconstructed, starting_sample = reconstruct(
        model, scheduler, degrade, audio, config, device
    )

    reconstructed = reconstructed[..., :original_length]
    starting_sample = starting_sample[..., :original_length]

    save_audio(
        os.path.join(config.test_output_dir, "reconstructed.wav"),
        reconstructed,
        model.vae_sample_rate,
    )
    if config.degrade_input:
        save_audio(
            os.path.join(config.test_output_dir, "degraded.wav"),
            starting_sample,
            model.vae_sample_rate,
        )


if __name__ == "__main__":
    main()
