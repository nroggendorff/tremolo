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
from scheduler import build_noise_scheduler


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


def make_degrade_at(degrade, sample_rate, rng):
    base_state = rng.bit_generator.state

    def degrade_at(audio, strength):
        rng.bit_generator.state = base_state
        return np.stack(
            [degrade(channel, sample_rate, strength, rng) for channel in audio]
        )

    return degrade_at


def predict_clean(model, sample, timestep, device):
    latent = model.encode(torch.from_numpy(sample).float().unsqueeze(0).to(device))
    return model.decode(model(latent, timestep)).float().cpu().numpy()[0]


def reconstruct(model, scheduler, degrade, audio, config, device):
    degrade_at = make_degrade_at(
        degrade, model.vae_sample_rate, np.random.default_rng(config.seed)
    )
    timesteps = scheduler.sampling_timesteps(
        config.num_inference_steps, config.reconstruction_start_strength
    )

    sample = audio
    if config.degrade_input:
        sample = degrade_at(audio, scheduler.strength(timesteps[:1]).item())
    starting_sample = sample

    with torch.no_grad():
        for i in tqdm(range(len(timesteps)), desc="sampling"):
            timestep = timesteps[i : i + 1].to(device)
            prev_timestep = (
                timesteps[i + 1 : i + 2]
                if i + 1 < len(timesteps)
                else torch.zeros(1, dtype=torch.long)
            ).to(device)
            estimate = predict_clean(model, sample, timestep, device)
            sample = scheduler.step(estimate, prev_timestep, degrade_at)

    return estimate, starting_sample


def main():
    config = Config.load()
    os.makedirs(config.test_output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LatentAudioDiffusionModel.from_pretrained(
        os.path.join(config.output_dir, config.test_checkpoint_name), config
    )
    model.to(device)
    model.eval()

    scheduler = build_noise_scheduler(config)
    degrade = DegradationPipeline(config.degradation)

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
