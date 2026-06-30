import os

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from augmentations import DegradationPipeline
from config import Config
from model import LatentAudioDiffusionModel
from scheduler import build_noise_scheduler


def load_audio(path, target_sample_rate, mono):
    array, native_sample_rate = sf.read(path, always_2d=True)
    array = array.T.mean(axis=0, keepdims=True) if mono else array.T

    if native_sample_rate != target_sample_rate:
        from scipy import signal

        target_length = round(array.shape[-1] * target_sample_rate / native_sample_rate)
        array = signal.resample(array, target_length, axis=-1)

    return array.astype(np.float32)


def save_audio(path, audio, sample_rate):
    sf.write(path, np.clip(audio, -1.0, 1.0).T, sample_rate)


def to_vae_channels(audio, channels):
    return audio if audio.shape[1] == channels else audio.repeat(1, channels, 1)


def make_degrade_fn(model, degrade, sample_rate, rng, device):
    def degrade_at(audio, strength, state):
        rng.bit_generator.state = state
        degraded = np.stack(
            [
                np.stack(
                    [
                        degrade(channel, sample_rate, strength, rng)
                        for channel in example
                    ]
                )
                for example in audio
            ]
        )
        return model.encode(torch.from_numpy(degraded).float().to(device))

    def degrade_fn(latent_clean_estimate, strength_now, strength_prev):
        audio = model.decode(latent_clean_estimate).float().cpu().numpy()
        state = rng.bit_generator.state
        return degrade_at(audio, strength_now, state), degrade_at(
            audio, strength_prev, state
        )

    return degrade_fn


def reconstruct(model, scheduler, degrade, audio, config, device):
    latent = model.encode(
        to_vae_channels(
            torch.from_numpy(audio).unsqueeze(0).to(device), model.vae_audio_channels
        )
    )
    degrade_fn = make_degrade_fn(
        model,
        degrade,
        model.vae_sample_rate,
        np.random.default_rng(config.seed),
        device,
    )

    timesteps = scheduler.sampling_timesteps(config.num_inference_steps)
    with torch.no_grad():
        for i in tqdm(range(len(timesteps)), desc="sampling"):
            timestep = timesteps[i : i + 1].to(device)
            prev_timestep = (
                timesteps[i + 1 : i + 2]
                if i + 1 < len(timesteps)
                else torch.zeros(1, dtype=torch.long)
            ).to(device)
            prediction = model(latent, timestep)
            latent = scheduler.step(
                prediction, timestep, prev_timestep, latent, degrade_fn
            )

    return model.decode(latent).float().cpu().numpy()[0]


def main():
    config = Config.from_sagemaker()
    os.makedirs(config.test_output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LatentAudioDiffusionModel.from_pretrained(
        os.path.join(config.output_dir, config.test_checkpoint_name), config
    )
    model.to(device)
    model.eval()

    scheduler = build_noise_scheduler(config)
    degrade = DegradationPipeline(config.degradation)

    audio = load_audio(config.test_input_path, model.vae_sample_rate, config.mono)

    original_length = audio.shape[-1]
    align = 2048
    if original_length % align != 0:
        pad_amount = align - (original_length % align)
        audio = np.pad(audio, ((0, 0), (0, pad_amount)), mode="constant")
    else:
        pad_amount = 0

    reconstructed = reconstruct(model, scheduler, degrade, audio, config, device)

    if pad_amount > 0:
        reconstructed = reconstructed[..., :original_length]

    save_audio(
        os.path.join(config.test_output_dir, "reconstructed.wav"),
        reconstructed,
        model.vae_sample_rate,
    )


if __name__ == "__main__":
    main()
