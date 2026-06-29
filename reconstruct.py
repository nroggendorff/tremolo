import os
import argparse
import numpy as np
import torch
import soundfile as sf

from config import Config
from model import ViolinDiffusionModel
from scheduler import build_noise_scheduler
from augmentations import DegradationPipeline


def sample_size(cfg: Config):
    raw = int(cfg.sample_rate * cfg.segment_seconds)
    return (raw // 64) * 64


def fix_length(x, target_len):
    x = x[:target_len]
    if len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)))
    return x


def load_audio(path, target_sr):
    audio, sr = sf.read(path, always_2d=False)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype(np.float32)

    if sr != target_sr:

        idx = np.linspace(0, len(audio) - 1, int(len(audio) * target_sr / sr))
        i0 = np.floor(idx).astype(int)
        i1 = np.clip(i0 + 1, 0, len(audio) - 1)
        w = idx - i0
        audio = (1 - w) * audio[i0] + w * audio[i1]

    return audio.astype(np.float32)


def save_audio(path, audio, sr):
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio, sr)


def main():
    config = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default=os.path.join(config.output_dir, "final")
    )
    parser.add_argument("--input", type=str, default="test.flac")
    parser.add_argument("--output_dir", type=str, default="test_outputs")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--chunk_overlap", type=int, default=2048)
    args = parser.parse_args()

    config = Config.from_sagemaker()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViolinDiffusionModel.from_pretrained(args.checkpoint)
    model.to(device)
    model.eval()

    scheduler = build_noise_scheduler(config)
    degrade = DegradationPipeline(config.degradation)
    rng = np.random.default_rng(config.seed)

    audio = load_audio(args.input, config.sample_rate)

    chunk_size = sample_size(config)

    step = chunk_size - args.chunk_overlap

    out = np.zeros(len(audio), dtype=np.float32)
    weight = np.zeros(len(audio), dtype=np.float32)

    for start in range(0, len(audio), step):
        end = start + chunk_size
        chunk = audio[start:end]

        chunk = fix_length(chunk, chunk_size)

        degraded = degrade(chunk, config.sample_rate, strength=1.0, rng=rng)

        degraded = fix_length(degraded, chunk_size)

        x = torch.tensor(degraded, dtype=torch.float32, device=device)
        x = x.unsqueeze(0).unsqueeze(0)

        timesteps = torch.linspace(
            config.num_train_timesteps - 1,
            0,
            args.steps,
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            for t in timesteps:
                t = t.unsqueeze(0)

                pred = model(x, t)

                strength = scheduler.strength(t.cpu()).item()

                x = x + (pred - x) * strength

                x = torch.clamp(x, -1.0, 1.0)

        chunk_out = x.squeeze(0).squeeze(0).cpu().numpy()

        valid_len = min(chunk_size, len(audio) - start)

        out[start : start + valid_len] += chunk_out[:valid_len]
        weight[start : start + valid_len] += 1.0

    out = np.divide(out, weight, out=np.zeros_like(out), where=weight > 0)

    save_audio(
        os.path.join(args.output_dir, "reconstructed.wav"), out, config.sample_rate
    )


if __name__ == "__main__":
    main()
