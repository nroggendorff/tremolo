import numpy as np
import torch
from torch.utils.data import DataLoader


def collate_clean_batch(batch):
    channels = batch[0]["clean"].shape[0]
    max_length = max(example["clean"].shape[-1] for example in batch)
    clean = np.zeros((len(batch), channels, max_length), dtype=np.float32)
    degraded = np.zeros_like(clean)
    for i, example in enumerate(batch):
        clean[i, :, : example["clean"].shape[-1]] = example["clean"]
        degraded[i, :, : example["degraded"].shape[-1]] = example["degraded"]
    return {
        "clean": torch.from_numpy(clean),
        "degraded": torch.from_numpy(degraded),
        "lengths": torch.tensor(
            [example["length"] for example in batch], dtype=torch.long
        ),
        "strengths": torch.tensor(
            [example["strength"] for example in batch], dtype=torch.float32
        ),
    }


def build_dataloader(dataset, config, collate_fn=collate_clean_batch):
    workers = config.num_workers
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
        persistent_workers=workers > 0,
        **({"prefetch_factor": config.prefetch_factor} if workers > 0 else {}),
    )
