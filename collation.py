import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler


def collate_clean_batch(batch):
    channels = batch[0]["clean"].shape[0]
    max_length = max(example["clean"].shape[-1] for example in batch)
    padded = np.zeros((len(batch), channels, max_length), dtype=np.float32)
    for i, example in enumerate(batch):
        clean = example["clean"]
        padded[i, :, : clean.shape[-1]] = clean
    return {
        "clean": torch.from_numpy(padded),
        "lengths": torch.tensor(
            [example["length"] for example in batch], dtype=torch.long
        ),
    }


class LengthGroupedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, megabatch_size=50, seed=0):
        self.lengths = lengths
        self.batch_size = batch_size
        self.megabatch_size = megabatch_size * batch_size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.lengths) // self.batch_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        order = torch.randperm(len(self.lengths), generator=generator).tolist()
        megabatches = [
            sorted(
                order[i : i + self.megabatch_size],
                key=lambda index: self.lengths[index],
                reverse=True,
            )
            for i in range(0, len(order), self.megabatch_size)
        ]
        batches = [
            megabatch[i : i + self.batch_size]
            for megabatch in megabatches
            for i in range(0, len(megabatch) - self.batch_size + 1, self.batch_size)
        ]
        batch_order = torch.randperm(len(batches), generator=generator).tolist()
        for index in batch_order:
            yield batches[index]


def build_dataloader(dataset, config, collate_fn=collate_clean_batch):
    if config.length_grouped_batches:
        return DataLoader(
            dataset,
            batch_sampler=LengthGroupedBatchSampler(
                dataset.segment_lengths, config.batch_size, seed=config.seed
            ),
            num_workers=config.num_workers,
            collate_fn=collate_fn,
        )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
    )
