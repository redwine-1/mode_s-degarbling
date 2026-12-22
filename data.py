"""
Mixture dataset and dataloaders.

Reads the files written by the mixing cell of notebooks/create_dataset.ipynb:
    dataset/mixed/{train,val,test}/mixed_signal_{i}.pt
Each file is a dict with complex64 `mixed_signal`, `target_1`, `target_2`
(target_1 + target_2 == mixed_signal) plus the mixing parameters. Splits are
fixed on disk (no index-range splitting, no leakage between splits).
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

import config

META_KEYS = ("signal_1_id", "signal_2_id", "sir", "offset_freq", "relative_delay", "delay_samples")


class MixtureDataset(Dataset):
    """Item: (mixture (T,), targets (2, T)), all complex64.

    With return_meta=True a third item, a dict of the mixing parameters, is returned
    (needed later to break results down by SIR / frequency offset / delay).
    """

    def __init__(self, split, data_root=config.DATA_ROOT, return_meta=False):
        self.dir = Path(data_root) / "mixed" / split
        self.files = sorted(p.name for p in self.dir.glob("mixed_signal_*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No mixtures in {self.dir}. Run the mixing cell of the notebook first.")
        self.return_meta = return_meta

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = torch.load(self.dir / self.files[idx], weights_only=True)
        targets = torch.stack([d["target_1"], d["target_2"]])
        if self.return_meta:
            return d["mixed_signal"], targets, {k: d[k] for k in META_KEYS}
        return d["mixed_signal"], targets


def make_loader(split, batch_size, data_root=config.DATA_ROOT, num_workers=4, pin_memory=True,
                num_samples=None, return_meta=False):
    """
    num_samples: train -> random subset of this size, redrawn every epoch (None = whole split);
                 other splits -> the first num_samples items, fixed (None = whole split).
    """
    ds = MixtureDataset(split, data_root, return_meta)
    train = split == "train"
    if num_samples is not None:
        num_samples = min(num_samples, len(ds))

    if train:
        sampler = RandomSampler(ds, replacement=False, num_samples=num_samples)
    elif num_samples is not None:
        sampler = range(num_samples)
    else:
        sampler = None

    return DataLoader(
        ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=train,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def make_loaders(batch_size, data_root=config.DATA_ROOT, num_workers=4, pin_memory=True,
                 samples_per_epoch=None, val_samples=None):
    train = make_loader("train", batch_size, data_root, num_workers, pin_memory, samples_per_epoch)
    val = make_loader("val", batch_size, data_root, num_workers, pin_memory, val_samples)
    return train, val
