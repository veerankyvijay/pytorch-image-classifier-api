"""Data loading: FashionMNIST with a fixed-seed train/validation split."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Mean and std of FashionMNIST pixels (0-1 scale), used to normalise inputs.
MEAN, STD = 0.2860, 0.3530


def build_transform() -> transforms.Compose:
    """Turn a PIL image into a normalised 1x28x28 float tensor."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((MEAN,), (STD,)),
        ]
    )


def split_indices(n: int, train_size: int, val_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Shuffle 0..n-1 with a seed and return (train, val) index lists that do not overlap."""
    if train_size + val_size > n:
        raise ValueError("train_size + val_size is larger than the dataset")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator).tolist()
    return order[:train_size], order[train_size : train_size + val_size]


def make_loaders(
    full_train: Dataset,
    test: Dataset,
    train_size: int,
    val_size: int,
    batch_size: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test DataLoaders. num_workers=0 keeps RAM use low."""
    train_idx, val_idx = split_indices(len(full_train), train_size, val_size, seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(full_train, train_idx), batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(Subset(full_train, val_idx), batch_size=256)
    test_loader = DataLoader(test, batch_size=256)
    return train_loader, val_loader, test_loader


def load_fashion_mnist(data_dir: Path) -> tuple[Dataset, Dataset]:
    """Download (first time only) and return the FashionMNIST train and test sets."""
    transform = build_transform()
    train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
    return train, test
