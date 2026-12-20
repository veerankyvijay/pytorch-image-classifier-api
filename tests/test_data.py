"""Tests for data transforms and splitting (no download needed)."""

import numpy as np
from PIL import Image
from torchvision.datasets import FakeData

from classifier.data import build_transform, make_loaders, split_indices


def test_transform_gives_1x28x28() -> None:
    """Any RGB image of any size becomes one grayscale 28x28 channel."""
    image = Image.fromarray(np.random.randint(0, 255, (64, 50, 3), dtype=np.uint8))
    tensor = build_transform()(image)
    assert tuple(tensor.shape) == (1, 28, 28)


def test_split_is_seeded_and_disjoint() -> None:
    """Same seed -> same split; train and val never share an index."""
    train_a, val_a = split_indices(100, 70, 20, seed=1)
    train_b, val_b = split_indices(100, 70, 20, seed=1)
    assert train_a == train_b and val_a == val_b
    assert not set(train_a) & set(val_a)
    assert len(train_a) == 70 and len(val_a) == 20


def test_loader_batch_shapes() -> None:
    """A batch has shape (batch, 1, 28, 28) and integer labels."""
    fake = FakeData(size=50, image_size=(1, 28, 28), num_classes=10, transform=build_transform())
    train_loader, val_loader, _ = make_loaders(fake, fake, 30, 10, batch_size=8, seed=0)
    images, labels = next(iter(train_loader))
    assert tuple(images.shape) == (8, 1, 28, 28)
    assert labels.dtype.is_floating_point is False
    assert len(val_loader.dataset) == 10
