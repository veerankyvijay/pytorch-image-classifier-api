"""Shared test helpers."""

from pathlib import Path

import pytest
import torch

from classifier.model import SmallCNN
from classifier.train import export_onnx


@pytest.fixture()
def tiny_model_path(tmp_path: Path) -> Path:
    """An untrained ONNX model, so API tests never need real training."""
    torch.manual_seed(0)
    path = tmp_path / "model.onnx"
    export_onnx(SmallCNN(), path)
    return path
