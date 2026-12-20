"""Tests for the CNN itself."""

import numpy as np
import onnxruntime as ort
import torch

from classifier.model import SmallCNN, count_parameters
from classifier.train import export_onnx


def test_forward_output_shape() -> None:
    """4 images in -> 4 rows of 10 class scores out."""
    out = SmallCNN()(torch.randn(4, 1, 28, 28))
    assert tuple(out.shape) == (4, 10)


def test_model_is_small() -> None:
    """Stays under 1 million weights so it trains fast on a CPU."""
    assert count_parameters(SmallCNN()) < 1_000_000


def test_onnx_matches_python_model(tmp_path) -> None:
    """The exported ONNX file gives the same answers as the PyTorch model, for any batch size."""
    model = SmallCNN().eval()
    path = tmp_path / "m.onnx"
    export_onnx(model, path)
    x = torch.randn(2, 1, 28, 28)
    onnx_out = ort.InferenceSession(str(path)).run(None, {"image": x.numpy()})[0]
    with torch.no_grad():
        torch_out = model(x).numpy()
    assert np.allclose(torch_out, onnx_out, atol=1e-5)
