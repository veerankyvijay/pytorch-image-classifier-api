"""Tests for the FastAPI service using TestClient (no real server needed)."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from classifier import CLASS_NAMES, api


@pytest.fixture()
def client(tiny_model_path, monkeypatch) -> TestClient:
    """Point the API at the tiny test model."""
    monkeypatch.setattr(api, "MODEL_PATH", str(tiny_model_path))
    api.load_model.cache_clear()
    return TestClient(api.app)


def _png_bytes() -> bytes:
    """A random 28x28 grayscale PNG in memory."""
    buffer = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (28, 28), dtype=np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def test_health_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_valid_label(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in CLASS_NAMES
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top3"]) == 3


def test_predict_rejects_non_image(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_health_reports_missing_model(monkeypatch) -> None:
    monkeypatch.setattr(api, "MODEL_PATH", "does/not/exist.onnx")
    api.load_model.cache_clear()
    assert TestClient(api.app).get("/health").json()["model_loaded"] is False
