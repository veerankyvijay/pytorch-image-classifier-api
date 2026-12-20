"""FastAPI app: POST /predict with an image file, GET /health.

uv run uvicorn classifier.api:app --port 8000
"""

import io
import os
from functools import lru_cache
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from classifier import CLASS_NAMES
from classifier.data import build_transform

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.onnx")


class Prediction(BaseModel):
    """What /predict returns."""

    label: str = Field(description="Most likely clothing class")
    class_id: int = Field(ge=0, le=9)
    confidence: float = Field(ge=0.0, le=1.0)
    top3: dict[str, float] = Field(description="Three best classes with probabilities")


class Health(BaseModel):
    """What /health returns."""

    status: str
    model_loaded: bool


@lru_cache(maxsize=1)
def load_model(path: str = MODEL_PATH) -> ort.InferenceSession:
    """Load the ONNX model once and keep it in memory (CPU only)."""
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def softmax(logits: np.ndarray) -> np.ndarray:
    """Turn raw class scores into probabilities that add up to 1."""
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Bytes of any image -> normalised float32 array of shape (1, 1, 28, 28).

    Uses the same transform as training, so the model sees data in the same format.
    """
    image = Image.open(io.BytesIO(image_bytes))
    return build_transform()(image).unsqueeze(0).numpy()


app = FastAPI(title="FashionMNIST classifier", version="0.1.0")


@app.get("/health", response_model=Health)
def health() -> Health:
    """Tell a load balancer or Docker whether the service is ready."""
    try:
        load_model(MODEL_PATH)
        return Health(status="ok", model_loaded=True)
    except Exception:  # missing or broken model file
        return Health(status="model missing", model_loaded=False)


@app.post("/predict", response_model=Prediction)
async def predict(file: Annotated[UploadFile, File()]) -> Prediction:
    """Classify one uploaded image (PNG/JPG). Works best on a 28x28 grayscale item photo."""
    try:
        image = preprocess(await file.read())
    except UnidentifiedImageError as err:
        raise HTTPException(status_code=400, detail="File is not a readable image") from err
    logits = load_model(MODEL_PATH).run(None, {"image": image})[0][0]
    probs = softmax(logits)
    top3 = np.argsort(probs)[::-1][:3]  # indices of the 3 highest probabilities
    class_id = int(top3[0])
    return Prediction(
        label=CLASS_NAMES[class_id],
        class_id=class_id,
        confidence=round(float(probs[class_id]), 4),
        top3={CLASS_NAMES[int(i)]: round(float(probs[i]), 4) for i in top3},
    )
