# pytorch-image-classifier-api

[![CI](https://github.com/veerankyvijay/pytorch-image-classifier-api/actions/workflows/ci.yml/badge.svg)](https://github.com/veerankyvijay/pytorch-image-classifier-api/actions/workflows/ci.yml)

A small PyTorch CNN (convolutional neural network) that classifies clothing images from the
[FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) dataset, exported to ONNX and
served as a web API with FastAPI. Experiments are tracked with MLflow, tested with pytest,
packaged with Docker and checked by GitHub Actions CI (continuous integration).

## What and why

Training a model is only one step. This project practises the whole path from data to a running
service on a normal laptop CPU:

1. **Train** a small CNN (206,922 weights) with a fixed seed, so results can be repeated.
2. **Track** 3 experiments in MLflow (learning rate and dropout) and pick the best by validation accuracy.
3. **Export** the best model to ONNX (Open Neural Network Exchange), one portable file.
4. **Serve** it with FastAPI + ONNX Runtime: `POST /predict` (upload an image) and `GET /health`.
5. **Ship** it with tests, a Dockerfile and a CI pipeline (lint + tests + Docker build).

## Architecture

```mermaid
flowchart LR
    A[FashionMNIST<br/>torchvision download] --> B[data.py<br/>seeded split 20k train / 5k val]
    B --> C[train.py<br/>SmallCNN + Adam, 3 epochs]
    C -->|params, metrics, plots| D[(MLflow<br/>./mlruns)]
    C --> E[experiments.py<br/>3 runs, best by val acc]
    E --> F[models/model.onnx]
    E --> G[reports/<br/>curves + confusion matrix]
    F --> H[api.py<br/>FastAPI + ONNX Runtime]
    U[Client] -->|POST /predict image| H
    H -->|label, confidence, top 3| U
    H --> I[Docker image]
    J[GitHub Actions] -->|ruff, pytest, docker build + /health check| I
```

## Project layout

```
src/classifier/
  data.py         transform (shared by training and API), seeded split, DataLoaders
  model.py        SmallCNN: 2 conv blocks + small classifier head
  train.py        one training run: MLflow logging, plots, ONNX export
  experiments.py  runs 3 configs one after another, copies the best to models/
  api.py          FastAPI app with Pydantic response models
tests/            10 pytest tests (data shapes, model forward, ONNX export, API)
models/model.onnx best trained model (0.8 MB), used by the API and the Docker image
reports/          curves.png, confusion_matrix.png, results.json, train_log.txt
```

## How to run

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. CPU only, no API keys.

```bash
uv sync                                    # install locked dependencies (CPU PyTorch)
uv run pytest -q                           # 10 tests, no download or training needed
uv run ruff check .                        # lint

uv run python -m classifier.experiments    # download data (~30 MB), train 3 runs (~7 min CPU)
uv run python -m classifier.train --lr 0.002 --run-name my-run   # or one custom run
uv run mlflow ui --backend-store-uri ./mlruns                    # compare runs in the browser

uv run uvicorn classifier.api:app --port 8000                    # start the API
curl -F "file=@shoe.png" http://localhost:8000/predict
```

Interactive API docs: http://localhost:8000/docs

With Docker (not tested on my PC because Docker is not installed there; the CI pipeline builds the
image and checks `/health`):

```bash
docker compose up --build
```

Example `/predict` answer:

```json
{"label": "Shirt", "class_id": 6, "confidence": 0.5593,
 "top3": {"Shirt": 0.5593, "Pullover": 0.3985, "T-shirt/top": 0.0228}}
```

## Results (measured on 20 Dec 2026, laptop CPU, seed 42)

Each run: 20,000 training images, 5,000 validation images, 3 epochs, batch 64, Adam.
Test accuracy is on the full 10,000-image FashionMNIST test set.

| Run        | Learning rate | Dropout | Val accuracy | Test accuracy | Train time |
|------------|---------------|---------|--------------|---------------|------------|
| baseline   | 0.001         | 0.25    | 88.02%       | 86.80%        | 2.8 min    |
| **high-lr**| **0.003**     | **0.25**| **88.60%**   | **87.63%**    | **2.0 min**|
| no-dropout | 0.001         | 0.0     | 87.78%       | 86.43%        | 2.3 min    |

- Best run (chosen by validation accuracy): **high-lr, 87.63% test accuracy**.
- All 3 runs together took about 7 minutes of CPU training.
- API check: 40 of the first 50 test images classified correctly through `POST /predict`;
  median response time 19 ms with FastAPI's TestClient on the same laptop.
- The ONNX model gives the same outputs as the PyTorch model (difference below 0.00001, checked in a test).

Training and validation curves (best run):

![curves](reports/curves.png)

Confusion matrix on the test set (best run):

![confusion matrix](reports/confusion_matrix.png)

Per-class recall (share of each class found correctly):

| Class | Recall | Most often confused with |
|-------|--------|--------------------------|
| Sneaker | 99.0% | Ankle boot |
| Trouser | 98.1% | Dress |
| Bag | 97.8% | Sneaker |
| Sandal | 94.1% | Sneaker |
| Ankle boot | 89.6% | Sneaker |
| Dress | 86.5% | Shirt |
| T-shirt/top | 83.6% | Shirt |
| Pullover | 82.8% | Shirt |
| Coat | 76.9% | Pullover |
| Shirt | 67.9% | T-shirt/top |

The model is good at shapes that are clearly different (trousers, bags, shoes) and weakest on
upper-body clothes that look alike at 28x28 pixels: shirts, T-shirts, pullovers and coats.

## What I learned

1. **Use one preprocessing function for training and serving.** `build_transform()` is shared, so
   the API sees images exactly like the model did during training.
2. **Choose with validation data, report with test data.** The best run was picked by validation
   accuracy; the test set was only used to report the final number.
3. **Libraries change.** I planned TorchScript export, but PyTorch 2.16 no longer has
   `torch.jit.trace`. ONNX + ONNX Runtime was the more portable replacement, and a test now checks
   that the exported file gives the same answers as PyTorch.
4. **A higher learning rate helped in a short budget.** With only 3 epochs, lr 0.003 learned faster
   than 0.001. Dropout helped a little on test accuracy (86.80% vs 86.43%).
5. **Small hardware still works.** Subsets, `num_workers=0` and sequential runs kept RAM low, and
   the full pipeline trains in about 7 minutes on a laptop CPU.

## Limits and next steps

- FashionMNIST images are centred, grayscale and 28x28; real photos would need fine-tuning or a
  pretrained model.
- Next: data augmentation, more epochs, upload size limit, request logging, and the MLflow model registry.
