"""Train the SmallCNN on FashionMNIST, log to MLflow, save plots and an ONNX model.

Run one experiment:
    uv run python -m classifier.train --lr 0.001 --epochs 3 --run-name baseline
"""

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from classifier import CLASS_NAMES  # noqa: E402
from classifier.data import load_fashion_mnist, make_loaders  # noqa: E402
from classifier.model import SmallCNN, count_parameters  # noqa: E402


@dataclass
class TrainConfig:
    """All settings for one training run (also logged to MLflow as params)."""

    run_name: str = "baseline"
    lr: float = 1e-3
    epochs: int = 3
    batch_size: int = 64
    dropout: float = 0.25
    train_size: int = 20000
    val_size: int = 5000
    seed: int = 42
    data_dir: str = "data"
    out_dir: str = "artifacts"
    tracking_uri: str = "file:./mlruns"


def set_seed(seed: int) -> None:
    """Make runs repeatable: same seed -> same weights, same shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer
) -> tuple[float, float]:
    """One pass over the training data. Returns (mean loss, accuracy)."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Score the model without training. Returns (loss, accuracy, true labels, predictions)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, y_true, y_pred = 0.0, [], []
    for images, labels in loader:
        logits = model(images)
        total_loss += loss_fn(logits, labels).item()
        y_true.append(labels.numpy())
        y_pred.append(logits.argmax(1).numpy())
    true, pred = np.concatenate(y_true), np.concatenate(y_pred)
    return total_loss / len(true), float((true == pred).mean()), true, pred


def plot_curves(history: dict[str, list[float]], path: Path) -> None:
    """Save train/val loss and accuracy per epoch as one PNG."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, history["train_loss"], marker="o", label="train")
    ax1.plot(epochs, history["val_loss"], marker="o", label="val")
    ax1.set(title="Loss", xlabel="epoch")
    ax2.plot(epochs, history["train_acc"], marker="o", label="train")
    ax2.plot(epochs, history["val_acc"], marker="o", label="val")
    ax2.set(title="Accuracy", xlabel="epoch")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_confusion(true: np.ndarray, pred: np.ndarray, path: Path) -> np.ndarray:
    """Save the test-set confusion matrix as a PNG and return it."""
    matrix = confusion_matrix(true, pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return matrix


def export_onnx(model: nn.Module, path: Path) -> None:
    """Save the model as ONNX so the API can run it with ONNX Runtime, without this class.

    The batch size is left dynamic, so the file accepts 1 or many images at once.
    """
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 28, 28),),
        str(path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        external_data=False,  # keep weights inside the one .onnx file
    )


def run(cfg: TrainConfig) -> dict[str, float]:
    """Train, evaluate, save outputs and log everything to MLflow. Returns final metrics."""
    set_seed(cfg.seed)
    out = Path(cfg.out_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)

    full_train, test = load_fashion_mnist(Path(cfg.data_dir))
    train_loader, val_loader, test_loader = make_loaders(
        full_train, test, cfg.train_size, cfg.val_size, cfg.batch_size, cfg.seed
    )
    model = SmallCNN(dropout=cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # MLflow 3 prefers a database; we opt in to the simple local folder store (./mlruns).
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment("fashion-mnist-cnn")
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    start = time.perf_counter()
    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.log_params({**asdict(cfg), "num_params": count_parameters(model)})
        for epoch in range(1, cfg.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
            val_loss, val_acc, _, _ = evaluate(model, val_loader)
            for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc), strict=True):
                history[key].append(value)
                mlflow.log_metric(key, value, step=epoch)
            print(f"[{cfg.run_name}] epoch {epoch}: train={train_acc:.4f} val={val_acc:.4f}")

        _, test_acc, true, pred = evaluate(model, test_loader)
        minutes = (time.perf_counter() - start) / 60
        metrics = {
            "val_acc": history["val_acc"][-1],
            "test_acc": test_acc,
            "train_minutes": round(minutes, 2),
        }
        mlflow.log_metrics(metrics)

        plot_curves(history, out / "curves.png")
        matrix = plot_confusion(true, pred, out / "confusion_matrix.png")
        export_onnx(model, out / "model.onnx")
        (out / "metrics.json").write_text(
            json.dumps({**metrics, "confusion_matrix": matrix.tolist()}, indent=2)
        )
        mlflow.log_artifacts(str(out))
    print(f"[{cfg.run_name}] test_acc={test_acc:.4f} in {minutes:.1f} min")
    return metrics


def parse_args() -> TrainConfig:
    """Read command-line flags into a TrainConfig."""
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    for name, value in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    run(parse_args())
