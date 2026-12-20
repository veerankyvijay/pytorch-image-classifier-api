"""Run 3 small experiments, then copy the best model (by validation accuracy) to models/.

uv run python -m classifier.experiments
"""

import json
import shutil
from pathlib import Path

from classifier.train import TrainConfig, run

EXPERIMENTS: list[TrainConfig] = [
    TrainConfig(run_name="baseline", lr=1e-3, dropout=0.25),
    TrainConfig(run_name="high-lr", lr=3e-3, dropout=0.25),
    TrainConfig(run_name="no-dropout", lr=1e-3, dropout=0.0),
]


def main() -> None:
    """Train each config one after another (never in parallel, to save RAM)."""
    results = {cfg.run_name: run(cfg) for cfg in EXPERIMENTS}
    best = max(results, key=lambda name: results[name]["val_acc"])
    Path("models").mkdir(exist_ok=True)
    shutil.copy(Path("artifacts") / best / "model.onnx", Path("models") / "model.onnx")
    Path("reports").mkdir(exist_ok=True)
    for name in ("curves.png", "confusion_matrix.png"):
        shutil.copy(Path("artifacts") / best / name, Path("reports") / name)
    summary = {"best_run": best, "runs": results}
    Path("reports/results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
