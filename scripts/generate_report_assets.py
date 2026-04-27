from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TrainLog:
    step: int
    loss: float
    acc: float


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_moons_dataset_plot(*, X: np.ndarray, y: np.ndarray, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, cmap="jet")
    plt.title("Two-Moons Dataset (make_moons)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _train_mlp_and_log(*, X: np.ndarray, y: np.ndarray, steps: int) -> tuple[object, list[TrainLog]]:
    from micrograd.engine import Value
    from micrograd.nn import MLP

    model = MLP(2, [16, 16, 1])

    def loss(batch_size: int | None = None):
        if batch_size is None:
            Xb, yb = X, y
        else:
            ri = np.random.permutation(X.shape[0])[:batch_size]
            Xb, yb = X[ri], y[ri]

        inputs = [list(map(Value, xrow)) for xrow in Xb]
        scores = list(map(model, inputs))

        losses = [(1 + -yi * scorei).relu() for yi, scorei in zip(yb, scores)]
        data_loss = sum(losses) * (1.0 / len(losses))

        alpha = 1e-4
        reg_loss = alpha * sum((p * p for p in model.parameters()))
        total_loss = data_loss + reg_loss

        accuracy = [(yi > 0) == (scorei.data > 0) for yi, scorei in zip(yb, scores)]
        return total_loss, sum(accuracy) / len(accuracy)

    logs: list[TrainLog] = []
    for k in range(steps):
        total_loss, acc = loss()
        model.zero_grad()
        total_loss.backward()

        learning_rate = 1.0 - 0.9 * k / steps
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        logs.append(TrainLog(step=k, loss=float(total_loss.data), acc=float(acc)))

    return model, logs


def _save_training_curves(*, logs: list[TrainLog], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = [l.step for l in logs]
    losses = [l.loss for l in logs]
    accs = [l.acc * 100.0 for l in logs]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(steps, losses, color="#1f77b4", linewidth=2, label="Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(steps, accs, color="#d62728", linewidth=2, label="Accuracy (%)")
    ax2.set_ylabel("Accuracy (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    plt.title("Training Curves (micrograd MLP on make_moons)")
    fig.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_decision_boundary_plot(
    *,
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    h: float = 0.35,
) -> None:
    import matplotlib.pyplot as plt
    from micrograd.engine import Value

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Xmesh = np.c_[xx.ravel(), yy.ravel()]

    inputs = [list(map(Value, xrow)) for xrow in Xmesh]
    scores = list(map(model, inputs))
    Z = np.array([s.data > 0 for s in scores]).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k", linewidths=0.3)
    plt.title("Decision Boundary (micrograd MLP)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> int:
    # Reproducible run (matches the demo notebook).
    np.random.seed(1337)
    random.seed(1337)

    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=100, noise=0.1)
    y = y * 2 - 1  # -> {-1, +1}

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "report_assets"
    _ensure_dir(out_dir)

    _save_moons_dataset_plot(X=X, y=y, out_path=out_dir / "moons_dataset.png")

    model, logs = _train_mlp_and_log(X=X, y=y, steps=100)
    _save_training_curves(logs=logs, out_path=out_dir / "training_curves.png")
    _save_decision_boundary_plot(model=model, X=X, y=y, out_path=out_dir / "decision_boundary.png", h=0.35)

    # Minimal text output for confirmation in CLI usage.
    last = logs[-1]
    print(f"wrote={out_dir}")
    print(f"final_step={last.step} final_loss={last.loss:.4f} final_acc={last.acc*100:.1f}%")

    # Silence a common CI nit: this script is intentionally unused in packaging.
    os.environ.get("MICROGRAD_REPORT_ASSETS", "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

