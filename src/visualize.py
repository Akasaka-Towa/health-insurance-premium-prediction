import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


PLOTS_DIR = Path("outputs/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_loss_curves(history: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(history["val_loss"],   label="Val Loss",   linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Health Insurance Premium — Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = save_path or str(PLOTS_DIR / "loss_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved loss curve → {path}")


def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray,
                         save_path: str = None):
    yt = y_true.flatten()
    yp = y_pred.flatten()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(yt, yp, alpha=0.4, s=20, color="steelblue")
    lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Premium (INR/month)")
    ax.set_ylabel("Predicted Premium (INR/month)")
    ax.set_title("Predicted Premium vs Actual Premium")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = save_path or str(PLOTS_DIR / "pred_vs_actual.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved pred vs actual → {path}")


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                    save_path: str = None):
    yt = y_true.flatten()
    yp = y_pred.flatten()
    residuals = yt - yp
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(yp, residuals, alpha=0.4, s=20, color="darkorange")
    axes[0].axhline(0, color="red", linewidth=1.5, linestyle="--")
    axes[0].set_xlabel("Predicted Premium (INR/month)")
    axes[0].set_ylabel("Residual (INR/month)")
    axes[0].set_title("Residuals vs Predicted Premium")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(residuals, bins=40, color="mediumseagreen", edgecolor="white")
    axes[1].set_xlabel("Residual (INR/month)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = save_path or str(PLOTS_DIR / "residuals.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved residuals → {path}")


def plot_feature_importance(ranked_features: list, save_path: str = None):
    names  = [r[0] for r in ranked_features]
    scores = [r[1] for r in ranked_features]
    fig, ax = plt.subplots(figsize=(9, max(4, len(names) * 0.4)))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, scores, color="cornflowerblue", edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("|Weight|")
    ax.set_title("Insurance Premium — Feature Importance (|W|)")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    path = save_path or str(PLOTS_DIR / "feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved feature importance → {path}")
