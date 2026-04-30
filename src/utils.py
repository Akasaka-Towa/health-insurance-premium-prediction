import json
import numpy as np
from pathlib import Path


def save_metrics(metrics: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {path}")


def load_metrics(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_model_weights(weights: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, weights)
    print(f"Weights saved → {path}")


def load_model_weights(path: str) -> dict:
    return np.load(path, allow_pickle=True).item()


def feature_importance(W: np.ndarray, feature_names: list) -> list:
    abs_weights = np.abs(W.flatten())
    ranked = sorted(
        zip(feature_names, abs_weights.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked


def print_metrics(metrics: dict):
    print("\n=== Insurance Premium Evaluation Metrics ===")
    for k, v in metrics.items():
        print(f"  {k:>6}: {v:.4f}")
    print("============================================\n")
