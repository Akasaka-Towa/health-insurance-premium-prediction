import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from itertools import combinations_with_replacement


# ---------------------------------------------------------------------------
# Core preprocessing (unchanged from original)
# ---------------------------------------------------------------------------

def compute_stats(X: np.ndarray) -> dict:
    mean = X.mean(axis=0)
    std  = X.std(axis=0) + 1e-8
    return {"mean": mean.tolist(), "std": std.tolist()}


def normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.array(stats["mean"], dtype=np.float32)
    std  = np.array(stats["std"],  dtype=np.float32)
    return (X - mean) / std


def split_data(X: np.ndarray, y: np.ndarray,
               test_size: float = 0.2, seed: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def save_stats(stats: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)


def load_stats(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Polynomial features
# ---------------------------------------------------------------------------

def polynomial_features(X: np.ndarray, degree: int = 2) -> np.ndarray:
    if degree < 1:
        raise ValueError("degree must be >= 1")
    if degree == 1:
        return X.astype(np.float32)

    n_samples, n_features = X.shape
    col_indices = list(range(n_features))
    combos = []
    for d in range(1, degree + 1):
        combos.extend(combinations_with_replacement(col_indices, d))

    out = np.empty((n_samples, len(combos)), dtype=np.float32)
    for i, combo in enumerate(combos):
        col = np.ones(n_samples, dtype=np.float32)
        for idx in combo:
            col *= X[:, idx]
        out[:, i] = col
    return out


def poly_feature_names(feature_names: list, degree: int = 2) -> list:
    if degree == 1:
        return list(feature_names)
    col_indices = list(range(len(feature_names)))
    names = []
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(col_indices, d):
            parts = [feature_names[i] for i in combo]
            if len(set(parts)) == 1:
                names.append(parts[0] if d == 1 else f"{parts[0]}^{d}")
            else:
                names.append("*".join(parts))
    return names


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

def select_features_by_variance(X: np.ndarray, feature_names: list,
                                  threshold: float = 0.01):
    variances = X.var(axis=0)
    mask = variances >= threshold
    selected_indices = np.where(mask)[0]
    selected_names = [feature_names[i] for i in selected_indices]
    print(f"[Feature Selection/Variance] Kept {mask.sum()}/{len(mask)} features "
          f"(threshold={threshold})")
    return X[:, mask], selected_names, selected_indices.tolist()


def select_features_by_correlation(X: np.ndarray, y: np.ndarray,
                                    feature_names: list, top_k: int = None,
                                    threshold: float = None):
    if top_k is None and threshold is None:
        raise ValueError("Provide either top_k or threshold for correlation selection.")

    correlations = np.array([
        np.abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(X.shape[1])
    ])
    correlations = np.nan_to_num(correlations, nan=0.0)

    if top_k is not None:
        top_k = min(top_k, X.shape[1])
        selected_indices = np.argsort(correlations)[::-1][:top_k]
    else:
        selected_indices = np.where(correlations >= threshold)[0]

    selected_indices = np.sort(selected_indices)
    selected_names = [feature_names[i] for i in selected_indices]
    print(f"[Feature Selection/Correlation] Kept {len(selected_indices)}/{X.shape[1]} features")
    return X[:, selected_indices], selected_names, selected_indices.tolist()
