import tensorflow as tf
import numpy as np
import math
from model import LinearRegression, mse_loss, l2_regularization
from sklearn.model_selection import KFold


def build_dataset(X: np.ndarray, y: np.ndarray,
                  batch_size: int, shuffle: bool = True):
    ds = tf.data.Dataset.from_tensor_slices(
        (tf.cast(X, tf.float32), tf.cast(y, tf.float32))
    )
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=42)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# Learning rate schedulers
# ---------------------------------------------------------------------------

def lr_schedule(initial_lr: float, epoch: int,
                decay_rate: float = 0.95, decay_steps: int = 10) -> float:
    return initial_lr * (decay_rate ** (epoch // decay_steps))


def lr_exponential_decay(initial_lr: float, epoch: int,
                          decay_rate: float = 0.95,
                          decay_steps: int = 10) -> float:
    return initial_lr * (decay_rate ** (epoch / decay_steps))


def lr_cosine_decay(initial_lr: float, epoch: int,
                    total_epochs: int, alpha: float = 0.0) -> float:
    cosine = 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
    return alpha * initial_lr + (1 - alpha) * initial_lr * cosine


def get_lr(scheduler: str, initial_lr: float, epoch: int, total_epochs: int,
           decay_rate: float, decay_steps: int) -> float:
    if scheduler == "step":
        return lr_schedule(initial_lr, epoch, decay_rate, decay_steps)
    elif scheduler == "exponential":
        return lr_exponential_decay(initial_lr, epoch, decay_rate, decay_steps)
    elif scheduler == "cosine":
        return lr_cosine_decay(initial_lr, epoch, total_epochs)
    else:
        raise ValueError(f"Unknown scheduler: '{scheduler}'. "
                         f"Choose from: step, exponential, cosine")


# ---------------------------------------------------------------------------
# Training step with optional gradient clipping
# ---------------------------------------------------------------------------

def train_epoch(model: LinearRegression, dataset, lr: float,
                lam: float, clip_norm: float = 0.0):
    epoch_loss = []
    for X_batch, y_batch in dataset:
        with tf.GradientTape() as tape:
            y_pred = model.forward(X_batch)
            loss = mse_loss(y_pred, y_batch) + l2_regularization(model, lam)
        grads = tape.gradient(loss, model.trainable_variables())
        if clip_norm > 0.0:
            grads, _ = tf.clip_by_global_norm(grads, clip_norm)
        for var, grad in zip(model.trainable_variables(), grads):
            var.assign_sub(lr * grad)
        epoch_loss.append(loss.numpy())
    return float(np.mean(epoch_loss))


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    model: LinearRegression,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 200,
    batch_size: int = 32,
    initial_lr: float = 0.01,
    lam: float = 1e-4,
    decay_rate: float = 0.95,
    decay_steps: int = 10,
    verbose: bool = True,
    scheduler: str = "step",
    clip_norm: float = 0.0,
    patience: int = 0,
) -> dict:
    history = {"train_loss": [], "val_loss": []}
    train_ds = build_dataset(X_train, y_train, batch_size, shuffle=True)

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    for epoch in range(1, epochs + 1):
        lr = get_lr(scheduler, initial_lr, epoch, epochs, decay_rate, decay_steps)
        train_loss = train_epoch(model, train_ds, lr, lam, clip_norm)

        val_preds = model.forward(tf.cast(X_val, tf.float32))
        val_loss  = mse_loss(val_preds, tf.cast(y_val, tf.float32)).numpy()

        if np.isnan(train_loss) or np.isnan(val_loss):
            print(f"[Epoch {epoch}] NaN detected — stopping early.")
            break

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))

        if patience > 0:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_weights = model.get_weights()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"[Early Stopping] No improvement for {patience} epochs "
                              f"at epoch {epoch}. Restoring best weights.")
                    model.set_weights(best_weights)
                    break

        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(f"Epoch {epoch:>4}/{epochs} | lr={lr:.6f} | "
                  f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

    return history


# ---------------------------------------------------------------------------
# K-Fold cross-validation
# ---------------------------------------------------------------------------

def kfold_train(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 100,
    batch_size: int = 32,
    initial_lr: float = 0.01,
    lam: float = 1e-4,
    scheduler: str = "step",
    decay_rate: float = 0.95,
    decay_steps: int = 10,
    clip_norm: float = 0.0,
    patience: int = 0,
) -> list:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        print(f"\n--- Fold {fold}/{n_splits} ---")
        X_tr, X_vl = X[train_idx], X[val_idx]
        y_tr, y_vl = y[train_idx], y[val_idx]

        model = LinearRegression(n_features=X.shape[1])
        history = train(
            model, X_tr, y_tr, X_vl, y_vl,
            epochs=epochs, batch_size=batch_size,
            initial_lr=initial_lr, lam=lam,
            scheduler=scheduler, decay_rate=decay_rate,
            decay_steps=decay_steps, clip_norm=clip_norm,
            patience=patience,
        )
        fold_results.append({
            "fold": fold,
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss":   history["val_loss"][-1],
        })

    return fold_results
