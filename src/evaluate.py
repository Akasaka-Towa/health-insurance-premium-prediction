import tensorflow as tf
import numpy as np


def predict(model, X: np.ndarray) -> np.ndarray:
    return model.forward(tf.cast(X, tf.float32)).numpy().flatten()


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true.flatten() - y_pred.flatten())))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true.flatten() - y_pred.flatten()) ** 2)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.flatten()
    yp = y_pred.flatten()
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-8))


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    y_pred = predict(model, X)
    y_true = y.flatten()
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2":   r_squared(y_true, y_pred),
        "MSE":  float(np.mean((y_true - y_pred) ** 2)),
    }
