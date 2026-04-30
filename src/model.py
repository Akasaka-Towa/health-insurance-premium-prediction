import tensorflow as tf
import numpy as np
import json
from pathlib import Path


class LinearRegression:
    def __init__(self, n_features: int, seed: int = 42):
        tf.random.set_seed(seed)
        self.W = tf.Variable(
            tf.random.truncated_normal([n_features, 1], stddev=0.01), name="W"
        )
        self.b = tf.Variable(tf.zeros([1]), name="b")

    def forward(self, X: tf.Tensor) -> tf.Tensor:
        return tf.matmul(X, self.W) + self.b

    def trainable_variables(self):
        return [self.W, self.b]

    def get_weights(self) -> dict:
        return {
            "W": self.W.numpy().flatten().tolist(),
            "b": self.b.numpy().tolist(),
        }

    def set_weights(self, weights: dict):
        self.W.assign(np.array(weights["W"], dtype=np.float32).reshape(-1, 1))
        self.b.assign(np.array(weights["b"], dtype=np.float32))


def mse_loss(y_pred: tf.Tensor, y_true: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.square(y_pred - y_true))


def l2_regularization(model: LinearRegression, lam: float) -> tf.Tensor:
    if lam == 0.0:
        return tf.constant(0.0, dtype=tf.float32)
    return lam * tf.reduce_sum(tf.square(model.W))


# ---------------------------------------------------------------------------
# SavedModel export / load
# ---------------------------------------------------------------------------

class _InferenceModule(tf.Module):
    def __init__(self, W: np.ndarray, b: np.ndarray):
        super().__init__()
        self.W = tf.Variable(W.reshape(-1, 1).astype(np.float32),
                             trainable=False, name="W")
        self.b = tf.Variable(np.array(b, dtype=np.float32).flatten(),
                             trainable=False, name="b")

    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, None], dtype=tf.float32)
    ])
    def __call__(self, X):
        return tf.matmul(X, self.W) + self.b


def export_saved_model(model: LinearRegression, export_dir: str):
    weights = model.get_weights()
    module = _InferenceModule(
        W=np.array(weights["W"], dtype=np.float32),
        b=np.array(weights["b"], dtype=np.float32),
    )
    Path(export_dir).mkdir(parents=True, exist_ok=True)
    tf.saved_model.save(module, export_dir)
    print(f"SavedModel exported → {export_dir}")


def load_saved_model(export_dir: str):
    return tf.saved_model.load(export_dir)


def export_json_weights(model: LinearRegression, path: str):
    weights = model.get_weights()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(weights, f, indent=2)
    print(f"JSON weights exported → {path}")


def load_json_weights(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
