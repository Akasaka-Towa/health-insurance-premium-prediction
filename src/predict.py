"""
CLI prediction script — Health Insurance Premium Prediction.

Usage (npy weights):
    python predict.py --weights outputs/weights.npy \
                      --stats   outputs/scaler_stats.json \
                      --features 35 27.5 0 2 8.5 4.0 5 1 185 118 76 92 0 1 3.0 7 7.5 0 2 1

Usage (JSON weights):
    python predict.py --weights outputs/weights.json \
                      --stats   outputs/scaler_stats.json \
                      --features 35 27.5 0 2 8.5 4.0 5 1 185 118 76 92 0 1 3.0 7 7.5 0 2 1

Usage (SavedModel):
    python predict.py --savedmodel outputs/saved_model \
                      --stats      outputs/scaler_stats.json \
                      --features   35 27.5 0 2 8.5 4.0 5 1 185 118 76 92 0 1 3.0 7 7.5 0 2 1

Feature order (20 values):
    age_years, bmi, is_smoker, children_count, annual_income_lakh,
    exercise_hours_per_week, stress_level, existing_medical_conditions,
    cholesterol_mg_dl, systolic_bp, diastolic_bp, blood_glucose_fasting,
    family_history_heart_disease, family_history_diabetes,
    alcohol_units_per_week, diet_quality_score, sleep_hours_per_night,
    previous_hospitalizations, city_tier, plan_type_encoded
"""
import argparse
import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model import LinearRegression, load_saved_model
from preprocess import load_stats, normalize, polynomial_features
from utils import load_model_weights


def parse_args():
    parser = argparse.ArgumentParser(
        description="Health Insurance Premium Predictor"
    )
    parser.add_argument("--weights",    type=str, default=None,
                        help="Path to weights .npy or .json file")
    parser.add_argument("--savedmodel", type=str, default=None,
                        help="Path to SavedModel directory")
    parser.add_argument("--stats",      type=str, required=True,
                        help="Path to scaler_stats.json")
    parser.add_argument("--features",   nargs="+", type=float, required=True,
                        help="20 space-separated feature values (see docstring for order)")
    return parser.parse_args()


def _load_weights(path: str) -> dict:
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    return load_model_weights(path)


def predict_single(feature_values: list, weights_path: str = None,
                    stats_path: str = None, savedmodel_path: str = None) -> float:
    stats = load_stats(stats_path)

    X = np.array(feature_values, dtype=np.float32).reshape(1, -1)

    sel_indices = stats.get("feature_selection_indices")
    if sel_indices is not None:
        X = X[:, sel_indices]

    X_norm = normalize(X, stats)

    poly_degree = stats.get("poly_degree", 1)
    if poly_degree > 1:
        X_norm = polynomial_features(X_norm, degree=poly_degree)

    import tensorflow as tf

    if savedmodel_path is not None:
        module = load_saved_model(savedmodel_path)
        pred = module(tf.cast(X_norm, tf.float32)).numpy().flatten()[0]
    elif weights_path is not None:
        weights = _load_weights(weights_path)
        n_features = X_norm.shape[1]
        model = LinearRegression(n_features=n_features)
        model.set_weights(weights)
        pred = model.forward(tf.cast(X_norm, tf.float32)).numpy().flatten()[0]
    else:
        raise ValueError("Provide either --weights or --savedmodel.")

    return float(pred)


if __name__ == "__main__":
    args = parse_args()
    premium = predict_single(
        feature_values=args.features,
        weights_path=args.weights,
        stats_path=args.stats,
        savedmodel_path=args.savedmodel,
    )
    print(f"\nPredicted Monthly Insurance Premium: ₹{premium:,.2f} / month\n")
