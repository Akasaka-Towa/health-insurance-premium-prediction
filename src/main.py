"""
Health Insurance Premium Prediction using TensorFlow (from scratch linear regression)

Usage:
    python main.py
    python main.py --epochs 300 --lr 0.005
    python main.py --scheduler cosine
    python main.py --poly_degree 2
    python main.py --feature_selection variance
    python main.py --early_stopping --patience 20
    python main.py --clip_norm 5.0
    python main.py --export_format savedmodel
    python main.py --kfold
"""
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_generator import generate_and_save
from data_loader    import load_csv, validate_dataframe, get_features_target, TARGET_COL
from preprocess     import (compute_stats, normalize, split_data, save_stats,
                             polynomial_features, poly_feature_names,
                             select_features_by_variance,
                             select_features_by_correlation)
from model          import (LinearRegression, export_saved_model, export_json_weights)
from train          import train, kfold_train
from evaluate       import evaluate, predict
from utils          import (save_metrics, save_model_weights,
                             feature_importance, print_metrics)
from visualize      import (plot_loss_curves, plot_pred_vs_actual,
                             plot_residuals, plot_feature_importance)


WEIGHTS_PATH      = "outputs/weights.npy"
JSON_WEIGHTS_PATH = "outputs/weights.json"
SAVEDMODEL_DIR    = "outputs/saved_model"
STATS_PATH        = "outputs/scaler_stats.json"
METRICS_PATH      = "outputs/premium_metrics.json"
DATA_PATH         = "data/insurance.csv"


def parse_args():
    p = argparse.ArgumentParser(
        description="Health Insurance Premium Prediction — TensorFlow Linear Regression"
    )
    p.add_argument("--data",        type=str,   default=DATA_PATH)
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=0.01)
    p.add_argument("--lam",         type=float, default=1e-4,
                   help="L2 regularization coefficient (0.0 = disabled)")
    p.add_argument("--decay_rate",  type=float, default=0.95)
    p.add_argument("--decay_steps", type=int,   default=10)
    p.add_argument("--kfold",       action="store_true")
    p.add_argument("--n_splits",    type=int,   default=5)
    p.add_argument("--scheduler",   type=str,   default="step",
                   choices=["step", "exponential", "cosine"])
    p.add_argument("--poly_degree", type=int,   default=1)
    p.add_argument("--early_stopping", action="store_true")
    p.add_argument("--patience",    type=int,   default=20)
    p.add_argument("--clip_norm",   type=float, default=0.0)
    p.add_argument("--feature_selection", type=str, default=None,
                   choices=["variance", "correlation"])
    p.add_argument("--variance_threshold", type=float, default=0.01)
    p.add_argument("--correlation_top_k",  type=int,   default=15)
    p.add_argument("--export_format", type=str, default="npy",
                   choices=["npy", "json", "savedmodel", "all"])
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Health Insurance Premium Prediction")
    print("  TensorFlow Linear Regression (from scratch)")
    print("=" * 60)

    if not Path(args.data).exists():
        print(f"\nDataset not found at '{args.data}'. Generating synthetic dataset...")
        generate_and_save(output_path=args.data, n_samples=10000)

    print(f"\nLoading data from {args.data} ...")
    df = load_csv(args.data)
    df = validate_dataframe(df, target_col=TARGET_COL)
    X, y, feature_names = get_features_target(df, target_col=TARGET_COL)
    print(f"Dataset: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Target : {TARGET_COL}  |  "
          f"mean=₹{y.mean():.0f}  min=₹{y.min():.0f}  max=₹{y.max():.0f}")

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

    selected_indices = None
    if args.feature_selection == "variance":
        X_train, feature_names, selected_indices = select_features_by_variance(
            X_train, feature_names, threshold=args.variance_threshold
        )
        X_test = X_test[:, selected_indices]
    elif args.feature_selection == "correlation":
        X_train, feature_names, selected_indices = select_features_by_correlation(
            X_train, y_train, feature_names, top_k=args.correlation_top_k
        )
        X_test = X_test[:, selected_indices]

    stats = compute_stats(X_train)
    X_train_n = normalize(X_train, stats)
    X_test_n  = normalize(X_test,  stats)

    poly_names = list(feature_names)
    if args.poly_degree > 1:
        print(f"\nExpanding features to polynomial degree {args.poly_degree} ...")
        X_train_n = polynomial_features(X_train_n, degree=args.poly_degree)
        X_test_n  = polynomial_features(X_test_n,  degree=args.poly_degree)
        poly_names = poly_feature_names(list(feature_names), degree=args.poly_degree)
        print(f"  Feature count after expansion: {X_train_n.shape[1]}")

    stats["feature_selection_indices"] = selected_indices
    stats["poly_degree"] = args.poly_degree
    save_stats(stats, STATS_PATH)

    patience = args.patience if args.early_stopping else 0

    if args.kfold:
        print(f"\nRunning {args.n_splits}-fold cross-validation ...")
        fold_results = kfold_train(
            X_train_n, y_train,
            n_splits=args.n_splits,
            epochs=args.epochs,
            batch_size=args.batch_size,
            initial_lr=args.lr,
            lam=args.lam,
            scheduler=args.scheduler,
            decay_rate=args.decay_rate,
            decay_steps=args.decay_steps,
            clip_norm=args.clip_norm,
            patience=patience,
        )
        for fr in fold_results:
            print(f"  Fold {fr['fold']}: train_loss={fr['final_train_loss']:.4f}  "
                  f"val_loss={fr['final_val_loss']:.4f}")
        avg_val = float(np.mean([fr["final_val_loss"] for fr in fold_results]))
        print(f"\nAvg Val MSE across folds: {avg_val:.4f}")

    print("\nTraining final model ...")
    print(f"  scheduler={args.scheduler}  lam={args.lam}  "
          f"clip_norm={args.clip_norm}  "
          f"patience={patience if patience > 0 else 'disabled'}")

    val_size = int(0.1 * len(X_train_n))
    X_tr, X_vl = X_train_n[val_size:], X_train_n[:val_size]
    y_tr, y_vl = y_train[val_size:],   y_train[:val_size]

    model = LinearRegression(n_features=X_train_n.shape[1])
    history = train(
        model, X_tr, y_tr, X_vl, y_vl,
        epochs=args.epochs,
        batch_size=args.batch_size,
        initial_lr=args.lr,
        lam=args.lam,
        decay_rate=args.decay_rate,
        decay_steps=args.decay_steps,
        scheduler=args.scheduler,
        clip_norm=args.clip_norm,
        patience=patience,
    )

    train_metrics = evaluate(model, X_train_n, y_train)
    test_metrics  = evaluate(model, X_test_n,  y_test)
    print("\nTrain Metrics:"); print_metrics(train_metrics)
    print("Test Metrics:");  print_metrics(test_metrics)

    metrics = {"train": train_metrics, "test": test_metrics}
    if args.kfold:
        metrics["kfold_avg_val_mse"] = avg_val
    save_metrics(metrics, METRICS_PATH)

    Path("outputs").mkdir(exist_ok=True)
    fmt = args.export_format
    if fmt in ("npy", "all"):
        save_model_weights(model.get_weights(), WEIGHTS_PATH)
    if fmt in ("json", "all"):
        export_json_weights(model, JSON_WEIGHTS_PATH)
    if fmt in ("savedmodel", "all"):
        export_saved_model(model, SAVEDMODEL_DIR)

    plot_loss_curves(history)
    y_pred_test = predict(model, X_test_n)
    plot_pred_vs_actual(y_test, y_pred_test)
    plot_residuals(y_test, y_pred_test)

    ranked = feature_importance(model.W.numpy(), poly_names)
    print("\nTop 10 Features by |Weight| (Insurance Premium Drivers):")
    for name, score in ranked[:10]:
        print(f"  {name:>40s}  {score:.6f}")
    plot_feature_importance(ranked)

    print("\nDone. Outputs saved to outputs/")
    print("=" * 60)


if __name__ == "__main__":
    main()
