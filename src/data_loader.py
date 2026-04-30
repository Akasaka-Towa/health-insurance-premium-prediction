import pandas as pd
import numpy as np
from pathlib import Path


TARGET_COL = "monthly_premium_inr"


def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(p)
    return df


def validate_dataframe(df: pd.DataFrame,
                        target_col: str = TARGET_COL) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Columns: {df.columns.tolist()}"
        )
    df = df.dropna(how="all")
    df = df.drop_duplicates()
    return df


def get_features_target(df: pd.DataFrame, target_col: str = TARGET_COL):
    X = (df.drop(columns=[target_col])
           .select_dtypes(include=[np.number])
           .values.astype(np.float32))
    y = df[target_col].values.astype(np.float32).reshape(-1, 1)
    feature_names = (df.drop(columns=[target_col])
                       .select_dtypes(include=[np.number])
                       .columns.tolist())
    return X, y, feature_names
