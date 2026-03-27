"""
data_utils.py
─────────────
Load the Cleveland Heart Disease dataset from train/val/test CSV splits
produced by prepare_heart.py.

Returns standardised numpy feature arrays (not text).
The MLP model in strategy1.py operates directly on these arrays.

Feature standardisation
────────────────────────
StandardScaler is fitted on the training set only and applied to
val and test. The fitted scaler is saved to SCALER_PATH for
consistent preprocessing across strategies.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import DATA_DIR, SCALER_PATH, RANDOM_SEED

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def load_data() -> dict:
    """
    Load heart disease train/val/test CSVs, standardise features,
    and return numpy arrays.

    Returns
    -------
    dict with keys:
        X_train, X_val, X_test  – np.ndarray (N, 13) float32
        y_train, y_val, y_test  – np.ndarray (N,)    int
        feature_names           – list[str]
        scaler                  – fitted StandardScaler
    """
    def load_split(fname):
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                "Run prepare_heart.py first."
            )
        df = pd.read_csv(path)
        X  = df[FEATURE_COLS].values.astype(np.float32)
        y  = df["label"].values.astype(int)
        return X, y

    X_train, y_train = load_split("heart_train.csv")
    X_val,   y_val   = load_split("heart_val.csv")
    X_test,  y_test  = load_split("heart_test.csv")

    # Fit scaler on training set only
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    # Save scaler for consistent inference
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    # Print summary
    for split, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        c = np.bincount(y, minlength=2)
        print(f"{split:5}: {len(y):4} | "
              f"no disease(0): {c[0]:3} | disease(1): {c[1]:3}")

    return {
        "X_train":      X_train,
        "X_val":        X_val,
        "X_test":       X_test,
        "y_train":      y_train,
        "y_val":        y_val,
        "y_test":       y_test,
        "feature_names": FEATURE_COLS,
        "scaler":       scaler,
    }
