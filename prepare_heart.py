"""
prepare_heart.py
────────────────
Download and prepare the Cleveland Heart Disease dataset.
Run once before main.py.

Downloads via ucimlrepo (pip install ucimlrepo) or falls back to
a manual URL download if ucimlrepo is unavailable.

Label mapping (binary):
    0 = no heart disease  (target == 0)
    1 = heart disease     (target > 0, collapsed from 1-4)

Output files (saved to data/)
──────────────────────────────
    heart_train.csv   (~60% of 297 clean samples = ~178)
    heart_val.csv     (~20% = ~60)
    heart_test.csv    (~20% = ~60)

Each CSV has columns: [age, sex, cp, trestbps, chol, fbs, restecg,
                        thalach, exang, oldpeak, slope, ca, thal, label]

Usage
─────
    pip install ucimlrepo scikit-learn pandas numpy
    python prepare_heart.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR    = "data"
RANDOM_SEED = 42

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def load_cleveland() -> pd.DataFrame:
    """Load Cleveland Heart Disease data — tries ucimlrepo first."""

    # ── Method 1: ucimlrepo ───────────────────────────────────────────────
    try:
        from ucimlrepo import fetch_ucirepo
        print("Downloading via ucimlrepo...")
        ds  = fetch_ucirepo(id=45)
        X   = ds.data.features
        y   = ds.data.targets
        df  = pd.concat([X, y], axis=1)
        # Target column may be named "num" or "target"
        target_col = [c for c in df.columns if c not in FEATURE_COLS][0]
        df = df.rename(columns={target_col: "label"})
        print(f"  Loaded {len(df)} records via ucimlrepo")
        return df
    except Exception as e:
        print(f"  ucimlrepo failed ({e}), trying URL download...")

    # ── Method 2: direct URL download ────────────────────────────────────
    try:
        url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
               "heart-disease/processed.cleveland.data")
        cols = FEATURE_COLS + ["label"]
        df   = pd.read_csv(url, header=None, names=cols, na_values="?")
        print(f"  Loaded {len(df)} records via URL")
        return df
    except Exception as e:
        print(f"  URL download failed ({e})")

    # ── Method 3: sklearn-compatible fallback ─────────────────────────────
    try:
        import requests
        url  = ("https://raw.githubusercontent.com/sharmaroshan/"
                "Heart-UCI-Dataset/master/heart.csv")
        resp = requests.get(url, timeout=10)
        from io import StringIO
        df   = pd.read_csv(StringIO(resp.text))
        # Map kaggle column names to UCI names
        rename = {
            "target": "label",
            "chest_pain_type": "cp",
            "resting_blood_pressure": "trestbps",
            "serum_cholestoral": "chol",
            "fasting_blood_sugar": "fbs",
            "rest_ecg": "restecg",
            "Max_heart_rate": "thalach",
            "exercise_induced_angina": "exang",
            "oldpeak": "oldpeak",
            "slope": "slope",
            "vessels_colored_by_flourosopy": "ca",
            "thalassemia": "thal",
        }
        df = df.rename(columns={k: v for k, v in rename.items()
                                 if k in df.columns})
        print(f"  Loaded {len(df)} records via GitHub fallback")
        return df
    except Exception as e:
        raise RuntimeError(
            f"All download methods failed. Last error: {e}\n"
            "Please manually download processed.cleveland.data from\n"
            "https://archive.ics.uci.edu/dataset/45/heart+disease\n"
            "and place it in the data/ directory as heart_raw.csv\n"
            "with columns: age,sex,cp,trestbps,chol,fbs,restecg,"
            "thalach,exang,oldpeak,slope,ca,thal,label"
        )


def prepare():
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────
    df = load_cleveland()

    # Ensure all feature columns exist
    for col in FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}. Columns: {df.columns.tolist()}")

    # ── Clean ─────────────────────────────────────────────────────────────
    df = df[FEATURE_COLS + ["label"]].copy()
    df = df.replace("?", np.nan)
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    n_before = len(df)
    df = df.dropna()
    n_after  = len(df)
    print(f"  Dropped {n_before - n_after} rows with missing values "
          f"({n_after} remaining)")

    # ── Binarise label: 0 = no disease, 1 = disease ──────────────────────
    df["label"] = (df["label"] > 0).astype(int)
    counts = df["label"].value_counts().sort_index()
    print(f"  Label distribution: "
          f"no disease(0)={counts.get(0,0)} | "
          f"disease(1)={counts.get(1,0)}")

    # ── Stratified split 60/20/20 ─────────────────────────────────────────
    X     = df[FEATURE_COLS].values
    y     = df["label"].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED,
        stratify=y_temp
    )

    # ── Save CSVs ─────────────────────────────────────────────────────────
    def save_split(X, y, name):
        path = os.path.join(DATA_DIR, f"heart_{name}.csv")
        out  = pd.DataFrame(X, columns=FEATURE_COLS)
        out["label"] = y
        out.to_csv(path, index=False)
        c = np.bincount(y, minlength=2)
        print(f"  {name:5}: {len(y):4} | "
              f"no disease(0): {c[0]:3} | disease(1): {c[1]:3}")
        return path

    print("\nSaved splits:")
    save_split(X_train, y_train, "train")
    save_split(X_val,   y_val,   "val")
    save_split(X_test,  y_test,  "test")
    print(f"\nDone — files saved to {DATA_DIR}/")


if __name__ == "__main__":
    prepare()
