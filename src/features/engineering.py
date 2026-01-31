# src/features/engineering.py
import numpy as np
import pandas as pd

def build_features_for_api(df: pd.DataFrame, scaler=None) -> pd.DataFrame:
    """
    Build features expected by the model from raw transaction DataFrame.
    Only includes columns that were present in the training DataFrame:
    - V1 to V28 (PCA features from original dataset)
    - Amount_log1p (log-transformed amount)
    - Amount_scaled (standardized amount)
    - Hour (hour of day extracted from timestamp)

    df: DataFrame with columns like ['Time','Amount','V1','V2',...,'V28']
    scaler: optional StandardScaler used for amount scaling (fitted during training)
    """
    X = df.copy()

    # Ensure required columns exist (with defaults for missing ones)
    if "Amount" not in X.columns:
        X["Amount"] = 0.0
    if "Time" not in X.columns:
        X["Time"] = 0.0

    # Ensure V1-V28 columns exist (they should be in the input, but add defaults if missing)
    for i in range(1, 29):
        col = f"V{i}"
        if col not in X.columns:
            X[col] = 0.0

    # Engineered features (only these three were used in training)
    X["Amount_log1p"] = np.log1p(X["Amount"].astype(float))
    X["Hour"] = ((X["Time"].fillna(0).astype(float) // 3600) % 24).astype(int)

    # Scaled amount (if scaler provided)
    if scaler is not None:
        try:
            X["Amount_scaled"] = scaler.transform(X[["Amount"]])
        except Exception:
            # fallback to log1p if scaler fails
            X["Amount_scaled"] = X["Amount_log1p"]
    else:
        X["Amount_scaled"] = X["Amount_log1p"]

    # Keep only the features that were in training: V1-V28 + engineered features
    training_features = [f"V{i}" for i in range(1, 29)] + ["Amount_log1p", "Amount_scaled", "Hour"]
    X = X[training_features]

    return X
