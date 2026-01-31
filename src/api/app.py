# src/api/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import json
import os
import time
import uuid
import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.engineering import build_features_for_api
from src.features.rules_engine import run_rules
from src.database.db import init_db, save_transaction_log, add_feedback_label, get_metrics_snapshot
from src.api.monitoring import REQUEST_COUNT, REQUEST_LATENCY, update_avg_prob
from src.api.monitoring import router as monitoring_router
APP_NAME = "fraud-detection-api"
MODEL_DIR = os.getenv("MODEL_DIR", "model")  # default 'model' directory

# -----------------------------------------------------------------------------
# Load model + metadata + scaler
# -----------------------------------------------------------------------------
model = None
model_type = None
feature_columns = None
scaler = None
threshold = 0.5

def load_artifacts():
    global model, model_type, feature_columns, scaler, threshold

    # Try joblib artifact first (recommended). Expect dict with keys: model, scaler(optional), feature_columns
    joblib_path = os.path.join(MODEL_DIR, "fraud_xgboost.pkl")
    if os.path.exists(joblib_path):
        art = joblib.load(joblib_path)
        model = art.get("model") or art  # model object or artifact dict
        scaler = art.get("scaler") or art.get("preprocessor") or scaler
        feature_columns = art.get("feature_columns") or (feature_columns)
        model_type = "sklearn-like"
        print(f"[startup] Loaded joblib artifact from {joblib_path}")
    else:
        # Try raw xgboost json and metadata
        xgb_path = os.path.join(MODEL_DIR, "fraud_xgb.json")
        meta_path = os.path.join(MODEL_DIR, "metadata.json")
        if os.path.exists(xgb_path):
            booster = xgb.Booster()
            booster.load_model(xgb_path)
            model = booster
            model_type = "xgboost-booster"
            print(f"[startup] Loaded xgboost booster from {xgb_path}")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                threshold = float(meta.get("threshold", threshold))
                feature_columns = meta.get("feature_columns", feature_columns)
        else:
            raise RuntimeError("No model artifact found. Place fraud_xgboost.pkl or fraud_xgb.json in model/")

    # Try to load scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print(f"[startup] Loaded scaler from {scaler_path}")

# load on startup
try:
    load_artifacts()
except Exception as e:
    print("[startup] Warning: failed loading artifacts:", e)
    # Do not crash startup; API will return 500 on predict if model missing

# -----------------------------------------------------------------------------
# App + DB init
# -----------------------------------------------------------------------------
app = FastAPI(title=APP_NAME)
app.include_router(monitoring_router)
@app.on_event("startup")
def startup_event():
    init_db()
    # model already attempted to load above

# -----------------------------------------------------------------------------
# Pydantic models for request validation
# -----------------------------------------------------------------------------
class Transaction(BaseModel):
    Time: float = 0.0
    Amount: float = 0.0
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0


class BatchRequest(BaseModel):
    records: list[Transaction]

# -----------------------------------------------------------------------------
# Helper: make DataFrame, features, prediction
# -----------------------------------------------------------------------------
def predict_from_df(df: pd.DataFrame):
    if df.empty:
        return []

    # 1. Build features (uses same logic as training)
    X = build_features_for_api(df, scaler=scaler)

    # If feature_columns provided, reindex to ensure model input order/columns
    global feature_columns
    if feature_columns:
        # fill missing cols with 0
        X = X.reindex(columns=feature_columns, fill_value=0)

    # 2. Predict depending on model type
    if model is None:
        raise RuntimeError("Model not loaded")

    if model_type == "sklearn-like":
        # most scikit-learn wrappers have predict_proba
        probs = model.predict_proba(X)[:, 1]
    elif model_type == "xgboost-booster":
        dmat = xgb.DMatrix(X)
        probs = model.predict(dmat)
    else:
        raise RuntimeError(f"Unknown model_type: {model_type}")

    return probs

# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "app": APP_NAME}

@app.post("/predict")
def predict(request: Transaction):
    start = time.time()

    try:
        df = pd.DataFrame([request.dict()])
        X = build_features_for_api(df, scaler=scaler)
        X = X.reindex(columns=feature_columns, fill_value=0)
        probs = predict_from_df(df)
        prob = float(probs[0])
        is_fraud = prob >= threshold

        # Run business rules
        rules = run_rules(request, prob)

        # Log to database
        save_transaction_log(
            request_id=str(uuid.uuid4()),
            raw=request.dict(),
            features=X.to_dict(orient="records")[0],
            prob=prob,
            pred=is_fraud,
            rules=rules,
            latency=time.time() - start
        )

        # Update Prometheus metrics
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="200").inc()
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - start)
        update_avg_prob(prob)

        return {
            "fraud_probability": prob,
            "is_fraud": is_fraud,
            "rules_triggered": rules
        }

    except Exception as e:
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict")
def batch_predict(payload: BatchRequest):
    start = time.time()
    try:
        df = pd.DataFrame([r.dict() for r in payload.records])
        X = build_features_for_api(df, scaler=scaler)
        X = X.reindex(columns=feature_columns, fill_value=0)
        probs = predict_from_df(df)
        results = []
        for i, r in enumerate(payload.records):
            prob = float(probs[i])
            is_fraud = prob >= threshold

            # Run business rules
            rules = run_rules(r, prob)

            # Log to database
            save_transaction_log(
                request_id=str(uuid.uuid4()),
                raw=r.dict(),
                features=X.iloc[i].to_dict() if i < len(X) else {},
                prob=prob,
                pred=is_fraud,
                rules=rules,
                latency=time.time() - start
            )

            results.append({
                "fraud_probability": prob,
                "is_fraud": is_fraud,
                "rules_triggered": rules
            })
        return {"records": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def metrics():
    # returns DB-driven snapshot: avg prob, avg latency, fraud_rate
    return get_metrics_snapshot()

@app.post("/feedback")
def feedback(request_id: str, correct_label: bool):
    add_feedback_label(request_id, correct_label)
    return {"status": "ok", "request_id": request_id}
