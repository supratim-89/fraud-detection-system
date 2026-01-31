# src/database/db.py
import sqlite3
import json
import time
import os
from typing import Optional

DB_PATH = os.getenv("DB_PATH", "fraud_logs.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS transactions_log (
        request_id TEXT PRIMARY KEY,
        raw_json TEXT,
        features_json TEXT,
        prob REAL,
        pred INTEGER,
        rules_json TEXT,
        latency REAL,
        timestamp REAL,
        final_label INTEGER
    );
    """)
    conn.commit()
    conn.close()

def save_transaction_log(request_id: str, raw: dict, features: dict, prob: float, pred: bool, rules: list, latency: float):
    conn = get_conn()
    conn.execute("""
        INSERT OR REPLACE INTO transactions_log
        (request_id, raw_json, features_json, prob, pred, rules_json, latency, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        request_id,
        json.dumps(raw),
        json.dumps(features),
        float(prob),
        int(pred),
        json.dumps(rules),
        float(latency),
        time.time()
    ))
    conn.commit()
    conn.close()

def add_feedback_label(request_id: str, label: bool):
    conn = get_conn()
    conn.execute("UPDATE transactions_log SET final_label=? WHERE request_id=?", (int(label), request_id))
    conn.commit()
    conn.close()

def get_metrics_snapshot():
    conn = get_conn()
    cur = conn.execute("SELECT COUNT(*) as cnt, AVG(prob) as avg_prob, AVG(latency) as avg_latency, SUM(pred) as total_pred FROM transactions_log")
    row = cur.fetchone()
    conn.close()
    if row is None:
        return {}
    return {
        "total_requests": int(row["cnt"]),
        "avg_model_probability": float(row["avg_prob"]) if row["avg_prob"] is not None else None,
        "avg_latency_seconds": float(row["avg_latency"]) if row["avg_latency"] is not None else None,
        "total_predicted_fraud": int(row["total_pred"]) if row["total_pred"] is not None else 0
    }
