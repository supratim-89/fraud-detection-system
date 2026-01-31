# src/api/monitoring.py

import time
from fastapi import APIRouter, Response
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

router = APIRouter()

# -----------------------
# Prometheus Metrics
# -----------------------

# Count API requests
REQUEST_COUNT = Counter(
    "fraud_api_requests_total",
    "Total API requests",
    ["endpoint", "method", "status"]
)

# Track latency per endpoint
REQUEST_LATENCY = Histogram(
    "fraud_api_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"]
)

# Average predicted fraud probability (rolling average)
AVG_MODEL_PROB = Gauge(
    "fraud_api_avg_model_probability",
    "Rolling average of fraud model output probability"
)

# Local buffer for computing moving average
_prob_buffer = []


def update_avg_prob(prob, buffer_size=200):
    """Rolling average for monitoring fraud probability"""
    _prob_buffer.append(prob)
    if len(_prob_buffer) > buffer_size:
        _prob_buffer.pop(0)
    try:
        AVG_MODEL_PROB.set(sum(_prob_buffer)/len(_prob_buffer))
    except:
        pass


# -----------------------
# /prom-metrics
# -----------------------

@router.get("/prom-metrics")
def prom_metrics():
    """Prometheus server scrapes this endpoint"""
    metrics = generate_latest()
    return Response(content=metrics, media_type=CONTENT_TYPE_LATEST)
