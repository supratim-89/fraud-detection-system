# Docker Setup for Fraud Detection API

This directory contains Docker configuration files for running the fraud detection API.

## Quick Start

### Production Mode
```bash
cd docker
docker-compose up --build
``` 

### Development Mode
```bash
cd docker
docker-compose -f docker-compose.yml -f docker-compose.override.yml up --build
```

The API will be available at `http://localhost:8000`

## Testing the API

Once the container is running, test with:

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d @../examples/example_request.json
```

## Monitoring Setup

For full monitoring with Prometheus and Grafana, use:

```bash
cd docker
docker-compose -f docker-compose.yml -f docker-compose-monitoring.yml up --build
```

This will start:
- **API**: `http://localhost:8000`
- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3000` (admin/admin123)

### Monitoring Endpoints
- `/prom-metrics` - Prometheus metrics scraping
- `/metrics` - Database-driven metrics
- `/health` - Health check

## API Endpoints

- `GET /` - Health check
- `POST /predict` - Single transaction prediction
- `POST /batch_predict` - Batch transaction predictions
- `GET /metrics` - System metrics
- `POST /feedback` - Add feedback labels

## Files Description

- `docker-compose.yml` - Production configuration
- `docker-compose.override.yml` - Development configuration with hot reload
- `Dockerfile.api` - API service container definition

## Environment Variables

- `ENV` - Environment mode (production/development)
- `MODEL_DIR` - Path to model files
- `DB_PATH` - Path to SQLite database file

## Volumes

- `model` - Machine learning models (read-only)
- `data` - Training data (read-only)
- `fraud_logs` - SQLite database directory for transaction logs

## Health Check

The service includes a health check that verifies the API is responding correctly.
