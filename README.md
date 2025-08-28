# ML Pipeline Full

End-to-end ML pipeline demo demonstrating training, experiment tracking with MLflow, and serving via FastAPI.
Includes scripts to train a simple text classifier, log runs to MLflow, save model artifacts, and a FastAPI service for inference.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train model
python train.py --out models

# Run API (requires trained model or set MODEL_PATH env)
uvicorn app.main:app --reload

# Predict
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text":"good positive"}'
```

## MLflow
Run MLflow UI locally:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

## Docker
```bash
docker compose up --build
```
