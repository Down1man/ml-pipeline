import pytest
from fastapi.testclient import TestClient
from app.main import app
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from pathlib import Path

client = TestClient(app)

def test_health():
    r = client.get("/healthz")
    assert r.status_code == 200

def test_predict(tmp_path, monkeypatch):
    pipe = Pipeline([("vect", CountVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(["good","bad"], [1,0])
    model_path = tmp_path / "model.pkl"
    joblib.dump(pipe, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    # reload module state if necessary
    import importlib
    import app.main as app_main
    importlib.reload(app_main)
    r = client.post("/predict", json={"text":"good"})
    assert r.status_code == 200
    assert r.json()["prediction"] in [0,1]
