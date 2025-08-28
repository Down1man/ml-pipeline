import os
import joblib
from train import main as train_main

def test_training(tmp_path):
    out_dir = tmp_path / "models"
    train_main(str(out_dir))
    model_path = out_dir / "model.pkl"
    assert model_path.exists()
    model = joblib.load(model_path)
    pred = model.predict(["good positive"])[0]
    assert pred in [0,1]
