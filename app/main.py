from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import joblib

app = FastAPI(title="ML Pipeline API")

class InputText(BaseModel):
    text: str

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
_model = None

def load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"Model not found at {MODEL_PATH}, run train.py first")
        _model = joblib.load(MODEL_PATH)
    return _model

@app.get("/healthz")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(item: InputText):
    model = load_model()
    try:
        pred = model.predict([item.text])[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"prediction": int(pred)}
