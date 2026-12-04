from pathlib import Path
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

from schema.input import COLS, MachineInput

app = FastAPI(title="Machine Failure Prediction API")

# Adjust parent steps depending on where main.py sits (e.g., PulseMachine/Api/main.py -> PulseMachine/)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "machine_failure_model.joblib"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
threshold = float(bundle.get("threshold", 0.5))
feature_columns = bundle.get("feature_columns")


from fastapi.responses import FileResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")



@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "threshold": threshold,
    }


@app.post("/predict")
def predict(data: MachineInput):
    try:
        raw = data.model_dump() # to dictionary 
        mapped = {COLS[field]: value for field, value in raw.items()} # new dictionary..
        df = pd.DataFrame([mapped])

        if feature_columns:
            missing = [col for col in feature_columns if col not in df.columns]
            if missing:
                raise ValueError(f"Missing columns expected by model: {missing}")
            df = df[feature_columns]

        failure_prob = float(model.predict_proba(df)[:, 1][0])
        is_failure = bool(failure_prob >= threshold)

        return {
            "machine_failure": is_failure,
            "failure_probability": round(failure_prob, 4),
            "threshold": threshold,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))




