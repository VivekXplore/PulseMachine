from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent  # .../PulseMachine
model_path = BASE_DIR / "models" / "machine_failure_model.joblib"

print("Loading from:", model_path)
bundle = joblib.load(model_path)

model = bundle["model"]
print("Loaded bundle keys:", list(bundle.keys()))
print("Threshold:", bundle.get("threshold"))
print("Feature columns:", bundle.get("feature_columns"))
print("Model type:", type(model))

