from pathlib import Path
from typing import Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title = "Pump Failure Detection")

bundle = joblib.load(Path(__file__).parent / "model.joblib")
FEATURES = bundle["top_features"]

class Readings(BaseModel):
    rows: List[Dict[str, Optional[float]]]

def run_detection(df):
    
    X = df.reindex(columns = FEATURES).astype(float)
    X = X.fillna(pd.Series(bundle["fill_values"]))

    # XGBoost status probabilities
    Xs = pd.DataFrame(bundle["scaler"].transform(X), columns = FEATURES)
    proba = bundle["model"].predict_proba(Xs)
    pred = proba.argmax(axis = 1)

    # Anomaly score: how far the sensors are from normal behaviour
    score = ((X - bundle["baseline_mean"]) / bundle["baseline_std"]).abs().mean(axis = 1).to_numpy()
    unusual = score > bundle["anomaly_threshold"]
    severe = score > bundle["severe_threshold"]

    # XGBoost recovering first, then BROKEN or a very high score, then the unusual flag
    alert = np.where(pred == 1, "RECOVERING",
            np.where((pred == 2) | severe, "FAILURE",
            np.where(unusual, "UNUSUAL", "NORMAL")))

    return pd.DataFrame({
        "alert": alert,
        "anomaly_score": score,
        "is_unusual": unusual,
        "p_normal": proba[:, 0],
        "p_recovering": proba[:, 1],
        "p_broken": proba[:, 2],
    })

@app.get("/")
def home():
    return {"message": "Pump Failure Detection", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "features": FEATURES,
        "anomaly_threshold": bundle["anomaly_threshold"],
        "severe_threshold": bundle["severe_threshold"],
        "metrics": bundle.get("metrics", {}),
        "examples": bundle.get("examples", {}),
    }

@app.post("/detect")
def detect(payload: Readings):
    if not payload.rows:
        raise HTTPException(status_code = 400, detail = "No rows sent")
    return run_detection(pd.DataFrame(payload.rows)).to_dict(orient = "records")

if __name__ == "__main__":
    uvicorn.run("backend:app", host="localhost", port = 8000, reload = True)