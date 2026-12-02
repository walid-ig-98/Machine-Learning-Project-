"""
app.py
Minimal API that predicts whether a hotel booking will be cancelled.

Start it with:   uvicorn app:app --reload
Then open:       http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI

from preparation import prepare

# Load the saved pipeline (preparation + LightGBM) and the decision threshold.
# final_model.joblib is created by section 7.4 of the notebook.
saved = joblib.load("final_model.joblib")
pipeline = saved["pipeline"]
threshold = saved["threshold"]

app = FastAPI(title="Hotel booking cancellation API")


@app.get("/")
def home():
    return {"message": "Send a booking to POST /predict", "threshold": float(threshold)}


@app.post("/predict")
def predict(booking: dict):
    # Optional fields: missing = unknown
    for col in ["agent", "company", "children", "country"]:
        booking.setdefault(col, None)

    # Same preparation as in training
    X = prepare(pd.DataFrame([booking]))

    probability = float(pipeline.predict_proba(X)[0, 1])
    return {
        "probability": round(probability, 3),
        "cancel_risk": probability >= threshold,
    }
