
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "artifacts"
    / "nyc311_random_forest_temporal.joblib"
)

THRESHOLD = 0.5


def prepare_request(request_data):

    created_date = pd.to_datetime(
        request_data.get("created_date"),
        errors="coerce"
    )

    if pd.isna(created_date):
        raise ValueError("Please provide a valid created_date.")

    features = {
        "agency": request_data.get("agency"),
        "complaint_type": request_data.get("complaint_type"),
        "descriptor": request_data.get("descriptor"),
        "location_type": request_data.get("location_type"),
        "incident_zip": request_data.get("incident_zip"),
        "borough": request_data.get("borough"),
        "city": request_data.get("city"),
        "latitude": request_data.get("latitude"),
        "longitude": request_data.get("longitude"),
        "created_year": created_date.year,
        "created_month": created_date.month,
        "created_day_of_week": created_date.day_of_week,
        "created_hour": created_date.hour,
        "is_weekend": int(created_date.day_of_week >= 5),
    }

    return pd.DataFrame([features])


def predict_delay(request_data):

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    features = prepare_request(request_data)

    probability = float(model.predict_proba(features)[0][1])

    prediction = int(probability >= THRESHOLD)

    if probability < 0.30:
        risk_level = "Low"

    elif probability < 0.60:
        risk_level = "Medium"

    else:
        risk_level = "High"

    return {
        "delay_probability": round(probability, 4),
        "delay_probability_percent": round(probability * 100, 2),
        "delay_prediction": prediction,
        "prediction_label": (
            "Delayed (more than 7 days)"
            if prediction == 1
            else "Not delayed (7 days or less)"
        ),
        "risk_level": risk_level,
        "threshold": THRESHOLD,
    }


if __name__ == "__main__":

    example_request = {
        "created_date": "2026-11-19T10:30:00",
        "agency": "NYPD",
        "complaint_type": "Noise - Residential",
        "descriptor": "Loud Music/Party",
        "location_type": "Residential Building",
        "incident_zip": "10001",
        "borough": "MANHATTAN",
        "city": "NEW YORK",
        "latitude": 40.7500,
        "longitude": -73.9900,
    }

    result = predict_delay(example_request)

    print("=" * 55)
    print("NYC 311 RANDOM FOREST DELAY PREDICTION")
    print("=" * 55)
    print(f"Prediction: {result['prediction_label']}")
    print(f"Delay probability: {result['delay_probability_percent']}%")
    print(f"Risk level: {result['risk_level']}")
    print(f"Decision threshold: {result['threshold']}")
