from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEANED_FILE = PROJECT_ROOT / "data" / "processed" / "nyc311_cleaned.csv"
MODEL_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "nyc311_model_data.csv"

ARTIFACT_DIR = PROJECT_ROOT / "models" / "artifacts"
EVALUATION_DIR = PROJECT_ROOT / "models" / "evaluation"

TARGET = "delay_flag"

CATEGORICAL_FEATURES = [
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "borough",
    "city",
]

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "created_year",
    "created_month",
    "created_day_of_week",
    "created_hour",
    "is_weekend",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor():
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    return ColumnTransformer([
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ])


def main():
    print("=" * 70)
    print("NYC 311 - RANDOM FOREST FEATURE IMPORTANCE")
    print("=" * 70)

    cleaned = pd.read_csv(CLEANED_FILE, low_memory=False)
    model_df = pd.read_csv(MODEL_DATA_FILE, low_memory=False)

    # Verify row alignment
    if len(cleaned) != len(model_df):
        raise ValueError("Dataset row counts do not match.")

    if not cleaned[TARGET].equals(model_df[TARGET]):
        raise ValueError("Target alignment verification failed.")

    model_df["created_date"] = pd.to_datetime(
        cleaned["created_date"], errors="coerce"
    )

    # Same chronological split as previous experiments
    cutoff = model_df["created_date"].quantile(0.80)

    train_df = model_df[model_df["created_date"] <= cutoff]
    test_df = model_df[model_df["created_date"] > cutoff]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET]

    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")
    print(f"Cutoff: {cutoff}")

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print("\nTraining Random Forest...")
    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    print(f"Training completed in {training_seconds:.2f} seconds")

    # Permutation importance on original input features
    print("\nCalculating permutation importance...")
    start = time.time()

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )

    importance_seconds = time.time() - start

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False)

    print(f"Importance calculated in {importance_seconds:.2f} seconds")

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE RANKING")
    print("=" * 70)
    print(importance_df.to_string(index=False))

    # Save model and importance results
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ARTIFACT_DIR / "nyc311_random_forest_temporal.joblib"
    importance_path = EVALUATION_DIR / "random_forest_permutation_importance.csv"
    metadata_path = EVALUATION_DIR / "feature_importance_metadata.json"

    joblib.dump(model, model_path)
    importance_df.to_csv(importance_path, index=False)

    metadata = {
        "model": "RandomForestClassifier",
        "n_estimators": 100,
        "class_weight": "balanced",
        "random_state": 42,
        "split_strategy": "chronological_80_20",
        "cutoff_date": str(cutoff),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "importance_method": "permutation_importance",
        "importance_scoring": "f1",
        "permutation_repeats": 3,
        "training_seconds": round(training_seconds, 2),
        "importance_seconds": round(importance_seconds, 2),
        "features": FEATURE_COLUMNS,
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nSaved:")
    print(f"Model: {model_path}")
    print(f"Importance CSV: {importance_path}")
    print(f"Metadata: {metadata_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
