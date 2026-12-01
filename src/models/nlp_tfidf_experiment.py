from pathlib import Path
import time
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report


def project_root():
    for path in [Path.cwd(), *Path.cwd().parents]:
        if (path / "data" / "processed").is_dir():
            return path
    raise FileNotFoundError("Open this script from inside the NYC311-Triage-dev project.")


def structured_preprocessor(cat_cols, num_cols):
    return ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
        ("numerical", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols)
    ])


def evaluate(name, model, X_train, X_test, y_train, y_test):
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "training_seconds": elapsed
    }
    print(f"\n{name}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))
    return result


def main():
    root = project_root()
    cleaned = pd.read_csv(root / "data/processed/nyc311_cleaned.csv", low_memory=False)
    model_data = pd.read_csv(root / "data/processed/nyc311_model_data.csv", low_memory=False)

    required_cleaned = ["created_date", "descriptor", "descriptor_2", "delay_flag"]
    required_model = [
        "delay_flag", "agency", "complaint_type", "descriptor", "location_type",
        "incident_zip", "borough", "city", "latitude", "longitude",
        "created_year", "created_month", "created_day_of_week", "created_hour", "is_weekend"
    ]
    missing = [c for c in required_cleaned if c not in cleaned.columns]
    missing += [c for c in required_model if c not in model_data.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if len(cleaned) != len(model_data):
        raise ValueError("Cleaned and model datasets have different row counts.")
    if not cleaned.delay_flag.reset_index(drop=True).equals(model_data.delay_flag.reset_index(drop=True)):
        raise ValueError("Target rows do not align. Stopping.")

    cleaned["created_date"] = pd.to_datetime(cleaned["created_date"], errors="coerce")
    if cleaned.created_date.isna().any():
        raise ValueError("Invalid created_date values found.")

    data = cleaned[["created_date", "descriptor", "descriptor_2", "delay_flag"]].copy()
    features = model_data.drop(columns=["delay_flag", "descriptor"]).reset_index(drop=True)
    data = pd.concat([data.reset_index(drop=True), features], axis=1)
    data = data.sort_values("created_date", kind="stable").reset_index(drop=True)

    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut].copy(), data.iloc[cut:].copy()
    y_train, y_test = train.delay_flag.astype(int), test.delay_flag.astype(int)

    print("Project:", root)
    print("Train/test:", len(train), "/", len(test))
    print("Training dates:", train.created_date.min(), "to", train.created_date.max())
    print("Testing dates:", test.created_date.min(), "to", test.created_date.max())
    print("descriptor coverage:", f"{train.descriptor.notna().mean()*100:.2f}%")
    print("descriptor_2 coverage:", f"{train.descriptor_2.notna().mean()*100:.2f}%")

    cat = ["agency", "complaint_type", "descriptor", "location_type", "incident_zip", "borough", "city"]
    num = ["latitude", "longitude", "created_year", "created_month", "created_day_of_week", "created_hour", "is_weekend"]
    cat_no_desc = [c for c in cat if c != "descriptor"]
    results = []

    Xa_train, Xa_test = train[cat + num], test[cat + num]
    model_a = Pipeline([
        ("prep", structured_preprocessor(cat, num)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    results.append(evaluate("Structured Logistic Regression", model_a, Xa_train, Xa_test, y_train, y_test))

    Xb_train, Xb_test = train[cat_no_desc + num].copy(), test[cat_no_desc + num].copy()
    Xb_train["descriptor_text"] = train.descriptor.fillna("").astype(str)
    Xb_test["descriptor_text"] = test.descriptor.fillna("").astype(str)
    prep_b = ColumnTransformer([
        ("structured", structured_preprocessor(cat_no_desc, num), cat_no_desc + num),
        ("descriptor_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True), "descriptor_text")
    ])
    model_b = Pipeline([
        ("prep", prep_b),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    results.append(evaluate("Structured + descriptor TF-IDF", model_b, Xb_train, Xb_test, y_train, y_test))

    Xc_train, Xc_test = train[cat_no_desc + num].copy(), test[cat_no_desc + num].copy()
    Xc_train["descriptor_text"] = train.descriptor.fillna("").astype(str)
    Xc_test["descriptor_text"] = test.descriptor.fillna("").astype(str)
    Xc_train["descriptor2_text"] = train.descriptor_2.fillna("").astype(str)
    Xc_test["descriptor2_text"] = test.descriptor_2.fillna("").astype(str)
    prep_c = ColumnTransformer([
        ("structured", structured_preprocessor(cat_no_desc, num), cat_no_desc + num),
        ("descriptor_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True), "descriptor_text"),
        ("descriptor2_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True), "descriptor2_text")
    ])
    model_c = Pipeline([
        ("prep", prep_c),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    results.append(evaluate("Structured + both descriptor TF-IDF fields", model_c, Xc_train, Xc_test, y_train, y_test))

    text_train = train.descriptor.fillna("").astype(str) + " " + train.descriptor_2.fillna("").astype(str)
    text_test = test.descriptor.fillna("").astype(str) + " " + test.descriptor_2.fillna("").astype(str)
    model_d = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    results.append(evaluate("Text-only TF-IDF", model_d, text_train, text_test, y_train, y_test))

    comparison = pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
    baseline_f1 = comparison.loc[comparison.model == "Structured Logistic Regression", "f1"].iloc[0]
    comparison["f1_change_vs_structured"] = comparison.f1 - baseline_f1
    print("\nFINAL COMPARISON\n", comparison.round(4).to_string(index=False))

    output_dir = root / "models" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "nlp_tfidf_temporal_comparison.csv"
    comparison.to_csv(output, index=False)
    print("\nSaved results:", output)


if __name__ == "__main__":
    main()
