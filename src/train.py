"""
train.py
--------
მოდელის ვარჯიში + MLflow logging.

ფარავს დავალების მოთხოვნებს:
  • MLflow Experiment-ის შექმნა
  • Model Logging (mlflow.sklearn.log_model)
  • Parameters-ის შენახვა (model_type, C, solver, ...)
  • Metrics-ის შენახვა (accuracy, f1_macro, log_loss, naive_baseline)

მოდელი: Multinomial Logistic Regression (multi-class: H / D / A).
ეს არის Assignment 2-ის "smart baseline"-ის ბუნებრივი გაგრძელება —
ახლა მოდელი თავად სწავლობს feature-ების წონებს და აბრუნებს ალბათობებს.

გაშვება:  python -m src.train
"""

from __future__ import annotations
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report

from .data_loader import load_data, train_test_split_by_season
from .features import (
    build_team_stats, build_feature_matrix, FEATURE_NAMES, CLASS_LABELS,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
# MLflow tracking: sqlite backend (tracking) + ლოკალური mlartifacts/ (artifacts).
# Docker-ში გადაეცემა env-ით (გაზიარებული volume), ლოკალურად — default-ები.
# sqlite რეკომენდებულია MLflow 3.x-ში (file-store maintenance mode-შია).
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
ARTIFACT_URI = os.getenv("MLFLOW_ARTIFACT_LOCATION", (ROOT / "mlartifacts").as_uri())

# --- ჰიპერპარამეტრები (MLflow-ში დაილოგება) ---
MODEL_PARAMS = {
    "C": 1.0,                 # regularization-ის სიძლიერე
    "solver": "lbfgs",        # multinomial-ისთვის შესაფერისი
    "max_iter": 1000,
    "class_weight": "balanced",  # D კლასი იშვიათია — დაბალანსება ეხმარება
}

EXPERIMENT_NAME = "epl-match-prediction"


def naive_baseline_accuracy(y_test) -> float:
    """Assignment 2-ის Naive baseline: ყოველთვის 'H'."""
    return sum(1 for y in y_test if y == "H") / len(y_test)


def main():
    MODELS_DIR.mkdir(exist_ok=True)

    # MLflow tracking — sqlite backend (mlflow.db), artifacts -> mlartifacts/
    mlflow.set_tracking_uri(TRACKING_URI)
    try:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=ARTIFACT_URI)
    except mlflow.exceptions.MlflowException:
        pass  # experiment უკვე არსებობს
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 1) მონაცემები
    df = load_data()
    train_df, test_df = train_test_split_by_season(df)
    print(f"Train: {len(train_df)} მატჩი | Test: {len(test_df)} მატჩი")

    # 2) feature engineering (სტატისტიკა მხოლოდ train-ზე — no leakage)
    team_stats = build_team_stats(train_df)
    X_train, y_train = build_feature_matrix(train_df, team_stats)
    X_test, y_test = build_feature_matrix(test_df, team_stats)

    # 3) მოდელი: StandardScaler + Logistic Regression
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**MODEL_PARAMS)),
    ])

    with mlflow.start_run(run_name="logreg-baseline") as run:
        # --- ვარჯიში ---
        pipeline.fit(X_train, y_train)

        # --- შეფასება test-ზე ---
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        ll = log_loss(y_test, y_proba, labels=list(pipeline.classes_))
        naive_acc = naive_baseline_accuracy(y_test)

        # ---------- MLflow: PARAMETERS ----------
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", MODEL_PARAMS["C"])
        mlflow.log_param("solver", MODEL_PARAMS["solver"])
        mlflow.log_param("class_weight", MODEL_PARAMS["class_weight"])
        mlflow.log_param("n_features", len(FEATURE_NAMES))
        mlflow.log_param("train_seasons", "2021-22, 2022-23")
        mlflow.log_param("test_season", "2023-24")
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("n_test", len(X_test))

        # ---------- MLflow: METRICS ----------
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)
        mlflow.log_metric("log_loss", ll)
        mlflow.log_metric("naive_baseline_accuracy", naive_acc)
        mlflow.log_metric("improvement_over_naive", acc - naive_acc)

        # ---------- MLflow: MODEL LOGGING ----------
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            input_example=[X_train[0]],
        )

        # feature-ების მნიშვნელობა (artifact-ად)
        report = classification_report(y_test, y_pred, output_dict=True)
        report_path = MODELS_DIR / "classification_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        mlflow.log_artifact(str(report_path))

        # --- ლოკალური შენახვა (FastAPI-ს ამისთვის სჭირდება) ---
        joblib.dump(pipeline, MODELS_DIR / "model.joblib")
        (MODELS_DIR / "team_stats.json").write_text(
            json.dumps(team_stats, indent=2, ensure_ascii=False)
        )
        (MODELS_DIR / "metadata.json").write_text(json.dumps({
            "feature_names": FEATURE_NAMES,
            "class_labels": list(pipeline.classes_),
            "accuracy": round(acc, 4),
            "f1_macro": round(f1, 4),
            "log_loss": round(ll, 4),
            "naive_baseline_accuracy": round(naive_acc, 4),
            "mlflow_run_id": run.info.run_id,
        }, indent=2, ensure_ascii=False))

        # --- კონსოლის რეპორტი ---
        print("\n" + "=" * 50)
        print("შედეგები (test = 2023-24 სეზონი):")
        print("=" * 50)
        print(f"  Naive baseline (ყოველთვის H) : {naive_acc:.3f}")
        print(f"  Logistic Regression accuracy : {acc:.3f}")
        print(f"  გაუმჯობესება naive-თან       : {acc - naive_acc:+.3f}")
        print(f"  F1 (macro)                   : {f1:.3f}")
        print(f"  Log Loss                     : {ll:.3f}")
        print(f"\n  MLflow run_id: {run.info.run_id}")
        print("=" * 50)
        print("\nმოდელი შენახულია: models/model.joblib")
        print("MLflow UI გასაშვებად:  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
