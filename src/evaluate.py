import json
import joblib
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.config import (
    MODEL_PATH,
    VECTORIZER_PATH,
    METRICS_DIR,
    URL_COLUMN,
    TARGET_COLUMN
)
from src.data_loader import load_raw_data
from src.preprocessing import preprocess_dataframe
from src.feature_extraction import transform_features


class EvaluationError(Exception):
    """Raised when evaluation fails."""
    pass


def evaluate_model():
    # =========================
    # 1. Load data
    # =========================
    df = load_raw_data()
    df = preprocess_dataframe(df, URL_COLUMN)

    X = df[URL_COLUMN]
    y_true = df[TARGET_COLUMN].values

    # =========================
    # 2. Load artifacts
    # =========================
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise EvaluationError("Model or vectorizer not found. Train first.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    # =========================
    # 3. Feature extraction
    # =========================
    X_features = transform_features(vectorizer, X)

    # =========================
    # 4. Predictions
    # =========================
    y_pred = model.predict(X_features)

    # =========================
    # 5. Metrics
    # =========================
    cm = confusion_matrix(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    metrics = {
        "confusion_matrix": cm.tolist(),
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    # =========================
    # 6. Save metrics
    # =========================
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = METRICS_DIR / "evaluation.json"

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # =========================
    # 7. Print summary
    # =========================
    print("✅ Evaluation completed")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print(f"📁 Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    evaluate_model()

