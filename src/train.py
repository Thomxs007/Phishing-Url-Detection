import joblib
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    MODEL_PATH,
    VECTORIZER_PATH,
    URL_COLUMN,
    TARGET_COLUMN,
    RANDOM_STATE
)
from src.data_loader import load_raw_data
from src.preprocessing import preprocess_dataframe
from src.feature_extraction import (
    build_vectorizer,
    fit_transform_features
)
from src.imbalance_handler import compute_weights


class TrainingError(Exception):
    """Raised when model training fails."""
    pass


def train_model():
    # 1. Load & validate data
    df = load_raw_data()

    # 2. Preprocess URLs
    df = preprocess_dataframe(df, URL_COLUMN)

    X = df[URL_COLUMN]
    y = df[TARGET_COLUMN].values

    if len(X) != len(y):
        raise TrainingError("Feature and label size mismatch")

    # 3. Train / Validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # 4. Feature extraction
    vectorizer = build_vectorizer()
    X_train_features, vectorizer = fit_transform_features(
        vectorizer,
        X_train
    )

    # 5. Handle imbalance
    class_weights = compute_weights(y_train)

    # 6. Model initialization
    model = LogisticRegression(
        max_iter=2000,
        class_weight=class_weights,
        solver="liblinear"
    )

    # 7. Training
    model.fit(X_train_features, y_train)


    # 8. Save artifacts
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("✅ Model training completed successfully")
    print(f"📦 Model saved to: {MODEL_PATH}")
    print(f"📦 Vectorizer saved to: {VECTORIZER_PATH}")


# =========================
# Entry point
# =========================

if __name__ == "__main__":
    train_model()
