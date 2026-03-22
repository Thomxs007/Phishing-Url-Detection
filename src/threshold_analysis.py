import json
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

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


def analyze_thresholds():

    # 1. Load data

    df = load_raw_data()
    df = preprocess_dataframe(df, URL_COLUMN)

    X = df[URL_COLUMN]
    y_true = df[TARGET_COLUMN].values


    # 2. Load trained artifacts

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)


    # 3. Feature extraction

    X_features = transform_features(vectorizer, X)


    # 4. Get phishing probabilities

    phishing_probs = model.predict_proba(X_features)[:, 1]


    # 5. Threshold sweep

    thresholds = [0.5, 0.6, 0.65, 0.7, 0.75, 0.8]
    results = {}

    print("\n🔍 Threshold Analysis (Real-World Focus)\n")

    for t in thresholds:
        y_pred = (phishing_probs >= t).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        false_positive_rate = fp / (fp + tn)

        results[str(t)] = {
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "false_positive_rate": round(false_positive_rate, 4)
        }

        print(
            f"Threshold {t:.2f} | "
            f"Precision: {precision:.3f} | "
            f"Recall: {recall:.3f} | "
            f"FPR: {false_positive_rate:.3f}"
        )


    # 6. Save results

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = METRICS_DIR / "threshold_analysis.json"

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n📁 Threshold analysis saved to: {output_path}")


if __name__ == "__main__":
    analyze_thresholds()
