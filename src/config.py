from pathlib import Path

# =========================================================
# Project Root
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent


# =========================================================
# Data Paths
# =========================================================
DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "phishing_site_urls.csv"


# =========================================================
# Artifact Paths (Professional Structure)
# =========================================================
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Model artifacts
MODEL_DIR = ARTIFACTS_DIR / "model"
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.joblib"

# Metrics & evaluation
METRICS_DIR = ARTIFACTS_DIR / "metrics"

# Logs (future use)
LOGS_DIR = ARTIFACTS_DIR / "logs"


# =========================================================
# Dataset Columns
# =========================================================
URL_COLUMN = "URL"
TARGET_COLUMN = "label"


# =========================================================
# Reproducibility
# =========================================================
RANDOM_STATE = 42


# =========================================================
# Sanity Check (safe to remove later)
# =========================================================
if __name__ == "__main__":
    print("BASE_DIR:", BASE_DIR)
    print("RAW_DATA_PATH exists:", RAW_DATA_PATH.exists())
    print("MODEL_DIR:", MODEL_DIR)
    print("METRICS_DIR:", METRICS_DIR)
