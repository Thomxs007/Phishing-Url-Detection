import pandas as pd

from src.config import RAW_DATA_PATH, URL_COLUMN, TARGET_COLUMN


class DataLoadingError(Exception):
    """Custom exception for data loading issues."""
    pass


def load_raw_data() -> pd.DataFrame:
    """
    Load and validate raw phishing URL dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with:
        - URL column (string)
        - label column (int: benign=0, phishing=1)

    Raises
    ------
    DataLoadingError
        If file is missing, columns are invalid, or labels are unexpected.
    """

    # ---------- 1. Load CSV safely ----------
    try:
        df = pd.read_csv(RAW_DATA_PATH)
    except Exception as e:
        raise DataLoadingError(f"Failed to read CSV file: {e}")

    # ---------- 2. Column validation ----------
    required_columns = {URL_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise DataLoadingError(
            f"Missing required columns: {missing_columns}. "
            f"Found columns: {list(df.columns)}"
        )

    # ---------- 3. Keep only required columns ----------
    df = df[[URL_COLUMN, TARGET_COLUMN]].copy()

    # ---------- 4. Drop nulls explicitly ----------
    df.dropna(subset=[URL_COLUMN, TARGET_COLUMN], inplace=True)

    # ---------- 5. Enforce URL as string ----------
    df[URL_COLUMN] = df[URL_COLUMN].astype(str)

    # ---------- 6. Label normalization ----------
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.lower().str.strip()

    allowed_labels = {"benign", "phishing"}
    unique_labels = set(df[TARGET_COLUMN].unique())

    if not unique_labels.issubset(allowed_labels):
        raise DataLoadingError(
            f"Unexpected labels found: {unique_labels}. "
            f"Allowed labels: {allowed_labels}"
        )

    # Encode labels → ML safe
    label_mapping = {
        "benign": 0,
        "phishing": 1
    }
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(label_mapping)

    # ---------- 7. Final sanity checks ----------
    if df.empty:
        raise DataLoadingError("Dataset is empty after cleaning.")

    if df[TARGET_COLUMN].isnull().any():
        raise DataLoadingError("Label encoding failed; null labels detected.")

    return df


# ---------- Local verification ----------
if __name__ == "__main__":
    df = load_raw_data()

    print("✅ Data loaded successfully")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Label distribution:")
    print(df[TARGET_COLUMN].value_counts())
    print("\nSample URLs:")
    print(df[URL_COLUMN].head())
