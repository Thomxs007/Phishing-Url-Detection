import re
import pandas as pd
from urllib.parse import urlparse


class PreprocessingError(Exception):
    """Custom exception for preprocessing failures."""
    pass


def clean_url(url: str) -> str:
    """
    Normalize a URL for ML processing.
    This function MUST behave the same during training and inference.
    """

    if not isinstance(url, str):
        return ""

    url = url.strip().lower()

    if not url:
        return ""

    # Remove surrounding spaces and invisible characters
    url = re.sub(r"\s+", "", url)

    # Parse URL safely
    try:
        parsed = urlparse(url)
    except Exception:
        return ""

    # If scheme missing, urlparse puts everything in path
    netloc = parsed.netloc if parsed.netloc else parsed.path

    # Remove www
    netloc = re.sub(r"^www\.", "", netloc)

    # Keep path if exists (important for phishing patterns)
    path = parsed.path if parsed.netloc else ""

    cleaned = netloc + path

    # Remove trailing slash
    cleaned = cleaned.rstrip("/")

    return cleaned


def preprocess_dataframe(df: pd.DataFrame, url_column: str) -> pd.DataFrame:
    """
    Apply preprocessing to entire dataframe safely.
    """

    if url_column not in df.columns:
        raise PreprocessingError(f"URL column '{url_column}' not found in dataframe")

    df = df.copy()

    # Clean URLs
    df[url_column] = df[url_column].apply(clean_url)

    # Drop empty URLs
    df = df[df[url_column].str.len() > 0]

    # Drop duplicates AFTER cleaning
    df = df.drop_duplicates(subset=[url_column])

    if df.empty:
        raise PreprocessingError("All URLs removed during preprocessing")

    return df


# ---------- Local verification ----------
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "HTTP://CHATGPT.COM/",
        "https://leetcode.com/problems",
        "www.amazon.in",
        "   https://www.paypa1.com/login  ",
        "",
        None,
        "not a url at all"
    ]

    print("🔍 Preprocessing sanity check:\n")
    for u in test_urls:
        print(f"RAW: {u}")
        print(f"CLEAN: {clean_url(u)}")
        print("-" * 40)
