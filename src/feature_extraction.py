import math
import re
import numpy as np
import pandas as pd
from typing import Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix


class FeatureExtractionError(Exception):
    """Raised when feature extraction fails."""
    pass


# Handcrafted URL Features (Inference-safe, deterministic)

def url_entropy(url: str) -> float:
    if not url:
        return 0.0

    length = len(url)
    probs = [url.count(c) / length for c in set(url)]
    return -sum(p * math.log2(p) for p in probs)


def extract_handcrafted_features(urls: pd.Series) -> np.ndarray:
    ip_regex = re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b")

    features = []

    for url in urls:
        row = [
            len(url),
            sum(c.isdigit() for c in url),
            sum(not c.isalnum() for c in url),
            url.count("."),
            url.count("-"),
            url.count("/"),
            1 if ip_regex.search(url) else 0,
            url_entropy(url),
        ]
        features.append(row)

    return np.array(features, dtype=np.float32)


# Vectorizer (FITTED ONLY DURING TRAINING)

def build_vectorizer() -> TfidfVectorizer:
    """
    Character-level TF-IDF vectorizer.
    This is fitted ONCE during training.
    """
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=6000,
        sublinear_tf=True
    )


# Training-time feature generation

def fit_transform_features(
    vectorizer: TfidfVectorizer,
    urls: pd.Series
) -> Tuple[csr_matrix, TfidfVectorizer]:

    if urls.empty:
        raise FeatureExtractionError("Empty URL series")

    text_features = vectorizer.fit_transform(urls)
    handcrafted = extract_handcrafted_features(urls)

    combined = hstack([text_features, csr_matrix(handcrafted)])
    return combined, vectorizer


# Inference-time feature generation (REAL-WORLD SAFE)


def transform_features(
    vectorizer: TfidfVectorizer,
    urls: pd.Series
) -> csr_matrix:

    if urls.empty:
        raise FeatureExtractionError("Empty URL series")

    text_features = vectorizer.transform(urls)
    handcrafted = extract_handcrafted_features(urls)

    combined = hstack([text_features, csr_matrix(handcrafted)])
    return combined


# Local sanity check

if __name__ == "__main__":
    test_urls = pd.Series([
        "google.com",
        "paypa1.com/login",
        "secure-login-paypal.com/verify",
        "192.168.1.1/login",
        "chatgpt.com",
        "randomstringxqz.ru/ajd92k"
    ])

    vectorizer = build_vectorizer()
    X, _ = fit_transform_features(vectorizer, test_urls)

    print("✅ Feature extraction works")
    print("Shape:", X.shape)
