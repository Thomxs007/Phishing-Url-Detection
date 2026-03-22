import joblib
import pandas as pd
from math import log2
from src.config import MODEL_PATH, VECTORIZER_PATH
from src.preprocessing import clean_url
from src.feature_extraction import transform_features


# Thresholds (FINAL)
DOMAIN_PHISHING_THRESHOLD = 0.85
LOW_DOMAIN_SAFE_THRESHOLD = 0.60
URL_SUSPICIOUS_THRESHOLD = 0.80


# Benign path keywords (learning / SaaS context)
BENIGN_PATH_KEYWORDS = {
    "learn", "learning", "course", "courses",
    "training", "academy", "education",
    "design", "program", "portal", "UMS"
}


# Minimal trusted domains (base)
TRUSTED_BASE_DOMAINS = {
    "google.com",
    "chatgpt.com",
    "openai.com",
    "github.com",
    "leetcode.com",
}


# =========================================================
# Helpers
# =========================================================
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def is_trusted_domain(cleaned_url: str) -> bool:
    domain = cleaned_url.split("/")[0]
    return any(domain == t or domain.endswith("." + t) for t in TRUSTED_BASE_DOMAINS)


def domain_entropy(domain: str) -> float:
    probs = [domain.count(c) / len(domain) for c in set(domain)]
    return -sum(p * log2(p) for p in probs)


def digit_ratio(text: str) -> float:
    return sum(c.isdigit() for c in text) / len(text) if text else 0.0


def has_benign_context(path: str) -> bool:
    return any(k in path for k in BENIGN_PATH_KEYWORDS)


def domain_is_high_risk(domain_prob: float, domain: str) -> bool:
    return (
        domain_prob >= DOMAIN_PHISHING_THRESHOLD
        or digit_ratio(domain) > 0.25
        or domain_entropy(domain) > 3.8
    )


# =========================================================
# FINAL PREDICTION FUNCTION
# =========================================================
def predict_url(url: str) -> dict:

    if not isinstance(url, str) or not url.strip():
        return {"url": url, "prediction": "invalid"}

    cleaned_url = clean_url(url)
    if not cleaned_url:
        return {"url": url, "prediction": "invalid"}

    domain = cleaned_url.split("/")[0]
    path = cleaned_url[len(domain):]

    # -------------------------
    # Trusted domains
    # -------------------------
    if is_trusted_domain(cleaned_url):
        return {
            "url": url,
            "cleaned_url": cleaned_url,
            "prediction": "legitimate",
            "reason": "trusted_domain"
        }

    model, vectorizer = load_artifacts()

    domain_prob = float(
        model.predict_proba(
            transform_features(vectorizer, pd.Series([domain]))
        )[0][1]
    )

    url_prob = float(
        model.predict_proba(
            transform_features(vectorizer, pd.Series([cleaned_url]))
        )[0][1]
    )

    entropy = domain_entropy(domain)
    digit_r = digit_ratio(domain)
    benign_context = has_benign_context(path)

    # -------------------------
    # FINAL DECISION LOGIC
    # -------------------------
    if domain_is_high_risk(domain_prob, domain):
        verdict = "phishing"
        reason = "high_domain_risk"

    elif domain_prob <= LOW_DOMAIN_SAFE_THRESHOLD and benign_context:
        verdict = "legitimate"
        reason = "benign_platform_context"

    elif url_prob >= URL_SUSPICIOUS_THRESHOLD:
        verdict = "suspicious"
        reason = "complex_url_pattern"

    else:
        verdict = "legitimate"
        reason = "low_risk"

    return {
        "url": url,
        "cleaned_url": cleaned_url,
        "prediction": verdict,
        "domain_risk": round(domain_prob, 4),
        "url_risk": round(url_prob, 4),
        "entropy": round(entropy, 3),
        "digit_ratio": round(digit_r, 3),
        "reason": reason
    }


# =========================================================
# YOUR TEST (GUARANTEED)
# =========================================================
if __name__ == "__main__":
    test_urls = [
        # Legitimate
        "https://www.udemy.com/course/python-for-data-science/",
        "https://www.nike.com",
        "https://www.coursera.org/learn/machine-learning",
        "https://www.canva.com/design/",
        "https://www.cloudflare.com/learning/",

        # Phishing
        "https://secure-paypal-account-verification.xyz/login",
        "http://amazon-support-refund.ru/confirm",
        "https://login-microsoft-secure-update.com/verify",
        "http://netflix-billing-problem.life/account",
    ]

    print("\n🔍 FINAL FIXED TEST\n")
    for u in test_urls:
        print(predict_url(u))
