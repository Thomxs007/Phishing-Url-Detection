import sys
from pathlib import Path
import streamlit as st
import pandas as pd

# =========================================================
# Fix import path
# =========================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.predict import predict_url


# =========================================================
# Page Config
# =========================================================
st.set_page_config(
    page_title="Enterprise Phishing URL Detection",
    page_icon="🛡️",
    layout="wide"
)

# =========================================================
# Global CSS (Professional Dashboard Look)
# =========================================================
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
}
.card {
    background-color: #161b22;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 20px;
}
.metric-title {
    font-size: 14px;
    color: #9da5b4;
}
.metric-value {
    font-size: 28px;
    font-weight: 700;
}
.badge-legit {
    background-color: #1f8f55;
    padding: 6px 14px;
    border-radius: 20px;
    color: white;
    font-weight: 700;
}
.badge-suspicious {
    background-color: #f1c40f;
    padding: 6px 14px;
    border-radius: 20px;
    color: black;
    font-weight: 700;
}
.badge-phishing {
    background-color: #e74c3c;
    padding: 6px 14px;
    border-radius: 20px;
    color: white;
    font-weight: 700;
}
.section-title {
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 10px;
}
.small-text {
    color: #b0b3b8;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# Header
# =========================================================
st.markdown("## 🛡️ Enterprise Phishing URL Detection System")
st.markdown(
    "<span class='small-text'>URL-only Machine Learning system with explainable security decisions</span>",
    unsafe_allow_html=True
)
st.markdown("---")

# =========================================================
# URL Input
# =========================================================
url = st.text_input(
    "Enter URL to analyze",
    placeholder="https://example.com/login"
)

analyze = st.button("Analyze URL")

# =========================================================
# MAIN ANALYSIS
# =========================================================
if analyze and url.strip():

    result = predict_url(url)

    prediction = result.get("prediction")

    # -------------------------
    # Status Badge
    # -------------------------
    if prediction == "legitimate":
        badge = "<span class='badge-legit'>LEGITIMATE</span>"
    elif prediction == "suspicious":
        badge = "<span class='badge-suspicious'>SUSPICIOUS</span>"
    elif prediction == "phishing":
        badge = "<span class='badge-phishing'>PHISHING</span>"
    else:
        badge = "INVALID"

    st.markdown(f"### Analysis Result {badge}", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    # -------------------------
    # Risk Metrics
    # -------------------------
    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-title'>Domain Risk</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{result.get('domain_risk',0):.2f}</div>", unsafe_allow_html=True)
        st.progress(min(int(result.get("domain_risk",0)*100), 100))
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-title'>URL Risk</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{result.get('url_risk',0):.2f}</div>", unsafe_allow_html=True)
        st.progress(min(int(result.get("url_risk",0)*100), 100))
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-title'>Final Verdict</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-value'>{prediction.upper()}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================
    # Feature Breakdown
    # =========================================================
    st.markdown("### 🔬 URL Feature Breakdown")

    features = {
        "Cleaned URL": result.get("cleaned_url"),
        "Domain Entropy": result.get("entropy"),
        "Digit Ratio": result.get("digit_ratio"),
        "Domain Risk Score": result.get("domain_risk"),
        "URL Risk Score": result.get("url_risk"),
        "Decision Reason": result.get("reason"),
    }

    df_features = pd.DataFrame(
        features.items(),
        columns=["Feature", "Value"]
    )

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.dataframe(df_features, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================
    # Explanation Section
    # =========================================================
    st.markdown("### 🧠 Decision Explanation")

    if prediction == "legitimate":
        st.success(
            "The domain and URL structure match patterns commonly observed in trusted websites. "
            "No strong phishing indicators were detected."
        )

    elif prediction == "suspicious":
        st.warning(
            "The domain itself appears safe, but the URL structure resembles patterns "
            "often abused in phishing attacks (e.g., long paths, authentication keywords). "
            "Proceed only if you trust the source."
        )

    elif prediction == "phishing":
        st.error(
            "The URL shows strong phishing indicators such as suspicious domain characteristics, "
            "high entropy, impersonation patterns, or high ML confidence."
        )

# =========================================================
# Model Information Tabs
# =========================================================
st.markdown("---")
tab1, tab2, tab3 = st.tabs(["📊 Model Performance", "🧩 System Architecture", "⚠️ Important Notes"])

with tab1:
    st.markdown("""
    **Model Type:** Logistic Regression  
    **Input:** Raw URLs only  

    **Performance Metrics:**
    - Accuracy: ~90%
    - Precision (Phishing): ~98%
    - Recall (Phishing): ~75%
    - False Positive Rate: ~1%

    The model is intentionally conservative to avoid blocking legitimate websites.
    """)

with tab2:
    st.markdown("""
    **Pipeline Overview:**
    1. URL Cleaning & Normalization
    2. Feature Extraction (Character n-grams)
    3. ML Probability Scoring
    4. Domain Risk Analysis
    5. Decision Fusion (Legitimate / Suspicious / Phishing)

    This layered design mirrors real-world security systems.
    """)

with tab3:
    st.markdown("""
    ⚠️ **Why not binary classification?**

    Real-world phishing detection is **not a yes/no problem**.

    Some legitimate URLs look suspicious (login pages, portals).
    Instead of blocking them, the system marks them as *Suspicious* to reduce false positives.

    This approach is used by browsers, email gateways, and enterprise firewalls.
    """)

# =========================================================
# Footer
# =========================================================
st.markdown("---")
st.markdown(
    "<center class='small-text'>Enterprise-grade phishing detection | Built with ML & Streamlit</center>",
    unsafe_allow_html=True
)
