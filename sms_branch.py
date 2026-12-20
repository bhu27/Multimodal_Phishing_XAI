
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models" / "sms"

MODEL_FILE = MODEL_DIR / "best_model_xgboost.pkl"
FEATURES_FILE = MODEL_DIR / "sms_features.json"

BEST_MODEL_NAME = "XGBoost"

EXPECTED_WORD_FEATURES = 5000
EXPECTED_CHAR_FEATURES = 3000
EXPECTED_NUMERIC_FEATURES = 46

HIGH_RISK_THRESHOLD = 80.0
MEDIUM_RISK_THRESHOLD = 50.0


# ============================================================
# 2. TEXT CLEANING
# ============================================================

def clean_sms_text(message: str) -> str:

    if message is None:
        return ""

    return str(message).lower().strip()


# ============================================================
# 3. LOAD SAVED SMS MODEL AND PREPROCESSING ARTIFACTS
# ============================================================

def load_saved_artifacts():

    print("\nLoading best SMS model...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"SMS model not found: {MODEL_FILE}"
        )

    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"SMS feature JSON not found: {FEATURES_FILE}"
        )

    artifacts = joblib.load(MODEL_FILE)

    if not isinstance(artifacts, dict):
        raise TypeError(
            "Expected the saved SMS model to be a dictionary bundle."
        )

    required_keys = [
        "model",
        "word_vectorizer",
        "char_vectorizer",
        "scaler",
        "feature_columns"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in artifacts
    ]

    if missing_keys:
        raise KeyError(
            f"Missing keys in SMS model bundle: {missing_keys}"
        )

    with open(FEATURES_FILE, "r", encoding="utf-8") as f:
        feature_metadata = json.load(f)

    feature_columns = feature_metadata.get(
        "feature_columns", []
    )

    if len(feature_columns) != EXPECTED_NUMERIC_FEATURES:
        raise ValueError(
            f"Expected 46 numerical features, "
            f"found {len(feature_columns)}"
        )

    if len(set(feature_columns)) != EXPECTED_NUMERIC_FEATURES:
        raise ValueError(
            "Duplicate feature names found in features.json"
        )

    if feature_metadata.get("model") != "XGBoost":
        raise ValueError(
            "Model name in features.json does not match XGBoost."
        )

    saved_columns = list(artifacts["feature_columns"])

    if saved_columns != feature_columns:
        raise ValueError(
            "Feature order mismatch between model bundle "
            "and features.json."
        )

    word_vectorizer = artifacts["word_vectorizer"]
    char_vectorizer = artifacts["char_vectorizer"]
    scaler = artifacts["scaler"]
    model = artifacts["model"]

    if len(word_vectorizer.vocabulary_) != EXPECTED_WORD_FEATURES:
        raise ValueError("Word TF-IDF vocabulary mismatch.")

    if len(char_vectorizer.vocabulary_) != EXPECTED_CHAR_FEATURES:
        raise ValueError("Character TF-IDF vocabulary mismatch.")

    if getattr(scaler, "n_features_in_", None) != EXPECTED_NUMERIC_FEATURES:
        raise ValueError("Numerical scaler feature count mismatch.")

    expected_total = (
        EXPECTED_WORD_FEATURES
        + EXPECTED_CHAR_FEATURES
        + EXPECTED_NUMERIC_FEATURES
    )

    if getattr(model, "n_features_in_", None) != expected_total:
        raise ValueError("XGBoost model input count mismatch.")

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Saved model does not support predict_proba()."
        )

    if list(model.classes_) != [0, 1]:
        raise ValueError(
            f"Unexpected model classes: {model.classes_}"
        )

    print("\nSMS model loaded successfully!")
    print("Selected model: XGBoost")
    print(f"Numerical features: {len(feature_columns)}")
    print(f"Word vocabulary: {len(word_vectorizer.vocabulary_)}")
    print(f"Character vocabulary: {len(char_vectorizer.vocabulary_)}")
    print(f"Total model inputs: {expected_total}")
    print("Feature order: MATCHED")

    return artifacts


# ============================================================
# 4. FEATURE EXTRACTION PATTERNS
# ============================================================

URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|co\.uk|us|ng|co|io|xyz|link|top|me|info|biz|ac)\b(?:/\S*)?",
    re.I,
)

SHORTENER_RE = re.compile(
    r"\b(?:bit\.ly|tinyurl\.com|fb\.me|t\.co|ow\.ly|goo\.gl|is\.gd|buff\.ly|adf\.ly|cutt\.ly|rb\.gy)\b",
    re.I,
)

SUSP_TLD_RE = re.compile(
    r"\.(?:xyz|top|link|click|loan|online|tk|ml|ga|cf|gq|zip|mov|work|buzz)\b",
    re.I,
)

IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_RE = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,5}\)?[-.\s]?)?\d{3,5}[-.\s]?\d{4,6}\b"
)

URGENT_KW = re.compile(
    r"\b(?:urgent|urgently|immediately|now|today|tonight|expire|expires|expired|within\s+\d+\s*(?:hr|hrs|hour|hours|min|mins|day|days)|hurry|limited|last|alert|warning|instant|instantly|asap|deadline)\b",
    re.I,
)

FINANCIAL_KW = re.compile(
    r"\b(?:bank|account|acct|balance|bal|credit|debit|loan|payment|pay|fee|charge|charged|transfer|refund|tax|naira|ngn|usd|euro|pounds|gbp|rs|airtime|recharge|billing|card|txn|transaction|order)\b",
    re.I,
)

CREDENTIAL_KW = re.compile(
    r"\b(?:verify|verification|password|passcode|pin|otp|login|log\s*in|sign\s*in|kyc|ssn|identity|credentials|username|security|blocked|bl0cked|suspended|locked|unauthorized)\b",
    re.I,
)

ACTION_KW = re.compile(
    r"\b(?:call|text|txt|reply|send|click|visit|dial|contact|activate|confirm|update|claim|redeem|register|join|subscribe|opt-?out|stop|access|review)\b",
    re.I,
)

REWARD_KW = re.compile(
    r"\b(?:free|win|won|winner|award|awarded|prize|bonus|gift|jackpot|selected|congratulations|congrats|offer|promo|grabs|voucher|cash)\b",
    re.I,
)

DELIVERY_KW = re.compile(
    r"\b(?:delivery|deliver|parcel|package|shipment|courier|dispatch|tracking|track|customs|post|mail)\b",
    re.I,
)


# ============================================================
# 5. EXTRACT 46 NUMERICAL FEATURES
# ============================================================

def extract_sms_features(message, feature_columns):

    txt = str(message).strip()
    msg_len = len(txt)

    words = re.findall(
        r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?",
        txt
    )

    wc = len(words)

    avg_wl = (
        sum(len(w) for w in words) / wc
        if wc > 0 else 0.0
    )

    uniq_ratio = (
        len(set(w.lower() for w in words)) / wc
        if wc > 0 else 0.0
    )

    digit_cnt = sum(1 for c in txt if c.isdigit())

    digit_rat = (
        digit_cnt / msg_len
        if msg_len > 0 else 0.0
    )

    alpha_cnt = sum(1 for c in txt if c.isalpha())
    upper_cnt = sum(1 for c in txt if c.isupper())

    upper_rat = (
        upper_cnt / alpha_cnt
        if alpha_cnt > 0 else 0.0
    )

    spec_cnt = sum(
        1 for c in txt
        if not c.isalnum() and not c.isspace()
    )

    spec_rat = (
        spec_cnt / msg_len
        if msg_len > 0 else 0.0
    )

    space_cnt = txt.count(" ")
    excl_cnt = txt.count("!")
    quest_cnt = txt.count("?")

    curr_cnt = sum(
        1 for c in txt
        if c in "$£€¥₹₦"
    )

    pct_cnt = txt.count("%")

    raw_tokens = txt.split()

    has_all_caps = int(
        any(
            len(re.sub(r"\W+", "", w)) >= 2
            and re.sub(r"\W+", "", w).isupper()
            for w in raw_tokens
        )
    )

    rep_punct = len(
        re.findall(r"([!?.,;:\-])\1+", txt)
    )

    rep_char = len(
        re.findall(r"([A-Za-z0-9])\1{2,}", txt)
    )

    leet_cnt = sum(
        1 for w in words
        if any(c.isalpha() for c in w)
        and any(c.isdigit() for c in w)
    )

    urls = URL_RE.findall(txt)

    url_cnt = len(urls)
    has_url = int(url_cnt > 0)

    url_chars = sum(len(u) for u in urls)

    avg_url_len = (
        url_chars / url_cnt
        if url_cnt > 0 else 0.0
    )

    short_url_cnt = sum(
        1 for u in urls
        if SHORTENER_RE.search(u)
    )

    susp_tld_cnt = sum(
        1 for u in urls
        if SUSP_TLD_RE.search(u)
    )

    ips = IP_RE.findall(txt)

    ip_cnt = len(ips)
    has_ip = int(ip_cnt > 0)

    emails = EMAIL_RE.findall(txt)

    email_cnt = len(emails)
    has_email = int(email_cnt > 0)

    txt_no_ip = IP_RE.sub(" ", txt)

    phones = [
        p for p in PHONE_RE.findall(txt_no_ip)
        if sum(c.isdigit() for c in p) >= 7
    ]

    phone_cnt = len(phones)
    has_phone = int(phone_cnt > 0)

    urg_cnt = len(URGENT_KW.findall(txt))
    fin_cnt = len(FINANCIAL_KW.findall(txt))
    cred_cnt = len(CREDENTIAL_KW.findall(txt))
    act_cnt = len(ACTION_KW.findall(txt))
    rew_cnt = len(REWARD_KW.findall(txt))
    del_cnt = len(DELIVERY_KW.findall(txt))

    susp_kw_cnt = (
        urg_cnt + fin_cnt + cred_cnt
        + act_cnt + rew_cnt
    )

    features = {
        "message_length": msg_len,
        "word_count": wc,
        "avg_word_length": round(avg_wl, 6),
        "unique_word_ratio": round(uniq_ratio, 6),
        "digit_count": digit_cnt,
        "digit_ratio": round(digit_rat, 6),
        "uppercase_count": upper_cnt,
        "uppercase_ratio": round(upper_rat, 6),
        "special_char_count": spec_cnt,
        "special_char_ratio": round(spec_rat, 6),
        "space_count": space_cnt,
        "exclamation_count": excl_cnt,
        "question_count": quest_cnt,
        "currency_symbol_count": curr_cnt,
        "percent_count": pct_cnt,
        "has_all_caps_word": has_all_caps,
        "repeated_punctuation_count": rep_punct,
        "repeated_character_count": rep_char,
        "leet_obfuscation_count": leet_cnt,
        "url_count": url_cnt,
        "has_url": has_url,
        "url_char_count": url_chars,
        "avg_url_length": round(avg_url_len, 6),
        "shortened_url_count": short_url_cnt,
        "suspicious_tld_count": susp_tld_cnt,
        "ip_address_count": ip_cnt,
        "has_ip_address": has_ip,
        "email_count": email_cnt,
        "has_email": has_email,
        "phone_count": phone_cnt,
        "has_phone": has_phone,
        "urgent_keyword_count": urg_cnt,
        "financial_keyword_count": fin_cnt,
        "credential_keyword_count": cred_cnt,
        "action_keyword_count": act_cnt,
        "reward_keyword_count": rew_cnt,
        "delivery_keyword_count": del_cnt,
        "suspicious_keyword_count": susp_kw_cnt,
        "has_urgent_language": int(urg_cnt > 0),
        "has_financial_language": int(fin_cnt > 0),
        "has_credential_language": int(cred_cnt > 0),
        "has_action_language": int(act_cnt > 0),
        "has_reward_language": int(rew_cnt > 0),
        "url_field_yes": has_url,
        "email_field_yes": has_email,
        "phone_field_yes": has_phone,
    }

    feature_df = pd.DataFrame(
        [[features[col] for col in feature_columns]],
        columns=feature_columns
    )

    return feature_df.astype(float)


# ============================================================
# 6. RISK CLASSIFICATION
# ============================================================

def calculate_risk_level(phishing_probability: float) -> str:

    if phishing_probability >= HIGH_RISK_THRESHOLD:
        return "HIGH"

    if phishing_probability >= MEDIUM_RISK_THRESHOLD:
        return "MEDIUM"

    return "LOW"


# ============================================================
# 7. SHAP OUTPUT NORMALIZATION
# ============================================================

def get_phishing_class_shap_values(
    explainer, X_dense, model
):

    shap_values = explainer.shap_values(X_dense)

    phishing_index = list(model.classes_).index(1)

    if isinstance(shap_values, list):

        values = np.asarray(
            shap_values[phishing_index]
        )[0]

    else:

        values = np.asarray(shap_values)

        if values.ndim == 3:
            values = values[0, :, phishing_index]

        elif values.ndim == 2:
            values = values[0]

        else:
            raise ValueError(
                f"Unsupported SHAP shape: {values.shape}"
            )

    expected = np.asarray(explainer.expected_value)

    if expected.ndim == 0 or expected.size == 1:
        base_value = float(expected.ravel()[0])
    else:
        base_value = float(
            expected.ravel()[phishing_index]
        )

    return np.asarray(values).ravel(), base_value


# ============================================================
# 8. SHAP EXPLANATION
#    Feature names and numerical SHAP values only.
# ============================================================

def display_shap_explanation(
    model,
    X_dense,
    word_vectorizer,
    char_vectorizer,
    feature_columns,
    raw_numeric_df,
    top_k=10
):

    word_tokens = list(
        word_vectorizer.get_feature_names_out()
    )

    char_tokens = list(
        char_vectorizer.get_feature_names_out()
    )

    word_count = len(word_tokens)
    char_count = len(char_tokens)

    numeric_offset = word_count + char_count

    all_names = (
        [f"word_tfidf: {word}" for word in word_tokens]
        + [f"char_tfidf: {char}" for char in char_tokens]
        + [f"feature: {col}" for col in feature_columns]
    )

    if X_dense.shape[1] != len(all_names):
        raise ValueError("SHAP feature-name mismatch.")

    print("\nPreparing SHAP explanation...")

    explainer = shap.TreeExplainer(model)

    shap_values, base_value = get_phishing_class_shap_values(
        explainer,
        X_dense,
        model
    )

    if len(shap_values) != len(all_names):
        raise ValueError("SHAP output feature count mismatch.")

    all_rows = []

    for index, impact in enumerate(shap_values):

        impact = float(impact)

        if abs(impact) < 1e-6:
            continue

        if index < word_count:

            value = float(X_dense[0, index])

            if value <= 1e-12:
                continue

            raw_name = word_tokens[index]
            feature_name = f"word_tfidf: {raw_name}"

        elif index < numeric_offset:

            value = float(X_dense[0, index])

            if value <= 1e-12:
                continue

            char_index = index - word_count
            raw_name = char_tokens[char_index]
            feature_name = f"char_tfidf: {raw_name}"

        else:

            numeric_index = index - numeric_offset
            raw_name = feature_columns[numeric_index]

            value = float(
                raw_numeric_df[raw_name].iloc[0]
            )

            feature_name = raw_name

        all_rows.append({
            "feature": feature_name,
            "raw_name": raw_name,
            "value": value,
            "shap_value": impact,
            "abs_shap": abs(impact)
        })

    all_rows.sort(
        key=lambda row: row["abs_shap"],
        reverse=True
    )

    # Structured factors for the Agentic AI orchestrator.
    explanation_factors = []

    for item in all_rows[:top_k]:

        explanation_factors.append({
            "feature": item["feature"],
            "value": round(float(item["value"]), 6),
            "shap_value": round(item["shap_value"], 6),
            "direction": (
                "PHISHING"
                if item["shap_value"] > 0
                else "LEGITIMATE"
            )
        })

    print("\nSHAP FACTORS")
    print("-" * 75)

    print(
        f"{'Feature':<48} | {'SHAP Value':<12} | Direction"
    )

    for item in explanation_factors:

        print(
            f"{item['feature'][:48]:<48} | "
            f"{item['shap_value']:+11.4f} | "
            f"{item['direction']}"
        )

    print("-" * 75)

    return explanation_factors


# ============================================================
# 9. SMS PREDICTION
# ============================================================

def predict(sms_text: str, artifacts: dict = None) -> dict:

    if sms_text is None or not str(sms_text).strip():
        raise ValueError("SMS input cannot be empty.")

    if artifacts is None:
        artifacts = load_saved_artifacts()

    model = artifacts["model"]
    word_vectorizer = artifacts["word_vectorizer"]
    char_vectorizer = artifacts["char_vectorizer"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts["feature_columns"]

    cleaned_text = clean_sms_text(sms_text)

    # Numerical feature extraction.
    numerical_features = extract_sms_features(
        sms_text,
        feature_columns
    )

    print(
        "Numerical features extracted:",
        numerical_features.shape
    )

    # TF-IDF transformations.
    word_vector = word_vectorizer.transform(
        [cleaned_text]
    )

    char_vector = char_vectorizer.transform(
        [cleaned_text]
    )

    # Numerical feature scaling.
    numeric_scaled = scaler.transform(
        numerical_features
    )

    # Combine all three feature groups.
    X_sparse = hstack(
        [
            word_vector,
            char_vector,
            csr_matrix(numeric_scaled)
        ],
        format="csr"
    )

    expected_features = getattr(
        model,
        "n_features_in_",
        X_sparse.shape[1]
    )

    if X_sparse.shape[1] != expected_features:
        raise ValueError(
            f"Model expects {expected_features} features, "
            f"but received {X_sparse.shape[1]}."
        )

    # Model prediction.
    pred_class = int(model.predict(X_sparse)[0])

    probabilities = model.predict_proba(X_sparse)[0]

    classes = list(model.classes_)

    legitimate_probability = (
        float(probabilities[classes.index(0)]) * 100
    )

    phishing_probability = (
        float(probabilities[classes.index(1)]) * 100
    )

    label = (
        "PHISHING" if pred_class == 1
        else "LEGITIMATE"
    )

    confidence = (
        phishing_probability
        if pred_class == 1
        else legitimate_probability
    )

    risk_level = calculate_risk_level(
        phishing_probability
    )

    # SHAP explanation.
    X_dense = X_sparse.toarray()

    explanation_factors = display_shap_explanation(
        model=model,
        X_dense=X_dense,
        word_vectorizer=word_vectorizer,
        char_vectorizer=char_vectorizer,
        feature_columns=feature_columns,
        raw_numeric_df=numerical_features,
        top_k=10
    )

    # Standardized result for application and Agentic AI.
    result = {
        "modality": "SMS",

        "prediction": label,
        "class_id": pred_class,
        "confidence": round(confidence, 2),

        "risk_level": risk_level,
        "risk_score": round(phishing_probability, 2),

        "legitimate_probability": round(
            legitimate_probability, 2
        ),

        "phishing_probability": round(
            phishing_probability, 2
        ),

        "model": BEST_MODEL_NAME,

        "explanation_factors": explanation_factors,

        "sms": str(sms_text),
        "cleaned_sms": cleaned_text
    }

    print("\n" + "=" * 75)
    print("SMS PHISHING DETECTION RESULT")
    print("=" * 75)

    print("Prediction :", result["prediction"])
    print("Confidence :", f'{result["confidence"]:.2f}%')
    print("Risk Level :", result["risk_level"])
    print("Risk Score :", f'{result["risk_score"]:.2f}%')

    print("=" * 75)

    return result


# ============================================================
# 10. AGENTIC AI INTEGRATION INTERFACE
# ============================================================

def analyze_sms(sms_text: str, artifacts: dict = None) -> dict:

    result = predict(
        sms_text,
        artifacts=artifacts
    )

    return result


# ============================================================
# 11. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 80)
    print("SMS PHISHING CLASSIFIER")
    print("XGBoost + SHAP + AGENTIC AI READY")
    print("=" * 80)

    try:

        saved_artifacts = load_saved_artifacts()

        while True:

            sms_input = input(
                "\nEnter SMS (or type 'exit' to quit): "
            ).strip()

            if sms_input.lower() in {"exit", "quit", "q"}:

                print("Exiting SMS classifier.")
                break

            if not sms_input:

                print("Please enter a valid SMS.")
                continue

            try:

                result = analyze_sms(
                    sms_input,
                    artifacts=saved_artifacts
                )

            except Exception as error:

                print("\nSMS ANALYSIS FAILED")
                print(type(error).__name__, ":", error)

    except Exception as error:

        print("\nFAILED TO LOAD SMS MODEL")
        print(type(error).__name__, ":", error)
