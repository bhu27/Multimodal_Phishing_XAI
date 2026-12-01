import os
import re
import string
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
import shap

warnings.filterwarnings("ignore")

MODEL_PATH = "SMS_Phishing_Models.pkl"
DATASET_PATH = "ExAIS_SMS_feature_extracted_balanced_48cols.csv"
BEST_MODEL_NAME = "XGBoost"

DEFAULT_FEATURE_COLUMNS = [
    "message_length", "word_count", "avg_word_length", "unique_word_ratio",
    "digit_count", "digit_ratio", "uppercase_count", "uppercase_ratio",
    "special_char_count", "special_char_ratio", "space_count",
    "exclamation_count", "question_count", "currency_symbol_count",
    "percent_count", "has_all_caps_word", "repeated_punctuation_count",
    "repeated_character_count", "leet_obfuscation_count", "url_count",
    "has_url", "url_char_count", "avg_url_length", "shortened_url_count",
    "suspicious_tld_count", "ip_address_count", "has_ip_address",
    "email_count", "has_email", "phone_count", "has_phone",
    "urgent_keyword_count", "financial_keyword_count",
    "credential_keyword_count", "action_keyword_count",
    "reward_keyword_count", "delivery_keyword_count",
    "suspicious_keyword_count", "has_urgent_language",
    "has_financial_language", "has_credential_language",
    "has_action_language", "has_reward_language", "url_field_yes",
    "email_field_yes", "phone_field_yes",
]

HUMAN_FEATURE_LABELS = {
    "message_length": "overall message length",
    "word_count": "total word count",
    "avg_word_length": "average word length",
    "unique_word_ratio": "vocabulary variety (unique words ratio)",
    "digit_count": "number of digits in the message",
    "digit_ratio": "proportion of digits in the message",
    "uppercase_count": "count of capital letters",
    "uppercase_ratio": "proportion of capital letters",
    "special_char_count": "count of punctuation/special characters",
    "special_char_ratio": "proportion of special characters",
    "space_count": "number of spaces",
    "exclamation_count": "number of exclamation marks (!)",
    "question_count": "number of question marks (?)",
    "currency_symbol_count": "currency symbols (such as $, £, €, ₹)",
    "percent_count": "percent signs (%)",
    "has_all_caps_word": "ALL-CAPS words (e.g., URGENT, FREE)",
    "repeated_punctuation_count": "repeated punctuation marks (e.g., !! or ??)",
    "repeated_character_count": "repeated characters in a row",
    "leet_obfuscation_count": "number/symbol substitutions (leetspeak)",
    "url_count": "number of web links in the message",
    "has_url": "presence of a web link",
    "url_char_count": "total length of web links",
    "avg_url_length": "average length of web links",
    "shortened_url_count": "shortened links (such as bit.ly or tinyurl)",
    "suspicious_tld_count": "high-risk link domains (such as .xyz, .top, .click, .info)",
    "ip_address_count": "raw IP addresses in links/text",
    "has_ip_address": "use of a raw IP address instead of a domain name",
    "email_count": "email addresses in the message",
    "has_email": "presence of an email address",
    "phone_count": "phone numbers in the message",
    "has_phone": "presence of a phone number",
    "urgent_keyword_count": "urgency words (such as urgent, immediately, today, suspended, blocked)",
    "financial_keyword_count": "money/account words (such as bank, account, payment, refund, prize)",
    "credential_keyword_count": "login/security words (such as otp, password, pin, verify)",
    "action_keyword_count": "call-to-action words (such as click, call, reply, confirm, open)",
    "reward_keyword_count": "reward/offer words (such as free, winner, claim, gift, bonus)",
    "delivery_keyword_count": "delivery/order words (such as delivery, parcel, package, shipment, order)",
    "suspicious_keyword_count": "overall count of common phishing/spam trigger words",
    "has_urgent_language": "urgent or threatening pressure language",
    "has_financial_language": "banking, payment, or financial wording",
    "has_credential_language": "requests to verify codes, OTPs, PINs, or passwords",
    "has_action_language": "instructions prompting immediate action (like clicking a link)",
    "has_reward_language": "freebies, prizes, or claim-reward wording",
    "url_field_yes": "inclusion of a link/URL field",
    "email_field_yes": "inclusion of an email address",
    "phone_field_yes": "inclusion of a phone number",
}


def clean_sms_text(message: str) -> str:
    if message is None:
        return ""
    return str(message).lower().strip()


def extract_sms_features(message: str, feature_columns: list = None) -> pd.DataFrame:
    cols = feature_columns if feature_columns is not None else DEFAULT_FEATURE_COLUMNS
    text = str(message)
    lower = text.lower()
    words = text.split()
    urls = re.findall(r"https?://\S+|www\.\S+", lower)

    urgent_words = [
        "urgent", "immediately", "now", "today", "limited",
        "expire", "deadline", "suspended", "blocked"
    ]
    financial_words = [
        "bank", "account", "payment", "money", "cash",
        "refund", "credit", "debit", "prize", "win", "reward"
    ]
    credential_words = [
        "password", "otp", "pin", "verify", "verification",
        "login", "credentials", "identity"
    ]
    action_words = [
        "click", "call", "reply", "submit", "update",
        "confirm", "visit", "open"
    ]
    reward_words = [
        "free", "won", "winner", "gift", "claim", "bonus"
    ]
    delivery_words = [
        "delivery", "parcel", "package", "shipment", "order"
    ]
    suspicious_words = [
        "urgent", "verify", "account", "password", "otp",
        "click", "free", "winner", "claim", "suspended",
        "blocked", "prize", "bank", "refund"
    ]

    def count_words(word_list):
        return sum(lower.count(word) for word in word_list)

    url_lengths = [len(url) for url in urls]
    has_email_match = bool(re.search(r"\b[\w.-]+@[\w.-]+\.\w+\b", lower))
    has_phone_match = bool(re.search(r"\b\d{7,}\b", text))
    has_ip_match = bool(re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", lower))

    features = {
        "message_length": len(text),
        "word_count": len(words),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "unique_word_ratio": len(set(words)) / len(words) if words else 0.0,
        "digit_count": sum(c.isdigit() for c in text),
        "digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
        "uppercase_count": sum(c.isupper() for c in text),
        "uppercase_ratio": sum(c.isupper() for c in text) / max(len(text), 1),
        "special_char_count": sum(c in string.punctuation for c in text),
        "special_char_ratio": sum(c in string.punctuation for c in text) / max(len(text), 1),
        "space_count": text.count(" "),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "currency_symbol_count": sum(c in "₹$£€" for c in text),
        "percent_count": text.count("%"),
        "has_all_caps_word": int(any(w.isupper() and len(w) > 1 for w in words)),
        "repeated_punctuation_count": len(re.findall(r"([!?.,])\1+", text)),
        "repeated_character_count": len(re.findall(r"(.)\1{2,}", lower)),
        "leet_obfuscation_count": sum(lower.count(x) for x in ["0", "1", "3", "4", "5", "@"]),
        "url_count": len(urls),
        "has_url": int(len(urls) > 0),
        "url_char_count": sum(url_lengths),
        "avg_url_length": float(np.mean(url_lengths)) if url_lengths else 0.0,
        "shortened_url_count": sum(x in lower for x in ["bit.ly", "tinyurl", "t.co", "goo.gl"]),
        "suspicious_tld_count": sum(lower.count(x) for x in [".xyz", ".top", ".click", ".info"]),
        "ip_address_count": len(re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", lower)),
        "has_ip_address": int(has_ip_match),
        "email_count": len(re.findall(r"\b[\w.-]+@[\w.-]+\.\w+\b", lower)),
        "has_email": int(has_email_match),
        "phone_count": len(re.findall(r"\b\d{7,}\b", text)),
        "has_phone": int(has_phone_match),
        "urgent_keyword_count": count_words(urgent_words),
        "financial_keyword_count": count_words(financial_words),
        "credential_keyword_count": count_words(credential_words),
        "action_keyword_count": count_words(action_words),
        "reward_keyword_count": count_words(reward_words),
        "delivery_keyword_count": count_words(delivery_words),
        "suspicious_keyword_count": count_words(suspicious_words),
        "has_urgent_language": int(count_words(urgent_words) > 0),
        "has_financial_language": int(count_words(financial_words) > 0),
        "has_credential_language": int(count_words(credential_words) > 0),
        "has_action_language": int(count_words(action_words) > 0),
        "has_reward_language": int(count_words(reward_words) > 0),
        "url_field_yes": int(len(urls) > 0),
        "email_field_yes": int(has_email_match),
        "phone_field_yes": int(has_phone_match),
    }

    return pd.DataFrame([features])[cols].astype(float)


def load_saved_artifacts(model_path: str = MODEL_PATH) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Saved model file '{model_path}' not found in {os.getcwd()}.")
    return joblib.load(model_path)


def _describe_single_factor(item: dict) -> str:
    kind = item.get("kind", "")
    raw_name = item.get("raw_name", item["feature"])
    val = item["value"]
    if kind == "numeric":
        desc = HUMAN_FEATURE_LABELS.get(raw_name, raw_name.replace("_", " "))
        return f"{desc} (value: {val})"
    if kind == "word":
        return f"the word/phrase '{raw_name}' (TF-IDF: {val})"
    if kind == "char":
        return f"the character pattern '{raw_name}' (TF-IDF: {val})"
    return f"{item['feature']} (value: {val})"


def build_shap_explanation(label: str, confidence: float, all_rows: list) -> str:
    phishing_cues = [r for r in all_rows if r["shap_value"] > 0]
    legit_cues = [r for r in all_rows if r["shap_value"] < 0]

    lines = [f"The model classified this SMS as {label} with {confidence:.2f}% confidence."]

    if phishing_cues:
        top_p = [_describe_single_factor(r) for r in phishing_cues[:3]]
        lines.append("Signs pushing toward PHISHING: " + "; ".join(top_p) + ".")
    else:
        lines.append("No strong phishing indicators stood out in the message features.")

    if legit_cues:
        top_l = [_describe_single_factor(r) for r in legit_cues[:3]]
        lines.append("Signs pushing toward LEGITIMATE: " + "; ".join(top_l) + ".")
    else:
        lines.append("No strong legitimate-message cues pushed the score down.")

    return " ".join(lines)


def display_shap_explanation(
    model,
    X_dense: np.ndarray,
    word_vectorizer,
    char_vectorizer,
    feature_columns: list,
    raw_numeric_df: pd.DataFrame,
    label: str,
    confidence: float,
    top_k: int = 10,
) -> str:
    word_tokens = list(word_vectorizer.get_feature_names_out())
    char_tokens = list(char_vectorizer.get_feature_names_out())
    word_names = [f"word_tfidf: '{w}'" for w in word_tokens]
    char_names = [f"char_tfidf: '{c}'" for c in char_tokens]
    num_names = [f"feature: {col}" for col in feature_columns]
    all_names = word_names + char_names + num_names

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_dense)

    if isinstance(shap_values, list):
        sv = np.array(shap_values[1])[0]
    else:
        sv = np.array(shap_values)
        sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]

    base_val = explainer.expected_value
    base_val = float(np.ravel(base_val)[-1]) if isinstance(base_val, (list, np.ndarray)) else float(base_val)

    num_offset = len(word_names) + len(char_names)
    word_offset = len(word_names)
    all_rows = []

    for idx, impact in enumerate(sv):
        if abs(impact) < 1e-6:
            continue
        if idx >= num_offset:
            col_name = feature_columns[idx - num_offset]
            raw_val = float(raw_numeric_df[col_name].iloc[0])
            val_str = f"{raw_val:.2f}" if not raw_val.is_integer() else f"{int(raw_val)}"
            kind = "numeric"
            raw_name = col_name
        elif idx >= word_offset:
            tfidf_val = float(X_dense[0, idx])
            val_str = f"{tfidf_val:.3f}"
            kind = "char"
            raw_name = char_tokens[idx - word_offset]
        else:
            tfidf_val = float(X_dense[0, idx])
            val_str = f"{tfidf_val:.3f}"
            kind = "word"
            raw_name = word_tokens[idx]

        all_rows.append({
            "feature": all_names[idx],
            "value": val_str,
            "shap_value": float(impact),
            "abs_shap": abs(float(impact)),
            "kind": kind,
            "raw_name": raw_name,
        })

    all_rows.sort(key=lambda r: r["abs_shap"], reverse=True)

    shap_summary = build_shap_explanation(label, confidence, all_rows)

    print("\nSHAP EXPLANATION")
    print("-" * 78)
    print(shap_summary)
    print("-" * 78)
    print(f"Base Value (log-odds) : {base_val:+.4f}")
    print(f"Output Margin         : {base_val + float(np.sum(sv)):+.4f}")
    print(f"{'Feature':<38} | {'Value':<8} | {'SHAP Impact':<12} | Direction")
    print("-" * 78)
    for item in all_rows[:top_k]:
        direction = "-> PHISHING (+)" if item["shap_value"] > 0 else "-> LEGITIMATE (-)"
        print(f"{item['feature'][:38]:<38} | {item['value']:<8} | {item['shap_value']:+11.4f} | {direction}")
    print("-" * 78)

    return shap_summary


def predict(sms_text: str, artifacts: dict = None) -> dict:
    if artifacts is None:
        artifacts = load_saved_artifacts(MODEL_PATH)

    models = artifacts["models"]
    model = models[BEST_MODEL_NAME]
    word_vectorizer = artifacts["word_vectorizer"]
    char_vectorizer = artifacts["char_vectorizer"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts.get("feature_columns", DEFAULT_FEATURE_COLUMNS)

    cleaned_text = clean_sms_text(sms_text)
    if not cleaned_text:
        raise ValueError("SMS input is empty. Please provide a valid SMS message.")

    numeric_df = extract_sms_features(sms_text, feature_columns)
    word_vec = word_vectorizer.transform([cleaned_text])
    char_vec = char_vectorizer.transform([cleaned_text])
    numeric_scaled = scaler.transform(numeric_df)

    X_sparse = hstack([word_vec, char_vec, csr_matrix(numeric_scaled)]).tocsr()
    X_dense = X_sparse.toarray()

    pred_class = int(model.predict(X_sparse)[0])
    probs = model.predict_proba(X_sparse)[0]
    legit_prob = float(probs[0]) * 100.0
    phishing_prob = float(probs[1]) * 100.0
    label = "PHISHING" if pred_class == 1 else "LEGITIMATE"
    confidence = phishing_prob if pred_class == 1 else legit_prob

    print("\n" + "=" * 78)
    print(f"PREDICTION RESULT (Model: {BEST_MODEL_NAME})")
    print("=" * 78)
    print(f"Input SMS   : {sms_text}")
    print(f"Cleaned SMS : {cleaned_text}")
    print(f"Prediction  : {label}")
    print(f"Confidence  : {confidence:.2f}% (Legitimate: {legit_prob:.2f}% | Phishing: {phishing_prob:.2f}%)")
    print("=" * 78)

    explanation = display_shap_explanation(
        model=model,
        X_dense=X_dense,
        word_vectorizer=word_vectorizer,
        char_vectorizer=char_vectorizer,
        feature_columns=feature_columns,
        raw_numeric_df=numeric_df,
        label=label,
        confidence=confidence,
        top_k=10,
    )

    return {
        "sms": sms_text,
        "cleaned_sms": cleaned_text,
        "prediction": label,
        "class_id": pred_class,
        "confidence": round(confidence, 2),
        "legitimate_probability": round(legit_prob, 2),
        "phishing_probability": round(phishing_prob, 2),
        "model": BEST_MODEL_NAME,
        "explanation": explanation,
    }


if __name__ == "__main__":
    print("=" * 78)
    print("SMS PHISHING CLASSIFIER (XGBOOST + SHAP EXPLANATION)")
    print("=" * 78)
    artifacts = load_saved_artifacts(MODEL_PATH)
    while True:
        sms_input = input("\nEnter SMS message (or type 'exit' to quit): ").strip()
        if sms_input.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break
        if not sms_input:
            print("Please enter a non-empty SMS message.")
            continue
        predict(sms_input, artifacts=artifacts)
