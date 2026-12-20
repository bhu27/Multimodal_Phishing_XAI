
"""
Email Phishing Detection Branch
SHAP explanations display feature names and numerical contributions only.
"""

from pathlib import Path
import re
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.exceptions import InconsistentVersionWarning


# ---------------------------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

PROCESSED_EMAIL_DIR = PROJECT_ROOT / "email_dataset" / "processed"
CLEANED_DATA_PATH = PROCESSED_EMAIL_DIR / "email_cleaned.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "email"

MODEL_FILES = [
    "best_email_model.pkl",
    "random_forest_final.joblib",
    "xgboost_final.joblib",
    "tfidf_vectorizer_final.joblib",
    "numerical_scaler_final.joblib",
    "numerical_feature_names_final.joblib",
]

LABEL_NAMES = {
    0: "Legitimate",
    1: "Spam / Malicious",
}

SHAP_THRESHOLD = 0.01

warnings.filterwarnings(
    "ignore",
    category=InconsistentVersionWarning
)


# ---------------------------------------------------------------------
# 2. KEYWORD LISTS
# ---------------------------------------------------------------------

urgency_words = [
    "urgent", "immediately", "now", "hurry",
    "expires", "limited time", "act now"
]

threat_words = [
    "suspended", "blocked", "terminated",
    "locked", "deactivated", "unauthorized"
]

financial_words = [
    "bank", "payment", "account", "invoice",
    "refund", "credit card", "transaction", "money"
]


# ---------------------------------------------------------------------
# 3. LOAD MODELS
# ---------------------------------------------------------------------

lr_model = None
rf_model = None
xgb_model = None

tfidf_vectorizer = None
scaler = None
numerical_feature_names = None

_shap_explainer = None


def load_email_models(force_reload=False):

    global lr_model, rf_model, xgb_model
    global tfidf_vectorizer, scaler, numerical_feature_names

    if (
        not force_reload
        and lr_model is not None
        and rf_model is not None
        and xgb_model is not None
        and tfidf_vectorizer is not None
        and scaler is not None
        and numerical_feature_names is not None
    ):
        return

    missing_files = [
        filename for filename in MODEL_FILES
        if not (MODEL_DIR / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing email model files:\n"
            + "\n".join(missing_files)
        )

    lr_model = joblib.load(
        MODEL_DIR / "best_email_model.pkl"
    )

    rf_model = joblib.load(
        MODEL_DIR / "random_forest_final.joblib"
    )

    xgb_model = joblib.load(
        MODEL_DIR / "xgboost_final.joblib"
    )

    tfidf_vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer_final.joblib"
    )

    scaler = joblib.load(
        MODEL_DIR / "numerical_scaler_final.joblib"
    )

    numerical_feature_names = joblib.load(
        MODEL_DIR / "numerical_feature_names_final.joblib"
    )

    print("All email models and preprocessing components loaded.")


# ---------------------------------------------------------------------
# 4. NUMERICAL FEATURE EXTRACTION
# ---------------------------------------------------------------------

def extract_numerical_features(text):

    if not isinstance(text, str):
        text = ""

    text = text.lower()

    return {
        "text_length": len(text),
        "word_count": len(text.split()),

        "url_count": len(
            re.findall(r"https?://\S+|www\.\S+", text)
        ),

        "urgency_count": sum(
            len(
                re.findall(
                    r"\b" + re.escape(word) + r"\b",
                    text
                )
            )
            for word in urgency_words
        ),

        "threat_count": sum(
            len(
                re.findall(
                    r"\b" + re.escape(word) + r"\b",
                    text
                )
            )
            for word in threat_words
        ),

        "financial_count": sum(
            len(
                re.findall(
                    r"\b" + re.escape(word) + r"\b",
                    text
                )
            )
            for word in financial_words
        ),
    }


# ---------------------------------------------------------------------
# 5. EMAIL PREPROCESSING
# ---------------------------------------------------------------------

def normalize_email(text):

    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    return text


def preprocess_email(email_text=None, subject=None, body=None):

    load_email_models()

    if subject is not None or body is not None:

        subject = "" if subject is None else str(subject)
        body = "" if body is None else str(body)

        email_text = (subject + " " + body).strip()

    else:

        email_text = (
            "" if email_text is None
            else str(email_text).strip()
        )

    if not email_text:
        raise ValueError("Please provide email text.")

    custom_num_df = pd.DataFrame(
        [extract_numerical_features(email_text)],
        columns=numerical_feature_names
    )

    custom_num_scaled = scaler.transform(custom_num_df)

    custom_tfidf = tfidf_vectorizer.transform(
        [email_text]
    )

    X_custom = hstack(
        [
            custom_tfidf,
            csr_matrix(custom_num_scaled)
        ],
        format="csr"
    )

    expected_features = (
        len(tfidf_vectorizer.get_feature_names_out())
        + len(numerical_feature_names)
    )

    if X_custom.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch: expected {expected_features}, "
            f"got {X_custom.shape[1]}"
        )

    return X_custom


# ---------------------------------------------------------------------
# 6. PREDICTION USING ALL THREE MODELS
# ---------------------------------------------------------------------

def predict_email(email_text=None, subject=None, body=None):

    load_email_models()

    X_custom = preprocess_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    models = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
    }

    results = {}

    for model_name, model in models.items():

        prediction = int(model.predict(X_custom)[0])

        probabilities = model.predict_proba(X_custom)[0]
        classes = list(model.classes_)

        legitimate_probability = float(
            probabilities[classes.index(0)] * 100
        )

        malicious_probability = float(
            probabilities[classes.index(1)] * 100
        )

        results[model_name] = {
            "prediction": prediction,
            "predicted_label": LABEL_NAMES[prediction],
            "legitimate_probability": legitimate_probability,
            "malicious_probability": malicious_probability,
        }

    return results


# ---------------------------------------------------------------------
# 7. CREATE SHAP EXPLAINER
# ---------------------------------------------------------------------

def get_shap_explainer():

    global _shap_explainer

    load_email_models()

    if _shap_explainer is not None:
        return _shap_explainer

    print("\nPreparing SHAP background data...")

    try:
        import shap
        from sklearn.model_selection import train_test_split

    except ImportError as exc:
        raise ImportError(
            "Install SHAP using: pip install shap"
        ) from exc

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {CLEANED_DATA_PATH}"
        )

    training_df = pd.read_csv(CLEANED_DATA_PATH)

    training_df = training_df.drop_duplicates(
        subset=["email_text"]
    ).reset_index(drop=True)

    X = training_df["email_text"].fillna("")
    y = training_df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    background_indices = []

    for label in [0, 1]:

        class_indices = y_train[y_train == label].index[:100]

        background_indices.extend(class_indices)

    background_texts = X.loc[background_indices]

    print("Transforming background emails...")

    background_numerical = pd.DataFrame(
        [
            extract_numerical_features(text)
            for text in background_texts
        ],
        columns=numerical_feature_names
    )

    background_num_scaled = scaler.transform(
        background_numerical
    )

    background_tfidf = tfidf_vectorizer.transform(
        background_texts
    )

    background_data = hstack(
        [
            background_tfidf,
            csr_matrix(background_num_scaled)
        ],
        format="csr"
    )

    print("Creating SHAP explainer...")

    _shap_explainer = shap.LinearExplainer(
        lr_model,
        background_data
    )

    print("SHAP explainer ready.")

    return _shap_explainer


# ---------------------------------------------------------------------
# 8. SHAP EXPLANATION
#    Displays feature names and SHAP values only.
# ---------------------------------------------------------------------

def explain_email(email_text=None, subject=None, body=None):

    load_email_models()

    X_custom = preprocess_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    explainer = get_shap_explainer()

    shap_values = np.asarray(
        explainer.shap_values(X_custom)
    ).reshape(-1)

    feature_names = (
        tfidf_vectorizer.get_feature_names_out().tolist()
        + list(numerical_feature_names)
    )

    if len(shap_values) != len(feature_names):
        raise ValueError(
            "SHAP value count does not match feature names."
        )

    prediction = int(lr_model.predict(X_custom)[0])

    probabilities = lr_model.predict_proba(X_custom)[0]
    classes = list(lr_model.classes_)

    legitimate_probability = float(
        probabilities[classes.index(0)] * 100
    )

    malicious_probability = float(
        probabilities[classes.index(1)] * 100
    )

    feature_contributions = [
        (feature_names[i], float(shap_values[i]))
        for i in range(len(feature_names))
        if abs(float(shap_values[i])) >= SHAP_THRESHOLD
    ]

    # Positive values support phishing (class 1).
    # Negative values support legitimate (class 0).

    if prediction == 1:

        predicted_class = "Spam / Malicious"

        supporting = [
            item for item in feature_contributions
            if item[1] > 0
        ]

        opposing = [
            item for item in feature_contributions
            if item[1] < 0
        ]

    else:

        predicted_class = "Legitimate"

        supporting = [
            item for item in feature_contributions
            if item[1] < 0
        ]

        opposing = [
            item for item in feature_contributions
            if item[1] > 0
        ]

    supporting.sort(
        key=lambda item: abs(item[1]),
        reverse=True
    )

    opposing.sort(
        key=lambda item: abs(item[1]),
        reverse=True
    )

    # Only feature names and SHAP values are returned.
    supporting_features = [
        {
            "feature": feature,
            "shap_contribution": value
        }
        for feature, value in supporting[:5]
    ]

    opposing_features = [
        {
            "feature": feature,
            "shap_contribution": value
        }
        for feature, value in opposing[:3]
    ]

    return {
        "model": "Logistic Regression",
        "prediction": prediction,
        "predicted_label": predicted_class,

        "legitimate_probability": legitimate_probability,
        "malicious_probability": malicious_probability,

        "supporting_features": supporting_features,
        "opposing_features": opposing_features,

        "shap_threshold": SHAP_THRESHOLD,
    }


# ---------------------------------------------------------------------
# 9. COMPLETE EMAIL ANALYSIS
# ---------------------------------------------------------------------

def analyze_email(email_text=None, subject=None, body=None):

    if subject is not None or body is not None:

        subject_text = "" if subject is None else str(subject)
        body_text = "" if body is None else str(body)

        original_email = (
            subject_text + " " + body_text
        ).strip()

    else:

        original_email = (
            "" if email_text is None
            else str(email_text).strip()
        )

    if not original_email:
        raise ValueError("Please provide email text.")

    # Predictions from all three models.
    model_results = predict_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    # SHAP explanation using Logistic Regression.
    shap_result = explain_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    prediction_class = int(shap_result["prediction"])

    prediction = (
        "PHISHING" if prediction_class == 1
        else "LEGITIMATE"
    )

    legitimate_probability = float(
        shap_result["legitimate_probability"]
    )

    phishing_probability = float(
        shap_result["malicious_probability"]
    )

    confidence = max(
        legitimate_probability,
        phishing_probability
    )

    if phishing_probability >= 70:
        risk_level = "HIGH"

    elif phishing_probability >= 50:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    # Standardized SHAP factors for integration.
    explanation_factors = []

    for item in shap_result["supporting_features"]:

        explanation_factors.append({
            "feature": str(item["feature"]),
            "direction": prediction,
            "shap_value": float(item["shap_contribution"]),
            "contribution_type": "SUPPORTING"
        })

    for item in shap_result["opposing_features"]:

        explanation_factors.append({
            "feature": str(item["feature"]),
            "direction": (
                "LEGITIMATE" if prediction == "PHISHING"
                else "PHISHING"
            ),
            "shap_value": float(item["shap_contribution"]),
            "contribution_type": "OPPOSING"
        })

    return {
        "modality": "EMAIL",

        "prediction": prediction,
        "class_id": prediction_class,
        "confidence": round(confidence, 2),

        "risk_level": risk_level,
        "risk_score": round(phishing_probability, 2),

        "legitimate_probability": round(
            legitimate_probability, 2
        ),

        "phishing_probability": round(
            phishing_probability, 2
        ),

        "model": str(shap_result["model"]),

        "model_comparison": model_results,

        # Feature names and numerical SHAP values only.
        "explanation_factors": explanation_factors,

        "email": original_email
    }


# ---------------------------------------------------------------------
# 10. DISPLAY RESULTS
# ---------------------------------------------------------------------

def display_email_results(results):

    print("\n========== EMAIL MODEL COMPARISON ==========")

    for model_name, result in results["model_comparison"].items():

        print(f"\n{model_name}")
        print("Prediction:", result["predicted_label"])

        print(
            f"Legitimate Probability: "
            f"{result['legitimate_probability']:.2f}%"
        )

        print(
            f"Malicious Probability: "
            f"{result['malicious_probability']:.2f}%"
        )

    print("\n========== EMAIL SHAP ANALYSIS ==========")

    print("Prediction:", results["prediction"])

    print(
        f"Phishing Probability: "
        f"{results['phishing_probability']:.2f}%"
    )

    print("\nImportant Factors:")

    if results["explanation_factors"]:

        for index, item in enumerate(
            results["explanation_factors"], 1
        ):

            print(
                f"{index}. {item['feature']:<30} "
                f"{item['shap_value']:+.4f} "
                f"({item['contribution_type']})"
            )

    else:

        print("No features crossed the SHAP threshold.")

    print("\n==========================================")


# ---------------------------------------------------------------------
# 11. STANDALONE TEST
# ---------------------------------------------------------------------

if __name__ == "__main__":

    print("\nEMAIL PHISHING DETECTION SYSTEM")
    print("--------------------------------")

    print("\nPaste your complete email below.")
    print("Type END on a separate line when finished.\n")

    email_lines = []

    while True:

        try:

            line = input()

            if line.strip().upper() == "END":
                break

            email_lines.append(line)

        except EOFError:
            break

    email_text = "\n".join(email_lines).strip()

    print("\nEmail input length:", len(email_text))

    if not email_text:

        print("ERROR: No email provided.")

    else:

        try:

            results = analyze_email(email_text=email_text)

            display_email_results(results)

        except Exception as error:

            print("\nEMAIL ANALYSIS FAILED:")
            print(type(error).__name__, ":", error)

            raise
