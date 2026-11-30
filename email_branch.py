
"""
Email Phishing Detection Branch
--------------------------------
Loads the trained email models, extracts features,
predicts email categories, and generates SHAP explanations.
"""

from pathlib import Path
import re
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.exceptions import InconsistentVersionWarning


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

warnings.filterwarnings(
    "ignore",
    category=InconsistentVersionWarning
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FILES = [
    "logistic_regression_final.joblib",
    "random_forest_final.joblib",
    "xgboost_final.joblib",
    "tfidf_vectorizer_final.joblib",
    "numerical_scaler_final.joblib",
    "numerical_feature_names_final.joblib"
]

MODEL_DIR_CANDIDATES = [
    PROJECT_ROOT / "email_dataset" / "processed" / "email" / "models",
    PROJECT_ROOT / "email_dataset" / "processed" / "email" / "models",
    PROJECT_ROOT / "models" / "email"
]

CLEANED_DATA_CANDIDATES = [
    PROJECT_ROOT / "email_dataset" / "processed" / "email" / "email_cleaned.csv",
    PROJECT_ROOT / "email_dataset" / "processed" / "email" / "email_cleaned.csv"
]

MODEL_DIR = None

models = {}
tfidf_vectorizer = None
scaler = None
numerical_feature_names = None

_shap_explainer = None


# --------------------------------------------------
# 2. FIND THE SAVED MODEL FILES
# --------------------------------------------------

def find_model_directory():

    for folder in MODEL_DIR_CANDIDATES:

        if all((folder / file).exists() for file in MODEL_FILES):
            return folder

    raise FileNotFoundError(
        "Could not find all six saved model files.\n"
        "Checked these locations:\n"
        + "\n".join(str(p) for p in MODEL_DIR_CANDIDATES)
    )


# --------------------------------------------------
# 3. LOAD TRAINED MODELS AND PREPROCESSORS
# --------------------------------------------------

def load_email_models():

    global MODEL_DIR
    global models
    global tfidf_vectorizer
    global scaler
    global numerical_feature_names

    if models:
        return models

    MODEL_DIR = find_model_directory()

    models = {
        "Logistic Regression": joblib.load(
            MODEL_DIR / "logistic_regression_final.joblib"
        ),
        "Random Forest": joblib.load(
            MODEL_DIR / "random_forest_final.joblib"
        ),
        "XGBoost": joblib.load(
            MODEL_DIR / "xgboost_final.joblib"
        )
    }

    tfidf_vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer_final.joblib"
    )

    scaler = joblib.load(
        MODEL_DIR / "numerical_scaler_final.joblib"
    )

    numerical_feature_names = joblib.load(
        MODEL_DIR / "numerical_feature_names_final.joblib"
    )

    print("Email models loaded successfully!")

    return models


# --------------------------------------------------
# 4. EXTRACT SIX NUMERICAL FEATURES
# --------------------------------------------------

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


def extract_numerical_features(text):

    text = str(text).lower()

    return {
        "text_length": len(text),

        "word_count": len(text.split()),

        "url_count": len(
            re.findall(r"https?://\S+|www\.\S+", text)
        ),

        "urgency_count": sum(
            len(re.findall(r"\b" + re.escape(word) + r"\b", text))
            for word in urgency_words
        ),

        "threat_count": sum(
            len(re.findall(r"\b" + re.escape(word) + r"\b", text))
            for word in threat_words
        ),

        "financial_count": sum(
            len(re.findall(r"\b" + re.escape(word) + r"\b", text))
            for word in financial_words
        )
    }


# --------------------------------------------------
# 5. PREPROCESS EMAIL
# --------------------------------------------------

def preprocess_email(email_text):

    load_email_models()

    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please provide valid email text.")

    numerical_df = pd.DataFrame(
        [extract_numerical_features(email_text)],
        columns=numerical_feature_names
    )

    numerical_scaled = scaler.transform(numerical_df)

    tfidf_features = tfidf_vectorizer.transform(
        [email_text]
    )

    combined_features = hstack(
        [
            tfidf_features,
            csr_matrix(numerical_scaled)
        ],
        format="csr"
    )

    expected_features = len(
        tfidf_vectorizer.get_feature_names_out()
    ) + len(numerical_feature_names)

    if combined_features.shape[1] != expected_features:
        raise ValueError("Email feature dimension mismatch.")

    return combined_features


# --------------------------------------------------
# 6. PREDICT EMAIL USING ALL THREE MODELS
# --------------------------------------------------

def predict_email(email_text):

    load_email_models()

    email_features = preprocess_email(email_text)

    results = {}

    for model_name, model in models.items():

        prediction = int(
            model.predict(email_features)[0]
        )

        probabilities = model.predict_proba(
            email_features
        )[0]

        classes = list(model.classes_)

        legitimate_probability = (
            probabilities[classes.index(0)] * 100
        )

        malicious_probability = (
            probabilities[classes.index(1)] * 100
        )

        results[model_name] = {
            "prediction": prediction,

            "label": (
                "Legitimate"
                if prediction == 0
                else "Spam / Malicious"
            ),

            "legitimate_probability": round(
                float(legitimate_probability), 2
            ),

            "malicious_probability": round(
                float(malicious_probability), 2
            )
        }

    return results


# --------------------------------------------------
# 7. PREPARE SHAP EXPLAINER
# --------------------------------------------------

def get_shap_explainer():

    global _shap_explainer

    if _shap_explainer is not None:
        return _shap_explainer

    load_email_models()

    import shap

    cleaned_file = next(
        (
            path for path in CLEANED_DATA_CANDIDATES
            if path.exists()
        ),
        None
    )

    if cleaned_file is None:
        raise FileNotFoundError(
            "The cleaned training dataset email_cleaned.csv "
            "is needed to create the SHAP background data. "
            "Please check the processed email folder."
        )

    training_df = pd.read_csv(cleaned_file)

    training_df = training_df.drop_duplicates(
        subset=["email_text"]
    ).reset_index(drop=True)

    X = training_df["email_text"].fillna("")
    y = training_df["label"].astype(int)

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Use the first 100 training emails as background data
    background_text = X_train.iloc[:100]

    background_numerical = pd.DataFrame(
        [
            extract_numerical_features(text)
            for text in background_text
        ],
        columns=numerical_feature_names
    )

    background_scaled = scaler.transform(
        background_numerical
    )

    background_tfidf = tfidf_vectorizer.transform(
        background_text
    )

    background_data = hstack(
        [
            background_tfidf,
            csr_matrix(background_scaled)
        ],
        format="csr"
    )

    _shap_explainer = shap.LinearExplainer(
        models["Logistic Regression"],
        background_data
    )

    return _shap_explainer


# --------------------------------------------------
# 8. EXPLAIN INDIVIDUAL SHAP FEATURES
# --------------------------------------------------

def explain_feature(feature):

    feature = feature.lower()

    if any(word in feature for word in [
        "suspended", "blocked", "locked",
        "terminated", "deactivated"
    ]):
        return (
            "This language suggests a possible threat "
            "or restriction on account access."
        )

    elif any(word in feature for word in [
        "account", "bank", "payment",
        "credit card", "financial"
    ]):
        return (
            "This relates to accounts or financial information."
        )

    elif any(word in feature for word in [
        "urgent", "immediately", "expires",
        "hurry", "limited time"
    ]):
        return (
            "This language may create urgency "
            "or pressure the recipient."
        )

    elif any(word in feature for word in [
        "verify", "verification",
        "password", "credentials"
    ]):
        return (
            "This relates to identity verification "
            "or sensitive account details."
        )

    elif any(word in feature for word in [
        "meeting", "project", "students",
        "lecture", "assignment"
    ]):
        return (
            "This supports an academic or ordinary "
            "work-related context."
        )

    elif any(word in feature for word in [
        "report", "scheduled", "friday",
        "review", "discussion"
    ]):
        return (
            "This is associated with routine "
            "communication or scheduled activities."
        )

    else:
        return (
            "This feature contributed to the model's "
            "decision based on patterns learned during training."
        )


# --------------------------------------------------
# 9. GENERATE SHAP EXPLANATION
# --------------------------------------------------

def explain_email(email_text, threshold=0.01):

    load_email_models()

    import shap

    email_features = preprocess_email(email_text)

    explainer = get_shap_explainer()

    lr_model = models["Logistic Regression"]

    prediction = int(
        lr_model.predict(email_features)[0]
    )

    probabilities = lr_model.predict_proba(
        email_features
    )[0]

    classes = list(lr_model.classes_)

    legitimate_probability = (
        probabilities[classes.index(0)] * 100
    )

    malicious_probability = (
        probabilities[classes.index(1)] * 100
    )

    shap_values = np.asarray(
        explainer.shap_values(email_features)
    ).reshape(-1)

    feature_names = (
        tfidf_vectorizer.get_feature_names_out().tolist()
        + list(numerical_feature_names)
    )

    feature_contributions = [
        (feature_names[i], float(shap_values[i]))
        for i in range(len(feature_names))
        if abs(shap_values[i]) >= threshold
    ]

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

    return {
        "prediction": predicted_class,

        "legitimate_probability": round(
            float(legitimate_probability), 2
        ),

        "malicious_probability": round(
            float(malicious_probability), 2
        ),

        "supporting_features": [
            {
                "feature": feature,
                "shap_value": round(value, 4),
                "explanation": explain_feature(feature)
            }
            for feature, value in supporting[:5]
        ],

        "opposing_features": [
            {
                "feature": feature,
                "shap_value": round(value, 4),
                "explanation": explain_feature(feature)
            }
            for feature, value in opposing[:3]
        ]
    }


# --------------------------------------------------
# 10. MAIN EMAIL ANALYSIS FUNCTION
# --------------------------------------------------

def analyze_email(email_text):

    predictions = predict_email(email_text)

    shap_explanation = explain_email(email_text)

    return {
        "model_predictions": predictions,
        "shap_explanation": shap_explanation
    }


# --------------------------------------------------
# 11. DIRECT TESTING
# --------------------------------------------------

if __name__ == "__main__":

    print("EMAIL PHISHING DETECTION BRANCH")

    sample_email = input(
        "\nEnter email text:\n"
    ).strip()

    if sample_email:

        result = analyze_email(sample_email)

        print("\n========== MODEL RESULTS ==========")

        for model_name, details in result[
            "model_predictions"
        ].items():

            print("\n", model_name)
            print("Prediction:", details["label"])

            print(
                "Malicious Probability:",
                details["malicious_probability"], "%"
            )

        explanation = result["shap_explanation"]

        print("\n========== SHAP EXPLANATION ==========")

        print("Prediction:", explanation["prediction"])

        print(
            "Malicious Probability:",
            explanation["malicious_probability"], "%"
        )

        print("\nSupporting features:")

        for item in explanation["supporting_features"]:
            print(
                item["feature"],
                "-",
                item["explanation"]
            )

        print("\nOpposing features:")

        for item in explanation["opposing_features"]:
            print(
                item["feature"],
                "-",
                item["explanation"]
            )
