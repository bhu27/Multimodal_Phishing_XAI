"""
Email Phishing Detection Branch
Based on the project's email_data_cleaning, email_feature_extraction,
and email_shap_explainability notebooks.

Expected project structure:
Multimodal_Phishing_XAI/
    email_branch.py
    email_dataset/
        processed/
            email_cleaned.csv
    models/
        email/
            best_email_model.pkl
            random_forest_final.joblib
            xgboost_final.joblib
            tfidf_vectorizer_final.joblib
            numerical_scaler_final.joblib
            numerical_feature_names_final.joblib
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

PROCESSED_EMAIL_DIR = (
    PROJECT_ROOT / "email_dataset" / "processed"
)

CLEANED_DATA_PATH = (
    PROCESSED_EMAIL_DIR / "email_cleaned.csv"
)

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


# Suppress only the known scikit-learn model-version warning.
warnings.filterwarnings(
    "ignore",
    category=InconsistentVersionWarning
)


# ---------------------------------------------------------------------
# 2. KEYWORD LISTS - SAME AS THE FEATURE EXTRACTION NOTEBOOK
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
# 3. LOAD MODELS AND PREPROCESSING COMPONENTS
# ---------------------------------------------------------------------

lr_model = None
rf_model = None
xgb_model = None
tfidf_vectorizer = None
scaler = None
numerical_feature_names = None

_shap_explainer = None
_shap_module = None


def load_email_models(force_reload=False):
    """
    Load all three trained models and preprocessing components.

    Returns a dictionary containing the loaded components.
    """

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
        return {
            "lr_model": lr_model,
            "rf_model": rf_model,
            "xgb_model": xgb_model,
            "tfidf_vectorizer": tfidf_vectorizer,
            "scaler": scaler,
            "numerical_feature_names": numerical_feature_names,
        }

    missing_files = [
        filename
        for filename in MODEL_FILES
        if not (MODEL_DIR / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "The following email model files are missing from "
            f"{MODEL_DIR}:\n- " + "\n- ".join(missing_files)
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

    return {
        "lr_model": lr_model,
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "tfidf_vectorizer": tfidf_vectorizer,
        "scaler": scaler,
        "numerical_feature_names": numerical_feature_names,
    }


# ---------------------------------------------------------------------
# 4. NUMERICAL FEATURE EXTRACTION
#    Same six features and keyword lists as the notebook.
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
# 5. EMAIL TEXT PREPARATION AND FEATURE COMBINATION
# ---------------------------------------------------------------------

def normalize_email(text):
    """Apply the same basic normalization used for overlap checking."""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def preprocess_email(email_text, subject=None, body=None):
    """
    Prepare one email using the same preprocessing pipeline as training.

    Pass either:
        preprocess_email("Subject: ... Body ...")

    Or:
        preprocess_email(subject="...", body="...")

    The cleaning notebook combines subject and body with one space,
    then the feature notebook applies TF-IDF and the six numerical
    features.
    """

    load_email_models()

    if subject is not None or body is not None:
        subject = "" if subject is None else str(subject)
        body = "" if body is None else str(body)
        email_text = (subject + " " + body).strip()
    else:
        email_text = "" if email_text is None else str(email_text).strip()

    if not email_text:
        raise ValueError("Please provide email text, subject, or body.")

    # Numerical features in the exact saved feature order.
    custom_num_df = pd.DataFrame(
        [extract_numerical_features(email_text)],
        columns=numerical_feature_names
    )

    # Apply the already-fitted scaler.
    custom_num_scaled = scaler.transform(custom_num_df)

    # Apply the already-fitted TF-IDF vectorizer.
    custom_tfidf = tfidf_vectorizer.transform([email_text])

    # Combine TF-IDF and numerical features.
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
            "Feature count mismatch. "
            f"Expected {expected_features}, got {X_custom.shape[1]}."
        )

    return X_custom


# ---------------------------------------------------------------------
# 6. PREDICTION USING ALL THREE MODELS
# ---------------------------------------------------------------------

def predict_email(email_text=None, subject=None, body=None):
    """
    Predict whether an email is legitimate or malicious using
    Logistic Regression, Random Forest and XGBoost.

    Returns a dictionary containing each model's prediction
    and class probabilities.
    """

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
# 7. SHAP EXPLAINER CREATION
#    Uses Logistic Regression and 100 training samples as background,
#    following the SHAP notebook's LinearExplainer approach.
# ---------------------------------------------------------------------


def get_shap_explainer():
    global _shap_explainer, _shap_module

    load_email_models()

    # Reuse the explainer if it has already been created.
    if _shap_explainer is not None:
        return _shap_explainer

    print("\nPreparing SHAP background data...")

    try:
        import shap
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise ImportError(
            "SHAP and scikit-learn are required. "
            "Install SHAP using: pip install shap"
        ) from exc

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned email dataset not found: {CLEANED_DATA_PATH}"
        )

    # Load and clean the dataset.
    training_df = pd.read_csv(CLEANED_DATA_PATH)

    training_df = training_df.drop_duplicates(
        subset=["email_text"]
    ).reset_index(drop=True)

    X = training_df["email_text"].fillna("")
    y = training_df["label"].astype(int)

    # Recreate the original stratified 80:20 split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Select 100 legitimate and 100 phishing emails.
    background_indices = []

    for label in [0, 1]:
        class_indices = y_train[y_train == label].index[:100]
        background_indices.extend(class_indices)

    background_texts = X.loc[background_indices]

    print("Transforming 200 background emails...")

    # Extract numerical features only for these 200 emails.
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

    # Transform only the selected emails using TF-IDF.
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

    _shap_module = shap

    _shap_explainer = shap.LinearExplainer(
        lr_model,
        background_data
    )

    print("SHAP explainer ready.")

    return _shap_explainer



# ---------------------------------------------------------------------
# 8. HUMAN-READABLE FEATURE DESCRIPTIONS
#    Same keyword-pattern explanation approach as the notebook.
# ---------------------------------------------------------------------

def explain_feature(feature):
    f = str(feature).lower()

    if any(
        word in f
        for word in [
            "suspended", "blocked", "locked",
            "terminated", "deactivated"
        ]
    ):
        return (
            "This language suggests a possible threat "
            "or restriction on account access."
        )

    elif any(
        word in f
        for word in [
            "account", "bank", "payment",
            "credit card", "financial"
        ]
    ):
        return (
            "This relates to accounts or financial information."
        )

    elif any(
        word in f
        for word in [
            "urgent", "immediately", "expires",
            "hurry", "limited time"
        ]
    ):
        return (
            "This language may create urgency or pressure the recipient."
        )

    elif any(
        word in f
        for word in [
            "verify", "verification",
            "password", "credentials"
        ]
    ):
        return (
            "This relates to identity verification "
            "or sensitive account details."
        )

    elif any(
        word in f
        for word in [
            "meeting", "project", "students",
            "lecture", "assignment"
        ]
    ):
        return (
            "This supports an academic or ordinary work-related context."
        )

    elif any(
        word in f
        for word in [
            "report", "scheduled", "friday",
            "review", "discussion"
        ]
    ):
        return (
            "This is associated with routine communication "
            "or scheduled activities."
        )

    else:
        return (
            "This feature contributed to the model's decision "
            "based on patterns learned during training."
        )


# ---------------------------------------------------------------------
# 9. SHAP EXPLANATION FOR ONE EMAIL
# ---------------------------------------------------------------------

def explain_email(email_text=None, subject=None, body=None):
    """
    Explain the Logistic Regression prediction using SHAP.

    Positive SHAP values support class 1 (Spam/Malicious).
    Negative SHAP values support class 0 (Legitimate), matching
    the binary Logistic Regression model used in the notebook.

    Returns prediction, probabilities, supporting features,
    opposing features and their plain-language descriptions.
    """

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
            "SHAP value count does not match the feature-name count."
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

    supporting_features = [
        {
            "feature": feature,
            "shap_contribution": value,
            "explanation": explain_feature(feature),
        }
        for feature, value in supporting[:5]
    ]

    opposing_features = [
        {
            "feature": feature,
            "shap_contribution": value,
            "explanation": explain_feature(feature),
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
        "note": (
            "SHAP contributions show how features influenced the model. "
            "The descriptions are explanatory keyword patterns."
        ),
    }


# ---------------------------------------------------------------------
# 10. COMPLETE EMAIL ANALYSIS FUNCTION
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# 10. COMPLETE EMAIL ANALYSIS FUNCTION
# ---------------------------------------------------------------------

def analyze_email(email_text=None, subject=None, body=None):
    """
    Public application interface for Email phishing detection.

    Uses Logistic Regression as the primary prediction model,
    preserves all three model predictions, and returns SHAP
    explanations in a JSON-serializable dictionary.
    """

    # Prepare the original email text for the final result.
    if subject is not None or body is not None:
        subject_text = "" if subject is None else str(subject)
        body_text = "" if body is None else str(body)
        original_email = (subject_text + " " + body_text).strip()
    else:
        original_email = (
            "" if email_text is None else str(email_text).strip()
        )

    if not original_email:
        raise ValueError("Please provide email text, subject, or body.")

    # Run predictions using all three models.
    model_results = predict_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    # Generate SHAP explanation using Logistic Regression.
    shap_result = explain_email(
        email_text=email_text,
        subject=subject,
        body=body
    )

    # Logistic Regression is the primary model because
    # the SHAP explainer is built specifically for this model.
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

    # Determine risk level using phishing probability.
    if phishing_probability >= 70:
        risk_level = "HIGH"
    elif phishing_probability >= 50:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    # Convert SHAP results into a unified explanation structure.
    explanation_factors = []

    for item in shap_result["supporting_features"]:
        explanation_factors.append({
            "feature": str(item["feature"]),
            "description": str(item["explanation"]),
            "reason": "This feature supports the final prediction.",
            "direction": prediction,
            "shap_value": float(item["shap_contribution"]),
            "contribution_type": "SUPPORTING"
        })

    for item in shap_result["opposing_features"]:
        explanation_factors.append({
            "feature": str(item["feature"]),
            "description": str(item["explanation"]),
            "reason": "This feature opposes the final prediction.",
            "direction": (
                "LEGITIMATE" if prediction == "PHISHING"
                else "PHISHING"
            ),
            "shap_value": float(item["shap_contribution"]),
            "contribution_type": "OPPOSING"
        })

    # Human-readable overall explanation.
    explanation = (
        f"The Email model classified this message as {prediction}. "
        f"Logistic Regression estimated a phishing probability of "
        f"{phishing_probability:.2f}% and a legitimate probability "
        f"of {legitimate_probability:.2f}%. "
        f"SHAP identifies the words and features that influenced "
        f"this prediction. These explanations are not proof of "
        f"malicious activity."
    )

    # Final standardized result.
    result = {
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

        # Preserve predictions from all three models.
        "model_comparison": model_results,

        # SHAP explanation.
        "explanation": explanation,
        "explanation_factors": explanation_factors,

        # Preserve the original input.
        "email": original_email
    }

    return result

# ---------------------------------------------------------------------
# 11. DISPLAY RESULTS
# ---------------------------------------------------------------------

def display_email_results(results):
    """Print model comparison and SHAP explanation in readable form."""

    print("\n========== EMAIL MODEL COMPARISON ==========")

    for model_name, result in results["model_comparison"].items():
        print(f"\n{model_name}")
        print("Prediction:", result["predicted_label"])
        print(
            "Legitimate Probability: "
            f"{result['legitimate_probability']:.2f}%"
        )
        print(
            "Malicious Probability: "
            f"{result['malicious_probability']:.2f}%"
        )

    explanation = results["explanation"]

    print("\n========== EMAIL SHAP ANALYSIS ==========")
    print("Prediction:", explanation["predicted_label"])
    print(
        "Legitimate Probability: "
        f"{explanation['legitimate_probability']:.2f}%"
    )
    print(
        "Malicious Probability: "
        f"{explanation['malicious_probability']:.2f}%"
    )

    print("\nImportant features supporting the prediction:")

    if explanation["supporting_features"]:
        for index, item in enumerate(
            explanation["supporting_features"], 1
        ):
            print(f"\n{index}. Feature: '{item['feature']}'")
            print("   Explanation:", item["explanation"])
            print(
                "   SHAP contribution: "
                f"{item['shap_contribution']:.4f}"
            )
    else:
        print("No features crossed the SHAP threshold.")

    print("\nFeatures that opposed the prediction:")

    if explanation["opposing_features"]:
        for index, item in enumerate(
            explanation["opposing_features"], 1
        ):
            print(
                f"{index}. '{item['feature']}' "
                f"(SHAP: {item['shap_contribution']:.4f})"
            )
            print("   Explanation:", item["explanation"])
    else:
        print("No opposing features crossed the SHAP threshold.")

    print("\nNote:", explanation["note"])
    print("==========================================")


# ---------------------------------------------------------------------
# 12. STANDALONE TEST
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# 12. STANDALONE TEST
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
        print("ERROR: No email provided. Please try again.")
    else:
        try:
            results = analyze_email(email_text=email_text)
            display_email_results(results)

        except Exception as error:
            print("\nEMAIL ANALYSIS FAILED:")
            print(type(error).__name__, ":", error)
            raise
