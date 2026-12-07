"""
AGENTIC AI ORCHESTRATOR
Multi-Modal Phishing Detection System with Explainable AI

Coordinates URL, Email and SMS detection tools.

For email inputs, the agent also extracts URLs and invokes
the URL detection tool for each extracted URL.
"""

import re

from url_branch import analyze_url
from email_branch import analyze_email
from sms_branch import analyze_sms

from llm_client import (
    analyze_detection_result,
    analyze_combined_detection_results
)


# ============================================================
# 1. SUPPORTED INPUT MODALITIES
# ============================================================

SUPPORTED_MODALITIES = ["URL", "EMAIL", "SMS"]


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

def validate_input(input_text, modality=None):

    if not isinstance(input_text, str):
        raise TypeError("Input must be a string.")

    input_text = input_text.strip()

    if not input_text:
        raise ValueError("Please provide input for analysis.")

    if modality is not None:

        if not isinstance(modality, str):
            raise TypeError("Modality must be a string.")

        modality = modality.upper().strip()

        if modality not in SUPPORTED_MODALITIES:
            raise ValueError(
                "Unsupported modality. Choose URL, EMAIL, or SMS."
            )

    return input_text, modality


# ============================================================
# 3. AUTOMATIC MODALITY DETECTION
# ============================================================

def detect_modality(input_text):
    """
    Rule-based identification of URL, email or SMS input.
    """

    text = input_text.strip()

    email_headers = [
        r"(?im)^subject\s*:",
        r"(?im)^from\s*:",
        r"(?im)^to\s*:"
    ]

    if any(re.search(pattern, text) for pattern in email_headers):
        return "EMAIL"

    url_pattern = (
        r"^(?:https?://)?"
        r"(?:www\.)?"
        r"[a-zA-Z0-9-]+"
        r"(?:\.[a-zA-Z0-9-]+)+"
        r"(?::\d+)?"
        r"(?:[/#?].*)?$"
    )

    if re.match(url_pattern, text, re.IGNORECASE):
        return "URL"

    return "SMS"



# ============================================================
# 4. URL EXTRACTION FROM EMAIL AND SMS
# ============================================================

def extract_urls_from_email(email_text):
    """
    Extracts unique URLs from an email.
    Does not open or visit the URLs.
    """

    url_pattern = r"""(?:https?://|www\.)[^\s<>"']+"""

    matches = re.findall(
        url_pattern,
        email_text,
        flags=re.IGNORECASE
    )

    extracted_urls = []
    seen_urls = set()

    for url in matches:

        url = url.rstrip(".,;:!?")

        # Remove unmatched closing brackets.
        while url and url[-1] in ")]}":

            closing = url[-1]

            opening = {
                ")": "(",
                "]": "[",
                "}": "{"
            }[closing]

            if url.count(closing) > url.count(opening):
                url = url[:-1]
            else:
                break

        if not url:
            continue

        normalized_url = url.casefold()

        if normalized_url not in seen_urls:
            seen_urls.add(normalized_url)
            extracted_urls.append(url)

    return extracted_urls


def extract_urls_from_sms(sms_text):
    """
    Extracts URLs from an SMS without visiting them.
    Uses the same extraction logic as email.
    """

    return extract_urls_from_email(sms_text)

# ============================================================
# 5. DETECTION TOOL EXECUTION
# ============================================================

def execute_detection_tool(input_text, modality):

    print(f"\nAgent selected {modality} detection tool.")

    if modality == "URL":
        return analyze_url(input_text)

    elif modality == "EMAIL":
        return analyze_email(email_text=input_text)

    elif modality == "SMS":
        return analyze_sms(input_text)

    raise ValueError("Unsupported modality.")


# ============================================================
# 6. AGENT-LEVEL CONFIDENCE ASSESSMENT
# ============================================================



def assess_detection_result(result):
    """
    Evaluates an ML detection result and decides
    whether manual review is required.

    Does not modify the original ML prediction,
    confidence or risk score.
    """

    prediction = str(
        result.get("prediction", "UNKNOWN")
    ).strip().upper()

    risk_level = str(
        result.get("risk_level", "UNKNOWN")
    ).strip().upper()

    try:
        confidence = float(result.get("confidence", 0))

    except (TypeError, ValueError):
        confidence = 0

    # 1. Validate prediction.
    if prediction not in ["PHISHING", "LEGITIMATE"]:

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": "Prediction is unavailable or unrecognised."
        }

    # 2. Validate confidence.
    if not 0 <= confidence <= 100:

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": "Invalid model confidence value."
        }

    # 3. HIGH risk requires manual review.
    if risk_level == "HIGH":

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": (
                "The detection model assigned a HIGH risk level. "
                "Further investigation is recommended."
            )
        }

    # 4. MEDIUM risk requires manual review.
    if risk_level == "MEDIUM":

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": (
                "The detection model assigned a MEDIUM risk level. "
                "Manual review is recommended."
            )
        }

    # 5. Low-confidence results require review.
    if confidence < 60:

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": (
                f"Model confidence is only {confidence:.2f}%. "
                "The result is inconclusive."
            )
        }

    # 6. Validate risk level.
    if risk_level != "LOW":

        return {
            "review_status": "NEEDS_REVIEW",
            "reason": "Risk level is missing or unrecognised."
        }

    # 7. Remaining results do not trigger escalation.
    return {
        "review_status": "NORMAL",
        "reason": (
            f"The model returned a LOW risk prediction "
            f"with {confidence:.2f}% confidence. "
            "This does not guarantee correctness."
        )
    }
# ============================================================
# 7. MULTI-TOOL EMAIL INVESTIGATION
# ============================================================


def investigate_email_with_urls(email_text):

    print("\nAgent is starting multi-tool email investigation...")

    # TOOL 1: Run the email classifier.
    print("\n[TOOL 1] Running Email Detection...")

    email_result = analyze_email(email_text=email_text)

    print(
        "Email detection completed:",
        email_result.get("prediction")
    )

    # Extract URLs from the original email.
    extracted_urls = extract_urls_from_email(email_text)

    print(
        f"\nAgent extracted {len(extracted_urls)} unique URL(s)."
    )

    url_results = []

    # TOOL 2: Run the URL classifier on every extracted URL.
    for index, url in enumerate(extracted_urls, start=1):

        print(
            f"\n[TOOL 2 - URL {index}] "
            "Running URL Detection..."
        )

        try:
            detection_result = analyze_url(url)

            url_results.append({
                "url": url,
                "status": "SUCCESS",
                "detection_result": detection_result
            })

            print(
                "URL detection completed:",
                detection_result.get("prediction")
            )

        except Exception as error:

            print(
                f"URL {index} analysis failed:",
                error
            )

            url_results.append({
                "url": url,
                "status": "FAILED",
                "error": str(error)
            })

    # Assess the email classifier.
    email_assessment = assess_detection_result(email_result)

    # Assess each URL classifier.
    url_assessments = []

    for index, item in enumerate(url_results, start=1):

        if item["status"] == "FAILED":

            url_assessments.append({
                "url": item["url"],
                "review_status": "NEEDS_REVIEW",
                "reason": "URL analysis failed."
            })

        else:

            assessment = assess_detection_result(
                item["detection_result"]
            )

            url_assessments.append({
                "url": item["url"],
                **assessment
            })

    # Compare the email prediction with each successful URL prediction.
    email_prediction = str(
        email_result.get("prediction", "UNKNOWN")
    ).upper()

    successful_url_predictions = []

    for index, item in enumerate(url_results, start=1):

        if item["status"] == "SUCCESS":

            url_prediction = str(
                item["detection_result"].get(
                    "prediction", "UNKNOWN"
                )
            ).upper()

            successful_url_predictions.append({
                "url_number": index,
                "prediction": url_prediction
            })

    predictions_disagree = any(
        item["prediction"] != email_prediction
        for item in successful_url_predictions
    )

    # Collect the actual reasons for manual review.
    review_reasons = []

    if email_assessment["review_status"] == "NEEDS_REVIEW":

        review_reasons.append(
            "Email: " + email_assessment["reason"]
        )

    for index, assessment in enumerate(url_assessments, start=1):

        if assessment["review_status"] == "NEEDS_REVIEW":

            review_reasons.append(
                f"URL {index}: {assessment['reason']}"
            )

    # Identify exactly which URL predictions disagree.
    for item in successful_url_predictions:

        if item["prediction"] != email_prediction:

            review_reasons.append(
                f"Prediction disagreement: Email is "
                f"{email_prediction}, but URL "
                f"{item['url_number']} is "
                f"{item['prediction']}."
            )

    # Determine the combined investigation status.
    needs_review = len(review_reasons) > 0

    if needs_review:

        combined_assessment = {
            "review_status": "NEEDS_REVIEW",
            "reason": " ".join(review_reasons),
            "predictions_disagree": predictions_disagree
        }

    else:

        combined_assessment = {
            "review_status": "NORMAL",
            "reason": (
                "The email and all successfully analyzed URLs "
                "returned LOW-risk predictions with sufficient "
                "model confidence, without prediction disagreement. "
                "This does not guarantee correctness or prove safety."
            ),
            "predictions_disagree": False
        }

    return {
        "email_result": email_result,
        "email_assessment": email_assessment,
        "extracted_urls": extracted_urls,
        "url_results": url_results,
        "url_assessments": url_assessments,
        "predictions_disagree": predictions_disagree,
        "agent_assessment": combined_assessment
    }

# ============================================================
# 7B. MULTI-TOOL SMS INVESTIGATION
# ============================================================

def investigate_sms_with_urls(sms_text):

    print("\nAgent is starting multi-tool SMS investigation...")

    # TOOL 1: Run SMS classifier.
    print("\n[TOOL 1] Running SMS Detection...")

    sms_result = analyze_sms(sms_text)

    print(
        "SMS detection completed:",
        sms_result.get("prediction")
    )

    # Extract URLs from the SMS.
    extracted_urls = extract_urls_from_sms(sms_text)

    print(
        f"\nAgent extracted {len(extracted_urls)} unique URL(s)."
    )

    url_results = []

    # TOOL 2: Run URL classifier on every extracted URL.
    for index, url in enumerate(extracted_urls, start=1):

        print(
            f"\n[TOOL 2 - URL {index}] Running URL Detection..."
        )

        try:

            detection_result = analyze_url(url)

            url_results.append({
                "url": url,
                "status": "SUCCESS",
                "detection_result": detection_result
            })

            print(
                "URL detection completed:",
                detection_result.get("prediction")
            )

        except Exception as error:

            print(f"URL {index} analysis failed:", error)

            url_results.append({
                "url": url,
                "status": "FAILED",
                "error": str(error)
            })

    # Assess SMS result.
    sms_assessment = assess_detection_result(sms_result)

    # Assess URL results.
    url_assessments = []

    for item in url_results:

        if item["status"] == "FAILED":

            url_assessments.append({
                "url": item["url"],
                "review_status": "NEEDS_REVIEW",
                "reason": "URL analysis failed."
            })

        else:

            assessment = assess_detection_result(
                item["detection_result"]
            )

            url_assessments.append({
                "url": item["url"],
                **assessment
            })

    # Compare SMS prediction with successful URL predictions.
    sms_prediction = str(
        sms_result.get("prediction", "UNKNOWN")
    ).upper()

    successful_url_predictions = []

    for index, item in enumerate(url_results, start=1):

        if item["status"] == "SUCCESS":

            url_prediction = str(
                item["detection_result"].get(
                    "prediction", "UNKNOWN"
                )
            ).upper()

            successful_url_predictions.append({
                "url_number": index,
                "prediction": url_prediction
            })

    predictions_disagree = any(
        item["prediction"] != sms_prediction
        for item in successful_url_predictions
    )

    # Collect review reasons.
    review_reasons = []

    if sms_assessment["review_status"] == "NEEDS_REVIEW":

        review_reasons.append(
            "SMS: " + sms_assessment["reason"]
        )

    for index, assessment in enumerate(url_assessments, start=1):

        if assessment["review_status"] == "NEEDS_REVIEW":

            review_reasons.append(
                f"URL {index}: {assessment['reason']}"
            )

    for item in successful_url_predictions:

        if item["prediction"] != sms_prediction:

            review_reasons.append(
                f"Prediction disagreement: SMS is "
                f"{sms_prediction}, but URL "
                f"{item['url_number']} is "
                f"{item['prediction']}."
            )

    # Determine combined investigation status.
    needs_review = len(review_reasons) > 0

    if needs_review:

        combined_assessment = {
            "review_status": "NEEDS_REVIEW",
            "reason": " ".join(review_reasons),
            "predictions_disagree": predictions_disagree
        }

    else:

        combined_assessment = {
            "review_status": "NORMAL",
            "reason": (
                "The SMS and all successfully analyzed URLs "
                "returned LOW-risk predictions with sufficient "
                "model confidence and without prediction disagreement. "
                "This does not guarantee correctness or prove safety."
            ),
            "predictions_disagree": False
        }

    return {
        "sms_result": sms_result,
        "sms_assessment": sms_assessment,
        "extracted_urls": extracted_urls,
        "url_results": url_results,
        "url_assessments": url_assessments,
        "predictions_disagree": predictions_disagree,
        "agent_assessment": combined_assessment
    }

# ============================================================
# 8. MAIN AGENTIC ORCHESTRATOR
# ============================================================

def analyze_input(input_text, modality=None):

    input_text, modality = validate_input(input_text, modality)

    # Step 1: Identify modality.
    if modality is None:

        modality = detect_modality(input_text)

        print(
            f"\nAgent automatically identified input as {modality}."
        )

    else:

        print(f"\nAgent received {modality} input.")

    print("\nSelecting the appropriate detection workflow...")

    # --------------------------------------------------------
    # EMAIL: MULTI-TOOL INVESTIGATION
    # --------------------------------------------------------

    if modality == "EMAIL":

        investigation = investigate_email_with_urls(input_text)

        email_result = investigation["email_result"]

        print("\nAgent is preparing the combined investigation...")

        try:

            ai_analysis = analyze_combined_detection_results(
                email_result,
                investigation["url_results"]
            )

            llm_status = "SUCCESS"

        except Exception as error:

            print("\nLLM analysis unavailable:", error)

            ai_analysis = (
                "Combined AI-assisted analysis is unavailable. "
                "Please refer to the individual email and URL "
                "classifier predictions and SHAP explanations."
            )

            llm_status = "FAILED"

        return {
            "agent": "Phishing Detection Agent",
            "status": "SUCCESS",
            "modality": "EMAIL",
            "investigation_type": "EMAIL_WITH_URL_ANALYSIS",

            # Preserves the original email classifier output.
            "detection_result": email_result,

            "email_investigation": investigation,

            "agent_assessment": investigation["agent_assessment"],

            "ai_analysis": ai_analysis,

            "llm_status": llm_status
        }

    
    # --------------------------------------------------------
    # SMS: MULTI-TOOL INVESTIGATION
    # --------------------------------------------------------

    if modality == "SMS":

        investigation = investigate_sms_with_urls(input_text)

        sms_result = investigation["sms_result"]

        print("\nAgent is preparing the combined SMS investigation...")

        try:

            ai_analysis = analyze_combined_detection_results(
                sms_result,
                investigation["url_results"],
                message_type="SMS"
            )

            llm_status = "SUCCESS"

        except Exception as error:

            print("\nLLM analysis unavailable:", error)

            ai_analysis = (
                "Combined AI-assisted analysis is unavailable. "
                "Please refer to the individual SMS and URL "
                "classifier predictions and SHAP explanations."
            )

            llm_status = "FAILED"

        return {
            "agent": "Phishing Detection Agent",
            "status": "SUCCESS",
            "modality": "SMS",
            "investigation_type": "SMS_WITH_URL_ANALYSIS",

            "detection_result": sms_result,

            "sms_investigation": investigation,

            "agent_assessment": investigation["agent_assessment"],

            "ai_analysis": ai_analysis,

            "llm_status": llm_status
        }

    # --------------------------------------------------------
    # URL: SINGLE-TOOL WORKFLOW
    # --------------------------------------------------------

    print("Executing the URL detection tool...")

    result = execute_detection_tool(input_text, "URL")

    print("URL detection completed.")

    review_assessment = assess_detection_result(result)

    print("\nAgent is evaluating the detection result...")

    try:

        ai_analysis = analyze_detection_result(result)
        llm_status = "SUCCESS"

    except Exception as error:

        print("\nLLM analysis unavailable:", error)

        ai_analysis = (
            "AI-assisted analysis is currently unavailable. "
            "Please refer to the original ML prediction "
            "and SHAP explanation."
        )

        llm_status = "FAILED"

    return {
        "agent": "Phishing Detection Agent",
        "status": "SUCCESS",
        "modality": "URL",
        "investigation_type": "SINGLE_TOOL",
        "detection_result": result,
        "agent_assessment": review_assessment,
        "ai_analysis": ai_analysis,
        "llm_status": llm_status
    }

# ============================================================
# 9. MANUAL TESTING
# ============================================================

if __name__ == "__main__":

    sample_email = """
Dear Customer,

We noticed unusual activity on your account. Please verify your account immediately to avoid suspension.

Visit the following links for verification and information:

https://secure-bank-account-verify.example.com/login

https://www.google.com

https://www.microsoft.com

Regards,
Security Support Team
"""

    output = analyze_input(sample_email, "EMAIL")

    print("\n" + "=" * 65)
    print("FINAL AGENT INVESTIGATION")
    print("=" * 65)

    print("Modality:", output["modality"])
    print("Investigation:", output["investigation_type"])

    print(
        "Email prediction:",
        output["detection_result"]["prediction"]
    )

    investigation = output["email_investigation"]

    print("\nExtracted URLs:", len(investigation["extracted_urls"]))

    for index, item in enumerate(
        investigation["url_results"],
        start=1
    ):

        print(f"\nURL {index}:", item["url"])
        print("Analysis status:", item["status"])

        if item["status"] == "SUCCESS":
            print(
                "Prediction:",
                item["detection_result"]["prediction"]
            )
            print(
                "Confidence:",
                item["detection_result"]["confidence"]
            )

        else:
            print("Error:", item["error"])

    print(
        "\nPredictions disagree:",
        investigation["predictions_disagree"]
    )

    print(
        "Agent review:",
        output["agent_assessment"]["review_status"]
    )

    print("LLM status:", output["llm_status"])

    print("\nAI INVESTIGATION:")
    print(output["ai_analysis"])