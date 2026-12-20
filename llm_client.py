
import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
    RateLimitError
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY not found. Check your .env file."
    )

MODEL_NAME = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

MAX_ATTEMPTS = 3
REQUEST_TIMEOUT = 45

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    timeout=REQUEST_TIMEOUT,
    max_retries=0,
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "Multi-Modal Phishing Detection XAI"
    }
)


# ============================================================
# 2. HUMAN-READABLE FEATURE NAMES
# ============================================================

FEATURE_LABELS = {

    # URL features
    "dot_count": "Number of dots in the URL",
    "path_length": "Length of the URL path",
    "digit_ratio": "Proportion of numbers in the URL",
    "url_length": "Total length of the URL",
    "domain_length": "Length of the domain name",
    "subdomain_count": "Number of subdomains",
    "hyphen_count": "Number of hyphens in the URL",
    "special_char_count": "Number of special characters",
    "at_symbol": "Presence of an @ symbol",
    "https": "Use of HTTPS",
    "https_token": "Presence of HTTPS-related text",
    "ip_address": "Use of an IP address instead of a domain",
    "suspicious_words": "Presence of suspicious words",
    "query_length": "Length of the URL query section",
    "entropy": "Randomness of the URL characters",

    # Email features
    "subject_length": "Length of the email subject",
    "body_length": "Length of the email body",
    "email_length": "Total length of the email",
    "url_count": "Number of links in the email",
    "exclamation_count": "Number of exclamation marks",
    "uppercase_ratio": "Proportion of uppercase letters",
    "special_char_ratio": "Proportion of special characters",
    "sender_domain": "Sender domain characteristics",

    # SMS features
    "message_length": "Length of the text message",
    "word_count": "Number of words in the message",
    "digit_count": "Number of numbers in the message",
    "uppercase_count": "Number of uppercase letters",
    "url_count_sms": "Number of links in the message",
    "phone_count": "Number of phone numbers detected"
}


def humanize_feature_name(feature_name):

    if not isinstance(feature_name, str):
        return "Model feature"

    key = feature_name.strip().lower()

    if key in FEATURE_LABELS:
        return FEATURE_LABELS[key]

    # Do not pretend that unknown features have known meanings.
    if key.startswith(("tfidf_", "word_", "char_")):
        return "Text pattern identified by the model"

    return key.replace("_", " ").replace("-", " ").capitalize()


def prepare_factors(factors, limit=3):

    if not isinstance(factors, list):
        return []

    prepared = []

    for factor in factors[:limit]:

        if not isinstance(factor, dict):
            prepared.append(factor)
            continue

        item = dict(factor)

        feature_name = (
            item.get("feature_name")
            or item.get("feature")
            or item.get("name")
        )

        if feature_name:
            item["human_readable_feature"] = (
                humanize_feature_name(str(feature_name))
            )

        prepared.append(item)

    return prepared


# ============================================================
# 3. RETRY HELPER
# ============================================================

def get_retry_delay(error, attempt):

    if isinstance(error, APIStatusError):

        try:
            retry_after = error.response.headers.get(
                "retry-after"
            )

            if retry_after:
                return min(float(retry_after), 60)

        except (ValueError, TypeError):
            pass

    return min(2 ** attempt, 30)


def is_retryable_error(error):

    if isinstance(
        error,
        (APIConnectionError, APITimeoutError, RateLimitError)
    ):
        return True

    if isinstance(error, APIStatusError):
        return (
            error.status_code == 429
            or error.status_code >= 500
        )

    return False


# ============================================================
# 4. LLM RESPONSE FUNCTION
# ============================================================


def get_llm_response(prompt, max_tokens=2500):

    last_error = None

    for attempt in range(MAX_ATTEMPTS):

        try:
            print(
                f"\nConnecting to OpenRouter "
                f"(attempt {attempt + 1}/{MAX_ATTEMPTS})..."
            )

            response = client.chat.completions.create(
                model=MODEL_NAME,

                messages=[
                    {
                        "role": "system",
                        "content": """
You are a cybersecurity explanation assistant
for a phishing detection application.

Your job is to explain machine-learning results
in simple, natural language.

IMPORTANT COMMUNICATION RULES:

1. Write for an ordinary person, not a machine-learning expert.
2. Use short sentences and familiar words.
3. Avoid unexplained technical terms such as SHAP,
   TF-IDF, entropy, and feature importance.
4. Never change the original classifier prediction.
5. Never describe model confidence as a real-world
   probability or guarantee.
6. Explain only the evidence provided in the input.
7. Never invent website, sender, domain, or message details.
8. Never claim that you visited or verified a website.
9. Do not assume that one URL characteristic proves
   that a website is malicious or legitimate.
10. Explain that model features show patterns, not proof.
11. If a feature is unfamiliar, describe it cautiously.
12. Never invent the meaning of text fragments.
13. Do not repeat the same information in multiple sections.
14. Give practical and realistic safety recommendations.

SHAP EXPLANATION RULES:

- SHAP values describe how a feature influenced
  this particular model prediction.
- A positive or negative SHAP value must not be
  interpreted without considering the prediction class.
- Use the supplied direction or influence information
  when available.
- Preserve the supplied feature names and values
  in the technical explanation.
- Do not invent SHAP percentages or values.

OUTPUT STYLE:

The report should sound like a helpful cybersecurity
assistant speaking to a normal user.

Avoid robotic phrases and excessive technical language.
"""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                temperature=0.2,
                max_tokens=max_tokens,

                extra_body={
                    "reasoning": {
                        "enabled": False
                    }
                }
            )

            choice = response.choices[0]
            message = choice.message

            print("\n--- OPENROUTER DEBUG ---")
            print("Model:", response.model)
            print("Finish reason:", choice.finish_reason)

            if response.usage:
                print(
                    "Token usage:",
                    response.usage.model_dump()
                )

            print("Content received:", bool(message.content))
            print("------------------------\n")

            content = message.content

            if not content or not content.strip():
                raise RuntimeError(
                    "OpenRouter returned an empty response. "
                    f"Finish reason: {choice.finish_reason}."
                )

            if choice.finish_reason == "length":
                raise RuntimeError(
                    "The LLM response was truncated because "
                    "the token limit was reached."
                )

            return content.strip()

        except Exception as error:

            last_error = error

            if not is_retryable_error(error):
                print(
                    "\nLLM request failed:",
                    type(error).__name__,
                    str(error)
                )
                raise

            if attempt == MAX_ATTEMPTS - 1:
                break

            wait_time = get_retry_delay(error, attempt)

            print(
                f"\nTemporary OpenRouter error: "
                f"{type(error).__name__}"
            )

            if isinstance(error, APIStatusError):
                print("HTTP status:", error.status_code)

            print(
                f"Retrying in {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)

    print("\n--- FINAL OPENROUTER ERROR ---")

    if last_error is not None:
        print("Error type:", type(last_error).__name__)
        print("Error details:", repr(last_error))

        if isinstance(last_error, APIStatusError):
            print("HTTP status:", last_error.status_code)

    print("------------------------------")

    raise RuntimeError(
        f"LLM unavailable after {MAX_ATTEMPTS} attempts. "
        f"Last error: {type(last_error).__name__}: {last_error}"
    ) from last_error
# ============================================================
# 5. COMMON HELPERS
# ============================================================

def get_top_factors(factors, limit=3):

    if not isinstance(factors, list):
        return []

    return prepare_factors(factors, limit)


def shorten_explanation(explanation, limit=250):

    if not isinstance(explanation, str):
        return ""

    return explanation[:limit]


def validate_detection_result(result, modality):

    if not isinstance(result, dict):
        raise ValueError(
            f"{modality} detection result must be a dictionary."
        )

    required_fields = [
        "modality",
        "prediction",
        "confidence",
        "risk_level",
        "explanation_factors"
    ]

    for field in required_fields:

        if field not in result:
            raise ValueError(
                f"{modality} detection result is missing: {field}"
            )


# ============================================================
# 6. INDIVIDUAL DETECTION ANALYSIS
# ============================================================

def analyze_detection_result(detection_result):

    validate_detection_result(
        detection_result,
        "Detection"
    )

    safe_result = {
        "modality": detection_result["modality"],
        "prediction": detection_result["prediction"],
        "confidence": detection_result["confidence"],
        "risk_level": detection_result["risk_level"],
        "risk_score": detection_result.get("risk_score"),
        "model": detection_result.get("model"),
        "explanation_factors": get_top_factors(
            detection_result["explanation_factors"],
            4
        )
    }

    prompt = f"""
Explain this phishing detection result to an ordinary user.

DETECTION DATA:
{json.dumps(safe_result, separators=(",", ":"))}

REQUIREMENTS:

- Keep the classifier prediction unchanged.
- Confidence is a model score, not a real-world probability.
- Explain the strongest supplied factors in plain English.
- Use human_readable_feature when available.
- Explain what the feature measures, not what it proves.
- Explain whether the supplied factor influenced the
  prediction towards PHISHING or LEGITIMATE, if that
  direction is available.
- If direction is missing, do not guess it.
- Mention conflicting factors when they are present.
- Never invent evidence.
- Do not claim the URL or message was independently verified.

Return these headings:

DETECTION SUMMARY:
Explain the result in 1-2 simple sentences.

WHY THIS RESULT:
Explain the strongest supplied factors in everyday language.
Mention both supporting and opposing factors when available.

RISK INTERPRETATION:
Explain what the result means and its limitations.

RECOMMENDED ACTIONS:
Give 2-3 practical safety recommendations.

TECHNICAL EXPLANATION (SHAP):
Briefly list the original feature names and their supplied
SHAP values, directions and importance percentages,
when those values are available.
Do not invent missing values.

Keep the entire report under 200 words.
Use natural language. Avoid unnecessary jargon.
"""

    return get_llm_response(
        prompt,
        max_tokens=1800
    )


# ============================================================
# 7. COMBINED EMAIL/SMS + URL INVESTIGATION
# ============================================================

def analyze_combined_detection_results(
    message_result,
    url_results,
    message_type="EMAIL"
):

    message_type = message_type.upper().strip()

    if message_type not in ["EMAIL", "SMS"]:
        raise ValueError(
            "message_type must be EMAIL or SMS."
        )

    validate_detection_result(
        message_result,
        message_type
    )

    if str(message_result["modality"]).upper() != message_type:

        raise ValueError(
            f"Expected {message_type}, received "
            f"{message_result['modality']}."
        )

    if not isinstance(url_results, list):
        url_results = []

    safe_message = {
        "prediction": message_result["prediction"],
        "confidence": message_result["confidence"],
        "risk_level": message_result["risk_level"],
        "model": message_result.get("model"),
        "factors": get_top_factors(
            message_result["explanation_factors"],
            3
        )
    }

    safe_urls = []

    for index, item in enumerate(url_results, start=1):

        if not isinstance(item, dict):
            continue

        if item.get("status") != "SUCCESS":

            safe_urls.append({
                "url_number": index,
                "status": "FAILED"
            })

            continue

        result = item.get("detection_result", {})

        if not isinstance(result, dict):
            result = {}

        safe_urls.append({
            "url_number": index,
            "status": "SUCCESS",
            "prediction": result.get("prediction"),
            "confidence": result.get("confidence"),
            "risk_level": result.get("risk_level"),
            "model": result.get("model"),
            "trusted_domain_override": result.get(
                "trusted_domain_override", False
            ),
            "factors": get_top_factors(
                result.get("explanation_factors", []),
                3
            )
        })

    safe_data = {
        "message_type": message_type,
        "message": safe_message,
        "url_count": len(url_results),
        "urls": safe_urls
    }

    prompt = f"""
Prepare a user-friendly combined phishing investigation report.

INVESTIGATION DATA:
{json.dumps(safe_data, separators=(",", ":"))}

STRICT RULES:

- Never change any classifier prediction.
- Explain the message and each URL separately.
- Compare the message prediction with every successfully
  analyzed URL prediction.
- State agreements and disagreements accurately.
- Never average confidence scores.
- Confidence is a model score, not proof or a
  real-world probability.
- A trusted-domain override is not proof that a message
  or website is safe.
- Explain supplied SHAP factors in plain English.
- Use human_readable_feature when available.
- Preserve the original technical feature names and values.
- Never invent indicators, sender details or URL properties.
- Never claim that a website was visited or verified.
- If URL analysis failed, mention that.
- If no URLs were extracted, state that clearly.
- Give practical safety advice.

Use ALL these headings:

INVESTIGATION SUMMARY:
Summarize the message and overall findings.

{message_type} ANALYSIS:
Explain the message classification and its strongest
available evidence in everyday language.

URL ANALYSIS:
Explain the results of each analyzed URL.
If no URLs were found, state that clearly.

CROSS-CHECK:
Explain whether the message and URL predictions agree
or disagree. Do not hide disagreements.

OVERALL RISK INTERPRETATION:
Explain what the findings mean without making guarantees.

RECOMMENDED ACTIONS:
Give practical steps the user should take.

TECHNICAL EXPLANATION (SHAP):
List important supplied feature names and SHAP values
when available. Do not invent missing values.

Keep the report under 250 words.
Use short paragraphs and natural language.
Avoid repeating information.
"""

    print("\n--- COMBINED REPORT DEBUG ---")
    print("Prompt characters:", len(prompt))
    print("Prompt words:", len(prompt.split()))
    print("-----------------------------")

    return get_llm_response(
        prompt,
        max_tokens=1200
    )

# ============================================================
# 8. CONNECTION TEST
# ============================================================

if __name__ == "__main__":

    print("\nTesting OpenRouter connection...")

    try:

        answer = get_llm_response(
            "Reply with exactly: OpenRouter connection successful.",
            max_tokens=500
        )

        print("\nConnection response:")
        print(answer)

    except Exception as error:

        print("\nConnection failed:")
        print(type(error).__name__, str(error))
