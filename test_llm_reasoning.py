
from llm_client import analyze_detection_result

sample_result = {
    "modality": "SMS",
    "prediction": "PHISHING",
    "confidence": 85.5,
    "risk_level": "HIGH",
    "risk_score": 85.5,
    "model": "XGBoost",
    "explanation": "Suspicious URL and urgency-related indicators.",
    "explanation_factors": [
        "Contains a suspicious URL",
        "Uses urgent language",
        "Requests account verification"
    ]
}

print("\nSending sample detection result to LLM...")

analysis = analyze_detection_result(sample_result)

print("\n" + "=" * 60)
print("AI-ASSISTED PHISHING ANALYSIS")
print("=" * 60)

print(analysis)
