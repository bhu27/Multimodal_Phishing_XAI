
from agentic_orchestrator import analyze_input


sample_sms = """
ALERT: Your bank account will be suspended today.

Verify your account immediately using the link below:
https://secure-bank-account-verify.example.com/login

Failure to verify may result in account restriction.
"""


print("\n" + "=" * 65)
print("SMS + URL AGENT INVESTIGATION TEST")
print("=" * 65)

output = analyze_input(sample_sms, "SMS")

investigation = output["sms_investigation"]

print("\n" + "=" * 65)
print("FINAL INVESTIGATION RESULTS")
print("=" * 65)

print("\nModality:", output["modality"])
print("Investigation:", output["investigation_type"])

print(
    "\nSMS prediction:",
    investigation["sms_result"]["prediction"]
)

print(
    "SMS confidence:",
    investigation["sms_result"]["confidence"]
)

print("\nExtracted URLs:", len(investigation["extracted_urls"]))

for index, item in enumerate(investigation["url_results"], start=1):

    print(f"\nURL {index}:", item["url"])
    print("Status:", item["status"])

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
    "Agent assessment:",
    output["agent_assessment"]["review_status"]
)

print("LLM status:", output["llm_status"])

print("\nCOMBINED AI INVESTIGATION:")
print(output["ai_analysis"])
