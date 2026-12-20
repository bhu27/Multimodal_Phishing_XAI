
from agentic_orchestrator import analyze_input


def run_test(modality, sample_input):

    print("\n" + "=" * 70)
    print(f"TESTING {modality} THROUGH AGENTIC ORCHESTRATOR")
    print("=" * 70)

    try:
        result = analyze_input(sample_input, modality)

        print("\nDETECTION RESULT:")
        print("Prediction:", result["detection_result"]["prediction"])
        print("Confidence:", result["detection_result"]["confidence"])
        print("Risk:", result["detection_result"]["risk_level"])

        print("\nAGENT ASSESSMENT:")
        print("Review status:", result["agent_assessment"]["review_status"])
        print("Reason:", result["agent_assessment"]["reason"])

        print("\nLLM STATUS:", result["llm_status"])

        print("\nAI ANALYSIS:")
        print(result["ai_analysis"])

        if result["status"] == "SUCCESS":
            if result["llm_status"] == "SUCCESS":
                print(f"\n{modality} TEST PASSED")
            else:
                print(f"\n{modality} DETECTION PASSED, LLM UNAVAILABLE")

    except Exception as error:
        print(f"\n{modality} TEST FAILED:", error)


if __name__ == "__main__":

    url_sample = (
        "http://secure-bank-account-verify.example.com/login"
    )

    email_sample = """
Subject: Urgent Account Verification Required

Dear Customer,

Your bank account will be suspended unless you verify
your identity immediately.

Click here to verify your account:
http://secure-bank-account-verify.example.com/login

Please provide your account credentials to avoid suspension.

Regards,
Security Team
"""

    sms_sample = """
ALERT: Your bank account will be blocked today.
Verify your account immediately:
https://secure-bank-account-verify.example.com/login
"""

    run_test("URL", url_sample)
    run_test("EMAIL", email_sample)
    run_test("SMS", sms_sample)
