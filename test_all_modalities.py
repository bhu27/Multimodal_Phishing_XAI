
from agentic_orchestrator import analyze_input
import json

tests = [
    {
        "modality": "URL",
        "input": "https://secure-bank-account-verify.example.com/login"
    },
    {
        "modality": "EMAIL",
        "input": """Subject: Urgent Account Verification Required
From: security@example-mail.com

Your bank account will be suspended.
Verify your account immediately:
https://secure-bank-account-verify.example.com/login

Do not ignore this message."""
    },
    {
        "modality": "SMS",
        "input": """URGENT! Your bank account will be blocked.
Verify immediately:
https://secure-bank-account-verify.example.com/login"""
    }
]

for test in tests:
    print("\n" + "=" * 75)
    print(f"TESTING: {test['modality']}")
    print("=" * 75)

    try:
        result = analyze_input(
            test["input"],
            modality=test["modality"]
        )

        print(json.dumps(result, indent=4, default=str))

    except Exception as error:
        print(f"ERROR: {error}")

    print("\nTEST COMPLETED")
