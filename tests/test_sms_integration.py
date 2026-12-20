
from sms_branch import analyze_sms

sample_sms = """
our bank account has been temporarily suspended.
Verify your account immediately to avoid permanent closure.
Click here: https://secure-bank-account-verify.example.com/login
"""

print("\nRUN 1")
result1 = analyze_sms(sample_sms)

print("\nRUN 2")
result2 = analyze_sms(sample_sms)

print("\nCONSISTENCY CHECK")
print("Prediction 1:", result1["prediction"])
print("Prediction 2:", result2["prediction"])

print("Probability 1:", result1["phishing_probability"])
print("Probability 2:", result2["phishing_probability"])

print(
    "Same prediction:",
    result1["prediction"] == result2["prediction"]
)

print(
    "Same probability:",
    result1["phishing_probability"] == result2["phishing_probability"]
)
