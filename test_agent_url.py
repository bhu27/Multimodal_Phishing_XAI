from agentic_orchestrator import analyze_input

sample_url = "https://secure-bank-account-verify.example.com/login"

output = analyze_input(sample_url, "URL")

print("\nFINAL URL AGENT RESULT")
print("=" * 60)

print("Agent:", output["agent"])
print("Modality:", output["modality"])
print("Investigation:", output["investigation_type"])

print("\nML Prediction:")
print(output["detection_result"]["prediction"])
print("Confidence:", output["detection_result"]["confidence"])
print("Risk:", output["detection_result"]["risk_level"])

print("\nAgent Assessment:")
print(output["agent_assessment"])

print("\nLLM Status:", output["llm_status"])
print("\nAI Analysis:")
print(output["ai_analysis"])