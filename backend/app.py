
import sys
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Allow backend to import project files
sys.path.insert(0, str(PROJECT_ROOT))

from agentic_orchestrator import analyze_input


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
CORS(app)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "SUCCESS",
        "message": "Phishing Detection API is running.",
        "available_modalities": ["URL", "EMAIL", "SMS"]
    }), 200


# --------------------------------------------------
# PHISHING ANALYSIS
# --------------------------------------------------

@app.route("/api/analyze", methods=["POST"])
def analyze():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "FAILED",
                "error": "Request must contain valid JSON."
            }), 400

        input_text = data.get("input_text", data.get("text", ""))
        modality = data.get("modality", "")

        if not isinstance(input_text, str) or not input_text.strip():
            return jsonify({
                "status": "FAILED",
                "error": "Please enter text or a URL to analyze."
            }), 400

        modality = modality.upper().strip()

        if modality not in ["URL", "EMAIL", "SMS"]:
            return jsonify({
                "status": "FAILED",
                "error": "Modality must be URL, EMAIL or SMS."
            }), 400

        print(f"\nNew {modality} analysis request received.")

        result = analyze_input(
            input_text=input_text.strip(),
            modality=modality
        )

        return jsonify(result), 200

    except Exception as error:
        print("Backend error:", str(error))

        return jsonify({
            "status": "FAILED",
            "error": "An internal error occurred during analysis."
        }), 500


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":

    print("\nMULTI-MODAL PHISHING DETECTION SYSTEM")
    print("FLASK BACKEND STARTING...\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
