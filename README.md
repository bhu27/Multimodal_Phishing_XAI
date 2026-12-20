# Multi-Modal Phishing Detection System with Explainable AI (XAI) and Agentic AI

## Overview

Phishing attacks are increasingly distributed through multiple communication channels, including URLs, emails, and SMS messages. Traditional phishing detection systems often focus on a single modality, limiting their ability to identify threats across different platforms.

This project presents a **Multi-Modal Phishing Detection System** that identifies potentially malicious URLs, emails, and SMS messages using Machine Learning and Explainable AI (XAI). It further incorporates Agentic AI to enhance the analysis process by coordinating detection components and providing contextual reasoning.

The system uses separate detection pipelines for each modality, allowing independent analysis while providing a unified application experience.

## Key Features

- **Multi-Modal Detection:** Identifies phishing threats in URLs, emails, and SMS messages.
- **Machine Learning:** Uses trained classification models to distinguish legitimate and malicious inputs.
- **Explainable AI (XAI):** Integrates SHAP to identify the factors influencing model predictions.
- **Agentic AI Integration:** Uses an agentic orchestration layer to coordinate analysis and LLM-based reasoning.
- **LLM Integration:** Uses an LLM client to support contextual analysis and reasoning.
- **Modular Architecture:** Maintains independent URL, email, and SMS detection pipelines.
- **Unified Analysis:** Supports analysis across all three modalities through the orchestration component.

## System Architecture

The project consists of three independent phishing detection branches integrated with an Agentic AI orchestration layer.

### 1. URL Phishing Detection
- Extracts relevant URL-based features.
- Processes URL characteristics for classification.
- Identifies legitimate and potentially malicious URLs.
- Uses SHAP to interpret prediction factors.

### 2. Email Phishing Detection
- Processes email content and relevant numerical features.
- Uses machine learning and text-based feature extraction.
- Classifies emails as legitimate or phishing/spam.
- Provides SHAP-based explanations for predictions.

### 3. SMS Phishing Detection
- Analyses SMS content using text and numerical features.
- Uses word-level and character-level text representations.
- Classifies messages as legitimate or malicious.
- Provides explainability through SHAP.

### 4. Agentic AI Integration
- Coordinates the individual detection branches.
- Integrates the LLM client for language-model-based reasoning.
- Supports analysis across multiple communication modalities.
- Enhances the detection workflow with contextual reasoning.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Natural Language Processing | TF-IDF |
| Agentic AI | Python-based orchestration |
| LLM Integration | LLM API through LLM client |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Data Processing | Pandas, NumPy |
| Development Tools | Jupyter Notebook, VS Code, Git, GitHub |

## Project Structure

```text
Multimodal_Phishing_XAI/
│
├── url_branch.py
├── email_branch.py
├── sms_branch.py
│
├── agentic_orchestrator.py
├── llm_client.py
│
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── tests/
│
├── url_dataset/
├── email_dataset/
├── sms_dataset/
│
├── models/
│
└── frontend/
```

*The directory structure above represents the main project components. Dataset, model and frontend subdirectories may contain additional files.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bhu27/MultiModal-Phishing-Detector.git
```

### 2. Navigate to the Project Directory

```bash
cd MultiModal-Phishing-Detector
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure LLM Credentials

Configure the required LLM API credentials using environment variables. Do not upload API keys or `.env` files containing secrets to GitHub.

### 6. Run the Application

Run the appropriate application entry point configured in the project to start the backend and frontend.

## Explainable AI (XAI)

The system incorporates SHAP (SHapley Additive exPlanations) to improve the interpretability of machine learning predictions.

SHAP identifies the contribution of individual features towards a prediction, helping users understand why an input was classified as legitimate or malicious.

The explanations help highlight influential characteristics such as:

- URL-related features.
- Suspicious words and phrases in emails.
- SMS text patterns.
- Other numerical and textual features used by the respective detection models.

## Agentic AI

The Agentic AI component introduces an orchestration layer that coordinates the individual detection modules.

The `agentic_orchestrator.py` module manages the detection workflow, while `llm_client.py` handles communication with the configured language model.

This integration aims to provide additional contextual reasoning alongside the predictions and feature-level explanations generated by the machine learning models.

## Project Objectives

1. Develop a phishing detection system supporting URLs, emails, and SMS.
2. Apply machine learning techniques for malicious content classification.
3. Improve prediction transparency using SHAP-based explainability.
4. Integrate Agentic AI for coordinated and contextual threat analysis.
5. Develop a modular and extensible architecture for multi-modal phishing detection.

## Future Scope

- Integration of additional communication modalities.
- Improved detection of emerging phishing techniques.
- Integration of real-time threat intelligence.
- Enhanced agent-based investigation and contextual analysis.
- Continuous evaluation against previously unseen phishing samples.

## Authors

Developed as an academic project by:

- Anjali R Nijagal
- Bhagyashree S
- Bhumika G

## License

This project is developed for academic and educational purposes.
