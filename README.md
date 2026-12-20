# 🛡️ Multi-Modal Phishing Detection System with Explainable AI (XAI) and Agentic AI

An intelligent phishing detection system that analyzes **URLs, Emails, and SMS messages** using Machine Learning, Explainable AI (SHAP), and Agentic AI to identify potential cyber threats and provide contextual investigation reports.

---

## 📌 Overview

Phishing attacks are increasingly distributed through multiple communication channels, including malicious URLs, emails, and SMS messages. Traditional detection systems often focus on individual communication modalities, limiting their ability to identify threats across different platforms.

This project presents a **Multi-Modal Phishing Detection System** that integrates three independent detection pipelines into a unified application.

The system combines machine learning-based classification with SHAP-based explainability and an Agentic AI orchestration layer. It analyzes suspicious content, extracts embedded URLs from emails and SMS messages, cross-checks detection results, and generates contextual investigation reports using an integrated Large Language Model (LLM).

The objective is to improve phishing detection, prediction transparency, and contextual threat analysis through a modular and extensible architecture.

## ✨ Key Features

- **Multi-Modal Detection:** Analyzes URLs, emails, and SMS messages independently.
- **Machine Learning Classification:** Uses trained ML models to identify legitimate and potentially malicious content.
- **Explainable AI (XAI):** Integrates SHAP to interpret model predictions and identify influential features.
- **Agentic AI Integration:** Coordinates detection modules and supports contextual investigation.
- **LLM-Assisted Reasoning:** Generates contextual explanations and investigation summaries.
- **Cross-Modal Verification:** Extracts embedded URLs from emails and SMS messages and sends them for independent URL analysis.
- **Risk Assessment:** Combines detection findings to support threat assessment and review.
- **Unified Dashboard:** Provides a centralized interface for analyzing different communication channels.
- **Modular Architecture:** Maintains independent detection pipelines for easier development and extension.

## 🏗️ System Architecture

The system consists of three independent detection branches integrated through an Agentic AI orchestration layer.

![System Architecture](docs/images/system-architecture.webp)

### 1. URL Phishing Detection

- Extracts 35 relevant URL-based features.
- Processes URL characteristics for classification.
- Uses machine learning models including XGBoost, Random Forest, LightGBM, and Logistic Regression.
- Applies SHAP to interpret influential URL features.

### 2. Email Phishing Detection

- Processes email content and numerical features.
- Performs text preprocessing and feature extraction.
- Uses Logistic Regression for classification.
- Supports SHAP-based prediction explanations.

### 3. SMS Phishing Detection

- Processes SMS content using text and numerical features.
- Uses word-level and character-level text representations.
- Evaluates models including Logistic Regression, Random Forest, SVM, and XGBoost.
- Supports explainability through the system's SHAP analysis pipeline.

### 4. Agentic AI Integration

The Agentic AI component acts as the orchestration layer connecting the individual detection modules.

Its responsibilities include:

- Coordinating URL, email, and SMS detection workflows.
- Extracting URLs embedded within emails and SMS messages.
- Sending extracted URLs to the URL detection pipeline.
- Cross-checking message and URL predictions.
- Supporting risk assessment and review decisions.
- Integrating LLM-based contextual reasoning.
- Generating investigation summaries alongside model explanations.

## 🔄 Agentic Investigation Workflow

The following workflow illustrates how emails and SMS messages are investigated through message classification, embedded URL extraction, independent URL analysis, and combined threat assessment.

![Agentic Investigation Workflow](docs/images/agentic-workflow.webp)

## 🖥️ Application Interface

The system provides a centralized security operations dashboard for accessing the different detection modules.

![Application Dashboard](docs/images/application-dashboard.webp)

The dashboard includes:

- Overview and security monitoring.
- Website URL analysis.
- Email analysis.
- SMS analysis.
- Scan history.
- Detection engine information.
- Explainability and investigation features.

## 📊 Model Performance and Evaluation

The following figure presents the internal and external detection accuracy values across the three modalities.

![Internal vs External Detection Accuracy](docs/images/detection-accuracy.webp)

### Accuracy Comparison

| Detection Category | Internal Accuracy | External Accuracy |
|---|---:|---:|
| URL | 99.50% | 93.50% |
| Email | 99.03% | 90.50% |
| SMS | 89.39% | 80.62% |

The comparison illustrates the difference between internal and external evaluation performance across the three detection categories.

External evaluation is important for examining model performance beyond the internal evaluation data.

*Note: Accuracy values are reported from the project's evaluation results. Refer to the corresponding evaluation notebooks for dataset sizes, split methodology, and detailed metrics.*

## 🧠 Explainable AI (XAI)

The system incorporates SHAP (SHapley Additive exPlanations) to improve the interpretability of machine learning predictions.

SHAP helps identify the contribution of individual features towards a model's prediction, providing insight into why an input was classified as legitimate or potentially malicious.

Relevant features include:

- URL structure and lexical characteristics.
- Suspicious words and phrases in emails.
- SMS text patterns.
- Numerical and textual features used by individual detection models.

This provides additional transparency beyond the classification result.

## 🤖 Agentic AI and LLM Integration

The Agentic AI component introduces an orchestration layer that coordinates the individual detection pipelines.

The architecture includes:

- `agentic_orchestrator.py` – Manages the detection and investigation workflow.
- `llm_client.py` – Handles communication with the configured Large Language Model.

The LLM integration supports contextual reasoning and investigation report generation using detection findings and available explanations.

The Agentic AI layer complements the machine learning predictions rather than replacing the underlying classification models.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Explainable AI | SHAP |
| Natural Language Processing | TF-IDF |
| Agentic AI | Python-based orchestration |
| LLM Integration | LLM API |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 📁 Project Structure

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
├── models/
│
├── url_dataset/
├── email_dataset/
├── sms_dataset/
│
├── notebooks/
│
├── tests/
│
├── frontend/
│
├── docs/
│   └── images/
│
├── requirements.txt
├── environment.yml
├── .gitignore
├── .gitattributes
└── README.md
```

*The structure represents the main project components. Additional files and subdirectories may be present.*

## ⚙️ Installation and Setup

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

Activate the environment.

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

Alternatively, to recreate the Conda environment:

```bash
conda env create -f environment.yml
conda activate url
```

### 5. Configure LLM Credentials

Configure the required LLM API credentials using environment variables.

Do not upload API keys or `.env` files containing sensitive credentials to GitHub.

### 6. Run the Application

Start the Flask backend using the project's configured application entry point and launch the frontend according to its setup instructions.

## 🎯 Project Objectives

1. Develop a phishing detection system supporting URLs, emails, and SMS.
2. Apply machine learning techniques for malicious content classification.
3. Improve prediction transparency using SHAP-based explainability.
4. Integrate Agentic AI for coordinated and contextual threat investigation.
5. Cross-check embedded URLs within email and SMS messages.
6. Develop a modular and extensible architecture for multi-modal threat detection.

## 🚀 Future Scope

- Integration of additional communication modalities.
- Improved detection of emerging phishing techniques.
- Integration of real-time threat intelligence.
- Enhanced agent-based investigation and contextual reasoning.
- Continuous evaluation against previously unseen phishing samples.
- Improved detection generalization across different datasets.
- Expansion of automated threat investigation capabilities.

## 👩‍💻 Authors

Developed as an academic project by:

- Anjali R Nijagal
- Bhagyashree S
- Bhumika G

## 📄 License

This project is developed for academic and educational purposes.
