import { Globe, Mail, MessageSquare } from "lucide-react";

export const MODES = [
  {
    id: "URL",
    label: "Website URL",
    shortLabel: "URL",
    tagline: "Domain, entropy & lexical SHAP",
    icon: Globe,
    description: "Inspect domain structure, lexical entropy, and URL SHAP features",
    placeholder: "Paste a suspicious URL, e.g. https://secure-verify-login.example.com/auth",
    inputLabel: "Website address",
  },
  {
    id: "EMAIL",
    label: "Email",
    shortLabel: "Email",
    tagline: "Headers, body & embedded URLs",
    icon: Mail,
    description: "Analyze email text + automatically extract & scan embedded URLs",
    placeholder:
      "Paste the complete email here, including Subject:, From:, and message body...",
    inputLabel: "Email headers & body",
  },
  {
    id: "SMS",
    label: "SMS",
    shortLabel: "SMS",
    tagline: "Smishing lures & link extraction",
    icon: MessageSquare,
    description: "Detect smishing urgency lures and scan any embedded links",
    placeholder: "Paste the SMS message text here...",
    inputLabel: "SMS message content",
  },
];

export const SAMPLE_PRESETS = {
  URL: [
    {
      id: "url-phish",
      label: "Credential Phish",
      tone: "danger",
      value: "https://secure-bank-account-verify.example.com/login?session=89231",
    },
    {
      id: "url-legit",
      label: "Trusted Domain",
      tone: "safe",
      value: "https://www.wikipedia.org/wiki/Transport_Layer_Security",
    },
  ],
  EMAIL: [
    {
      id: "email-phish",
      label: "Urgent Bank Alert",
      tone: "danger",
      value: `Subject: Urgent Account Verification Required
From: security@example-mail.com

Your bank account will be suspended within 24 hours due to unusual activity.
Verify your account immediately using the secure portal below:
https://secure-bank-account-verify.example.com/login

Do not ignore this automated security notice.`,
    },
    {
      id: "email-legit",
      label: "Team Meeting Notes",
      tone: "safe",
      value: `Subject: Q3 Architecture Review Notes & Slides
From: engineering@company-internal.org

Hi team,

Thanks for joining today's architecture sync. I've uploaded the updated sequence diagrams and release checklist to our documentation portal:
https://github.com/docs

Let me know if you have any feedback before Friday's standup.

Best regards,
Platform Engineering`,
    },
  ],
  SMS: [
    {
      id: "sms-phish",
      label: "Bank Block Lure",
      tone: "danger",
      value: `URGENT! Your bank account has been temporarily restricted. Verify immediately to avoid suspension: https://secure-bank-account-verify.example.com/login`,
    },
    {
      id: "sms-legit",
      label: "Delivery Update",
      tone: "safe",
      value: `Hi! Your package #PG-4029 is out for delivery today between 2 PM and 5 PM. Reply STOP to opt out of SMS alerts.`,
    },
  ],
};

/**
 * Lightweight client-side hint to detect when pasted content strongly matches
 * a different modality than the currently selected tab.
 */
export function detectSuggestedModality(text, currentMode) {
  const trimmed = (text || "").trim();
  if (!trimmed || trimmed.length < 6) return null;

  const hasEmailHeaders =
    /(?:^|\n)\s*(?:subject|from|to|reply-to)\s*:/i.test(trimmed);
  if (hasEmailHeaders && currentMode !== "EMAIL") {
    return "EMAIL";
  }

  const singleUrlRegex =
    /^(?:https?:\/\/)?(?:www\.)?[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?::\d+)?(?:[/#?]\S*)?$/i;
  if (singleUrlRegex.test(trimmed) && currentMode !== "URL") {
    return "URL";
  }

  return null;
}

export const DEMO_EMAIL_RESULT = {
  is_demo_preview: true,
  agent: "Phishing Detection Agent",
  status: "SUCCESS",
  modality: "EMAIL",
  investigation_type: "EMAIL_WITH_URL_ANALYSIS",
  llm_status: "SUCCESS",
  detection_result: {
    modality: "EMAIL",
    prediction: "PHISHING",
    class_id: 1,
    confidence: 96.42,
    risk_level: "HIGH",
    risk_score: 96.42,
    phishing_probability: 96.42,
    legitimate_probability: 3.58,
    model: "TF-IDF + Ensemble Classifier",
    explanation:
      "High-urgency credential harvesting language combined with a suspicious multi-hyphen banking domain.",
    explanation_factors: [
      {
        feature: "urgency_suspended",
        description: "Account suspension urgency phrase",
        direction: "PHISHING",
        shap_value: 0.4218,
        importance_percent: 31.4,
      },
      {
        feature: "verify_account_cta",
        description: "Immediate verification call-to-action",
        direction: "PHISHING",
        shap_value: 0.3105,
        importance_percent: 23.1,
      },
      {
        feature: "embedded_login_url",
        description: "Contains external login portal URL",
        direction: "PHISHING",
        shap_value: 0.248,
        importance_percent: 18.5,
      },
      {
        feature: "security_sender_spoof",
        description: "Generic security@ sender domain pattern",
        direction: "PHISHING",
        shap_value: 0.1642,
        importance_percent: 12.2,
      },
      {
        feature: "formal_greeting_absent",
        description: "Impersonal automated notice structure",
        direction: "PHISHING",
        shap_value: 0.109,
        importance_percent: 8.1,
      },
      {
        feature: "standard_charset",
        description: "Normal ASCII text encoding",
        direction: "LEGITIMATE",
        shap_value: -0.089,
        importance_percent: 6.7,
      },
    ],
  },
  email_investigation: {
    extracted_urls: [
      "https://secure-bank-account-verify.example.com/login",
    ],
    url_results: [
      {
        url: "https://secure-bank-account-verify.example.com/login",
        status: "SUCCESS",
        detection_result: {
          modality: "URL",
          url: "https://secure-bank-account-verify.example.com/login",
          prediction: "PHISHING",
          class_id: 1,
          confidence: 94.85,
          risk_level: "HIGH",
          risk_score: 94.85,
          phishing_probability: 94.85,
          legitimate_probability: 5.15,
          model: "XGBoost URL Classifier",
          explanation:
            "Suspicious multi-hyphen subdomain imitating banking authentication combined with high lexical entropy.",
          explanation_factors: [
            {
              feature: "hostname_hyphen_count",
              value: 3,
              description: "Multiple hyphens in subdomain",
              reason: "Phishing kits often chain security keywords with hyphens",
              direction: "PHISHING",
              shap_value: 0.389,
              importance_percent: 34.2,
            },
            {
              feature: "suspicious_keywords",
              value: 3,
              description: "Contains 'secure', 'bank', 'verify'",
              reason: "Brand-impersonation terms present in hostname",
              direction: "PHISHING",
              shap_value: 0.312,
              importance_percent: 27.4,
            },
            {
              feature: "url_entropy",
              value: 4.18,
              description: "Elevated URL Shannon entropy",
              reason: "Longer deceptive path and hostname tokens",
              direction: "PHISHING",
              shap_value: 0.194,
              importance_percent: 17.1,
            },
            {
              feature: "has_https",
              value: 1,
              description: "Uses HTTPS scheme",
              reason: "TLS certificate present (common even on phish sites)",
              direction: "LEGITIMATE",
              shap_value: -0.112,
              importance_percent: 9.8,
            },
          ],
        },
      },
    ],
    url_assessments: [
      {
        url: "https://secure-bank-account-verify.example.com/login",
        review_status: "NEEDS_REVIEW",
        reason:
          "The URL classifier assigned a HIGH risk level (94.85% confidence).",
      },
    ],
  },
  agent_assessment: {
    review_status: "NEEDS_REVIEW",
    predictions_disagree: false,
    reason:
      "Both the Email classifier (96.42%) and the extracted URL classifier (94.85%) independently flagged this message as HIGH-risk PHISHING.",
  },
  ai_analysis: `### Threat Summary
This email exhibits classic **credential-harvesting phishing** indicators. It uses artificial urgency ("suspended within 24 hours") to pressure the recipient into clicking an untrusted login link.

### Key Evidence
- **Deceptive Domain Structure:** The embedded URL uses chained trust keywords (\`secure-bank-account-verify\`) on an unrelated domain.
- **Urgency & Coercion:** Threatening immediate account suspension is a high-signal social engineering pattern.
- **Cross-Branch Consensus:** Both the Email NLP model and URL structural model agree with **>94% confidence**.

### Recommended Actions
1. **Do not click** the embedded verification link or enter credentials.
2. **Verify independently** by navigating directly to your bank's official app or bookmarked website.
3. **Report & delete** the message through your email security team.`,
};
