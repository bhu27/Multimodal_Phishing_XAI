
import { useEffect, useState } from "react";
import {
  ShieldCheck,
  LayoutDashboard,
  ScanSearch,
  Globe,
  Mail,
  MessageSquare,
  Activity,
  Settings,
  Bell,
  ChevronRight,
  ArrowUpRight,
  AlertTriangle,
  CheckCircle2,
  LoaderCircle,
  Sparkles,
  ShieldAlert,
  Clock3,
  Trash2,
  LockKeyhole,
  Zap,
  Server,
  ExternalLink,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:5000/api/analyze";
const HEALTH_URL = "http://127.0.0.1:5000/api/health";

const modes = [
  { id: "URL", label: "Website URL", icon: Globe },
  { id: "EMAIL", label: "Email", icon: Mail },
  { id: "SMS", label: "SMS", icon: MessageSquare },
];

const samples = {
  URL: "https://secure-bank-account-verify.example.com/login",
  EMAIL: `Subject: Urgent Account Verification Required
From: security@example-mail.com

Your bank account will be suspended.
Verify your account immediately:
https://secure-bank-account-verify.example.com/login

Do not ignore this message.`,
  SMS: `URGENT! Your bank account will be blocked.
Verify immediately:
https://secure-bank-account-verify.example.com/login`,
};

const placeholders = {
  URL: "Paste a website URL here, e.g. https://example.com",
  EMAIL:
    "Paste the complete email here, including subject, sender and message body if available...",
  SMS: "Paste the SMS message you received here...",
};

function formatImpact(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "Not available";
  return `${number > 0 ? "+" : ""}${number.toFixed(4)}`;
}

function ResultCard({ result, title }) {
  if (!result) return null;

  const isPhishing =
    String(result.prediction || "").toUpperCase() === "PHISHING";
  const confidence = Number(result.confidence ?? 0);
  const factors = Array.isArray(result.explanation_factors)
    ? result.explanation_factors
    : [];

  const maxImpact = Math.max(
    0.000001,
    ...factors.map((factor) =>
      Math.abs(Number(factor.shap_impact ?? factor.shap_value ?? 0))
    )
  );

  return (
    <div className="result-card">
      <div className="result-card-top">
        <div>
          <span className="result-modality">
            {title || result.modality || "DETECTION"}
          </span>
          {result.model && (
            <div className="model-caption">{result.model} model</div>
          )}
        </div>

        <span className={`risk-pill ${isPhishing ? "danger" : "safe"}`}>
          {isPhishing ? (
            <ShieldAlert size={14} />
          ) : (
            <ShieldCheck size={14} />
          )}
          {result.prediction || "UNKNOWN"}
        </span>
      </div>

      <div className="result-confidence">
        <div>
          <span className="muted-label">Model confidence</span>
          <h2>
            {confidence.toFixed(2)}
            <small>%</small>
          </h2>
        </div>
        <div className={`confidence-icon ${isPhishing ? "danger-text" : "safe-text"}`}>
          {isPhishing ? (
            <AlertTriangle size={22} />
          ) : (
            <CheckCircle2 size={22} />
          )}
        </div>
      </div>

      <div className="progress-track">
        <div
          className={`progress-fill ${isPhishing ? "danger-fill" : "safe-fill"}`}
          style={{
            width: `${Math.min(100, Math.max(0, confidence))}%`,
          }}
        />
      </div>

      <div className="probability-grid">
        <div>
          <span>Phishing probability</span>
          <strong>{Number(result.phishing_probability ?? 0).toFixed(2)}%</strong>
        </div>
        <div>
          <span>Legitimate probability</span>
          <strong>
            {Number(result.legitimate_probability ?? 0).toFixed(2)}%
          </strong>
        </div>
      </div>

      <div className="result-details">
        <div>
          <span>Risk level</span>
          <strong>{result.risk_level || "Not provided"}</strong>
        </div>
        <div>
          <span>Risk score</span>
          <strong>
            {result.risk_score ?? "—"}
            {result.risk_score !== undefined ? "%" : ""}
          </strong>
        </div>
        <div>
          <span>Class ID</span>
          <strong>{result.class_id ?? "—"}</strong>
        </div>
      </div>

      {result.url && (
        <div className="analyzed-url">
          <span className="muted-label">Analyzed URL</span>
          <p>{result.url}</p>
        </div>
      )}

      {result.explanation && (
        <div className="explanation-box">
          <span className="muted-label">Model explanation</span>
          <p>{result.explanation}</p>
        </div>
      )}

      {factors.length > 0 && (
        <div className="factor-section">
          <div className="factor-heading">
            <span className="muted-label">SHAP explanation factors</span>
            <span className="factor-count">{factors.length} factors</span>
          </div>

          <p className="factor-note">
            These features influenced the model's prediction. Direction shows
            which class each feature supports.
          </p>

          {factors.slice(0, 6).map((factor, index) => {
            const impact = Number(
              factor.shap_impact ?? factor.shap_value ?? 0
            );
            const magnitude = Math.abs(impact);
            const width = (magnitude / maxImpact) * 100;
            const direction = String(factor.direction || "").toUpperCase();
            const supportsPhishing = direction === "PHISHING";

            return (
              <div className="shap-factor" key={`${factor.feature || "factor"}-${index}`}>
                <div className="shap-factor-top">
                  <span className="shap-feature-name">
                    {factor.description || factor.feature || `Factor ${index + 1}`}
                  </span>
                  <span
                    className={`shap-direction ${
                      supportsPhishing ? "phishing-direction" : "legitimate-direction"
                    }`}
                  >
                    {direction || "UNKNOWN"}
                  </span>
                </div>

                <div className="shap-bar-track">
                  <div
                    className={`shap-bar ${
                      supportsPhishing ? "phishing-bar" : "legitimate-bar"
                    }`}
                    style={{ width: `${width}%` }}
                  />
                </div>

                <div className="shap-factor-meta">
                  <span>SHAP impact: {formatImpact(impact)}</span>
                  {factor.value !== undefined && (
                    <span>Feature value: {String(factor.value)}</span>
                  )}
                  {factor.importance_percent !== undefined && (
                    <span>
                      Importance: {Number(factor.importance_percent).toFixed(2)}%
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function UrlInvestigation({ investigation }) {
  if (!investigation) return null;

  const urls = Array.isArray(investigation.url_results)
    ? investigation.url_results
    : [];

  const extractedUrls = Array.isArray(investigation.extracted_urls)
    ? investigation.extracted_urls
    : [];

  if (extractedUrls.length === 0 && urls.length === 0) return null;

  return (
    <div className="report-card url-investigation-card">
      <div className="report-title">
        <div className="report-icon">
          <Globe size={19} />
        </div>
        <div>
          <h3>Extracted URL investigation</h3>
          <p>URLs independently analyzed by the URL detection model</p>
        </div>
      </div>

      {extractedUrls.length > 0 && (
        <div className="extracted-url-list">
          <span className="muted-label">
            Extracted URLs ({extractedUrls.length})
          </span>
          {extractedUrls.map((url, index) => (
            <div className="extracted-url" key={`${url}-${index}`}>
              <span>{url}</span>
              <span className="url-index">URL {index + 1}</span>
            </div>
          ))}
        </div>
      )}

      
{urls.length > 0 ? (
  <div className="url-result-list">
    {urls.map((item, index) => {
      const assessment = investigation.url_assessments?.[index];

      return (
        <div
          className="url-result-item"
          key={`${item.url || index}-${index}`}
        >
          <div className="url-result-heading">
            <strong>URL {index + 1} detection</strong>
            <span className="url-result-status">
              {item.status || "Processed"}
            </span>
          </div>

          <ResultCard
            result={item.detection_result}
            title="URL DETECTION"
          />

          {assessment?.reason && (
            <p className="url-assessment-reason">
              <AlertTriangle size={14} />
              {assessment.reason}
            </p>
          )}
        </div>
      );
    })}
  </div>
) : (
  <p className="empty-note">
    URLs were extracted, but no URL detection result was returned.
  </p>
)}
    </div>
  );
}


function AgentAssessment({ assessment }) {
  if (!assessment) return null;

  const status = assessment.review_status || "ASSESSMENT AVAILABLE";
  const needsReview = status.toUpperCase() === "NEEDS_REVIEW";

  return (
    <div className="report-card">
      <div className="report-title">
        <div className="report-icon">
          <ShieldAlert size={19} />
        </div>
        <div>
          <h3>Agentic AI assessment</h3>
          <p>Cross-check and investigation status</p>
        </div>
      </div>

      <div
        className={`assessment-status ${
          needsReview ? "review-needed" : "review-normal"
        }`}
      >
        {needsReview ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />}
        {status}
      </div>

      <p className="assessment-reason">
        {assessment.reason || "The agent completed its investigation."}
      </p>

      {assessment.predictions_disagree !== undefined && (
        <div className="disagreement-row">
          <span>Prediction disagreement</span>
          <strong
            className={
              assessment.predictions_disagree ? "danger-text" : "safe-text"
            }
          >
            {assessment.predictions_disagree ? "Detected" : "Not detected"}
          </strong>
        </div>
      )}
    </div>
  );
}

function LLMReport({ result }) {
  const llmStatus = String(result?.llm_status || "UNKNOWN").toUpperCase();
  const report = result?.ai_analysis;
  const succeeded = llmStatus === "SUCCESS";

  return (
    <div className="report-card">
      <div className="report-title">
        <div className="report-icon purple">
          <Sparkles size={19} />
        </div>
        <div>
          <h3>AI investigation report</h3>
          <p>OpenRouter language model analysis</p>
        </div>
        <span className={`llm-status ${succeeded ? "llm-success" : "llm-failed"}`}>
          {llmStatus}
        </span>
      </div>

      {succeeded && report ? (
        <div className="ai-report-text">{report}</div>
      ) : (
        <div className="llm-unavailable">
          <AlertTriangle size={17} />
          <div>
            <strong>AI-generated report unavailable</strong>
            <p>
              The language model did not return a successful response for this
              request. The URL and message classifier results and their SHAP
              explanations are still available above.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

function App() {
  const [activeMode, setActiveMode] = useState("URL");
  const [inputText, setInputText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [backendOnline, setBackendOnline] = useState(false);
  const [healthChecked, setHealthChecked] = useState(false);

  useEffect(() => {
    let mounted = true;

    const checkBackend = async () => {
      try {
        const response = await fetch(HEALTH_URL);
        const data = await response.json();

        if (mounted) {
          setBackendOnline(response.ok && data.status === "SUCCESS");
          setHealthChecked(true);
        }
      } catch {
        if (mounted) {
          setBackendOnline(false);
          setHealthChecked(true);
        }
      }
    };

    checkBackend();
    const intervalId = window.setInterval(checkBackend, 15000);

    return () => {
      mounted = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const selectMode = (mode) => {
    setActiveMode(mode);
    setInputText("");
    setResult(null);
    setError("");
  };

  const analyzeInput = async () => {
    if (!inputText.trim()) {
      setError("Please enter content to analyze.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          modality: activeMode,
          input_text: inputText.trim(),
        }),
      });

      const data = await response.json();

      if (!response.ok || data.status === "FAILED") {
        throw new Error(data.error || "Analysis could not be completed.");
      }

      setResult(data);
    } catch (err) {
      const message = String(err.message || "");

      setError(
        message.includes("Failed to fetch")
          ? "Cannot connect to Flask. Start your backend at http://127.0.0.1:5000."
          : message
      );
    } finally {
      setLoading(false);
    }
  };

  const clearInput = () => {
    setInputText("");
    setError("");
    setResult(null);
  };

  const mainDetection = result?.detection_result;

  const investigation =
    activeMode === "SMS"
      ? result?.sms_investigation
      : activeMode === "EMAIL"
        ? result?.email_investigation
        : null;

  const agentAssessment = result?.agent_assessment;
  const showResults = Boolean(result);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>
          <div>
            <h2>
              PhishGuard<span>AI</span>
            </h2>
            <p>INTELLIGENCE PLATFORM</p>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>
        <nav className="nav-menu">
          <button className="nav-item active">
            <LayoutDashboard size={18} /> Overview
          </button>
          <button
            className="nav-item"
            onClick={() =>
              document
                .getElementById("analyzer")
                ?.scrollIntoView({ behavior: "smooth" })
            }
          >
            <ScanSearch size={18} /> Threat Analyzer
          </button>
        </nav>

        <div className="sidebar-label second-label">DETECTION MODULES</div>
        <nav className="nav-menu">
          {modes.map((mode) => {
            const Icon = mode.icon;
            return (
              <button
                className={`nav-item ${
                  activeMode === mode.id ? "selected" : ""
                }`}
                key={mode.id}
                onClick={() => selectMode(mode.id)}
              >
                <Icon size={18} /> {mode.label}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span
              className={`online-dot ${
                backendOnline ? "" : "offline-dot"
              }`}
            />
            <div>
              <strong>Detection engine</strong>
              <small>
                {!healthChecked
                  ? "Checking connection..."
                  : backendOnline
                    ? "Backend connected"
                    : "Backend disconnected"}
              </small>
            </div>
          </div>
          <button className="nav-item">
            <Settings size={18} /> Settings
          </button>
          <div className="sidebar-footer">
            MULTI-MODAL PHISHING DETECTION
            <br />
            WITH EXPLAINABLE AI
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              Workspace <ChevronRight size={13} /> Overview
            </div>
            <h1>Security Overview</h1>
          </div>
          <div className="topbar-right">
            <div
              className={`system-status ${
                backendOnline ? "" : "system-offline"
              }`}
            >
              <span
                className={`online-dot ${
                  backendOnline ? "" : "offline-dot"
                }`}
              />
              {backendOnline ? "System operational" : "Backend offline"}
            </div>
            <button className="icon-button" aria-label="Notifications">
              <Bell size={19} />
            </button>
            <div className="avatar">PG</div>
          </div>
        </header>

        <section className="welcome-section">
          <div>
            <div className="eyebrow">
              <Sparkles size={14} /> AI-POWERED THREAT DETECTION
            </div>
            <h2>
              Stay one step ahead of <span>phishing threats.</span>
            </h2>
            <p>
              Analyze suspicious URLs, emails and SMS messages with explainable
              AI and intelligent investigation.
            </p>
          </div>
          <div className="welcome-decoration">
            <ShieldCheck size={76} strokeWidth={1.1} />
          </div>
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-icon blue">
              <ScanSearch size={20} />
            </div>
            <span>Detection modules</span>
            <strong>03</strong>
            <small>URL · EMAIL · SMS</small>
          </div>
          <div className="stat-card">
            <div className="stat-icon purple">
              <Zap size={20} />
            </div>
            <span>AI investigation</span>
            <strong>Active</strong>
            <small>Agentic orchestration</small>
          </div>
          <div className="stat-card">
            <div className="stat-icon green">
              <Activity size={20} />
            </div>
            <span>Explainability</span>
            <strong>SHAP</strong>
            <small>Human-readable factors</small>
          </div>
        </section>

        <section className="analyzer-section" id="analyzer">
          <div className="section-heading">
            <div>
              <div className="eyebrow">THREAT ANALYSIS</div>
              <h2>Analyze suspicious content</h2>
              <p>
                Choose a detection type and submit content for investigation.
              </p>
            </div>
            <div className="secure-tag">
              <LockKeyhole size={14} /> Private analysis
            </div>
          </div>

          <div className="analyzer-card">
            <div className="mode-tabs">
              {modes.map((mode) => {
                const Icon = mode.icon;
                return (
                  <button
                    key={mode.id}
                    className={`mode-tab ${
                      activeMode === mode.id ? "active" : ""
                    }`}
                    onClick={() => selectMode(mode.id)}
                  >
                    <Icon size={18} />
                    <span>{mode.label}</span>
                  </button>
                );
              })}
            </div>

            <div className="input-area">
              <div className="input-label-row">
                <label htmlFor="analysis-input">
                  {activeMode === "URL"
                    ? "Website address"
                    : activeMode === "EMAIL"
                      ? "Email content"
                      : "SMS message"}
                </label>
                <span className="input-type-label">
                  {activeMode} DETECTION
                </span>
              </div>

              <textarea
                id="analysis-input"
                value={inputText}
                onChange={(event) => setInputText(event.target.value)}
                placeholder={placeholders[activeMode]}
                rows={activeMode === "URL" ? 3 : 7}
              />

              <div className="input-footer">
                <span>{inputText.length} characters</span>
                <div className="input-actions">
                  <button
                    className="text-button"
                    onClick={() => {
                      setInputText(samples[activeMode]);
                      setError("");
                      setResult(null);
                    }}
                  >
                    <Sparkles size={14} /> Try sample
                  </button>
                  <button className="text-button clear-button" onClick={clearInput}>
                    <Trash2 size={14} /> Clear
                  </button>
                </div>
              </div>
            </div>

            {error && (
              <div className="error-message">
                <AlertTriangle size={17} /> {error}
              </div>
            )}

            <div className="analyze-footer">
              <div className="privacy-note">
                <LockKeyhole size={14} /> Your content is analyzed by the
                selected detection model.
              </div>
              <button
                className="analyze-button"
                onClick={analyzeInput}
                disabled={loading || !inputText.trim()}
              >
                {loading ? (
                  <>
                    <LoaderCircle className="spin" size={18} /> Analyzing...
                  </>
                ) : (
                  <>
                    <ScanSearch size={18} /> Analyze content{" "}
                    <ArrowUpRight size={17} />
                  </>
                )}
              </button>
            </div>
          </div>
        </section>

        {loading && (
          <div className="loading-panel">
            <LoaderCircle className="spin" size={26} />
            <div>
              <strong>Investigating your content...</strong>
              <p>
                Running detection models, extracting explanations and
                coordinating the AI agent.
              </p>
            </div>
          </div>
        )}

        {showResults && (
          <section className="results-section">
            <div className="section-heading">
              <div>
                <div className="eyebrow">ANALYSIS OUTPUT</div>
                <h2>Investigation results</h2>
                <p>
                  Results returned by your Flask detection and investigation
                  pipeline.
                </p>
              </div>
              <span className="success-tag">
                <CheckCircle2 size={15} /> Detection completed
              </span>
            </div>

            <div className="results-grid">
              {mainDetection ? (
                <ResultCard
                  result={mainDetection}
                  title={`${activeMode} DETECTION`}
                />
              ) : (
                <div className="result-card">
                  <p>
                    The API returned a response, but no main detection result
                    was found.
                  </p>
                </div>
              )}
            </div>

            {investigation && (
              <UrlInvestigation investigation={investigation} />
            )}

            <AgentAssessment assessment={agentAssessment} />

            <LLMReport result={result} />

            <details className="raw-response">
              <summary>View complete API response</summary>
              <pre>{JSON.stringify(result, null, 2)}</pre>
            </details>
          </section>
        )}

        <footer className="page-footer">
          <span>
            PhishGuard AI · Multi-Modal Phishing Detection with XAI
          </span>
          <span>
            <Clock3 size={13} /> AI-assisted analysis · Always verify
            independently
          </span>
        </footer>
      </main>
    </div>
  );
}

export default App;
