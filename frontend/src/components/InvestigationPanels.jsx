import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  Bot,
  Check,
  CheckCircle2,
  Copy,
  GitBranch,
  Globe,
  Link2,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  parseInlineTokens,
  parseMarkdownBlocks,
  truncateText,
} from "../utils/formatters";
import { useCardSpotlight } from "../utils/useCursorGlow";
import { EASE_OUT_EXPO, SPRING_SNAPPY } from "../utils/motionConstants";
import { Tooltip } from "./MotionPrimitives";
import { ResultCard } from "./ResultCard";

function InlineMarkdown({ text }) {
  const tokens = parseInlineTokens(text);
  return (
    <>
      {tokens.map((tok, i) => {
        if (tok.type === "bold") return <strong key={i}>{tok.content}</strong>;
        if (tok.type === "code")
          return (
            <code className="inline-code" key={i}>
              {tok.content}
            </code>
          );
        return <span key={i}>{tok.content}</span>;
      })}
    </>
  );
}

export function PipelineTimeline({ result, activeMode }) {
  const spotlight = useCardSpotlight();
  if (!result) return null;

  const investigation =
    activeMode === "SMS"
      ? result.sms_investigation
      : activeMode === "EMAIL"
        ? result.email_investigation
        : null;

  const extractedCount = investigation?.extracted_urls?.length ?? 0;
  const llmSuccess = String(result.llm_status || "").toUpperCase() === "SUCCESS";
  const needsReview =
    String(result.agent_assessment?.review_status || "").toUpperCase() ===
    "NEEDS_REVIEW";

  const steps = [
    {
      label: `${activeMode} Classifier`,
      detail: result.detection_result?.prediction || "Completed",
      status: "done",
    },
    ...(activeMode !== "URL"
      ? [
          {
            label: "URL Extraction",
            detail:
              extractedCount > 0
                ? `${extractedCount} URL${extractedCount > 1 ? "s" : ""} scanned`
                : "No URLs found",
            status: extractedCount > 0 ? "done" : "neutral",
          },
        ]
      : []),
    {
      label: "Agent Cross-Check",
      detail: needsReview ? "Needs Review" : "Normal",
      status: needsReview ? "warn" : "done",
    },
    {
      label: "LLM Synthesis",
      detail: llmSuccess ? "Generated" : "Fallback",
      status: llmSuccess ? "done" : "warn",
    },
  ];

  return (
    <motion.div
      className="pipeline-strip spotlight-card"
      aria-label="Agent execution pipeline"
      {...spotlight}
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: EASE_OUT_EXPO }}
    >
      <div className="pipeline-title">
        <GitBranch size={14} />
        <span>Agent Execution Trace</span>
      </div>
      <div className="pipeline-steps">
        {steps.map((step, index) => (
          <motion.div
            className="pipeline-step-wrap"
            key={step.label}
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: index * 0.07, duration: 0.28 }}
          >
            <motion.div
              className={`pipeline-node status-${step.status}`}
              whileHover={{ y: -2, scale: 1.02 }}
              transition={SPRING_SNAPPY}
            >
              <span className="pipeline-dot" />
              <div>
                <strong>{step.label}</strong>
                <small>{step.detail}</small>
              </div>
            </motion.div>
            {index < steps.length - 1 && (
              <span className="pipeline-connector" aria-hidden="true" />
            )}
          </motion.div>
        ))}
      </div>
    </motion.div>
  );
}

export function UrlInvestigation({ investigation, compactShap }) {
  const [selectedIndex, setSelectedIndex] = useState(0);
  const spotlight = useCardSpotlight();

  if (!investigation) return null;

  const urls = Array.isArray(investigation.url_results)
    ? investigation.url_results
    : [];
  const extractedUrls = Array.isArray(investigation.extracted_urls)
    ? investigation.extracted_urls
    : [];

  if (extractedUrls.length === 0 && urls.length === 0) return null;

  const safeIndex = Math.min(selectedIndex, Math.max(0, urls.length - 1));
  const activeItem = urls[safeIndex];
  const activeAssessment = investigation.url_assessments?.[safeIndex];

  return (
    <motion.div
      className="report-card url-investigation-card spotlight-card"
      {...spotlight}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.1 }}
      transition={{ duration: 0.4, ease: EASE_OUT_EXPO }}
    >
      <div className="report-title">
        <div className="report-icon cyan">
          <Globe size={19} />
        </div>
        <div>
          <h3>Extracted URL investigation</h3>
          <p>
            {extractedUrls.length} unique URL
            {extractedUrls.length === 1 ? "" : "s"} extracted and independently
            verified by the URL classifier
          </p>
        </div>
        <span className="count-pill tabular-nums">{extractedUrls.length} URLs</span>
      </div>

      {extractedUrls.length > 0 && (
        <div className="extracted-url-chips">
          {extractedUrls.map((url, index) => {
            const matchedResult = urls[index];
            const verdict = matchedResult?.detection_result?.prediction;
            const isPhish =
              String(verdict || "").toUpperCase() === "PHISHING";
            const isSelected = index === safeIndex;

            return (
              <Tooltip
                content={url}
                key={`${url}-${index}`}
                placement="top"
                fullWidth
              >
                <motion.button
                  type="button"
                  className={`url-selector-chip ${isSelected ? "selected" : ""}`}
                  onClick={() => setSelectedIndex(index)}
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.99 }}
                  transition={SPRING_SNAPPY}
                >
                  <span className="url-chip-index">
                    <Link2 size={13} /> URL {index + 1}
                  </span>
                  <span className="url-chip-text mono-text">
                    {truncateText(url, 48)}
                  </span>
                  {verdict ? (
                    <span
                      className={`mini-verdict ${isPhish ? "danger" : "safe"}`}
                    >
                      {verdict}
                    </span>
                  ) : (
                    <span className="mini-verdict neutral">
                      {matchedResult?.status || "Queued"}
                    </span>
                  )}
                </motion.button>
              </Tooltip>
            );
          })}
        </div>
      )}

      {urls.length > 0 && activeItem ? (
        <AnimatePresence mode="wait">
          <motion.div
            key={`${activeItem.url}-${safeIndex}`}
            className="url-result-active"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.22 }}
          >
            <div className="url-result-heading">
              <div>
                <strong>URL {safeIndex + 1} detailed inspection</strong>
                <span className="mono-text url-full-preview">{activeItem.url}</span>
              </div>
              <span
                className={`url-result-status ${
                  activeItem.status === "FAILED" ? "danger-text" : "safe-text"
                }`}
              >
                {activeItem.status || "Processed"}
              </span>
            </div>

            {activeItem.detection_result ? (
              <ResultCard
                result={activeItem.detection_result}
                title={`EXTRACTED URL ${safeIndex + 1}`}
                compactShap={compactShap}
              />
            ) : (
              <div className="error-message inline-error">
                <AlertTriangle size={16} />
                <span>{activeItem.error || "URL analysis failed."}</span>
              </div>
            )}

            {activeAssessment?.reason && (
              <p className="url-assessment-reason">
                <AlertTriangle size={14} />
                <span>{activeAssessment.reason}</span>
              </p>
            )}
          </motion.div>
        </AnimatePresence>
      ) : (
        <p className="empty-note">
          URLs were extracted, but no URL detection result was returned.
        </p>
      )}
    </motion.div>
  );
}

export function AgentAssessment({ assessment }) {
  const spotlight = useCardSpotlight();
  if (!assessment) return null;

  const status = String(assessment.review_status || "ASSESSMENT AVAILABLE");
  const needsReview = status.toUpperCase() === "NEEDS_REVIEW";

  return (
    <motion.div
      className="report-card assessment-card spotlight-card"
      {...spotlight}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.4, ease: EASE_OUT_EXPO }}
    >
      <div className="report-title">
        <div className={`report-icon ${needsReview ? "amber" : "green"}`}>
          {needsReview ? <ShieldAlert size={19} /> : <ShieldCheck size={19} />}
        </div>
        <div>
          <h3>Agentic AI assessment</h3>
          <p>Automated confidence threshold &amp; cross-modality verification</p>
        </div>
        <span
          className={`assessment-status ${
            needsReview ? "review-needed" : "review-normal"
          }`}
        >
          {needsReview ? (
            <AlertTriangle size={13} />
          ) : (
            <CheckCircle2 size={13} />
          )}
          {status}
        </span>
      </div>

      <p className="assessment-reason">
        {assessment.reason || "The agent completed its investigation."}
      </p>

      {assessment.predictions_disagree !== undefined && (
        <div className="disagreement-row">
          <span>Cross-modality prediction disagreement</span>
          <strong
            className={
              assessment.predictions_disagree ? "danger-text" : "safe-text"
            }
          >
            {assessment.predictions_disagree
              ? "Detected (Message vs. URL conflict)"
              : "Consistent across analyzers"}
          </strong>
        </div>
      )}
    </motion.div>
  );
}

export function LLMReport({ result }) {
  const [copied, setCopied] = useState(false);
  const spotlight = useCardSpotlight();
  const llmStatus = String(result?.llm_status || "UNKNOWN").toUpperCase();
  const report = result?.ai_analysis;
  const succeeded = llmStatus === "SUCCESS";
  const blocks = succeeded && report ? parseMarkdownBlocks(report) : [];

  const handleCopy = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(report);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <motion.div
      className="report-card llm-report-card spotlight-card"
      {...spotlight}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.42, ease: EASE_OUT_EXPO }}
    >
      <div className="report-title">
        <div className="report-icon purple">
          <Bot size={19} />
        </div>
        <div>
          <h3>AI investigation report</h3>
          <p>Synthesized threat intelligence &amp; recommended user actions</p>
        </div>
        <div className="report-title-actions">
          {succeeded && report && (
            <Tooltip content="Copy markdown narrative">
              <motion.button
                type="button"
                className="ghost-mini-btn"
                onClick={handleCopy}
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.96 }}
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
                {copied ? "Copied" : "Copy"}
              </motion.button>
            </Tooltip>
          )}
          <span
            className={`llm-status ${succeeded ? "llm-success" : "llm-failed"}`}
          >
            <Sparkles size={11} /> {llmStatus}
          </span>
        </div>
      </div>

      {succeeded && report ? (
        <div className="ai-report-structured">
          {blocks.map((block, index) => {
            if (block.type === "heading") {
              return (
                <h4 key={index} className={`md-heading level-${block.level}`}>
                  {block.content}
                </h4>
              );
            }
            if (block.type === "ul") {
              return (
                <ul key={index} className="md-list">
                  {block.items.map((item, idx) => (
                    <li key={idx}>
                      <InlineMarkdown text={item} />
                    </li>
                  ))}
                </ul>
              );
            }
            if (block.type === "ol") {
              return (
                <ol key={index} className="md-list ordered">
                  {block.items.map((item, idx) => (
                    <li key={idx}>
                      <InlineMarkdown text={item} />
                    </li>
                  ))}
                </ol>
              );
            }
            return (
              <p key={index} className="md-paragraph">
                <InlineMarkdown text={block.content} />
              </p>
            );
          })}
        </div>
      ) : (
        <div className="llm-unavailable">
          <AlertTriangle size={17} />
          <div>
            <strong>AI-generated report unavailable</strong>
            <p>
              The language model did not return a successful response for this
              request. The ML classifier verdicts and SHAP attributions above
              remain complete and reliable.
            </p>
          </div>
        </div>
      )}
    </motion.div>
  );
}
