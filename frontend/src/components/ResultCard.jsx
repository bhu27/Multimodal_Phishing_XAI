import { useId, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion, useDragControls } from "framer-motion";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  GripHorizontal,
  Info,
  ListTree,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Verified,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatImpact } from "../utils/formatters";
import { useCardSpotlight } from "../utils/useCursorGlow";
import {
  EASE_OUT_EXPO,
  SPRING_SNAPPY,
} from "../utils/motionConstants";
import {
  AnimatedNumber,
  Tooltip,
} from "./MotionPrimitives";

function ConfidenceRing({ value, isPhishing }) {
  const clamped = Math.min(100, Math.max(0, Number(value) || 0));
  const radius = 32;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (clamped / 100) * circumference;

  return (
    <Tooltip
      content={`Model confidence: ${clamped.toFixed(2)}%`}
      placement="left"
    >
      <motion.div
        className="confidence-ring"
        aria-label={`Confidence ${clamped.toFixed(1)}%`}
        whileHover={{ scale: 1.06 }}
        transition={SPRING_SNAPPY}
      >
        <svg viewBox="0 0 80 80" className="ring-svg">
          <circle cx="40" cy="40" r={radius} className="ring-track" />
          <motion.circle
            cx="40"
            cy="40"
            r={radius}
            className={`ring-progress ${isPhishing ? "ring-danger" : "ring-safe"}`}
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset }}
            transition={{ duration: 0.9, ease: EASE_OUT_EXPO }}
            transform="rotate(-90 40 40)"
          />
        </svg>
        <div className="ring-center">
          {isPhishing ? (
            <AlertTriangle size={18} className="danger-text" />
          ) : (
            <CheckCircle2 size={18} className="safe-text" />
          )}
        </div>
      </motion.div>
    </Tooltip>
  );
}

function ShapChartTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const item = payload[0].payload;
  const isPhish = item.direction === "PHISHING";

  return (
    <div className="shap-tooltip">
      <div className="shap-tooltip-title">{item.fullName}</div>
      <div className="shap-tooltip-row">
        <span>Direction</span>
        <strong className={isPhish ? "danger-text" : "safe-text"}>
          {item.direction}
        </strong>
      </div>
      <div className="shap-tooltip-row">
        <span>SHAP Impact</span>
        <strong>{formatImpact(item.signedImpact)}</strong>
      </div>
      {item.value !== undefined && (
        <div className="shap-tooltip-row">
          <span>Feature Value</span>
          <strong>{String(item.value)}</strong>
        </div>
      )}
      {item.importance_percent !== undefined && (
        <div className="shap-tooltip-row">
          <span>Importance</span>
          <strong>{Number(item.importance_percent).toFixed(2)}%</strong>
        </div>
      )}
      <div className="shap-tooltip-hint">Click bar to pin &amp; inspect</div>
    </div>
  );
}

function DraggableFactorPopup({
  factor,
  constraintsRef,
  onClose,
}) {
  const dragControls = useDragControls();
  const [moved, setMoved] = useState(false);
  const [resetCount, setResetCount] = useState(0);

  if (!factor) return null;

  const supportsPhishing =
    String(factor.direction || "").toUpperCase() === "PHISHING";

  return (
    <motion.div
      key={resetCount}
      className="factor-detail-popup draggable-panel"
      role="region"
      aria-label="Selected SHAP factor details"
      drag
      dragControls={dragControls}
      dragListener={false}
      dragConstraints={constraintsRef}
      dragElastic={0.12}
      dragMomentum={false}
      onDragEnd={() => setMoved(true)}
      initial={{ opacity: 0, y: 10, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: 8, scale: 0.96 }}
      transition={{ duration: 0.2, ease: EASE_OUT_EXPO }}
    >
      <div className="factor-popup-head">
        <div className="factor-popup-drag-row">
          <button
            type="button"
            className="drag-grip-btn"
            onPointerDown={(e) => dragControls.start(e)}
            title="Drag factor inspector"
            aria-label="Drag factor inspector"
          >
            <GripHorizontal size={14} />
          </button>
          <span className="factor-popup-title">
            <Info size={14} />
            {factor.description || factor.feature}
          </span>
        </div>
        <div className="factor-popup-actions">
          {moved && (
            <Tooltip content="Snap back to default position">
              <button
                type="button"
                className="text-button clear-button"
                onClick={() => {
                  setResetCount((c) => c + 1);
                  setMoved(false);
                }}
                aria-label="Reset inspector position"
              >
                <RotateCcw size={13} />
              </button>
            </Tooltip>
          )}
          <button
            type="button"
            className="text-button clear-button"
            onClick={onClose}
            aria-label="Close factor detail"
          >
            <X size={14} />
          </button>
        </div>
      </div>
      {factor.reason && (
        <p className="factor-popup-reason">{factor.reason}</p>
      )}
      <div className="factor-popup-metrics tabular-nums">
        <span>
          Supports:{" "}
          <strong className={supportsPhishing ? "danger-text" : "safe-text"}>
            {factor.direction || "UNKNOWN"}
          </strong>
        </span>
        <span>
          SHAP Impact:{" "}
          <strong>
            {formatImpact(factor.shap_impact ?? factor.shap_value)}
          </strong>
        </span>
        {factor.value !== undefined && (
          <span>
            Value: <strong>{String(factor.value)}</strong>
          </span>
        )}
        {factor.importance_percent !== undefined && (
          <span>
            Weight: <strong>{Number(factor.importance_percent).toFixed(2)}%</strong>
          </span>
        )}
      </div>
    </motion.div>
  );
}

export function ResultCard({ result, title, compactShap = false }) {
  const [shapView, setShapView] = useState("chart");
  const [showAllFactors, setShowAllFactors] = useState(false);
  const [selectedFactor, setSelectedFactor] = useState(null);
  const spotlight = useCardSpotlight();
  const cardBoundsRef = useRef(null);
  const toggleGroupId = useId();

  const factors = useMemo(
    () =>
      Array.isArray(result?.explanation_factors)
        ? result.explanation_factors
        : [],
    [result]
  );

  const chartData = useMemo(() => {
    return factors.slice(0, 8).map((factor, index) => {
      const rawImpact = Number(factor.shap_impact ?? factor.shap_value ?? 0);
      const direction = String(factor.direction || "").toUpperCase();
      // Ensure visual polarity matches direction even if email branch uses positive magnitude
      const signedImpact =
        direction === "LEGITIMATE" && rawImpact > 0
          ? -rawImpact
          : direction === "PHISHING" && rawImpact < 0
            ? Math.abs(rawImpact)
            : rawImpact;

      const labelRaw = String(
        factor.feature || factor.description || `Factor ${index + 1}`
      );
      const shortLabel =
        labelRaw.length > 22 ? `${labelRaw.slice(0, 20)}…` : labelRaw;

      return {
        name: shortLabel,
        fullName: factor.description || factor.feature || `Factor ${index + 1}`,
        signedImpact,
        rawImpact,
        direction: direction || (signedImpact >= 0 ? "PHISHING" : "LEGITIMATE"),
        value: factor.value,
        reason: factor.reason,
        importance_percent: factor.importance_percent,
      };
    });
  }, [factors]);

  if (!result) return null;

  const isPhishing =
    String(result.prediction || "").toUpperCase() === "PHISHING";
  const confidence = Number(result.confidence ?? 0);
  const phishProb = Math.min(
    100,
    Math.max(0, Number(result.phishing_probability ?? 0))
  );
  const legitProb = Math.min(
    100,
    Math.max(0, Number(result.legitimate_probability ?? 0))
  );
  const riskLevel = String(result.risk_level || "UNKNOWN").toUpperCase();

  const maxImpact = Math.max(
    0.000001,
    ...factors.map((factor) =>
      Math.abs(Number(factor.shap_impact ?? factor.shap_value ?? 0))
    )
  );

  const defaultLimit = compactShap ? 4 : 6;
  const visibleFactors = showAllFactors
    ? factors
    : factors.slice(0, defaultLimit);

  return (
    <motion.div
      ref={cardBoundsRef}
      className={`result-card spotlight-card ${
        isPhishing ? "card-danger-glow" : "card-safe-glow"
      }`}
      {...spotlight}
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.42, ease: EASE_OUT_EXPO }}
    >
      <div className="result-card-top">
        <div>
          <span className="result-modality">
            {title || result.modality || "DETECTION"}
          </span>
          <div className="model-meta-row">
            {result.model && (
              <span className="model-caption">{result.model}</span>
            )}
            {result.trusted_override && (
              <Tooltip content="Verified against trusted domain allowlist">
                <span className="trusted-badge">
                  <Verified size={12} /> Trusted Domain Override
                </span>
              </Tooltip>
            )}
          </div>
        </div>

        <motion.span
          className={`risk-pill ${isPhishing ? "danger" : "safe"}`}
          initial={{ scale: 0.9, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={SPRING_SNAPPY}
        >
          {isPhishing ? <ShieldAlert size={14} /> : <ShieldCheck size={14} />}
          {result.prediction || "UNKNOWN"}
        </motion.span>
      </div>

      <div className="result-confidence">
        <div>
          <span className="muted-label">Model confidence</span>
          <h2 className="tabular-nums">
            <AnimatedNumber value={confidence} decimals={2} />
            <small>%</small>
          </h2>
          <div className="risk-badge-row">
            <span
              className={`risk-level-chip risk-${
                riskLevel === "HIGH"
                  ? "high"
                  : riskLevel === "MEDIUM"
                    ? "medium"
                    : "low"
              }`}
            >
              {riskLevel} RISK
            </span>
            {result.risk_score !== undefined && (
              <span className="risk-score-text tabular-nums">
                Score: <AnimatedNumber value={result.risk_score} decimals={2} suffix="%" />
              </span>
            )}
          </div>
        </div>

        <ConfidenceRing value={confidence} isPhishing={isPhishing} />
      </div>

      {/* Dual-sided probability split bar */}
      <div className="probability-split-box">
        <div className="split-labels">
          <span className="danger-text tabular-nums">
            Phishing {phishProb.toFixed(2)}%
          </span>
          <span className="safe-text tabular-nums">
            Legitimate {legitProb.toFixed(2)}%
          </span>
        </div>
        <div
          className="split-bar-track"
          role="img"
          aria-label={`Phishing ${phishProb.toFixed(1)}% vs Legitimate ${legitProb.toFixed(1)}%`}
        >
          <motion.div
            className="split-bar-phish"
            initial={{ width: 0 }}
            animate={{ width: `${phishProb}%` }}
            transition={{ duration: 0.7, ease: EASE_OUT_EXPO }}
          />
          <motion.div
            className="split-bar-legit"
            initial={{ width: 0 }}
            animate={{ width: `${legitProb}%` }}
            transition={{ duration: 0.7, ease: EASE_OUT_EXPO, delay: 0.08 }}
          />
        </div>
      </div>

      <div className="result-details">
        <div className="detail-cell">
          <span>Risk level</span>
          <strong>{result.risk_level || "Not provided"}</strong>
        </div>
        <div className="detail-cell">
          <span>Risk score</span>
          <strong className="tabular-nums">
            {result.risk_score !== undefined
              ? `${Number(result.risk_score).toFixed(2)}%`
              : "—"}
          </strong>
        </div>
        <div className="detail-cell">
          <span>Class ID</span>
          <strong className="tabular-nums">{result.class_id ?? "—"}</strong>
        </div>
      </div>

      {result.url && (
        <div className="analyzed-url">
          <span className="muted-label">Analyzed URL</span>
          <p className="mono-text">{result.url}</p>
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
            <div>
              <span className="muted-label">SHAP feature attributions</span>
              <span className="factor-count"> ({factors.length} factors)</span>
            </div>

            <div className="shap-view-toggle" role="tablist" aria-label="SHAP view">
              <button
                type="button"
                role="tab"
                aria-selected={shapView === "chart"}
                className={`toggle-chip ${shapView === "chart" ? "active" : ""}`}
                onClick={() => setShapView("chart")}
              >
                {shapView === "chart" && (
                  <motion.span
                    layoutId={`shap-pill-${toggleGroupId}`}
                    className="toggle-chip-bg"
                    transition={SPRING_SNAPPY}
                  />
                )}
                <span className="toggle-chip-label">
                  <BarChart3 size={13} /> Chart
                </span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={shapView === "list"}
                className={`toggle-chip ${shapView === "list" ? "active" : ""}`}
                onClick={() => setShapView("list")}
              >
                {shapView === "list" && (
                  <motion.span
                    layoutId={`shap-pill-${toggleGroupId}`}
                    className="toggle-chip-bg"
                    transition={SPRING_SNAPPY}
                  />
                )}
                <span className="toggle-chip-label">
                  <ListTree size={13} /> Breakdown
                </span>
              </button>
            </div>
          </div>

          <p className="factor-note">
            Positive bars push the prediction toward <strong>PHISHING</strong>;
            negative bars push toward <strong>LEGITIMATE</strong>. Click any bar
            or card to inspect details.
          </p>

          <AnimatePresence mode="wait">
            {shapView === "chart" && chartData.length > 0 && (
              <motion.div
                key="shap-chart"
                className="shap-chart-wrap"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
              >
                <ResponsiveContainer
                  width="100%"
                  height={Math.max(195, chartData.length * 32)}
                >
                  <BarChart
                    data={chartData}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 6, bottom: 4 }}
                  >
                    <XAxis
                      type="number"
                      tick={{ fill: "var(--text-muted)", fontSize: 10 }}
                      axisLine={{ stroke: "var(--border-medium)" }}
                      tickLine={false}
                      tickFormatter={(v) => Number(v).toFixed(2)}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={135}
                      tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <RechartsTooltip
                      content={<ShapChartTooltip />}
                      cursor={{ fill: "rgba(110, 212, 229, 0.08)" }}
                    />
                    <ReferenceLine x={0} stroke="#415875" strokeDasharray="3 3" />
                    <Bar
                      dataKey="signedImpact"
                      radius={[5, 5, 5, 5]}
                      maxBarSize={18}
                      onClick={(data) => {
                        if (data?.payload) {
                          setSelectedFactor({
                            description: data.payload.fullName,
                            direction: data.payload.direction,
                            shap_value: data.payload.signedImpact,
                            value: data.payload.value,
                            reason: data.payload.reason,
                            importance_percent: data.payload.importance_percent,
                          });
                        }
                      }}
                      style={{ cursor: "pointer" }}
                    >
                      {chartData.map((entry, idx) => (
                        <Cell
                          key={`cell-${idx}`}
                          fill={
                            entry.direction === "PHISHING"
                              ? "#ff4d79"
                              : "#00f5a0"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </motion.div>
            )}

            {shapView === "list" && (
              <motion.div
                key="shap-list"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
              >
                <div className="shap-list">
                  {visibleFactors.map((factor, index) => {
                    const impact = Number(
                      factor.shap_impact ?? factor.shap_value ?? 0
                    );
                    const magnitude = Math.abs(impact);
                    const width = (magnitude / maxImpact) * 100;
                    const direction = String(
                      factor.direction || ""
                    ).toUpperCase();
                    const supportsPhishing = direction === "PHISHING";

                    return (
                      <motion.button
                        type="button"
                        className="shap-factor interactive-factor"
                        key={`${factor.feature || "factor"}-${index}`}
                        onClick={() => setSelectedFactor(factor)}
                        initial={{ opacity: 0, x: -8 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{
                          delay: Math.min(index * 0.04, 0.28),
                          duration: 0.22,
                        }}
                        whileHover={{ x: 3 }}
                        whileTap={{ scale: 0.99 }}
                      >
                        <div className="shap-factor-top">
                          <div>
                            <span className="shap-feature-name">
                              {factor.description ||
                                factor.feature ||
                                `Factor ${index + 1}`}
                            </span>
                            {factor.reason && (
                              <p className="shap-feature-reason">
                                {factor.reason}
                              </p>
                            )}
                          </div>
                          <span
                            className={`shap-direction ${
                              supportsPhishing
                                ? "phishing-direction"
                                : "legitimate-direction"
                            }`}
                          >
                            {direction || "UNKNOWN"}
                          </span>
                        </div>

                        <div className="shap-bar-track">
                          <motion.div
                            className={`shap-bar ${
                              supportsPhishing
                                ? "phishing-bar"
                                : "legitimate-bar"
                            }`}
                            initial={{ width: 0 }}
                            animate={{ width: `${width}%` }}
                            transition={{
                              duration: 0.55,
                              delay: Math.min(index * 0.04, 0.24),
                              ease: EASE_OUT_EXPO,
                            }}
                          />
                        </div>

                        <div className="shap-factor-meta tabular-nums">
                          <span>SHAP impact: {formatImpact(impact)}</span>
                          {factor.value !== undefined && (
                            <span>Value: {String(factor.value)}</span>
                          )}
                          {factor.importance_percent !== undefined && (
                            <span>
                              Weight:{" "}
                              {Number(factor.importance_percent).toFixed(2)}%
                            </span>
                          )}
                        </div>
                      </motion.button>
                    );
                  })}
                </div>

                {factors.length > defaultLimit && (
                  <motion.button
                    type="button"
                    className="expand-factors-btn"
                    onClick={() => setShowAllFactors((prev) => !prev)}
                    whileHover={{ y: -1 }}
                    whileTap={{ scale: 0.98 }}
                  >
                    {showAllFactors ? (
                      <>
                        Show fewer factors <ChevronUp size={14} />
                      </>
                    ) : (
                      <>
                        Show all {factors.length} factors{" "}
                        <ChevronDown size={14} />
                      </>
                    )}
                  </motion.button>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          <AnimatePresence>
            {selectedFactor && (
              <DraggableFactorPopup
                key={`${selectedFactor.feature || selectedFactor.description}`}
                factor={selectedFactor}
                constraintsRef={cardBoundsRef}
                onClose={() => setSelectedFactor(null)}
              />
            )}
          </AnimatePresence>
        </div>
      )}
    </motion.div>
  );
}
