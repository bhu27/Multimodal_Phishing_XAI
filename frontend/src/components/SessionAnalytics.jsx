import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Eye,
  Globe,
  Mail,
  MessageSquare,
  PieChart as PieChartIcon,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useCardSpotlight } from "../utils/useCursorGlow";
import { EASE_OUT_EXPO } from "../utils/motionConstants";

function VerdictTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const item = payload[0];
  return (
    <div className="shap-tooltip">
      <div className="shap-tooltip-title">{item.name}</div>
      <div className="shap-tooltip-row">
        <span>Scans</span>
        <strong>{item.value}</strong>
      </div>
    </div>
  );
}

function TrendTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const item = payload[0].payload;
  return (
    <div className="shap-tooltip">
      <div className="shap-tooltip-title">
        {item.modality} · {item.verdict}
      </div>
      <div className="shap-tooltip-row">
        <span>Confidence</span>
        <strong>{Number(item.confidence).toFixed(1)}%</strong>
      </div>
      <div className="shap-tooltip-row">
        <span>Risk Score</span>
        <strong>{Number(item.riskScore).toFixed(1)}%</strong>
      </div>
    </div>
  );
}

export function SessionAnalytics({ history, onLoadDemo, onSelectMode }) {
  const [collapsed, setCollapsed] = useState(false);
  const spotlight = useCardSpotlight();

  const analytics = useMemo(() => {
    const total = history.length;
    const phishingCount = history.filter(
      (h) => String(h.verdict || "").toUpperCase() === "PHISHING"
    ).length;
    const legitimateCount = Math.max(0, total - phishingCount);

    const byModality = ["URL", "EMAIL", "SMS"].map((mod) => {
      const items = history.filter((h) => h.modality === mod);
      const threats = items.filter(
        (h) => String(h.verdict || "").toUpperCase() === "PHISHING"
      ).length;
      return {
        id: mod,
        count: items.length,
        threats,
        percent: total > 0 ? Math.round((items.length / total) * 100) : 0,
      };
    });

    const trendData = [...history]
      .slice(0, 12)
      .reverse()
      .map((item, idx) => ({
        index: `#${idx + 1}`,
        modality: item.modality,
        verdict: item.verdict,
        confidence: Number(item.confidence ?? 0),
        riskScore: Number(item.result?.detection_result?.risk_score ?? item.confidence ?? 0),
      }));

    const pieData = [
      { name: "Phishing", value: phishingCount, color: "#ff5c84" },
      { name: "Legitimate", value: legitimateCount, color: "#00f5a0" },
    ].filter((d) => d.value > 0);

    return { total, phishingCount, legitimateCount, byModality, trendData, pieData };
  }, [history]);

  const modalityIcons = {
    URL: Globe,
    EMAIL: Mail,
    SMS: MessageSquare,
  };

  return (
    <motion.section
      className="analytics-panel spotlight-card"
      {...spotlight}
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: EASE_OUT_EXPO }}
    >
      <div className="analytics-head">
        <div className="analytics-head-left">
          <span className="analytics-badge-icon">
            <PieChartIcon size={17} />
          </span>
          <div>
            <h3>Session Threat Telemetry</h3>
            <p>
              {analytics.total > 0
                ? `Live breakdown across ${analytics.total} recorded investigation${analytics.total === 1 ? "" : "s"}`
                : "Interactive modality mix & confidence telemetry (updates automatically after scans)"}
            </p>
          </div>
        </div>

        <div className="analytics-head-actions">
          {analytics.total === 0 && (
            <button
              type="button"
              className="ghost-mini-btn"
              onClick={onLoadDemo}
            >
              <Eye size={13} /> Load Sample Data
            </button>
          )}
          <button
            type="button"
            className="ghost-mini-btn"
            onClick={() => setCollapsed((c) => !c)}
            aria-expanded={!collapsed}
          >
            {collapsed ? (
              <>
                Expand <ChevronDown size={14} />
              </>
            ) : (
              <>
                Collapse <ChevronUp size={14} />
              </>
            )}
          </button>
        </div>
      </div>

      <AnimatePresence initial={false}>
        {!collapsed && (
          <motion.div
            className="analytics-body"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.25, ease: EASE_OUT_EXPO }}
          >
            {analytics.total === 0 ? (
              <div className="analytics-empty-grid">
                <div className="analytics-empty-copy">
                  <div className="empty-pulse-badge">
                    <Activity size={14} /> Ready for Telemetry
                  </div>
                  <h4>Run your first scan to populate live threat charts</h4>
                  <p>
                    Each URL, Email, or SMS analysis records verdict ratios,
                    confidence scores, and cross-branch escalations locally in
                    your browser.
                  </p>
                </div>
                <div className="analytics-quick-modes">
                  {["URL", "EMAIL", "SMS"].map((mod) => {
                    const Icon = modalityIcons[mod];
                    return (
                      <button
                        key={mod}
                        type="button"
                        className="analytics-mode-pill"
                        onClick={() => onSelectMode(mod)}
                      >
                        <Icon size={14} />
                        <span>Scan {mod}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="analytics-charts-grid">
                {/* 1. Verdict Split */}
                <div className="analytics-subcard">
                  <div className="subcard-head">
                    <span>Verdict Ratio</span>
                    <strong className="tabular-nums">
                      {analytics.phishingCount} / {analytics.total} Flagged
                    </strong>
                  </div>
                  <div className="verdict-chart-row">
                    <div className="donut-box">
                      <ResponsiveContainer width="100%" height={126}>
                        <PieChart>
                          <Pie
                            data={analytics.pieData}
                            dataKey="value"
                            nameKey="name"
                            innerRadius={34}
                            outerRadius={52}
                            paddingAngle={3}
                            stroke="none"
                          >
                            {analytics.pieData.map((entry) => (
                              <Cell key={entry.name} fill={entry.color} />
                            ))}
                          </Pie>
                          <RechartsTooltip content={<VerdictTooltip />} />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="verdict-legend">
                      <div className="legend-row">
                        <span className="legend-dot danger" />
                        <span>Phishing</span>
                        <strong className="danger-text tabular-nums">
                          {analytics.phishingCount}
                        </strong>
                      </div>
                      <div className="legend-row">
                        <span className="legend-dot safe" />
                        <span>Legitimate</span>
                        <strong className="safe-text tabular-nums">
                          {analytics.legitimateCount}
                        </strong>
                      </div>
                      <div className="legend-pill-note">
                        {analytics.phishingCount > 0 ? (
                          <>
                            <ShieldAlert size={12} />{" "}
                            {Math.round(
                              (analytics.phishingCount / analytics.total) * 100
                            )}
                            % threat rate
                          </>
                        ) : (
                          <>
                            <ShieldCheck size={12} /> 100% clean session
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                </div>

                {/* 2. Modality Breakdown */}
                <div className="analytics-subcard">
                  <div className="subcard-head">
                    <span>Modality Coverage</span>
                    <strong className="tabular-nums">3 Active Branches</strong>
                  </div>
                  <div className="modality-bars">
                    {analytics.byModality.map((m) => {
                      const Icon = modalityIcons[m.id];
                      return (
                        <button
                          type="button"
                          key={m.id}
                          className="modality-bar-row"
                          onClick={() => onSelectMode(m.id)}
                          title={`Switch to ${m.id} analyzer`}
                        >
                          <div className="modality-bar-label">
                            <Icon size={13} />
                            <span>{m.id}</span>
                          </div>
                          <div className="modality-bar-track">
                            <motion.div
                              className="modality-bar-fill"
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.max(m.percent, m.count > 0 ? 8 : 0)}%` }}
                              transition={{ duration: 0.55, ease: EASE_OUT_EXPO }}
                            />
                          </div>
                          <span className="modality-bar-count tabular-nums">
                            {m.count}
                            {m.threats > 0 && (
                              <em className="danger-text"> ({m.threats}!)</em>
                            )}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* 3. Confidence Trend */}
                <div className="analytics-subcard">
                  <div className="subcard-head">
                    <span>
                      <TrendingUp size={13} /> Confidence Trajectory
                    </span>
                    <strong className="tabular-nums">
                      Last {analytics.trendData.length}
                    </strong>
                  </div>
                  <div className="trend-chart-box">
                    <ResponsiveContainer width="100%" height={122}>
                      <AreaChart
                        data={analytics.trendData}
                        margin={{ top: 6, right: 6, left: -24, bottom: 0 }}
                      >
                        <defs>
                          <linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%" stopColor="#00f5a0" stopOpacity={0.38} />
                            <stop offset="100%" stopColor="#00d9f5" stopOpacity={0.0} />
                          </linearGradient>
                        </defs>
                        <XAxis
                          dataKey="index"
                          tick={{ fill: "var(--text-muted)", fontSize: 10 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <YAxis
                          domain={[0, 100]}
                          tick={{ fill: "var(--text-muted)", fontSize: 10 }}
                          axisLine={false}
                          tickLine={false}
                        />
                        <RechartsTooltip content={<TrendTooltip />} />
                        <Area
                          type="monotone"
                          dataKey="confidence"
                          stroke="#00f5a0"
                          strokeWidth={2}
                          fill="url(#confGrad)"
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </motion.section>
  );
}
