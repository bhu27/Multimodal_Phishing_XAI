import { useEffect, useId, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  Bell,
  Bot,
  CheckCircle2,
  Clock,
  Cpu,
  Globe,
  History,
  LayoutGrid,
  Link2,
  Mail,
  MessageSquare,
  RotateCcw,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Table2,
  Trash2,
  X,
} from "lucide-react";
import { formatTimestamp, truncateText } from "../utils/formatters";
import { useCardSpotlight } from "../utils/useCursorGlow";
import { EASE_OUT_EXPO, SPRING_SNAPPY } from "../utils/motionConstants";
import { Tooltip } from "./MotionPrimitives";

const modalityIcons = {
  URL: Globe,
  EMAIL: Mail,
  SMS: MessageSquare,
};

function useEscapeKey(active, onClose) {
  useEffect(() => {
    if (!active) return;
    const handler = (e) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [active, onClose]);
}

function ToggleSwitch({ checked, onChange, labelId }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-labelledby={labelId}
      className={`ui-switch ${checked ? "on" : ""}`}
      onClick={() => onChange(!checked)}
    >
      <motion.span
        className="ui-switch-thumb"
        layout
        transition={SPRING_SNAPPY}
      />
    </button>
  );
}

export function HistoryDrawer({
  open,
  onClose,
  history,
  onSelectEntry,
  onDeleteEntry,
  onClearHistory,
}) {
  const [query, setQuery] = useState("");
  const [filterMode, setFilterMode] = useState("ALL");
  const [viewMode, setViewMode] = useState("cards");
  const filterGroupId = useId();
  const viewGroupId = useId();

  useEscapeKey(open, onClose);

  const filtered = useMemo(() => {
    return history.filter((item) => {
      if (filterMode !== "ALL" && item.modality !== filterMode) return false;
      if (!query.trim()) return true;
      const q = query.toLowerCase();
      return (
        item.inputText.toLowerCase().includes(q) ||
        String(item.verdict || "").toLowerCase().includes(q) ||
        item.modality.toLowerCase().includes(q)
      );
    });
  }, [history, query, filterMode]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="drawer-backdrop"
          onClick={onClose}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
        >
          <motion.aside
            className="drawer-panel"
            onClick={(e) => e.stopPropagation()}
            aria-label="Scan history"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ duration: 0.28, ease: EASE_OUT_EXPO }}
          >
            <div className="drawer-header">
              <div className="drawer-title-group">
                <div className="drawer-icon">
                  <History size={18} />
                </div>
                <div>
                  <h3>Investigation History</h3>
                  <p>{history.length} saved local scans</p>
                </div>
              </div>
              <Tooltip content="Close drawer" shortcut="ESC" placement="left">
                <motion.button
                  type="button"
                  className="icon-button"
                  onClick={onClose}
                  aria-label="Close history"
                  whileHover={{ rotate: 90 }}
                  whileTap={{ scale: 0.92 }}
                  transition={{ duration: 0.18 }}
                >
                  <X size={18} />
                </motion.button>
              </Tooltip>
            </div>

            <div className="drawer-controls">
              <div className="search-input-wrap">
                <Search size={14} />
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filter by text, URL, or verdict..."
                />
                {query && (
                  <button
                    type="button"
                    className="text-button clear-button"
                    onClick={() => setQuery("")}
                    aria-label="Clear filter"
                  >
                    <X size={13} />
                  </button>
                )}
              </div>

              <div className="drawer-filter-bar">
                <div className="filter-pills">
                  {["ALL", "URL", "EMAIL", "SMS"].map((mode) => (
                    <button
                      type="button"
                      key={mode}
                      className={`filter-pill ${filterMode === mode ? "active" : ""}`}
                      onClick={() => setFilterMode(mode)}
                    >
                      {filterMode === mode && (
                        <motion.span
                          layoutId={`filter-bg-${filterGroupId}`}
                          className="filter-pill-bg"
                          transition={SPRING_SNAPPY}
                        />
                      )}
                      <span className="filter-pill-text">{mode}</span>
                    </button>
                  ))}
                </div>

                <div className="shap-view-toggle" role="tablist" aria-label="History layout">
                  <Tooltip content="Card view">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={viewMode === "cards"}
                      className={`toggle-chip ${viewMode === "cards" ? "active" : ""}`}
                      onClick={() => setViewMode("cards")}
                      aria-label="Card view"
                    >
                      {viewMode === "cards" && (
                        <motion.span
                          layoutId={`hist-view-${viewGroupId}`}
                          className="toggle-chip-bg"
                          transition={SPRING_SNAPPY}
                        />
                      )}
                      <span className="toggle-chip-label">
                        <LayoutGrid size={13} />
                      </span>
                    </button>
                  </Tooltip>
                  <Tooltip content="Compact table view">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={viewMode === "table"}
                      className={`toggle-chip ${viewMode === "table" ? "active" : ""}`}
                      onClick={() => setViewMode("table")}
                      aria-label="Table view"
                    >
                      {viewMode === "table" && (
                        <motion.span
                          layoutId={`hist-view-${viewGroupId}`}
                          className="toggle-chip-bg"
                          transition={SPRING_SNAPPY}
                        />
                      )}
                      <span className="toggle-chip-label">
                        <Table2 size={13} />
                      </span>
                    </button>
                  </Tooltip>
                </div>
              </div>
            </div>

            <div className="drawer-body">
              {filtered.length === 0 ? (
                <motion.div
                  className="drawer-empty"
                  initial={{ opacity: 0, scale: 0.96 }}
                  animate={{ opacity: 1, scale: 1 }}
                >
                  <div className="empty-icon-ring">
                    <Clock size={26} />
                  </div>
                  <strong>No matching scans</strong>
                  <p>
                    {history.length === 0
                      ? "Completed URL, Email, and SMS analyses will appear here automatically."
                      : "Try clearing your search or modality filter."}
                  </p>
                </motion.div>
              ) : viewMode === "table" ? (
                <div className="history-table-wrap">
                  <table className="history-table">
                    <thead>
                      <tr>
                        <th>Type</th>
                        <th>Content</th>
                        <th>Verdict</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {filtered.map((item) => {
                        const Icon = modalityIcons[item.modality] || Globe;
                        const isPhishing =
                          String(item.verdict || "").toUpperCase() === "PHISHING";
                        return (
                          <tr
                            key={item.id}
                            className="history-table-row"
                            onClick={() => {
                              onSelectEntry(item);
                              onClose();
                            }}
                          >
                            <td>
                              <span className="history-modality">
                                <Icon size={12} /> {item.modality}
                              </span>
                            </td>
                            <td className="history-table-snippet">
                              <span>{truncateText(item.inputText, 38)}</span>
                              <small className="tabular-nums">
                                {Number(item.confidence ?? 0).toFixed(1)}% ·{" "}
                                {formatTimestamp(item.timestamp)}
                              </small>
                            </td>
                            <td>
                              <span
                                className={`mini-verdict ${
                                  isPhishing ? "danger" : "safe"
                                }`}
                              >
                                {item.verdict || "UNKNOWN"}
                              </span>
                            </td>
                            <td onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                className="table-delete-btn"
                                onClick={() => onDeleteEntry(item.id)}
                                aria-label="Delete scan from history"
                                title="Delete entry"
                              >
                                <Trash2 size={13} />
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="history-list">
                  <AnimatePresence initial={false}>
                    {filtered.map((item, idx) => {
                      const Icon = modalityIcons[item.modality] || Globe;
                      const isPhishing =
                        String(item.verdict || "").toUpperCase() === "PHISHING";
                      return (
                        <motion.div
                          className="history-item"
                          key={item.id}
                          layout
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, x: 24, scale: 0.96 }}
                          transition={{
                            duration: 0.2,
                            delay: Math.min(idx * 0.03, 0.18),
                          }}
                          whileHover={{ y: -2 }}
                        >
                          <button
                            type="button"
                            className="history-item-main"
                            onClick={() => {
                              onSelectEntry(item);
                              onClose();
                            }}
                          >
                            <div className="history-item-top">
                              <span className="history-modality">
                                <Icon size={13} /> {item.modality}
                              </span>
                              <span
                                className={`mini-verdict ${
                                  isPhishing ? "danger" : "safe"
                                }`}
                              >
                                {isPhishing ? (
                                  <ShieldAlert size={11} />
                                ) : (
                                  <ShieldCheck size={11} />
                                )}
                                {item.verdict || "UNKNOWN"}
                              </span>
                            </div>
                            <p className="history-snippet">
                              {truncateText(item.inputText, 92)}
                            </p>
                            <div className="history-item-meta tabular-nums">
                              <span>
                                Confidence:{" "}
                                {Number(item.confidence ?? 0).toFixed(1)}%
                              </span>
                              <span>{formatTimestamp(item.timestamp)}</span>
                            </div>
                          </button>
                          <button
                            type="button"
                            className="history-delete-btn"
                            onClick={() => onDeleteEntry(item.id)}
                            aria-label="Delete scan from history"
                            title="Delete entry"
                          >
                            <Trash2 size={14} />
                          </button>
                        </motion.div>
                      );
                    })}
                  </AnimatePresence>
                </div>
              )}
            </div>

            {history.length > 0 && (
              <div className="drawer-footer">
                <motion.button
                  type="button"
                  className="danger-outline-btn"
                  onClick={onClearHistory}
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.98 }}
                >
                  <Trash2 size={14} /> Clear all history
                </motion.button>
              </div>
            )}
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function SettingsModal({
  open,
  onClose,
  settings,
  onUpdateSettings,
  onResetDefaults,
}) {
  const [draftUrl, setDraftUrl] = useState(settings.apiBaseUrl);

  useEscapeKey(open, onClose);

  const handleSave = (e) => {
    e.preventDefault();
    const cleaned = draftUrl.trim().replace(/\/+$/, "");
    onUpdateSettings({
      ...settings,
      apiBaseUrl: cleaned || "http://127.0.0.1:5000",
    });
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="modal-backdrop"
          onClick={onClose}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
        >
          <motion.div
            className="modal-card"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-label="Workspace settings"
            initial={{ opacity: 0, scale: 0.95, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 10 }}
            transition={{ duration: 0.22, ease: EASE_OUT_EXPO }}
          >
            <div className="modal-header">
              <div className="drawer-title-group">
                <div className="drawer-icon">
                  <Settings size={18} />
                </div>
                <div>
                  <h3>Console Settings</h3>
                  <p>Configure backend endpoint and display preferences</p>
                </div>
              </div>
              <motion.button
                type="button"
                className="icon-button"
                onClick={onClose}
                aria-label="Close settings"
                whileHover={{ rotate: 90 }}
                whileTap={{ scale: 0.92 }}
              >
                <X size={18} />
              </motion.button>
            </div>

            <form onSubmit={handleSave} className="modal-body">
              <div className="setting-field">
                <label htmlFor="api-base-url">Flask Backend Base URL</label>
                <input
                  id="api-base-url"
                  type="url"
                  value={draftUrl}
                  onChange={(e) => setDraftUrl(e.target.value)}
                  placeholder="http://127.0.0.1:5000"
                />
                <small>
                  Used for <code>/api/health</code> and <code>/api/analyze</code>.
                </small>
              </div>

              <div className="setting-toggle-row">
                <div id="setting-autoscroll-label">
                  <strong>Auto-scroll to results</strong>
                  <small>
                    Smoothly jump to the investigation output when complete
                  </small>
                </div>
                <ToggleSwitch
                  labelId="setting-autoscroll-label"
                  checked={settings.autoScroll}
                  onChange={(val) =>
                    onUpdateSettings({ ...settings, autoScroll: val })
                  }
                />
              </div>

              <div className="setting-toggle-row">
                <div id="setting-rawjson-label">
                  <strong>Show raw API JSON inspector</strong>
                  <small>
                    Display expandable JSON payload under investigation cards
                  </small>
                </div>
                <ToggleSwitch
                  labelId="setting-rawjson-label"
                  checked={settings.showRawJson}
                  onChange={(val) =>
                    onUpdateSettings({ ...settings, showRawJson: val })
                  }
                />
              </div>

              <div className="setting-toggle-row">
                <div id="setting-compactshap-label">
                  <strong>Compact SHAP factor breakdown</strong>
                  <small>Show top 4 factors initially in breakdown mode</small>
                </div>
                <ToggleSwitch
                  labelId="setting-compactshap-label"
                  checked={settings.compactShap}
                  onChange={(val) =>
                    onUpdateSettings({ ...settings, compactShap: val })
                  }
                />
              </div>

              <div className="modal-footer">
                <motion.button
                  type="button"
                  className="ghost-mini-btn"
                  onClick={() => {
                    onResetDefaults();
                    setDraftUrl("http://127.0.0.1:5000");
                  }}
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.97 }}
                >
                  <RotateCcw size={13} /> Reset defaults
                </motion.button>
                <motion.button
                  type="submit"
                  className="analyze-button compact-btn glow-cta"
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.97 }}
                >
                  Save changes
                </motion.button>
              </div>
            </form>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

export function NotificationsPopover({
  open,
  onClose,
  alerts,
  onClearAlerts,
}) {
  useEscapeKey(open, onClose);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="notifications-popover"
          role="region"
          aria-label="Session alerts"
          initial={{ opacity: 0, scale: 0.94, y: -8 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.95, y: -6 }}
          transition={{ duration: 0.18, ease: EASE_OUT_EXPO }}
          style={{ transformOrigin: "top right" }}
        >
          <div className="popover-header">
            <span>
              <Bell size={14} /> Session Alerts ({alerts.length})
            </span>
            <div className="popover-header-actions">
              {alerts.length > 0 && (
                <button
                  type="button"
                  className="text-button"
                  onClick={onClearAlerts}
                >
                  Clear
                </button>
              )}
              <button
                type="button"
                className="text-button clear-button"
                onClick={onClose}
                aria-label="Close notifications"
              >
                <X size={14} />
              </button>
            </div>
          </div>

          <div className="popover-body">
            {alerts.length === 0 ? (
              <div className="popover-empty">
                <CheckCircle2 size={20} />
                <p>No active security alerts in this session.</p>
              </div>
            ) : (
              alerts.slice(0, 6).map((alert, idx) => (
                <motion.div
                  className={`alert-row tone-${alert.tone}`}
                  key={alert.id}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: idx * 0.04 }}
                >
                  {alert.tone === "danger" ? (
                    <AlertTriangle size={14} />
                  ) : (
                    <CheckCircle2 size={14} />
                  )}
                  <div>
                    <strong>{alert.title}</strong>
                    <p>{alert.message}</p>
                    <small>{formatTimestamp(alert.timestamp)}</small>
                  </div>
                </motion.div>
              ))
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

const ENGINE_MODULES = [
  {
    id: "URL",
    icon: Globe,
    title: "URL Lexical & Structural Branch",
    model: "Gradient Boosted Trees + Trusted Domain Allowlist",
    highlights: [
      "Extracts entropy, subdomain depth, hyphen bursts, IP/punycode & token patterns",
      "Computes exact TreeSHAP feature contributions per URL",
    ],
  },
  {
    id: "EMAIL",
    icon: Mail,
    title: "Email NLP + Multi-URL Pipeline",
    model: "TF-IDF Vectorization + Classifier Ensemble",
    highlights: [
      "Detects urgency lures, credential harvesting cues & spoofed headers",
      "Automatically extracts embedded URLs and cross-checks each with URL Branch",
    ],
  },
  {
    id: "SMS",
    icon: MessageSquare,
    title: "SMS Smishing Hybrid Branch",
    model: "Word/Char N-grams + Behavioral Numeric Features",
    highlights: [
      "Flags delivery/banking lures, shorteners, and panic triggers",
      "Escalates cross-modality disagreements to NEEDS_REVIEW automatically",
    ],
  },
];

export function EngineMatrixModal({
  open,
  onClose,
  onSelectMode,
  backendOnline,
}) {
  const spotlight = useCardSpotlight();
  useEscapeKey(open, onClose);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="modal-backdrop"
          onClick={onClose}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
        >
          <motion.div
            className="modal-card wide-modal"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-label="Detection Engine Architecture"
            initial={{ opacity: 0, scale: 0.95, y: 14 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 10 }}
            transition={{ duration: 0.22, ease: EASE_OUT_EXPO }}
          >
            <div className="modal-header">
              <div className="drawer-title-group">
                <div className="drawer-icon">
                  <Cpu size={18} />
                </div>
                <div>
                  <h3>Multi-Modal XAI Engine Matrix</h3>
                  <p>
                    {backendOnline
                      ? "All 3 detection branches & SHAP explainers are online"
                      : "Architecture overview (start Flask backend for live inference)"}
                  </p>
                </div>
              </div>
              <motion.button
                type="button"
                className="icon-button"
                onClick={onClose}
                aria-label="Close engine matrix"
                whileHover={{ rotate: 90 }}
                whileTap={{ scale: 0.92 }}
              >
                <X size={18} />
              </motion.button>
            </div>

            <div className="modal-body">
              <div className="matrix-grid">
                {ENGINE_MODULES.map((mod, idx) => {
                  const Icon = mod.icon;
                  return (
                    <motion.div
                      className="matrix-card spotlight-card"
                      key={mod.id}
                      {...spotlight}
                      initial={{ opacity: 0, y: 12 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: idx * 0.06, duration: 0.24 }}
                      whileHover={{ y: -4 }}
                    >
                      <div className="matrix-card-head">
                        <div className="matrix-icon">
                          <Icon size={17} />
                        </div>
                        <div>
                          <strong>{mod.title}</strong>
                          <small>{mod.model}</small>
                        </div>
                      </div>
                      <ul className="matrix-list">
                        {mod.highlights.map((h) => (
                          <li key={h}>{h}</li>
                        ))}
                      </ul>
                      <motion.button
                        type="button"
                        className="ghost-mini-btn matrix-try-btn"
                        onClick={() => {
                          onSelectMode(mod.id);
                          onClose();
                        }}
                        whileHover={{ y: -1 }}
                        whileTap={{ scale: 0.97 }}
                      >
                        <Sparkles size={12} /> Open {mod.id} Analyzer
                      </motion.button>
                    </motion.div>
                  );
                })}
              </div>

              <div className="matrix-footer-banner">
                <div className="matrix-banner-item">
                  <Activity size={15} />
                  <span>SHAP Feature Attributions</span>
                </div>
                <div className="matrix-banner-item">
                  <Link2 size={15} />
                  <span>Zero-Click URL Sandbox</span>
                </div>
                <div className="matrix-banner-item">
                  <Bot size={15} />
                  <span>Agentic LLM Forensics</span>
                </div>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
