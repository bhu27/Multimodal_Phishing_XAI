import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AnimatePresence,
  MotionConfig,
  Reorder,
  motion,
} from "framer-motion";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Bell,
  Bot,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Command,
  Copy,
  Cpu,
  Download,
  Eye,
  GripHorizontal,
  History,
  LayoutDashboard,
  Link2,
  LoaderCircle,
  LockKeyhole,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Sun,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import {
  DEMO_EMAIL_RESULT,
  MODES,
  SAMPLE_PRESETS,
  detectSuggestedModality,
} from "./data/presets";
import { buildMarkdownReport, truncateText } from "./utils/formatters";
import { useCardSpotlight } from "./utils/useCursorGlow";
import { ResultCard } from "./components/ResultCard";
import {
  AgentAssessment,
  LLMReport,
  PipelineTimeline,
  UrlInvestigation,
} from "./components/InvestigationPanels";
import {
  EngineMatrixModal,
  HistoryDrawer,
  NotificationsPopover,
  SettingsModal,
} from "./components/WorkspaceDrawers";
import { EASE_OUT_EXPO, SPRING_SNAPPY } from "./utils/motionConstants";
import {
  AnimatedNumber,
  FloatingQuickDock,
  Tooltip,
} from "./components/MotionPrimitives";
import { CommandPalette } from "./components/CommandPalette";
import { SessionAnalytics } from "./components/SessionAnalytics";
import "./App.css";

const HISTORY_STORAGE_KEY = "phishguard_history_v1";
const SETTINGS_STORAGE_KEY = "phishguard_settings_v1";
const KPI_ORDER_STORAGE_KEY = "phishguard_kpi_order_v1";

const DEFAULT_KPI_ORDER = ["scans", "threats", "engine"];

const DEFAULT_SETTINGS = {
  apiBaseUrl: "http://127.0.0.1:5000",
  autoScroll: true,
  showRawJson: true,
  compactShap: false,
  sidebarCollapsed: false,
  theme: "midnight",
};

const LOADING_STAGES = [
  "Normalizing & tokenizing submission",
  "Running modality-specific ML classifier",
  "Computing SHAP feature attributions",
  "Cross-checking embedded URLs & AI report",
];

function loadStoredJson(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function useIsDesktop(breakpoint = 861) {
  const [isDesktop, setIsDesktop] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= breakpoint : true
  );

  useEffect(() => {
    const mq = window.matchMedia(`(min-width: ${breakpoint}px)`);
    const update = () => setIsDesktop(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, [breakpoint]);

  return isDesktop;
}

function App() {
  const [settings, setSettings] = useState(() => ({
    ...DEFAULT_SETTINGS,
    ...loadStoredJson(SETTINGS_STORAGE_KEY, {}),
  }));
  const [history, setHistory] = useState(() => {
    const saved = loadStoredJson(HISTORY_STORAGE_KEY, []);
    return Array.isArray(saved) ? saved : [];
  });
  const [kpiOrder, setKpiOrder] = useState(() => {
    const saved = loadStoredJson(KPI_ORDER_STORAGE_KEY, DEFAULT_KPI_ORDER);
    return Array.isArray(saved) && saved.length === 3 ? saved : DEFAULT_KPI_ORDER;
  });

  const [activeMode, setActiveMode] = useState("URL");
  const [activeNavSection, setActiveNavSection] = useState("overview");
  const [inputText, setInputText] = useState("");
  const [loading, setLoading] = useState(false);
  const [loadingStageIndex, setLoadingStageIndex] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [backendOnline, setBackendOnline] = useState(false);
  const [healthChecked, setHealthChecked] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const [historyOpen, setHistoryOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [matrixOpen, setMatrixOpen] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [alerts, setAlerts] = useState([]);
  const [copiedReport, setCopiedReport] = useState(false);
  const [copiedJson, setCopiedJson] = useState(false);
  const [toast, setToast] = useState(null);

  const shellRef = useRef(null);
  const resultsRef = useRef(null);
  const analyzerRef = useRef(null);
  const overviewRef = useRef(null);
  const radarBoundsRef = useRef(null);
  const toastTimerRef = useRef(null);
  const spotlight = useCardSpotlight();
  const isDesktop = useIsDesktop(861);

  const apiBase = (settings.apiBaseUrl || DEFAULT_SETTINGS.apiBaseUrl).replace(
    /\/+$/,
    ""
  );
  const theme = settings.theme === "daylight" ? "daylight" : "midnight";
  const sidebarCollapsed = Boolean(settings.sidebarCollapsed);

  const showToast = useCallback((message, tone = "info") => {
    if (toastTimerRef.current) {
      window.clearTimeout(toastTimerRef.current);
    }
    setToast({ id: Date.now(), message, tone });
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
    }, 3000);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  // Global Ctrl+K / Cmd+K shortcut for Command Palette
  useEffect(() => {
    const onKeyDown = (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setCommandOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  // Step through multi-stage loading indicator while request is in-flight
  useEffect(() => {
    if (!loading) return;
    const timer = window.setInterval(() => {
      setLoadingStageIndex((prev) =>
        prev < LOADING_STAGES.length - 1 ? prev + 1 : prev
      );
    }, 1150);
    return () => window.clearInterval(timer);
  }, [loading]);

  useEffect(() => {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Ignore storage quota errors
    }
  }, [history]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        SETTINGS_STORAGE_KEY,
        JSON.stringify(settings)
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [settings]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        KPI_ORDER_STORAGE_KEY,
        JSON.stringify(kpiOrder)
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [kpiOrder]);

  const handleShellPointerMove = useCallback((event) => {
    if (!shellRef.current) return;
    shellRef.current.style.setProperty("--cursor-x", `${event.clientX}px`);
    shellRef.current.style.setProperty("--cursor-y", `${event.clientY}px`);
  }, []);

  const fetchHealthStatus = useCallback(async (baseUrl) => {
    try {
      const response = await fetch(`${baseUrl}/api/health`);
      const data = await response.json();
      return response.ok && data.status === "SUCCESS";
    } catch {
      return false;
    }
  }, []);

  const checkBackend = useCallback(async () => {
    setCheckingHealth(true);
    const ok = await fetchHealthStatus(apiBase);
    setBackendOnline(ok);
    setHealthChecked(true);
    setCheckingHealth(false);
    showToast(
      ok ? "Backend engine connected" : "Backend offline — Demo preview ready",
      ok ? "safe" : "warn"
    );
  }, [apiBase, fetchHealthStatus, showToast]);

  useEffect(() => {
    let cancelled = false;

    const runCheck = async () => {
      const ok = await fetchHealthStatus(apiBase);
      if (!cancelled) {
        setBackendOnline(ok);
        setHealthChecked(true);
      }
    };

    runCheck();
    const intervalId = window.setInterval(runCheck, 15000);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [apiBase, fetchHealthStatus]);

  const activeModeConfig = useMemo(
    () => MODES.find((m) => m.id === activeMode) || MODES[0],
    [activeMode]
  );

  const suggestedModality = useMemo(
    () => detectSuggestedModality(inputText, activeMode),
    [inputText, activeMode]
  );

  const stats = useMemo(() => {
    const total = history.length;
    const threats = history.filter(
      (item) => String(item.verdict || "").toUpperCase() === "PHISHING"
    ).length;
    const avgConfidence =
      total > 0
        ? history.reduce((acc, item) => acc + Number(item.confidence || 0), 0) /
          total
        : 0;
    return { total, threats, avgConfidence };
  }, [history]);

  const pushAlert = useCallback((alert) => {
    setAlerts((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toISOString(),
        ...alert,
      },
      ...prev.slice(0, 19),
    ]);
  }, []);

  const selectMode = useCallback((mode, keepInput = false) => {
    setActiveMode(mode);
    if (!keepInput) {
      setInputText("");
    }
    setResult(null);
    setError("");
    setMobileNavOpen(false);
  }, []);

  const toggleTheme = useCallback(() => {
    const next = theme === "daylight" ? "midnight" : "daylight";
    setSettings((prev) => ({
      ...prev,
      theme: next,
    }));
    showToast(
      next === "daylight"
        ? "Switched to Daylight theme"
        : "Switched to Cyber Dark theme"
    );
  }, [theme, showToast]);

  const toggleSidebarCollapse = useCallback(() => {
    setSettings((prev) => ({
      ...prev,
      sidebarCollapsed: !prev.sidebarCollapsed,
    }));
  }, []);

  const loadDemoPreview = useCallback(() => {
    setActiveMode("EMAIL");
    setInputText(SAMPLE_PRESETS.EMAIL[0].value);
    setError("");
    setResult(DEMO_EMAIL_RESULT);
    showToast("Loaded interactive Email + URL sample report", "info");
    window.setTimeout(() => {
      resultsRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    }, 90);
  }, [showToast]);

  const analyzeInput = async () => {
    const trimmed = inputText.trim();
    if (!trimmed) {
      setError("Please enter content to analyze.");
      return;
    }

    setLoading(true);
    setLoadingStageIndex(0);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${apiBase}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          modality: activeMode,
          input_text: trimmed,
        }),
      });

      const data = await response.json();

      if (!response.ok || data.status === "FAILED") {
        throw new Error(data.error || "Analysis could not be completed.");
      }

      setResult(data);

      const det = data.detection_result || {};
      const verdict = String(det.prediction || "UNKNOWN").toUpperCase();
      const confidence = Number(det.confidence ?? 0);

      const entry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        timestamp: new Date().toISOString(),
        modality: activeMode,
        inputText: trimmed,
        verdict,
        confidence,
        riskLevel: det.risk_level || "UNKNOWN",
        result: data,
      };
      setHistory((prev) => [entry, ...prev].slice(0, 30));

      if (verdict === "PHISHING") {
        pushAlert({
          tone: "danger",
          title: `${activeMode} Phishing Detected`,
          message: `${truncateText(trimmed, 56)} (${confidence.toFixed(1)}% confidence)`,
        });
        showToast(`PHISHING flagged (${confidence.toFixed(1)}%)`, "danger");
      } else if (
        String(data.agent_assessment?.review_status || "").toUpperCase() ===
        "NEEDS_REVIEW"
      ) {
        pushAlert({
          tone: "danger",
          title: `Manual Review Flagged (${activeMode})`,
          message: truncateText(data.agent_assessment?.reason || trimmed, 70),
        });
        showToast("Scan complete — Manual review flagged", "warn");
      } else {
        pushAlert({
          tone: "safe",
          title: `${activeMode} Scan Completed`,
          message: `Classified as ${verdict} (${confidence.toFixed(1)}% confidence)`,
        });
        showToast(`Verified ${verdict} (${confidence.toFixed(1)}%)`, "safe");
      }

      if (settings.autoScroll) {
        window.setTimeout(() => {
          resultsRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          });
        }, 80);
      }
    } catch (err) {
      const message = String(err.message || "");
      setError(
        message.includes("Failed to fetch")
          ? `Cannot connect to Flask backend at ${apiBase}. Start the server or click "Preview Demo Report" to explore the UI.`
          : message
      );
    } finally {
      setLoading(false);
    }
  };

  const handleTextareaKeyDown = (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      if (!loading && inputText.trim()) {
        analyzeInput();
      }
    }
  };

  const clearInput = () => {
    setInputText("");
    setError("");
    setResult(null);
  };

  const handleRestoreHistory = useCallback(
    (entry) => {
      setActiveMode(entry.modality);
      setInputText(entry.inputText);
      setResult(entry.result);
      setError("");
      showToast(`Restored ${entry.modality} investigation`);
      window.setTimeout(() => {
        resultsRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 80);
    },
    [showToast]
  );

  const handleCopyMarkdownReport = async () => {
    if (!result) return;
    try {
      const md = buildMarkdownReport(result, inputText);
      await navigator.clipboard.writeText(md);
      setCopiedReport(true);
      showToast("Markdown report copied to clipboard", "safe");
      window.setTimeout(() => setCopiedReport(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  const handleCopyRawJson = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
      setCopiedJson(true);
      showToast("Raw JSON copied to clipboard", "safe");
      window.setTimeout(() => setCopiedJson(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  const handleDownloadJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `phishguard-${activeMode.toLowerCase()}-${Date.now()}.json`;
    link.click();
    URL.revokeObjectURL(url);
    showToast("JSON telemetry exported", "safe");
  };

  const kpiCardsMap = {
    scans: {
      id: "scans",
      pill: "SESSION TELEMETRY",
      iconClass: "neon",
      icon: ScanSearch,
      label: "Scans recorded",
      value: stats.total > 0 ? <AnimatedNumber value={stats.total} /> : "03 Branches",
      sub:
        stats.total > 0
          ? `Avg confidence ${stats.avgConfidence.toFixed(1)}% · View history →`
          : "URL, Email & SMS models ready",
      onClick: () => setHistoryOpen(true),
    },
    threats: {
      id: "threats",
      pill: "AGENTIC TRIAGE",
      iconClass: "rose",
      icon: ShieldAlert,
      label: "Threats flagged",
      value: <AnimatedNumber value={stats.threats} />,
      sub: "Cross-checks embedded links & confidence",
      onClick: () => setHistoryOpen(true),
    },
    engine: {
      id: "engine",
      pill: "EXPLAINABLE AI",
      iconClass: "cyan",
      icon: Activity,
      label: "Attribution engine",
      value: "SHAP + LLM",
      sub: "Click to inspect model architecture →",
      onClick: () => setMatrixOpen(true),
    },
  };

  const isKpiReordered =
    kpiOrder.join(",") !== DEFAULT_KPI_ORDER.join(",");

  const mainDetection = result?.detection_result;
  const investigation =
    activeMode === "SMS"
      ? result?.sms_investigation
      : activeMode === "EMAIL"
        ? result?.email_investigation
        : null;
  const agentAssessment = result?.agent_assessment;
  const showResults = Boolean(result);
  const unreadDangerCount = alerts.filter((a) => a.tone === "danger").length;

  return (
    <MotionConfig reducedMotion="user">
      <div
        className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}
        data-theme={theme}
        ref={shellRef}
        onMouseMove={handleShellPointerMove}
      >
        <div className="cursor-spotlight" aria-hidden="true" />

        <div className="ambient-aurora" aria-hidden="true">
          <span className="aurora-orb orb-1" />
          <span className="aurora-orb orb-2" />
          <span className="aurora-orb orb-3" />
        </div>

        <AnimatePresence>
          {mobileNavOpen && (
            <motion.div
              className="mobile-sidebar-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileNavOpen(false)}
            />
          )}
        </AnimatePresence>

        <aside
          className={`sidebar ${mobileNavOpen ? "open" : ""} ${
            sidebarCollapsed ? "collapsed" : ""
          }`}
        >
          <div className="sidebar-top-row">
            <div className="brand">
              <motion.div
                className="brand-icon"
                whileHover={{ rotate: [0, -8, 8, 0], scale: 1.06 }}
                transition={{ duration: 0.45 }}
              >
                <ShieldCheck size={23} />
              </motion.div>
              {!sidebarCollapsed && (
                <div className="brand-text">
                  <h2>
                    PhishGuard<span>AI</span>
                  </h2>
                  <p>NEURAL THREAT CONSOLE</p>
                </div>
              )}
            </div>

            <Tooltip
              content={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              placement="right"
              disabled={!isDesktop}
            >
              <button
                type="button"
                className="sidebar-collapse-btn"
                onClick={toggleSidebarCollapse}
                aria-label={
                  sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"
                }
              >
                {sidebarCollapsed ? (
                  <PanelLeftOpen size={16} />
                ) : (
                  <PanelLeftClose size={16} />
                )}
              </button>
            </Tooltip>

            <button
              type="button"
              className="mobile-close-btn"
              onClick={() => setMobileNavOpen(false)}
              aria-label="Close navigation"
            >
              <X size={18} />
            </button>
          </div>

          {!sidebarCollapsed && <div className="sidebar-label">WORKSPACE</div>}
          <nav className="nav-menu" aria-label="Workspace navigation">
            <Tooltip
              content="Overview"
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <button
                type="button"
                className={`nav-item ${
                  activeNavSection === "overview" ? "active" : ""
                }`}
                onClick={() => {
                  setActiveNavSection("overview");
                  overviewRef.current?.scrollIntoView({ behavior: "smooth" });
                  setMobileNavOpen(false);
                }}
              >
                {activeNavSection === "overview" && (
                  <motion.span
                    layoutId="sidebar-workspace-pill"
                    className="nav-active-pill"
                    transition={SPRING_SNAPPY}
                  />
                )}
                <LayoutDashboard size={17} className="nav-icon" />
                {!sidebarCollapsed && <span className="nav-label">Overview</span>}
              </button>
            </Tooltip>

            <Tooltip
              content="Threat Analyzer"
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <button
                type="button"
                className={`nav-item ${
                  activeNavSection === "analyzer" ? "active" : ""
                }`}
                onClick={() => {
                  setActiveNavSection("analyzer");
                  analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
                  setMobileNavOpen(false);
                }}
              >
                {activeNavSection === "analyzer" && (
                  <motion.span
                    layoutId="sidebar-workspace-pill"
                    className="nav-active-pill"
                    transition={SPRING_SNAPPY}
                  />
                )}
                <ScanSearch size={17} className="nav-icon" />
                {!sidebarCollapsed && (
                  <span className="nav-label">Threat Analyzer</span>
                )}
              </button>
            </Tooltip>

            <Tooltip
              content={`Scan History (${history.length})`}
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <button
                type="button"
                className="nav-item"
                onClick={() => {
                  setHistoryOpen(true);
                  setMobileNavOpen(false);
                }}
              >
                <History size={17} className="nav-icon" />
                {!sidebarCollapsed && (
                  <>
                    <span className="nav-label">Scan History</span>
                    {history.length > 0 && (
                      <span className="nav-badge tabular-nums">
                        {history.length}
                      </span>
                    )}
                  </>
                )}
              </button>
            </Tooltip>

            <Tooltip
              content="Engine Matrix"
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <button
                type="button"
                className="nav-item"
                onClick={() => {
                  setMatrixOpen(true);
                  setMobileNavOpen(false);
                }}
              >
                <Cpu size={17} className="nav-icon" />
                {!sidebarCollapsed && (
                  <span className="nav-label">Engine Matrix</span>
                )}
              </button>
            </Tooltip>
          </nav>

          {!sidebarCollapsed && (
            <div className="sidebar-label second-label">DETECTION MODULES</div>
          )}
          {sidebarCollapsed && <div className="sidebar-divider" />}
          <nav className="nav-menu" aria-label="Detection modules">
            {MODES.map((mode) => {
              const Icon = mode.icon;
              const isSelected = activeMode === mode.id;
              return (
                <Tooltip
                  key={mode.id}
                  content={mode.label}
                  placement="right"
                  fullWidth
                  disabled={!sidebarCollapsed}
                >
                  <button
                    type="button"
                    className={`nav-item ${isSelected ? "selected" : ""}`}
                    onClick={() => selectMode(mode.id)}
                  >
                    {isSelected && (
                      <motion.span
                        layoutId="sidebar-module-pill"
                        className="nav-active-pill"
                        transition={SPRING_SNAPPY}
                      />
                    )}
                    <Icon size={17} className="nav-icon" />
                    {!sidebarCollapsed && (
                      <span className="nav-label">{mode.label}</span>
                    )}
                  </button>
                </Tooltip>
              );
            })}
          </nav>

          <div className="sidebar-bottom">
            <Tooltip
              content={
                backendOnline ? "Flask API connected" : "Backend offline"
              }
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <div className="sidebar-status">
                <span
                  className={`online-dot ${backendOnline ? "" : "offline-dot"}`}
                />
                {!sidebarCollapsed && (
                  <>
                    <div className="status-text">
                      <strong>Detection engine</strong>
                      <small>
                        {!healthChecked
                          ? "Checking connection..."
                          : backendOnline
                            ? "Flask API connected"
                            : "Backend offline"}
                      </small>
                    </div>
                    <button
                      type="button"
                      className="mini-refresh-btn"
                      onClick={checkBackend}
                      title="Re-check backend health"
                      aria-label="Re-check backend health"
                    >
                      <RefreshCw
                        size={13}
                        className={checkingHealth ? "spin" : ""}
                      />
                    </button>
                  </>
                )}
              </div>
            </Tooltip>

            <Tooltip
              content="Settings"
              placement="right"
              fullWidth
              disabled={!sidebarCollapsed}
            >
              <button
                type="button"
                className="nav-item"
                onClick={() => {
                  setSettingsOpen(true);
                  setMobileNavOpen(false);
                }}
              >
                <Settings size={17} className="nav-icon" />
                {!sidebarCollapsed && <span className="nav-label">Settings</span>}
              </button>
            </Tooltip>

            {!sidebarCollapsed && (
              <div className="sidebar-footer">
                MULTI-MODAL PHISHING DETECTION
                <br />
                WITH EXPLAINABLE AI
              </div>
            )}
          </div>
        </aside>

        <main className="main-content" ref={overviewRef}>
          <header className="topbar">
            <div className="topbar-left">
              <button
                type="button"
                className="icon-button mobile-menu-btn"
                onClick={() => setMobileNavOpen(true)}
                aria-label="Open menu"
              >
                <Menu size={19} />
              </button>
              <div>
                <div className="breadcrumb">
                  <button
                    type="button"
                    className="breadcrumb-link"
                    onClick={() =>
                      overviewRef.current?.scrollIntoView({ behavior: "smooth" })
                    }
                  >
                    Workspace
                  </button>
                  <ChevronRight size={13} />
                  <button
                    type="button"
                    className="breadcrumb-link active-crumb"
                    onClick={() =>
                      analyzerRef.current?.scrollIntoView({ behavior: "smooth" })
                    }
                  >
                    {activeModeConfig.label}
                  </button>
                </div>
                <h1>Security Operations Console</h1>
              </div>
            </div>

            <div className="topbar-right">
              <Tooltip content="Search commands, samples & history" shortcut="Ctrl+K">
                <motion.button
                  type="button"
                  className="topbar-search-btn"
                  onClick={() => setCommandOpen(true)}
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.98 }}
                >
                  <Search size={14} />
                  <span className="topbar-search-placeholder">
                    Quick search...
                  </span>
                  <kbd className="topbar-search-kbd">
                    <Command size={10} />K
                  </kbd>
                </motion.button>
              </Tooltip>

              <Tooltip content="Click to refresh backend status">
                <motion.button
                  type="button"
                  className={`system-status ${
                    backendOnline ? "" : "system-offline"
                  }`}
                  onClick={checkBackend}
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.97 }}
                >
                  <span
                    className={`online-dot ${backendOnline ? "" : "offline-dot"}`}
                  />
                  {backendOnline ? "System operational" : "Backend offline"}
                </motion.button>
              </Tooltip>

              <Tooltip content="Engine Matrix">
                <motion.button
                  type="button"
                  className="icon-button"
                  onClick={() => setMatrixOpen(true)}
                  aria-label="Open engine architecture matrix"
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.93 }}
                >
                  <Cpu size={18} />
                </motion.button>
              </Tooltip>

              <Tooltip
                content={
                  theme === "midnight"
                    ? "Switch to Daylight theme"
                    : "Switch to Cyber Dark theme"
                }
              >
                <motion.button
                  type="button"
                  className="icon-button"
                  onClick={toggleTheme}
                  aria-label={`Switch to ${
                    theme === "midnight" ? "light" : "dark"
                  } theme`}
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.93 }}
                >
                  <AnimatePresence mode="wait" initial={false}>
                    <motion.span
                      key={theme}
                      className="icon-morph-wrap"
                      initial={{ rotate: -45, opacity: 0, scale: 0.7 }}
                      animate={{ rotate: 0, opacity: 1, scale: 1 }}
                      exit={{ rotate: 45, opacity: 0, scale: 0.7 }}
                      transition={{ duration: 0.18 }}
                    >
                      {theme === "midnight" ? (
                        <Sun size={18} />
                      ) : (
                        <Moon size={18} />
                      )}
                    </motion.span>
                  </AnimatePresence>
                </motion.button>
              </Tooltip>

              <Tooltip content="Scan History">
                <motion.button
                  type="button"
                  className="icon-button"
                  onClick={() => setHistoryOpen(true)}
                  aria-label="Open scan history"
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.93 }}
                >
                  <History size={18} />
                </motion.button>
              </Tooltip>

              <div className="notification-anchor">
                <Tooltip content="Session Alerts">
                  <motion.button
                    type="button"
                    className="icon-button"
                    aria-label="Notifications"
                    onClick={() => setAlertsOpen((prev) => !prev)}
                    whileHover={{ y: -2 }}
                    whileTap={{ scale: 0.93 }}
                  >
                    <Bell size={18} />
                    {unreadDangerCount > 0 && (
                      <motion.span
                        className="notif-badge"
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        transition={SPRING_SNAPPY}
                      >
                        {unreadDangerCount}
                      </motion.span>
                    )}
                  </motion.button>
                </Tooltip>
                <NotificationsPopover
                  open={alertsOpen}
                  onClose={() => setAlertsOpen(false)}
                  alerts={alerts}
                  onClearAlerts={() => setAlerts([])}
                />
              </div>

              <Tooltip content="Console Settings">
                <motion.button
                  type="button"
                  className="icon-button"
                  onClick={() => setSettingsOpen(true)}
                  aria-label="Open settings"
                  whileHover={{ y: -2, rotate: 24 }}
                  whileTap={{ scale: 0.93 }}
                >
                  <Settings size={18} />
                </motion.button>
              </Tooltip>

              <Tooltip content="PhishGuard Analyst">
                <motion.div
                  className="avatar"
                  whileHover={{ scale: 1.07 }}
                  transition={SPRING_SNAPPY}
                >
                  PG
                </motion.div>
              </Tooltip>
            </div>
          </header>

          <motion.section
            className="welcome-section spotlight-card"
            {...spotlight}
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.48, ease: EASE_OUT_EXPO }}
          >
            <div className="welcome-copy">
              <div className="hero-badge-row">
                <span className="eyebrow-pill">
                  <Sparkles size={13} /> AGENTIC MULTI-MODAL XAI
                </span>
                <motion.button
                  type="button"
                  className="telemetry-chip clickable-chip"
                  onClick={() => setMatrixOpen(true)}
                  whileHover={{ y: -1, scale: 1.02 }}
                  whileTap={{ scale: 0.97 }}
                >
                  <Cpu size={12} /> URL · EMAIL · SMS + SHAP
                </motion.button>
              </div>

              <h2>
                Detect, explain, and neutralize{" "}
                <span className="gradient-text">phishing threats</span>.
              </h2>
              <p>
                Real-time threat classification powered by specialized ML models,
                interactive SHAP feature attributions, zero-click URL extraction,
                and AI forensic narratives.
              </p>

              <div className="hero-actions">
                <motion.button
                  type="button"
                  className="analyze-button compact-btn glow-cta"
                  onClick={() => {
                    setActiveNavSection("analyzer");
                    analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
                  }}
                  whileHover={{ y: -2, scale: 1.02 }}
                  whileTap={{ scale: 0.97 }}
                >
                  <ScanSearch size={16} /> Launch Threat Scan
                </motion.button>
                <motion.button
                  type="button"
                  className="ghost-hero-btn"
                  onClick={loadDemoPreview}
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.97 }}
                >
                  <Eye size={15} /> Preview Sample Report
                </motion.button>
                {history.length > 0 && (
                  <motion.button
                    type="button"
                    className="ghost-hero-btn"
                    onClick={() => setHistoryOpen(true)}
                    whileHover={{ y: -2 }}
                    whileTap={{ scale: 0.97 }}
                  >
                    <History size={15} /> History ({history.length})
                  </motion.button>
                )}
              </div>
            </div>

            <motion.div
              ref={radarBoundsRef}
              className="cyber-radar"
              whileHover={{ scale: 1.03 }}
              transition={SPRING_SNAPPY}
            >
              <div className="radar-ring r1" />
              <div className="radar-ring r2" />
              <div className="radar-sweep" />
              <motion.div
                className="radar-core"
                whileHover={{ scale: 1.12, rotate: 4 }}
                transition={SPRING_SNAPPY}
              >
                <ShieldCheck size={42} strokeWidth={1.5} />
              </motion.div>

              <motion.button
                type="button"
                className="floating-node fn-1"
                drag
                dragConstraints={radarBoundsRef}
                dragElastic={0.25}
                dragSnapToOrigin
                whileDrag={{ scale: 1.1, zIndex: 10 }}
                whileHover={{ scale: 1.07 }}
                onClick={() => setMatrixOpen(true)}
                title="Drag or click to inspect SHAP XAI"
              >
                <Activity size={12} /> SHAP XAI
              </motion.button>
              <motion.button
                type="button"
                className="floating-node fn-2"
                drag
                dragConstraints={radarBoundsRef}
                dragElastic={0.25}
                dragSnapToOrigin
                whileDrag={{ scale: 1.1, zIndex: 10 }}
                whileHover={{ scale: 1.07 }}
                onClick={() => setMatrixOpen(true)}
                title="Drag or click to inspect URL Sandbox"
              >
                <Link2 size={12} /> URL Sandbox
              </motion.button>
              <motion.button
                type="button"
                className="floating-node fn-3"
                drag
                dragConstraints={radarBoundsRef}
                dragElastic={0.25}
                dragSnapToOrigin
                whileDrag={{ scale: 1.1, zIndex: 10 }}
                whileHover={{ scale: 1.07 }}
                onClick={() => setMatrixOpen(true)}
                title="Drag or click to inspect AI Agent"
              >
                <Bot size={12} /> AI Agent
              </motion.button>
            </motion.div>
          </motion.section>

          <div className="kpi-section-wrap">
            <div className="kpi-section-toolbar">
              <span className="kpi-hint-label">
                <GripHorizontal size={12} />
                {isDesktop
                  ? "Drag telemetry cards to reorder your workspace"
                  : "Live Session Telemetry"}
              </span>
              {isKpiReordered && (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setKpiOrder(DEFAULT_KPI_ORDER)}
                >
                  <RotateCcw size={12} /> Reset layout
                </button>
              )}
            </div>

            <Reorder.Group
              axis={isDesktop ? "x" : "y"}
              values={kpiOrder}
              onReorder={setKpiOrder}
              className="stats-grid"
              as="section"
              aria-label="Workspace telemetry cards"
            >
              {kpiOrder.map((cardKey, idx) => {
                const card = kpiCardsMap[cardKey];
                if (!card) return null;
                const Icon = card.icon;
                return (
                  <Reorder.Item
                    key={card.id}
                    value={card.id}
                    dragListener={isDesktop}
                    className="stat-card interactive-stat spotlight-card"
                    {...spotlight}
                    initial={{ opacity: 0, y: 14 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{
                      delay: 0.08 + idx * 0.06,
                      duration: 0.35,
                      ease: EASE_OUT_EXPO,
                    }}
                    whileHover={{ y: -4, scale: 1.012 }}
                    whileDrag={{
                      scale: 1.04,
                      zIndex: 20,
                      boxShadow: "0 24px 56px rgba(0, 245, 160, 0.22)",
                    }}
                  >
                    <div className="stat-card-top">
                      <div className={`stat-icon ${card.iconClass}`}>
                        <Icon size={19} />
                      </div>
                      <div className="stat-top-right">
                        <span className="stat-pill">{card.pill}</span>
                        {isDesktop && (
                          <span
                            className="card-drag-indicator"
                            title="Drag card to reorder"
                          >
                            <GripHorizontal size={14} />
                          </span>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="stat-card-body-btn"
                      onClick={card.onClick}
                    >
                      <span>{card.label}</span>
                      <strong className="tabular-nums">{card.value}</strong>
                      <small>{card.sub}</small>
                    </button>
                  </Reorder.Item>
                );
              })}
            </Reorder.Group>
          </div>

          <SessionAnalytics
            history={history}
            onLoadDemo={loadDemoPreview}
            onSelectMode={(mode) => {
              selectMode(mode);
              analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
            }}
          />

          <motion.section
            className="analyzer-section"
            id="analyzer"
            ref={analyzerRef}
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.1 }}
            transition={{ duration: 0.45, ease: EASE_OUT_EXPO }}
          >
            <div className="section-heading">
              <div>
                <div className="eyebrow">THREAT ANALYSIS WORKBENCH</div>
                <h2>Analyze suspicious content</h2>
                <p>{activeModeConfig.description}</p>
              </div>
              <div className="secure-tag">
                <LockKeyhole size={14} /> Zero-Click Local Analysis
              </div>
            </div>

            <div className="analyzer-glow-shell">
              <div className="analyzer-card">
                <div
                  className="modality-selector-grid"
                  role="tablist"
                  aria-label="Detection modality"
                >
                  {MODES.map((mode) => {
                    const Icon = mode.icon;
                    const isActive = activeMode === mode.id;
                    return (
                      <motion.button
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        key={mode.id}
                        className={`modality-card-tab spotlight-card ${
                          isActive ? "active" : ""
                        }`}
                        onClick={() => selectMode(mode.id)}
                        {...spotlight}
                        whileHover={{ y: -2 }}
                        whileTap={{ scale: 0.985 }}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="active-modality-bg"
                            className="modality-active-bg"
                            transition={SPRING_SNAPPY}
                          />
                        )}
                        <div className="modality-tab-icon">
                          <Icon size={18} />
                        </div>
                        <div className="modality-tab-copy">
                          <strong>{mode.label}</strong>
                          <span>{mode.tagline}</span>
                        </div>
                        {isActive && <span className="active-dot-indicator" />}
                      </motion.button>
                    );
                  })}
                </div>

                <div className="input-area">
                  <div className="input-label-row">
                    <label htmlFor="analysis-input">
                      {activeModeConfig.inputLabel}
                    </label>

                    <div className="preset-bar">
                      <span className="preset-label">Quick Samples:</span>
                      {(SAMPLE_PRESETS[activeMode] || []).map((preset) => (
                        <Tooltip
                          key={preset.id}
                          content={truncateText(preset.value, 60)}
                        >
                          <motion.button
                            type="button"
                            className={`preset-chip tone-${preset.tone}`}
                            onClick={() => {
                              setInputText(preset.value);
                              setError("");
                              setResult(null);
                              showToast(`Loaded "${preset.label}" sample`);
                            }}
                            whileHover={{ y: -2, scale: 1.02 }}
                            whileTap={{ scale: 0.96 }}
                          >
                            <Sparkles size={11} /> {preset.label}
                          </motion.button>
                        </Tooltip>
                      ))}
                    </div>
                  </div>

                  <AnimatePresence>
                    {suggestedModality && (
                      <motion.div
                        className="modality-hint"
                        initial={{ opacity: 0, height: 0, marginTop: 0 }}
                        animate={{ opacity: 1, height: "auto", marginTop: 12 }}
                        exit={{ opacity: 0, height: 0, marginTop: 0 }}
                        transition={{ duration: 0.22 }}
                      >
                        <Zap size={14} />
                        <span>
                          Detected <strong>{suggestedModality}</strong> pattern
                          in your input.
                        </span>
                        <button
                          type="button"
                          className="hint-switch-btn"
                          onClick={() => selectMode(suggestedModality, true)}
                        >
                          Switch to {suggestedModality}
                        </button>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  <textarea
                    id="analysis-input"
                    value={inputText}
                    onChange={(event) => setInputText(event.target.value)}
                    onKeyDown={handleTextareaKeyDown}
                    placeholder={activeModeConfig.placeholder}
                    rows={activeMode === "URL" ? 3 : 7}
                    className={activeMode === "URL" ? "mono-input" : ""}
                  />

                  <div className="input-footer">
                    <div className="input-counters tabular-nums">
                      <span>{inputText.length} chars</span>
                      <span>·</span>
                      <span>
                        {inputText.trim()
                          ? inputText.trim().split(/\s+/).length
                          : 0}{" "}
                        words
                      </span>
                      <span className="shortcut-hint">
                        · <kbd>Ctrl</kbd>+<kbd>Enter</kbd> to scan
                      </span>
                    </div>
                    <div className="input-actions">
                      <button
                        type="button"
                        className="text-button clear-button"
                        onClick={clearInput}
                        disabled={!inputText && !result && !error}
                      >
                        <Trash2 size={14} /> Clear
                      </button>
                    </div>
                  </div>
                </div>

                <AnimatePresence>
                  {error && (
                    <motion.div
                      className="error-message"
                      role="alert"
                      initial={{ opacity: 0, y: -6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -6 }}
                    >
                      <AlertTriangle size={17} />
                      <span>{error}</span>
                      <button
                        type="button"
                        className="hint-switch-btn"
                        onClick={loadDemoPreview}
                      >
                        Preview Demo Report
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>

                <div className="analyze-footer">
                  <div className="privacy-note">
                    <LockKeyhole size={14} />
                    <span>
                      Target: <code>{apiBase}/api/analyze</code> ({activeMode}{" "}
                      branch)
                    </span>
                  </div>
                  <motion.button
                    type="button"
                    className="analyze-button glow-cta"
                    onClick={analyzeInput}
                    disabled={loading || !inputText.trim()}
                    whileHover={
                      !loading && inputText.trim()
                        ? { y: -2, scale: 1.02 }
                        : undefined
                    }
                    whileTap={
                      !loading && inputText.trim()
                        ? { scale: 0.97 }
                        : undefined
                    }
                  >
                    {loading ? (
                      <>
                        <LoaderCircle className="spin" size={18} />{" "}
                        Investigating...
                      </>
                    ) : (
                      <>
                        <ScanSearch size={18} /> Analyze {activeMode}
                        <ArrowUpRight size={17} className="cta-arrow-icon" />
                      </>
                    )}
                  </motion.button>
                </div>
              </div>
            </div>
          </motion.section>

          <AnimatePresence>
            {loading && (
              <motion.div
                className="loading-panel"
                role="status"
                aria-live="polite"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.25 }}
              >
                <div className="scanner-beam" aria-hidden="true" />
                <div className="loading-main-row">
                  <LoaderCircle className="spin" size={26} />
                  <div>
                    <strong>Running multi-modal agent investigation...</strong>
                    <p>
                      Executing {activeMode} classifier, computing SHAP feature
                      attributions, scanning embedded URLs, and synthesizing the
                      AI report.
                    </p>
                  </div>
                </div>
                <div className="loading-stages">
                  {LOADING_STAGES.map((stage, idx) => {
                    const done = idx < loadingStageIndex;
                    const current = idx === loadingStageIndex;
                    return (
                      <div
                        key={stage}
                        className={`loading-stage-chip ${
                          done ? "done" : current ? "current" : ""
                        }`}
                      >
                        <span className="stage-dot" />
                        <span>{stage}</span>
                      </div>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {!showResults && !loading && (
            <section
              className="showcase-section"
              aria-label="Investigation workflow"
            >
              <div className="showcase-grid">
                {[
                  {
                    step: "01",
                    title: "Modality-Specific ML",
                    desc: "Dedicated classifiers inspect URL lexical structure, email NLP signals, or SMS urgency triggers without opening links.",
                  },
                  {
                    step: "02",
                    title: "Agentic URL Cross-Check",
                    desc: "Embedded URLs inside emails and SMS messages are automatically extracted, scored, and checked for cross-branch disagreement.",
                  },
                  {
                    step: "03",
                    title: "SHAP + AI Forensics",
                    desc: "Interactive diverging SHAP charts pinpoint why a verdict was made alongside a clear LLM-generated security briefing.",
                  },
                ].map((item, idx) => (
                  <motion.button
                    key={item.step}
                    type="button"
                    className="showcase-card spotlight-card"
                    onClick={() => setMatrixOpen(true)}
                    {...spotlight}
                    initial={{ opacity: 0, y: 16 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    viewport={{ once: true, amount: 0.2 }}
                    transition={{
                      delay: idx * 0.08,
                      duration: 0.38,
                      ease: EASE_OUT_EXPO,
                    }}
                    whileHover={{ y: -5, scale: 1.015 }}
                    whileTap={{ scale: 0.985 }}
                  >
                    <div className="showcase-step">{item.step}</div>
                    <h4>{item.title}</h4>
                    <p>{item.desc}</p>
                  </motion.button>
                ))}
              </div>
            </section>
          )}

          <AnimatePresence>
            {showResults && (
              <motion.section
                className="results-section"
                ref={resultsRef}
                initial={{ opacity: 0, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.4, ease: EASE_OUT_EXPO }}
              >
                <div className="section-heading">
                  <div>
                    <div className="eyebrow">
                      {result?.is_demo_preview
                        ? "INTERACTIVE SAMPLE PREVIEW"
                        : "ANALYSIS OUTPUT"}
                    </div>
                    <h2>Investigation results</h2>
                    <p>
                      Verdict, SHAP explainability chart, cross-checks, and AI
                      narrative for your {activeMode} submission.
                    </p>
                  </div>

                  <div className="results-toolbar">
                    {result?.is_demo_preview && (
                      <span className="demo-badge">
                        <Eye size={13} /> Sample Preview
                      </span>
                    )}
                    <Tooltip content="Copy full Markdown investigation report">
                      <motion.button
                        type="button"
                        className="ghost-mini-btn"
                        onClick={handleCopyMarkdownReport}
                        whileHover={{ y: -1 }}
                        whileTap={{ scale: 0.96 }}
                      >
                        {copiedReport ? <Check size={14} /> : <Copy size={14} />}
                        {copiedReport ? "Report Copied" : "Copy Report"}
                      </motion.button>
                    </Tooltip>
                    <Tooltip content="Download raw JSON payload">
                      <motion.button
                        type="button"
                        className="ghost-mini-btn"
                        onClick={handleDownloadJson}
                        whileHover={{ y: -1 }}
                        whileTap={{ scale: 0.96 }}
                      >
                        <Download size={14} /> Export JSON
                      </motion.button>
                    </Tooltip>
                    <span className="success-tag">
                      <CheckCircle2 size={14} /> Completed
                    </span>
                  </div>
                </div>

                <PipelineTimeline result={result} activeMode={activeMode} />

                <div className="results-grid">
                  {mainDetection ? (
                    <ResultCard
                      result={mainDetection}
                      title={`${activeMode} CLASSIFICATION`}
                      compactShap={settings.compactShap}
                    />
                  ) : (
                    <div className="result-card">
                      <p>
                        The API returned a response, but no main detection
                        result was found.
                      </p>
                    </div>
                  )}
                </div>

                {investigation && (
                  <UrlInvestigation
                    investigation={investigation}
                    compactShap={settings.compactShap}
                  />
                )}

                <AgentAssessment assessment={agentAssessment} />

                <LLMReport result={result} />

                {settings.showRawJson && (
                  <details className="raw-response">
                    <summary>
                      <span>View complete API JSON payload</span>
                      <button
                        type="button"
                        className="ghost-mini-btn json-copy-btn"
                        onClick={(e) => {
                          e.preventDefault();
                          handleCopyRawJson();
                        }}
                      >
                        {copiedJson ? <Check size={12} /> : <Copy size={12} />}
                        {copiedJson ? "Copied" : "Copy JSON"}
                      </button>
                    </summary>
                    <pre className="mono-text">
                      {JSON.stringify(result, null, 2)}
                    </pre>
                  </details>
                )}
              </motion.section>
            )}
          </AnimatePresence>

          <footer className="page-footer">
            <span>
              PhishGuard AI · Multi-Modal Phishing Detection with Explainable AI
            </span>
            <span>
              <Clock3 size={13} /> AI-assisted analysis · Always verify
              high-risk alerts independently
            </span>
          </footer>
        </main>

        <FloatingQuickDock
          theme={theme}
          onToggleTheme={toggleTheme}
          onScrollToAnalyzer={() =>
            analyzerRef.current?.scrollIntoView({ behavior: "smooth" })
          }
          onLoadDemo={loadDemoPreview}
          onOpenHistory={() => setHistoryOpen(true)}
          onOpenCommand={() => setCommandOpen(true)}
          onOpenMatrix={() => setMatrixOpen(true)}
          historyCount={history.length}
        />

        <AnimatePresence>
          {toast && (
            <motion.div
              key={toast.id}
              className={`toast-pill tone-${toast.tone}`}
              role="status"
              initial={{ opacity: 0, y: 18, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 12, scale: 0.95 }}
              transition={{ duration: 0.22, ease: EASE_OUT_EXPO }}
            >
              <Sparkles size={14} />
              <span>{toast.message}</span>
              <button
                type="button"
                className="toast-close-btn"
                onClick={() => setToast(null)}
                aria-label="Dismiss notification"
              >
                <X size={13} />
              </button>
              <motion.span
                className="toast-progress"
                initial={{ scaleX: 1 }}
                animate={{ scaleX: 0 }}
                transition={{ duration: 3, ease: "linear" }}
              />
            </motion.div>
          )}
        </AnimatePresence>

        <CommandPalette
          open={commandOpen}
          onClose={() => setCommandOpen(false)}
          activeMode={activeMode}
          theme={theme}
          history={history}
          onSelectMode={(mode) => {
            selectMode(mode);
            analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
          }}
          onLoadPreset={(mode, preset) => {
            setActiveMode(mode);
            setInputText(preset.value);
            setError("");
            setResult(null);
            showToast(`Loaded "${preset.label}" sample`);
            analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
          }}
          onRestoreHistory={handleRestoreHistory}
          onLoadDemo={loadDemoPreview}
          onOpenHistory={() => setHistoryOpen(true)}
          onOpenMatrix={() => setMatrixOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onToggleTheme={toggleTheme}
          onCheckBackend={checkBackend}
        />

        <HistoryDrawer
          open={historyOpen}
          onClose={() => setHistoryOpen(false)}
          history={history}
          onSelectEntry={handleRestoreHistory}
          onDeleteEntry={(id) =>
            setHistory((prev) => prev.filter((item) => item.id !== id))
          }
          onClearHistory={() => {
            setHistory([]);
            showToast("Cleared local scan history");
          }}
        />

        <SettingsModal
          key={settingsOpen ? settings.apiBaseUrl : "closed"}
          open={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          settings={settings}
          onUpdateSettings={setSettings}
          onResetDefaults={() => {
            setSettings(DEFAULT_SETTINGS);
            showToast("Settings reset to defaults");
          }}
        />

        <EngineMatrixModal
          open={matrixOpen}
          onClose={() => setMatrixOpen(false)}
          onSelectMode={(mode) => {
            selectMode(mode);
            analyzerRef.current?.scrollIntoView({ behavior: "smooth" });
          }}
          backendOnline={backendOnline}
        />
      </div>
    </MotionConfig>
  );
}

export default App;
