import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Command,
  CornerDownLeft,
  Cpu,
  Eye,
  Globe,
  History,
  Mail,
  MessageSquare,
  Moon,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import { MODES, SAMPLE_PRESETS } from "../data/presets";
import { formatTimestamp, truncateText } from "../utils/formatters";
import { EASE_OUT_EXPO } from "../utils/motionConstants";

const modeIconMap = {
  URL: Globe,
  EMAIL: Mail,
  SMS: MessageSquare,
};

export function CommandPalette({
  open,
  onClose,
  activeMode,
  theme,
  history = [],
  onSelectMode,
  onLoadPreset,
  onRestoreHistory,
  onLoadDemo,
  onOpenHistory,
  onOpenMatrix,
  onOpenSettings,
  onToggleTheme,
  onCheckBackend,
}) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef(null);

  useEffect(() => {
    if (open) {
      const timer = window.setTimeout(() => {
        inputRef.current?.focus();
      }, 40);
      return () => window.clearTimeout(timer);
    }
  }, [open]);

  const items = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = [];

    // 1. Detection Modes
    MODES.forEach((mode) => {
      list.push({
        id: `mode-${mode.id}`,
        group: "Detection Modules",
        title: `Switch to ${mode.label} Analyzer`,
        subtitle: mode.tagline,
        badge: activeMode === mode.id ? "Active" : mode.shortLabel,
        icon: mode.icon,
        tone: "cyan",
        action: () => onSelectMode(mode.id),
      });
    });

    // 2. Workspace Actions
    list.push(
      {
        id: "action-demo",
        group: "Workspace Actions",
        title: "Preview Interactive Email + URL Demo Report",
        subtitle: "Load full ML + SHAP + LLM sample telemetry",
        badge: "Demo",
        icon: Eye,
        tone: "neon",
        action: onLoadDemo,
      },
      {
        id: "action-matrix",
        group: "Workspace Actions",
        title: "Inspect Multi-Modal Engine Matrix",
        subtitle: "View URL, Email, and SMS model architectures",
        badge: "Models",
        icon: Cpu,
        tone: "cyan",
        action: onOpenMatrix,
      },
      {
        id: "action-history",
        group: "Workspace Actions",
        title: "Open Scan History Drawer",
        subtitle: `${history.length} saved investigation${history.length === 1 ? "" : "s"}`,
        badge: `${history.length}`,
        icon: History,
        tone: "neutral",
        action: onOpenHistory,
      },
      {
        id: "action-theme",
        group: "Workspace Actions",
        title:
          theme === "midnight"
            ? "Switch to Daylight Theme"
            : "Switch to Cyber Dark Theme",
        subtitle: "Toggle visual color palette",
        badge: "Theme",
        icon: theme === "midnight" ? Sun : Moon,
        tone: "neutral",
        action: onToggleTheme,
      },
      {
        id: "action-health",
        group: "Workspace Actions",
        title: "Re-check Flask Backend Connection",
        subtitle: "Ping /api/health endpoint",
        badge: "API",
        icon: RefreshCw,
        tone: "neutral",
        action: onCheckBackend,
      },
      {
        id: "action-settings",
        group: "Workspace Actions",
        title: "Open Console Settings",
        subtitle: "Configure API URL, auto-scroll, and SHAP density",
        badge: "Config",
        icon: Settings,
        tone: "neutral",
        action: onOpenSettings,
      }
    );

    // 3. Threat Presets
    Object.entries(SAMPLE_PRESETS).forEach(([mode, presets]) => {
      presets.forEach((preset) => {
        list.push({
          id: `preset-${preset.id}`,
          group: "Quick Threat Samples",
          title: `Load "${preset.label}" (${mode})`,
          subtitle: truncateText(preset.value, 66),
          badge: preset.tone === "danger" ? "Phish Sample" : "Safe Sample",
          icon: Sparkles,
          tone: preset.tone === "danger" ? "danger" : "safe",
          action: () => onLoadPreset(mode, preset),
        });
      });
    });

    // 4. Recent History
    history.slice(0, 6).forEach((entry) => {
      const isPhish = String(entry.verdict || "").toUpperCase() === "PHISHING";
      list.push({
        id: `hist-${entry.id}`,
        group: "Recent Investigations",
        title: `${entry.modality}: ${truncateText(entry.inputText, 54)}`,
        subtitle: `${entry.verdict} · ${Number(entry.confidence ?? 0).toFixed(1)}% · ${formatTimestamp(entry.timestamp)}`,
        badge: entry.verdict,
        icon: isPhish ? ShieldAlert : ShieldCheck,
        tone: isPhish ? "danger" : "safe",
        subIcon: modeIconMap[entry.modality] || Globe,
        action: () => onRestoreHistory(entry),
      });
    });

    if (!q) return list;
    return list.filter(
      (item) =>
        item.title.toLowerCase().includes(q) ||
        item.subtitle.toLowerCase().includes(q) ||
        item.group.toLowerCase().includes(q) ||
        String(item.badge || "")
          .toLowerCase()
          .includes(q)
    );
  }, [
    query,
    activeMode,
    theme,
    history,
    onSelectMode,
    onLoadPreset,
    onRestoreHistory,
    onLoadDemo,
    onOpenHistory,
    onOpenMatrix,
    onOpenSettings,
    onToggleTheme,
    onCheckBackend,
  ]);

  const safeActiveIndex = Math.min(activeIndex, Math.max(0, items.length - 1));

  const handleKeyDown = (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((prev) => (items.length ? (prev + 1) % items.length : 0));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((prev) =>
        items.length ? (prev - 1 + items.length) % items.length : 0
      );
    } else if (event.key === "Enter" && items[safeActiveIndex]) {
      event.preventDefault();
      items[safeActiveIndex].action();
      onClose();
    }
  };

  // Group filtered items while preserving order
  const grouped = useMemo(() => {
    const groups = [];
    const seen = new Map();
    items.forEach((item, flatIndex) => {
      if (!seen.has(item.group)) {
        const groupObj = { name: item.group, entries: [] };
        seen.set(item.group, groupObj);
        groups.push(groupObj);
      }
      seen.get(item.group).entries.push({ ...item, flatIndex });
    });
    return groups;
  }, [items]);

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="modal-backdrop command-backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.16 }}
          onClick={onClose}
        >
          <motion.div
            className="command-palette-card"
            onClick={(e) => e.stopPropagation()}
            onKeyDown={handleKeyDown}
            role="dialog"
            aria-modal="true"
            aria-label="Command palette"
            initial={{ opacity: 0, scale: 0.96, y: -14 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: -10 }}
            transition={{ duration: 0.2, ease: EASE_OUT_EXPO }}
          >
            <div className="command-search-row">
              <Search size={17} className="command-search-icon" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setActiveIndex(0);
                }}
                placeholder="Search modes, threat samples, scan history, or actions..."
                aria-label="Search commands"
              />
              {query && (
                <button
                  type="button"
                  className="text-button clear-button"
                  onClick={() => setQuery("")}
                  aria-label="Clear search"
                >
                  <X size={14} />
                </button>
              )}
              <kbd className="command-esc-kbd">ESC</kbd>
            </div>

            <div className="command-list-body">
              {grouped.length === 0 ? (
                <div className="command-empty">
                  <Command size={26} />
                  <strong>No matching commands</strong>
                  <p>
                    Try searching for &ldquo;URL&rdquo;, &ldquo;Email&rdquo;,
                    &ldquo;Demo&rdquo;, or &ldquo;Phish&rdquo;.
                  </p>
                </div>
              ) : (
                grouped.map((group) => (
                  <div className="command-group" key={group.name}>
                    <div className="command-group-title">{group.name}</div>
                    {group.entries.map((entry) => {
                      const Icon = entry.icon;
                      const isActive = entry.flatIndex === safeActiveIndex;
                      return (
                        <button
                          key={entry.id}
                          type="button"
                          className={`command-item ${isActive ? "active" : ""}`}
                          onMouseEnter={() => setActiveIndex(entry.flatIndex)}
                          onClick={() => {
                            entry.action();
                            onClose();
                          }}
                        >
                          <span className={`command-item-icon tone-${entry.tone}`}>
                            <Icon size={15} />
                          </span>
                          <span className="command-item-copy">
                            <strong>{entry.title}</strong>
                            <small>{entry.subtitle}</small>
                          </span>
                          {entry.badge && (
                            <span className={`command-badge tone-${entry.tone}`}>
                              {entry.badge}
                            </span>
                          )}
                          {isActive && (
                            <CornerDownLeft size={13} className="command-enter-hint" />
                          )}
                        </button>
                      );
                    })}
                  </div>
                ))
              )}
            </div>

            <div className="command-footer">
              <span>
                <kbd>↑</kbd> <kbd>↓</kbd> Navigate
              </span>
              <span>
                <kbd>↵</kbd> Execute
              </span>
              <span>
                <kbd>ESC</kbd> Close
              </span>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
