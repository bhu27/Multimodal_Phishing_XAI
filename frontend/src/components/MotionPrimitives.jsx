import { useEffect, useRef, useState } from "react";
import {
  AnimatePresence,
  animate,
  motion,
  useDragControls,
  useMotionValue,
} from "framer-motion";
import {
  ArrowUp,
  Command,
  Cpu,
  Eye,
  GripVertical,
  History,
  Moon,
  Plus,
  RotateCcw,
  ScanSearch,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import {
  EASE_OUT_EXPO,
  SPRING_GENTLE,
  SPRING_SNAPPY,
} from "../utils/motionConstants";

/**
 * Smoothly animates a numeric value from its previous state to the target number.
 */
export function AnimatedNumber({ value, decimals = 0, suffix = "" }) {
  const numeric = Number.isFinite(Number(value)) ? Number(value) : 0;
  const motionVal = useMotionValue(numeric);
  const [display, setDisplay] = useState(() => numeric.toFixed(decimals));

  useEffect(() => {
    const controls = animate(motionVal, numeric, {
      duration: 0.65,
      ease: EASE_OUT_EXPO,
      onUpdate: (latest) => setDisplay(latest.toFixed(decimals)),
    });
    return () => controls.stop();
  }, [numeric, decimals, motionVal]);

  return (
    <span className="tabular-nums">
      {display}
      {suffix}
    </span>
  );
}

/**
 * Lightweight, accessible tooltip that appears on hover/focus (desktop)
 * and avoids sticky hover states on touch devices.
 */
export function Tooltip({
  content,
  shortcut,
  placement = "top",
  fullWidth = false,
  children,
  disabled = false,
}) {
  const [visible, setVisible] = useState(false);
  const timerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearTimeout(timerRef.current);
    };
  }, []);

  if (!content || disabled) return children;

  const handleEnter = (e) => {
    if (e.pointerType === "touch") return;
    if (timerRef.current) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setVisible(true), 140);
  };

  const handleLeave = () => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    setVisible(false);
  };

  const offsetMap = {
    top: { y: 6 },
    bottom: { y: -6 },
    left: { x: 6 },
    right: { x: -6 },
  };

  return (
    <span
      className={`ui-tooltip-anchor ${fullWidth ? "full-width" : ""}`}
      onPointerEnter={handleEnter}
      onPointerLeave={handleLeave}
      onFocus={() => setVisible(true)}
      onBlur={() => setVisible(false)}
    >
      {children}
      <AnimatePresence>
        {visible && (
          <span className={`ui-tooltip-pos placement-${placement}`}>
            <motion.span
              role="tooltip"
              className="ui-tooltip-bubble"
              initial={{
                opacity: 0,
                scale: 0.94,
                ...(offsetMap[placement] || {}),
              }}
              animate={{ opacity: 1, scale: 1, x: 0, y: 0 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.14, ease: "easeOut" }}
            >
              <span>{content}</span>
              {shortcut && <kbd className="ui-tooltip-kbd">{shortcut}</kbd>}
            </motion.span>
          </span>
        )}
      </AnimatePresence>
    </span>
  );
}

/**
 * Draggable floating quick-action dock for rapid navigation & workspace controls.
 * Bounded strictly within the visible viewport via a fixed constraint overlay.
 */
export function FloatingQuickDock({
  theme,
  onToggleTheme,
  onScrollToAnalyzer,
  onLoadDemo,
  onOpenHistory,
  onOpenCommand,
  onOpenMatrix,
  historyCount = 0,
}) {
  const [expanded, setExpanded] = useState(false);
  const [isMoved, setIsMoved] = useState(false);
  const [resetKey, setResetKey] = useState(0);
  const dragControls = useDragControls();
  const isDraggingRef = useRef(false);
  const viewportBoundsRef = useRef(null);

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    setExpanded(false);
  };

  const quickActions = [
    {
      id: "scan",
      label: "Threat Scan",
      icon: ScanSearch,
      onClick: () => {
        onScrollToAnalyzer();
        setExpanded(false);
      },
    },
    {
      id: "command",
      label: "Command Palette",
      shortcut: "Ctrl+K",
      icon: Command,
      onClick: () => {
        onOpenCommand();
        setExpanded(false);
      },
    },
    {
      id: "demo",
      label: "Demo Report",
      icon: Eye,
      onClick: () => {
        onLoadDemo();
        setExpanded(false);
      },
    },
    {
      id: "history",
      label: `History${historyCount > 0 ? ` (${historyCount})` : ""}`,
      icon: History,
      onClick: () => {
        onOpenHistory();
        setExpanded(false);
      },
    },
    {
      id: "matrix",
      label: "Engine Matrix",
      icon: Cpu,
      onClick: () => {
        onOpenMatrix();
        setExpanded(false);
      },
    },
    {
      id: "theme",
      label: theme === "midnight" ? "Daylight Mode" : "Cyber Dark",
      icon: theme === "midnight" ? Sun : Moon,
      onClick: () => {
        onToggleTheme();
      },
    },
    {
      id: "top",
      label: "Back to Top",
      icon: ArrowUp,
      onClick: scrollToTop,
    },
  ];

  return (
    <div className="floating-dock-bounds" ref={viewportBoundsRef}>
      <motion.div
        key={resetKey}
        className="floating-dock-wrap"
        drag
        dragControls={dragControls}
        dragListener={false}
        dragConstraints={viewportBoundsRef}
        dragElastic={0.08}
        dragMomentum={false}
        onDragStart={() => {
          isDraggingRef.current = true;
        }}
        onDragEnd={() => {
          setIsMoved(true);
          window.setTimeout(() => {
            isDraggingRef.current = false;
          }, 80);
        }}
        initial={{ opacity: 0, y: 24, scale: 0.92 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ ...SPRING_GENTLE, delay: 0.35 }}
      >
        <AnimatePresence>
          {expanded && (
            <motion.div
              className="floating-dock-menu"
              initial={{ opacity: 0, y: 12, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 10, scale: 0.94 }}
              transition={{ duration: 0.18, ease: EASE_OUT_EXPO }}
            >
              <div className="dock-menu-head">
                <span>
                  <Sparkles size={12} /> Quick Command Dock
                </span>
                {isMoved && (
                  <button
                    type="button"
                    className="dock-reset-btn"
                    onClick={() => {
                      setResetKey((k) => k + 1);
                      setIsMoved(false);
                    }}
                    title="Snap dock back to corner"
                  >
                    <RotateCcw size={11} /> Snap
                  </button>
                )}
              </div>
              <div className="dock-menu-items">
                {quickActions.map((item, idx) => {
                  const Icon = item.icon;
                  return (
                    <motion.button
                      key={item.id}
                      type="button"
                      className="dock-menu-item"
                      onClick={item.onClick}
                      initial={{ opacity: 0, x: -8 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: idx * 0.025, duration: 0.16 }}
                      whileHover={{ x: 3 }}
                      whileTap={{ scale: 0.97 }}
                    >
                      <Icon size={14} />
                      <span>{item.label}</span>
                      {item.shortcut && <kbd>{item.shortcut}</kbd>}
                    </motion.button>
                  );
                })}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="floating-dock-pill">
          <button
            type="button"
            className="dock-drag-handle"
            onPointerDown={(e) => dragControls.start(e)}
            aria-label="Drag quick dock"
            title="Drag to reposition dock"
          >
            <GripVertical size={15} />
          </button>

          <Tooltip content="Open Command Palette" shortcut="Ctrl+K" placement="top">
            <button
              type="button"
              className="dock-quick-btn"
              onClick={() => {
                if (!isDraggingRef.current) onOpenCommand();
              }}
              aria-label="Command palette"
            >
              <Command size={15} />
            </button>
          </Tooltip>

          <motion.button
            type="button"
            className={`dock-fab-trigger ${expanded ? "active" : ""}`}
            onClick={() => {
              if (!isDraggingRef.current) setExpanded((prev) => !prev);
            }}
            aria-expanded={expanded}
            aria-label={expanded ? "Collapse quick actions" : "Expand quick actions"}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.94 }}
          >
            <motion.span
              className="dock-fab-icon"
              animate={{ rotate: expanded ? 45 : 0 }}
              transition={SPRING_SNAPPY}
            >
              {expanded ? <X size={16} /> : <Plus size={16} />}
            </motion.span>
            <span className="dock-fab-label">Quick Dock</span>
          </motion.button>
        </div>
      </motion.div>
    </div>
  );
}
