import { useCallback } from "react";

/**
 * Updates CSS custom properties (--mx, --my) on the hovered element
 * for cursor-responsive spotlight and border-glow micro-interactions.
 */
export function useCardSpotlight() {
  const onMouseMove = useCallback((event) => {
    const el = event.currentTarget;
    const rect = el.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    el.style.setProperty("--mx", `${x}px`);
    el.style.setProperty("--my", `${y}px`);
  }, []);

  return { onMouseMove };
}
