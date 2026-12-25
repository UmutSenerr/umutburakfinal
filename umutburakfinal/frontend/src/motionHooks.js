import { useEffect, useRef, useState } from "react";

export const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Calls back once, when the element is on screen. A hidden element (display: none) doesn't count.
export function whenVisible(element, callback, rootMargin = "0px 0px -12% 0px") {
  const observer = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      callback();
    },
    { rootMargin }
  );
  observer.observe(element);
  return () => observer.disconnect();
}

const SECTION_MS = 4200;    // longest section animation (see .seen in index.css)

// "unseen" -> "seen" (animations play) -> "settled" (no animations, so switching pages
// and coming back doesn't replay them).
export function useSeen() {
  const ref = useRef(null);
  const [phase, setPhase] = useState(() => (reducedMotion() ? "settled" : "unseen"));
  useEffect(() => {
    if (phase === "unseen") return whenVisible(ref.current, () => setPhase("seen"));
    if (phase === "seen") {
      const timer = setTimeout(() => setPhase("settled"), SECTION_MS);
      return () => clearTimeout(timer);
    }
  }, [phase]);
  return [ref, phase];
}

const KEY = "cvmatcher.intro";
const DRAW_MS = 1250;     // logo, underline, line grows to full width (see .intro in index.css)
const OPEN_MS = 700;

function alreadySeen() {
  try {
    return sessionStorage.getItem(KEY) === "1";
  } catch {
    return false;
  }
}

// "drawing" -> "opening" -> "off". Plays once per session; any input skips the drawing.
export function useIntro() {
  const [phase, setPhase] = useState(() => (alreadySeen() || reducedMotion() ? "off" : "drawing"));

  useEffect(() => {
    if (phase === "off") return;
    const next = phase === "drawing" ? "opening" : "off";
    const timer = setTimeout(() => setPhase(next), phase === "drawing" ? DRAW_MS : OPEN_MS);
    if (phase === "opening") {
      try {
        sessionStorage.setItem(KEY, "1");
      } catch { /* private mode: the intro simply plays again */ }
      return () => clearTimeout(timer);
    }
    const skip = () => setPhase("opening");
    const inputs = ["pointerdown", "keydown", "wheel", "touchmove"];
    inputs.forEach((name) => window.addEventListener(name, skip, { passive: true }));
    return () => {
      clearTimeout(timer);
      inputs.forEach((name) => window.removeEventListener(name, skip));
    };
  }, [phase]);

  return phase;
}
