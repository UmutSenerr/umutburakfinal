import { useEffect, useState } from "react";
import { reducedMotion } from "./motionHooks";

// Counts from `from` to `to` when `run` turns true. Screen readers only get the final value.
export function CountUp({ from = 0, to, run, delay = 0, duration = 900 }) {
  const [value, setValue] = useState(() => (reducedMotion() ? to : from));
  useEffect(() => {
    if (!run || reducedMotion()) return;
    let frame;
    let start;
    const tick = (now) => {
      start ??= now + delay;
      const p = Math.min(Math.max((now - start) / duration, 0), 1);
      setValue(Math.round(from + (to - from) * (1 - (1 - p) ** 3)));
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [run, from, to, delay, duration]);
  return (
    <>
      <span aria-hidden="true">{value}</span>
      <span className="sr-only">{to}</span>
    </>
  );
}

// The tip is the element's origin, so translate(x, y) puts the tip on that point.
export function Pencil({ ref, className = "" }) {
  return (
    <span ref={ref} className={`pencil ${className}`} aria-hidden="true">
      <svg viewBox="0 0 44 44" width="44" height="44">
        <path d="M1 43 4.5 31.500 12.500 39.500Z" fill="oklch(88% 0.045 75)" />
        <path d="M1 43 2.700 37.400 6.600 41.300Z" fill="var(--cobalt-deep)" />
        <path d="M4.500 31.500 31.500 4.500 39.500 12.500 12.500 39.500Z" fill="var(--cobalt)" />
        <path d="M8.500 35.500 35.500 8.500 39.500 12.500 12.500 39.500Z" fill="var(--cobalt-deep)" />
        <path d="M31.500 4.500 34 2a3 3 0 0 1 4.200 0L42 5.800a3 3 0 0 1 0 4.200L39.500 12.500Z" fill="oklch(78% 0.03 264)" />
      </svg>
    </span>
  );
}
