import { useEffect, useRef, useState } from 'react';
import type { HazardPoint } from '../types';

// ---------------------------------------------------------------------------
// Calm rAF interpolation helpers — the only motion primitives in the app.
// Strictly ease-out (never bouncy), duration 150–350ms (DESIGN_SPEC_V2 §3.7:
// nothing exceeds 350ms), and fully disabled under prefers-reduced-motion
// (values snap instead).
// ---------------------------------------------------------------------------

const prefersReducedMotion = (): boolean => {
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
};

/** Live prefers-reduced-motion flag (re-checked on system change). */
export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(prefersReducedMotion);
  useEffect(() => {
    let mq: MediaQueryList | null = null;
    try {
      mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    } catch {
      return;
    }
    const onChange = (e: MediaQueryListEvent): void => setReduced(e.matches);
    mq.addEventListener('change', onChange);
    setReduced(mq.matches);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  return reduced;
}

/** easeOutCubic — 300ms hero numbers. */
const easeOutCubic = (t: number): number => 1 - Math.pow(1 - t, 3);

/** Approximates cubic-bezier(0.22, 1, 0.36, 1) — the calm glide used by the
 *  hazard chart and driver rank shifts. */
export const easeOutQuint = (t: number): number => 1 - Math.pow(1 - t, 5);

/**
 * Animate a single number toward its target over durationMs (default 300ms,
 * ease-out). Returns the currently displayed value — mount it wherever a
 * probability morphs (e.g. 44.8% → 25.6%); tabular-nums keeps digits steady.
 */
export function useAnimatedNumber(target: number, durationMs = 300): number {
  const [display, setDisplay] = useState(target);
  const displayRef = useRef(target);

  useEffect(() => {
    if (prefersReducedMotion() || displayRef.current === target) {
      displayRef.current = target;
      setDisplay(target);
      return;
    }
    const from = displayRef.current;
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const v = from + (target - from) * easeOutCubic(t);
      displayRef.current = v;
      setDisplay(v);
      if (t < 1) raf = requestAnimationFrame(tick);
      else displayRef.current = target;
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);

  return display;
}

/**
 * countMorph — the Act 3 hero morph (spec §5.3): animates the displayed
 * probability and hands back a ready-to-render string with one decimal
 * ("44.8" → "25.6"). 300ms ease-out; instant under reduced motion.
 */
export function useCountMorph(target: number, decimals = 1, durationMs = 300): string {
  const display = useAnimatedNumber(target, durationMs);
  return display.toFixed(decimals);
}

/**
 * Stagger delay for choreographed redraws (spec §3.7 — 60ms offsets,
 * capped at 3 steps): returns a CSS transition/animation-delay string for
 * step `i`, or '0ms' under reduced motion.
 */
export function staggerDelay(i: number, stepMs = 60): string {
  if (i < 0) return '0ms';
  return prefersReducedMotion() ? '0ms' : `${Math.min(i, 3) * stepMs}ms`;
}

/**
 * Animate paired hazard trajectories (base + counterfactual overlay) toward
 * their targets. When cf goes null the overlay is kept mounted and glides back
 * onto the base curve; `cfActive` reports whether it should still be drawn.
 * All points share the fixed t grid 0/8/24/48/72h, so pairs interpolate
 * index-by-index. Duration 300ms, easeOutQuint (the §3.7 ceiling).
 */
export function useAnimatedHazard(
  base: HazardPoint[],
  cf: HazardPoint[] | null,
  durationMs = 300,
): { base: HazardPoint[]; cf: HazardPoint[]; cfActive: boolean } {
  const [displayBase, setDisplayBase] = useState<HazardPoint[]>(base);
  const [displayCf, setDisplayCf] = useState<HazardPoint[]>(cf ?? base);
  const [cfActive, setCfActive] = useState(cf != null);
  const stateRef = useRef({ base, cf: cf ?? base });

  useEffect(() => {
    const targetCf = cf ?? base;
    if (prefersReducedMotion()) {
      stateRef.current = { base, cf: targetCf };
      setDisplayBase(base);
      setDisplayCf(targetCf);
      setCfActive(cf != null);
      return;
    }
    const from = { base: stateRef.current.base, cf: stateRef.current.cf };
    const start = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const k = easeOutQuint(t);
      const lerpPts = (a: HazardPoint[], b: HazardPoint[]): HazardPoint[] =>
        b.map((p, i) => {
          const a0 = a[i] ?? p;
          return {
            t: p.t,
            p: a0.p + (p.p - a0.p) * k,
            lo: a0.lo + (p.lo - a0.lo) * k,
            hi: a0.hi + (p.hi - a0.hi) * k,
          };
        });
      const nextBase = lerpPts(from.base, base);
      const nextCf = lerpPts(from.cf, targetCf);
      stateRef.current = { base: nextBase, cf: nextCf };
      setDisplayBase(nextBase);
      setDisplayCf(nextCf);
      if (t < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        stateRef.current = { base, cf: targetCf };
        setCfActive(cf != null);
      }
    };
    // Activate immediately — the overlay glides out from the base curve. On
    // deactivate keep it mounted until the glide home finishes, then unmount.
    if (cf != null) setCfActive(true);
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [base, cf, durationMs]);

  return { base: displayBase, cf: displayCf, cfActive };
}
