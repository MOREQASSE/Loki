import { useEffect, useRef, useState } from "react";

interface WaveformProps {
  /** dB-mapped level 0..1 emitted by the Rust capture pipeline. */
  level: number;
  /** True while a listening session is running. */
  active: boolean;
  /** True while Silero VAD classifies the current frame as speech. */
  speech?: boolean;
  /** True while Whisper is transcribing an utterance. */
  busy?: boolean;
  /** Lane height in pixels. */
  height?: number;
  className?: string;
  label?: string;
}

/** 2px bar + 2px gap. */
const BAR_STEP = 4;
/** One new bar sample every 46 ms (~21 samples/s) for a calm, readable scroll. */
const SAMPLE_MS = 46;
const MIN_BAR = 2;

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Thin-stripe scrolling waveform. Bars are 2px wide with a 2px gap, centered
 * vertically, and driven by the real backend audio level plus VAD speech /
 * transcription state. History scrolls left via a transform on the inner
 * track; a ResizeObserver keeps the bar count matched to the lane width.
 * With prefers-reduced-motion the bars render as a static level meter.
 */
export default function Waveform({
  level,
  active,
  speech = false,
  busy = false,
  height = 40,
  className = "",
  label,
}: WaveformProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const barsRef = useRef<HTMLElement[]>([]);
  const historyRef = useRef<number[]>([]);
  const paintRef = useRef<() => void>(() => undefined);
  const propsRef = useRef({ level, active, speech, busy });
  propsRef.current = { level, active, speech, busy };
  const [reduced, setReduced] = useState(prefersReducedMotion);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  useEffect(() => {
    const root = rootRef.current;
    const track = trackRef.current;
    if (!root || !track) return;

    let disposed = false;
    let raf = 0;
    let lastTs = 0;
    let acc = 0;

    const amplitude = (): number => {
      const p = propsRef.current;
      if (p.active) {
        const lvl = Math.min(1, Math.max(0, Number.isFinite(p.level) ? p.level : 0));
        let amp = 0.04 + 0.96 * lvl;
        // Even a quiet voice that VAD hears should leave a visible trace.
        if (p.speech) amp = Math.max(amp, 0.16);
        return Math.min(1, amp);
      }
      return p.busy ? 0.08 : 0;
    };

    const paint = () => {
      if (disposed) return;
      const bars = barsRef.current;
      const laneH = Math.max(8, root.clientHeight);
      const span = laneH - MIN_BAR;
      if (reduced) {
        const a = amplitude();
        const h = Math.max(MIN_BAR, Math.round(MIN_BAR + a * span));
        for (let i = 0; i < bars.length; i++) bars[i].style.height = `${h}px`;
        return;
      }
      const history = historyRef.current;
      for (let i = 0; i < bars.length; i++) {
        const a = history[i] ?? 0;
        const h = Math.max(MIN_BAR, Math.round(MIN_BAR + a * span));
        bars[i].style.height = `${h}px`;
      }
    };
    paintRef.current = paint;

    const layout = () => {
      const width = Math.max(24, root.clientWidth);
      const count = Math.max(6, Math.ceil(width / BAR_STEP) + 1);
      if (count === barsRef.current.length) return;
      track.textContent = "";
      const bars: HTMLElement[] = [];
      for (let i = 0; i < count; i++) {
        const bar = document.createElement("i");
        bar.style.width = "2px";
        track.appendChild(bar);
        bars.push(bar);
      }
      barsRef.current = bars;
      historyRef.current = new Array<number>(count).fill(0);
      acc = 0;
      track.style.transform = "translate3d(0,0,0)";
      paint();
    };

    const pushSample = () => {
      const history = historyRef.current;
      if (history.length === 0) return;
      history.shift();
      history.push(amplitude());
    };

    const tick = (ts: number) => {
      if (disposed) return;
      if (!lastTs) lastTs = ts;
      const dt = Math.min(120, Math.max(0, ts - lastTs));
      lastTs = ts;
      acc += dt;
      let sampled = false;
      while (acc >= SAMPLE_MS) {
        acc -= SAMPLE_MS;
        pushSample();
        sampled = true;
      }
      if (sampled) paint();
      const phase = Math.min(1, acc / SAMPLE_MS);
      track.style.transform = `translate3d(${(-phase * BAR_STEP).toFixed(2)}px,0,0)`;
      raf = window.requestAnimationFrame(tick);
    };

    layout();
    if (reduced) {
      paint();
    } else {
      lastTs = 0;
      raf = window.requestAnimationFrame(tick);
    }

    const ro = new ResizeObserver(() => {
      layout();
      if (reduced) paint();
    });
    ro.observe(root);

    return () => {
      disposed = true;
      window.cancelAnimationFrame(raf);
      ro.disconnect();
      paintRef.current = () => undefined;
    };
  }, [reduced]);

  // Reduced-motion mode has no rAF loop; keep the static bars in sync with props.
  useEffect(() => {
    if (reduced) paintRef.current();
  }, [reduced, level, active, speech, busy]);

  const stateLabel = active
    ? speech ? "speech detected" : "listening"
    : busy ? "transcribing" : "idle";
  const ariaLabel = label ? `${label} — ${stateLabel}` : `Audio waveform — ${stateLabel}`;

  const showIdleFilament = !active && !busy;

  return (
    <div
      ref={rootRef}
      className={`waveform ${active ? "on" : ""} ${speech && active ? "speech" : ""} ${busy ? "busy" : ""} ${showIdleFilament ? "idle" : ""} ${className}`.replace(/\s+/g, " ").trim()}
      style={{ height }}
      role="img"
      aria-label={ariaLabel}
    >
      {showIdleFilament && (
        <svg
          className="waveform-idle-svg"
          viewBox="0 0 640 40"
          preserveAspectRatio="none"
          fill="none"
          aria-hidden="true"
          focusable="false"
        >
          <path
            className="wf-idle-gold"
            vectorEffect="non-scaling-stroke"
            d="M0 20 C24 20 34 14 58 14 C82 14 92 26 116 26 C140 26 150 13 174 13 C198 13 208 27 232 27 C256 27 266 11 290 11 C314 11 324 29 348 29 C372 29 382 12 406 12 C430 12 440 27 464 27 C488 27 498 14 522 14 C546 14 556 25 580 25 C604 25 616 20 640 20"
          />
          <path
            className="wf-idle-emerald"
            vectorEffect="non-scaling-stroke"
            d="M0 20 C24 20 34 26 58 26 C82 26 92 14 116 14 C140 14 150 27 174 27 C198 27 208 13 232 13 C256 13 266 29 290 29 C314 29 324 11 348 11 C372 11 382 28 406 28 C430 28 440 13 464 13 C488 13 498 26 522 26 C546 26 556 15 580 15 C604 15 616 20 640 20"
          />
        </svg>
      )}
      <div ref={trackRef} className="waveform-track" aria-hidden="true" />
    </div>
  );
}
