/**
 * Loki sigil — the official Loki icon artwork. Renders as an <img> so it
 * scales cleanly from the 18px titlebar glyph to the 28px sidebar badge via
 * the existing .loki-mark CSS sizing rules.
 */
export default function LokiMark({ className = "" }: { className?: string }) {
  return (
    <img
      className={`loki-mark ${className}`.trim()}
      src="/loki-icon.png"
      alt=""
      aria-hidden="true"
      draggable={false}
    />
  );
}
