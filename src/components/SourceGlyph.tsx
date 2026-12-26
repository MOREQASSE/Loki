import { AudioLines, Mic } from "lucide-react";
import type { AudioSource } from "../lib/types";

/** Icon-only glyph for a listening source: mic, system audio, or both. */
export function SourceGlyph({ id, size = 14 }: { id: AudioSource; size?: number }) {
  if (id === "mic") return <Mic size={size} aria-hidden="true" />;
  if (id === "system") return <AudioLines size={size} aria-hidden="true" />;
  return (
    <span className="src-glyph-both" aria-hidden="true">
      <Mic size={Math.max(10, size - 3)} />
      <AudioLines size={Math.max(10, size - 2)} />
    </span>
  );
}
