import { Cloud, Gauge, Target, Zap } from "lucide-react";
import type { ModelTagIcon } from "../lib/logic";

export type ModelTagIconName = ModelTagIcon | "api";

/** Meaningful icon for a model's one-word purpose tag (speed, balance, accuracy, API). */
export function ModelTagIcon({ icon, size = 12 }: { icon: ModelTagIconName; size?: number }) {
  if (icon === "zap") return <Zap size={size} aria-hidden="true" />;
  if (icon === "gauge") return <Gauge size={size} aria-hidden="true" />;
  if (icon === "target") return <Target size={size} aria-hidden="true" />;
  return <Cloud size={size} aria-hidden="true" />;
}

/** Minimal borderless/backgroundless purpose tag shown beside a clean model name. */
export default function ModelTag({ icon, label }: { icon: ModelTagIconName; label: string }) {
  return (
    <span className={`model-tag model-tag-${icon}`}>
      <ModelTagIcon icon={icon} size={11} />
      {label}
    </span>
  );
}
