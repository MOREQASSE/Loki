import {
  BrainCircuit, Briefcase, Code, Compass, Cpu, GraduationCap, Headphones, HeartPulse, Lightbulb,
  Megaphone, MessageSquare, PenLine, Phone, Presentation, Rocket, Scale, ScrollText, Sparkles,
  Target, Terminal, Users, type LucideIcon,
} from "lucide-react";

export interface ModeIconOption {
  id: string;
  label: string;
  Icon: LucideIcon;
}

/** Selectable icons for answer modes (stored by id in modes.json). */
export const MODE_ICONS: ModeIconOption[] = [
  { id: "sparkles", label: "Sparkles", Icon: Sparkles },
  { id: "briefcase", label: "Briefcase", Icon: Briefcase },
  { id: "code", label: "Code", Icon: Code },
  { id: "users", label: "Users", Icon: Users },
  { id: "message", label: "Message", Icon: MessageSquare },
  { id: "graduation", label: "Graduation", Icon: GraduationCap },
  { id: "terminal", label: "Terminal", Icon: Terminal },
  { id: "presentation", label: "Presentation", Icon: Presentation },
  { id: "headphones", label: "Headphones", Icon: Headphones },
  { id: "phone", label: "Phone", Icon: Phone },
  { id: "target", label: "Target", Icon: Target },
  { id: "megaphone", label: "Megaphone", Icon: Megaphone },
  { id: "pen", label: "Pen", Icon: PenLine },
  { id: "brain", label: "Brain", Icon: BrainCircuit },
  { id: "cpu", label: "CPU", Icon: Cpu },
  { id: "scale", label: "Scale", Icon: Scale },
  { id: "heart", label: "Heart pulse", Icon: HeartPulse },
  { id: "compass", label: "Compass", Icon: Compass },
  { id: "lightbulb", label: "Lightbulb", Icon: Lightbulb },
  { id: "scroll", label: "Scroll", Icon: ScrollText },
  { id: "rocket", label: "Rocket", Icon: Rocket },
];

const ICON_MAP: Record<string, LucideIcon> = Object.fromEntries(
  MODE_ICONS.map((option) => [option.id, option.Icon]),
);

export function modeIcon(iconId: string): LucideIcon {
  return ICON_MAP[iconId] ?? Sparkles;
}

export function ModeIcon({ name, size = 15, className }: { name: string; size?: number; className?: string }) {
  const Icon = modeIcon(name);
  return <Icon size={size} className={className} aria-hidden="true" />;
}
