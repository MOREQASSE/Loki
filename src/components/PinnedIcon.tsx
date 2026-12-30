import {
  Award, BookOpen, Briefcase, ChartColumn, Clock, Code, Compass, Flag, Globe, HeartHandshake, Layers,
  Lightbulb, MessageCircle, Puzzle, Quote, Rocket, Shield, Sparkles, Star, Target, User, Users, Zap,
  type LucideIcon,
} from "lucide-react";

export interface PinnedIconOption {
  id: string;
  label: string;
  Icon: LucideIcon;
}

/** Mirrors `PINNED_ICONS` in `src-tauri/src/pinned.rs`. Keep ids in sync. */
export const PINNED_ICONS: PinnedIconOption[] = [
  { id: "sparkles", label: "Sparkles", Icon: Sparkles },
  { id: "user", label: "About you", Icon: User },
  { id: "briefcase", label: "Role", Icon: Briefcase },
  { id: "code", label: "Technical", Icon: Code },
  { id: "layers", label: "Systems", Icon: Layers },
  { id: "lightbulb", label: "Idea", Icon: Lightbulb },
  { id: "target", label: "Goal", Icon: Target },
  { id: "award", label: "Achievement", Icon: Award },
  { id: "heart-handshake", label: "Teamwork", Icon: HeartHandshake },
  { id: "message-circle", label: "Communication", Icon: MessageCircle },
  { id: "rocket", label: "Ambition", Icon: Rocket },
  { id: "puzzle", label: "Problem solving", Icon: Puzzle },
  { id: "shield", label: "Strengths", Icon: Shield },
  { id: "chart", label: "Impact", Icon: ChartColumn },
  { id: "clock", label: "Experience", Icon: Clock },
  { id: "globe", label: "Company", Icon: Globe },
  { id: "compass", label: "Career", Icon: Compass },
  { id: "zap", label: "Quick answer", Icon: Zap },
  { id: "book-open", label: "Learning", Icon: BookOpen },
  { id: "users", label: "Team", Icon: Users },
  { id: "flag", label: "Motivation", Icon: Flag },
  { id: "star", label: "Highlight", Icon: Star },
  { id: "quote", label: "Story", Icon: Quote },
];

const ICON_MAP: Record<string, LucideIcon> = Object.fromEntries(
  PINNED_ICONS.map((option) => [option.id, option.Icon]),
);

export function pinnedIcon(iconId: string): LucideIcon {
  return ICON_MAP[iconId] ?? Sparkles;
}

export function PinnedIcon({ name, size = 15, className }: { name: string; size?: number; className?: string }) {
  const Icon = pinnedIcon(name);
  return <Icon size={size} className={className} aria-hidden="true" />;
}

export default PinnedIcon;
