/**
 * Single fixed ambient layer behind the app: two low-opacity (10–16%) braided
 * emerald and antique-gold timeline curves weaving across the top canopy and
 * just above the bottom quick-try card, keeping body text areas free of glow.
 */
export default function Aurora({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`aurora-layer ${className}`.trim()}
      viewBox="0 0 1440 800"
      preserveAspectRatio="xMidYMid slice"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        <filter id="aurora-glow-soft" x="-15%" y="-80%" width="130%" height="260%">
          <feGaussianBlur stdDeviation="10" />
        </filter>
        <filter id="aurora-glow-tight" x="-10%" y="-50%" width="120%" height="200%">
          <feGaussianBlur stdDeviation="2.5" />
        </filter>

        {/* Subtle obsidian-emerald atmospheric depth pools (never over body text) */}
        <radialGradient id="aurora-mist-top" cx="68%" cy="13%" r="32%">
          <stop offset="0%" stopColor="var(--emerald-500)" stopOpacity="0.14" />
          <stop offset="50%" stopColor="var(--emerald-700)" stopOpacity="0.05" />
          <stop offset="100%" stopColor="var(--obsidian-950)" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="aurora-mist-low" cx="60%" cy="74%" r="28%">
          <stop offset="0%" stopColor="var(--emerald-500)" stopOpacity="0.09" />
          <stop offset="52%" stopColor="var(--gold-400)" stopOpacity="0.035" />
          <stop offset="100%" stopColor="var(--obsidian-950)" stopOpacity="0" />
        </radialGradient>

        {/* Top braided filament gradients */}
        <linearGradient id="aurora-top-emerald" x1="340" y1="0" x2="1440" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="var(--emerald-500)" stopOpacity="0" />
          <stop offset="0.18" stopColor="var(--emerald-500)" stopOpacity="0.6" />
          <stop offset="0.54" stopColor="var(--emerald-500)" stopOpacity="1" />
          <stop offset="0.86" stopColor="var(--emerald-500)" stopOpacity="0.7" />
          <stop offset="1" stopColor="var(--emerald-500)" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="aurora-top-gold" x1="380" y1="0" x2="1440" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="var(--gold-400)" stopOpacity="0" />
          <stop offset="0.22" stopColor="var(--gold-400)" stopOpacity="0.65" />
          <stop offset="0.58" stopColor="var(--gold-400)" stopOpacity="1" />
          <stop offset="0.88" stopColor="var(--gold-400)" stopOpacity="0.6" />
          <stop offset="1" stopColor="var(--gold-400)" stopOpacity="0" />
        </linearGradient>

        {/* Lower braided filament gradients — right along the top edge of quick-try card */}
        <linearGradient id="aurora-low-emerald" x1="250" y1="0" x2="1420" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="var(--emerald-500)" stopOpacity="0" />
          <stop offset="0.18" stopColor="var(--emerald-500)" stopOpacity="0.8" />
          <stop offset="0.52" stopColor="var(--emerald-500)" stopOpacity="1" />
          <stop offset="0.86" stopColor="var(--emerald-500)" stopOpacity="0.6" />
          <stop offset="1" stopColor="var(--emerald-500)" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="aurora-low-gold" x1="250" y1="0" x2="1420" y2="0" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="var(--gold-400)" stopOpacity="0" />
          <stop offset="0.2" stopColor="var(--gold-400)" stopOpacity="0.75" />
          <stop offset="0.5" stopColor="var(--gold-400)" stopOpacity="1" />
          <stop offset="0.84" stopColor="var(--gold-400)" stopOpacity="0.65" />
          <stop offset="1" stopColor="var(--gold-400)" stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* Atmospheric obsidian depth pools */}
      <rect x="0" y="0" width="1440" height="800" fill="url(#aurora-mist-top)" />
      <rect x="0" y="0" width="1440" height="800" fill="url(#aurora-mist-low)" />

      {/* Top canopy braid — sweeps gently above hero right / behind breadcrumb bar */}
      <g className="aurora-braid aurora-braid-top">
        <path
          d="M360 124 C510 176 648 64 810 104 C968 144 1068 38 1228 96 C1324 130 1396 86 1468 58"
          stroke="url(#aurora-top-emerald)"
          strokeWidth="16"
          filter="url(#aurora-glow-soft)"
          opacity="0.75"
        />
        <path
          d="M360 98 C518 60 668 162 824 112 C982 62 1094 148 1248 92 C1338 58 1408 118 1468 134"
          stroke="url(#aurora-top-gold)"
          strokeWidth="10"
          filter="url(#aurora-glow-soft)"
          opacity="0.58"
        />
        <path
          d="M360 124 C510 176 648 64 810 104 C968 144 1068 38 1228 96 C1324 130 1396 86 1468 58"
          stroke="url(#aurora-top-emerald)"
          strokeWidth="2.2"
          filter="url(#aurora-glow-tight)"
        />
        <path
          d="M360 98 C518 60 668 162 824 112 C982 62 1094 148 1248 92 C1338 58 1408 118 1468 134"
          stroke="url(#aurora-top-gold)"
          strokeWidth="1.6"
        />
        <path
          d="M500 134 C638 92 746 138 886 92 C1022 48 1138 132 1286 106 C1362 92 1418 76 1468 86"
          stroke="url(#aurora-top-emerald)"
          strokeWidth="1.15"
        />
        <path
          d="M560 108 C698 150 812 68 952 114 C1086 158 1192 54 1336 102 C1392 120 1430 104 1468 88"
          stroke="url(#aurora-top-gold)"
          strokeWidth="1"
        />
      </g>

      {/* Lower braid — sits right in the gap above the quick-try card */}
      <g className="aurora-braid aurora-braid-low">
        <path
          d="M250 582 C398 552 508 608 656 576 C804 544 912 602 1066 574 C1202 548 1308 594 1424 568"
          stroke="url(#aurora-low-emerald)"
          strokeWidth="14"
          filter="url(#aurora-glow-soft)"
          opacity="0.72"
        />
        <path
          d="M250 568 C402 598 518 550 670 580 C822 610 928 554 1076 582 C1208 606 1312 552 1424 578"
          stroke="url(#aurora-low-gold)"
          strokeWidth="9"
          filter="url(#aurora-glow-soft)"
          opacity="0.56"
        />
        <path
          d="M250 582 C398 552 508 608 656 576 C804 544 912 602 1066 574 C1202 548 1308 594 1424 568"
          stroke="url(#aurora-low-emerald)"
          strokeWidth="2"
          filter="url(#aurora-glow-tight)"
        />
        <path
          d="M250 568 C402 598 518 550 670 580 C822 610 928 554 1076 582 C1208 606 1312 552 1424 578"
          stroke="url(#aurora-low-gold)"
          strokeWidth="1.45"
        />
        <path
          d="M370 588 C492 566 592 596 714 568 C836 540 948 590 1094 566 C1208 548 1292 578 1396 568"
          stroke="url(#aurora-low-emerald)"
          strokeWidth="1.1"
        />
      </g>
    </svg>
  );
}
