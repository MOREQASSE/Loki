import type { Profile } from "./types";

export type ResumeImport = Partial<
  Pick<
    Profile,
    | "full_name"
    | "target_role"
    | "location"
    | "education"
    | "work_experience"
    | "projects"
    | "skills"
    | "summary"
    | "custom_notes"
  >
>;

type SectionKey =
  | "profile"
  | "education"
  | "experience"
  | "projects"
  | "skills"
  | "languages"
  | "certifications"
  | "activities"
  | "other";

const SECTION_ALIASES: Array<[SectionKey, RegExp]> = [
  ["profile", /^(profile|profil|about\s*me|summary|professional\s+summary|resume\s+summary|objectif|objective)$/i],
  ["education", /^(education|educa\s*tion|formation|forma\s*tion|academic|academics|studies)$/i],
  ["experience", /^(professional\s+experience|work\s+experience|experience|exp[eé]rience\s+professionnelle|exp[eé]rience|employment|internships?)$/i],
  ["projects", /^(projects?|projets?|personal\s+projects?|academic\s+projects?|selected\s+projects?)$/i],
  ["skills", /^(skills?|comp[eé]tences?|technical\s+skills?|core\s+skills?|technologies|tools)$/i],
  ["languages", /^(languages?|langues?|langages?)$/i],
  ["certifications", /^(certifications?|certifica\s*tions?|certificates?|licenses?|licences?)$/i],
  ["activities", /^(extra[-\s]?curricular\s+activities?|activities?|activit[eé]s?\s+extra[-\s]?scolaires?|leadership|volunteering|volunteer|interests?)$/i],
];

function cleanArtifacts(s: string): string {
  return s
    .replace(/\u00a0/g, " ")
    .replace(/[“”]/g, '"')
    .replace(/[‘’'`´]/g, "'")
    .replace(/[‐‑‒–—]/g, "-")
    // common PDF glyph artifacts from icon fonts (phone/mail/link/map markers etc.)
    .replace(/[ï§©®™•·●◦▪▸►◆★☆]/g, (m) => (m === "•" || m === "·" ? m : " "))
    .replace(/⌢/g, "")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeLine(s: string): string {
  return cleanArtifacts(s).replace(/\s+/g, " ").trim();
}

function repairSpacing(s: string): string {
  // Fix common PDF extraction glitches: "DevelopedCAT8k" -> "Developed CAT8k",
  // "5.15s(deployment" -> "5.15 s (deployment", "Educa tion" handled at heading level.
  let out = s
    .replace(/\u00a0/g, " ")
    .replace(/[""]/g, '"')
    .replace(/['']/g, "'")
    .replace(/[‐‑‒–—]/g, "-")
    .replace(/⌢/g, "")
    // remove stray icon glyphs but keep bullets/middots
    .replace(/[ï§©®™]/g, " ")
    .replace(/(\p{Ll})(\p{Lu})/gu, "$1 $2")
    .replace(/(\p{Lu}{2,})(\p{Lu}\p{Ll})/gu, "$1 $2")
    .replace(/(\d)(\p{L})/gu, "$1 $2")
    .replace(/(\p{L})(\d)/gu, "$1 $2")
    .replace(/([)\]])(\p{L})/gu, "$1 $2")
    .replace(/(\p{L})(\()/gu, "$1 $2")
    .replace(/\s+([,.;:])/g, "$1")
    .replace(/([,;:])(?=\p{L})/gu, "$1 ")
    .replace(/\s{2,}/g, " ")
    .trim();

  // common glued tokens / PDF word joins
  out = out
    .replace(/\brows of\b/gi, "rows of")
    .replace(/\browsof\b/gi, "rows of")
    .replace(/\blignesde\b/gi, "lignes de")
    .replace(/\btraitant(\d)/gi, "traitant $1")
    .replace(/\bprocessing(\d)/gi, "processing $1")
    .replace(/\bwhile leading\b/gi, "while leading")
    .replace(/\bto (\d+) while\b/gi, "to $1 while")
    .replace(/\bafull\b/gi, "a full")
    .replace(/\buncycle\b/gi, "un cycle")
    .replace(/\bdansun\b/gi, "dans un")
    .replace(/\bjusqu'a\b/gi, "jusqu'à")
    .replace(/\bjusqu a\b/gi, "jusqu'à")
    .replace(/\bfindingsvia\b/gi, "findings via")
    .replace(/\banomaliesvia\b/gi, "anomalies via")
    .replace(/\bpersonteam\b/gi, "person team")
    .replace(/\bde gestion([A-ZÀ-Ÿ])/g, "de gestion $1")
    .replace(/\s+([)\]])/g, "$1")
    .replace(/([(\[])\s+/g, "$1");

  // fix language levels broken by digit split: "C 1+" / "B 2" / "A 1"
  out = out.replace(/\b([ABC])\s+([12])(\+)?\b/g, "$1$2$3");

  // keep common tech tokens intact
  out = out
    .replace(/\bC\s*A\s*T\s*8\s*k\b/gi, "CAT8k")
    .replace(/\bHCIA\s*-\s*5\s*G\b/gi, "HCIA-5G")
    .replace(/\b4\s*G\b/g, "4G")
    .replace(/\b5\s*G\b/g, "5G")
    .replace(/\bLo\s*Ra\b/g, "LoRa")
    .replace(/\bIo\s*T\b/g, "IoT")
    .replace(/\bJinja\s*2\b/g, "Jinja2")
    .replace(/\bpywebview\b/gi, "pywebview")
    .replace(/\bGit\s*Hub\b/g, "GitHub")
    .replace(/\bOpen\s*Daylight\b/g, "OpenDaylight")
    .replace(/\bCell\s*Scope\b/g, "CellScope")
    .replace(/\bOpti\s*System\b/g, "OptiSystem")
    .replace(/\bMedi\s*Connect\b/g, "MediConnect")
    .replace(/\bCyber\s*Pro\s*Study\b/g, "CyberProStudy")
    .replace(/\bO\s*Do\s*S\b/g, "ODoS")
    .replace(/\bWeb\s*Socket\b/g, "WebSocket")
    .replace(/\bREST\s*CONF\b/g, "RESTCONF")
    .replace(/\bSR\s*WE\b/g, "SRWE")
    .replace(/\bGNS\s*3\b/g, "GNS3")
    .replace(/\bV\s*LAN\s*\/\s*802\s*\.\s*1\s*Q\b/gi, "VLAN/802.1Q")
    .replace(/\b802\s*\.\s*1\s*Q\b/g, "802.1Q")
    .replace(/\bV\s*LAN\b/g, "VLAN")
    .replace(/\bOSPF\b/g, "OSPF")
    .replace(/\bHSRP\b/g, "HSRP")
    .replace(/\bLACP\s*\/\s*RSTP\b/g, "LACP/RSTP")
    .replace(/\bDNS\s*\/\s*NTP\b/g, "DNS/NTP")
    .replace(/\bSF\s*7\b/g, "SF7")
    .replace(/\bQ\s*-\s*factor\b/gi, "Q-factor")
    .replace(/\bd\s*Bm\b/g, "dBm")
    .replace(/\bSQ\s*Lite\b/g, "SQLite")
    .replace(/\bMVC\b/g, "MVC")
    .replace(/\bPHP\b/g, "PHP")
    .replace(/\bSQL\b/g, "SQL")
    .replace(/\bTensor\s*Flow\b/g, "TensorFlow")
    .replace(/\bAnti\s*Gravity\b/g, "AntiGravity")
    .replace(/\bn\s*8\s*n\b/gi, "n8n")
    .replace(/\bv\s*(\d+\.\d+)/gi, "v$1")
    .replace(/\bV\s*(\d+\.\d+)/g, "V$1");

  // fix "Native English" stuck together by PDF extraction occasionally
  out = out.replace(/\b(Native|Natif|Nationale|Courant|Fluent|Bilingual|Maternel|Maternelle)(\p{Lu}\p{Ll})/gu, "$1 $2");

  // clean slash markers left from icon fonts in text (e.g. "/githubGitHub", "/linkedinName")
  out = out
    .replace(/\/\s*github\s*/gi, " GitHub ")
    .replace(/\/\s*linkedin\s*/gi, " LinkedIn ")
    .replace(/\/\s*gl\s*be\s*/gi, " ")
    .replace(/\bGitHub\s*:\s*GitHub\s*:?\b/gi, "GitHub")
    .replace(/\bLinkedIn\s*:\s*LinkedIn\s*:?\b/gi, "LinkedIn")
    .replace(/\bGitHub\s+GitHub\b/gi, "GitHub")
    .replace(/\bLinkedIn\s+LinkedIn\b/gi, "LinkedIn")
    .replace(/\s*·\s*SYNC\s+GitHub\b\s*:*/g, " ·SYNC (GitHub)")
    .replace(/\s{2,}/g, " ")
    .trim();

  // final cleanup for split artifacts around known tokens
  out = out
    .replace(/\b802\s*\.\s*1\s*Q\s*/g, "802.1Q ")
    .replace(/\b802\.1Q(\p{Ll})/gu, "802.1Q $1")
    .replace(/\b(\d+)\s*m\s*Lo\s*Ra\b/g, "$1 m LoRa")
    .replace(/\b(\d+)\s*s\s*\(/g, "$1 s (")
    .replace(/\bHCIA-5G\s+v2\.0\b/gi, "HCIA-5G V2.0")
    .replace(/\bv\s*7\.0\b/gi, "v7.0")
    .replace(/\s+([,;:])/g, "$1")
    .replace(/\s*·\s*SYNC\s*\(GitHub\)\s*/g, " ·SYNC (GitHub): ")
    .replace(/\(GitHub\):\s*:/g, "(GitHub):")
    .replace(/\s{2,}/g, " ")
    .trim();

  return out;
}

function normalizeForMatch(s: string): string {
  return normalizeLine(s)
    .toLowerCase()
    .replace(/\s+/g, " ")
    .replace(/[^a-zà-ÿ0-9\s\-]/g, "")
    .trim();
}

function detectSection(line: string): SectionKey | null {
  const raw = normalizeLine(line)
    .replace(/^[#*\-\s]+/, "")
    .replace(/[:\s]+$/, "")
    .trim();
  // Handle glued headings like "Educa tion" / "Forma tion" / "Certifica tions"
  const compact = raw.toLowerCase().replace(/\s+/g, "");
  const compactAliases: Array<[SectionKey, RegExp]> = [
    ["profile", /^(profile|profil|summary|aboutme|objectif|objective)$/],
    ["education", /^(education|formation|academic|academics|studies)$/],
    ["experience", /^(professionalexperience|workexperience|experience|expérienceprofessionnelle|experienceprofessionnelle|emploi|internships?)$/],
    ["projects", /^(projects?|projets?|personalprojects?|academicprojects?|selectedprojects?)$/],
    ["skills", /^(skills?|compétences?|competences?|technicalskills?|coreskills?|technologies|tools)$/],
    ["languages", /^(languages?|langues?|langages?)$/],
    ["certifications", /^(certifications?|certificates?|licenses?|licences?)$/],
    ["activities", /^(extracurricularactivities?|activities?|activitésextrascolaires?|activitesextrascolaires?|leadership|volunteering|interests?)$/],
  ];
  for (const [key, re] of compactAliases) {
    if (re.test(compact)) return key;
  }
  for (const [key, re] of SECTION_ALIASES) {
    if (re.test(raw)) return key;
  }
  return null;
}

function splitLines(text: string): string[] {
  return text
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((l) => l.replace(/\t/g, " ").trimEnd());
}

function isLikelyName(line: string): boolean {
  const s = normalizeLine(line).replace(/[|]/g, " ").replace(/\s+/g, " ").trim();
  if (!s || s.length < 4 || s.length > 60) return false;
  if (/@|\+?\d{6,}|https?:|www\.|linkedin|github/i.test(s)) return false;
  if (detectSection(s)) return false;
  // Mostly letters/spaces/hyphens/apostrophes, 2-5 words
  if (!/^[A-Za-zÀ-ÿ' -]+$/.test(s)) return false;
  const words = s.split(/\s+/).filter(Boolean);
  return words.length >= 2 && words.length <= 6;
}

function cleanLinkToken(token: string): string {
  let t = normalizeLine(token);
  t = t
    .replace(/^\/?\s*linkedin\s*/i, "LinkedIn: ")
    .replace(/^\/?\s*github\s*/i, "GitHub: ")
    .replace(/^\/?\s*gl\s*be\s*/i, "")
    .replace(/\s+/g, " ")
    .trim();
  // If it's "LinkedIn: Mohammed Reqasse" style label (name, not URL) keep as label; if URL-ish keep URL
  t = t.replace(/^LinkedIn:\s*([A-Za-zÀ-ÿ' -]{2,60})$/, "LinkedIn: $1");
  t = t.replace(/^GitHub:\s*([A-Za-z0-9_.-]{2,60})$/, "GitHub: $1");
  // turn bare domain/path into https url if it looks like a url
  if (!/^https?:\/\//i.test(t) && /^(?:[a-z0-9-]+\.)+[a-z]{2,}(?:\/\S*)?$/i.test(t) && !/^github:/i.test(t) && !/^linkedin:/i.test(t)) {
    t = "https://" + t;
  }
  return t.trim();
}

function formatPhone(raw: string): string {
  const digits = raw.replace(/[^\d+]/g, "");
  // Morocco/local formats: keep + if present, otherwise just group nicely
  const m = digits.match(/^(\+?\d{1,3})(\d{3})(\d{3})(\d{3})$/);
  if (m) return `${m[1]} ${m[2]} ${m[3]} ${m[4]}`;
  const m2 = digits.match(/^(\+?\d{1,3})(\d{2})(\d{2})(\d{2})(\d{2})$/);
  if (m2) return `${m2[1]} ${m2[2]} ${m2[3]} ${m2[4]} ${m2[5]}`;
  // fallback: return trimmed original cleaned
  return raw.replace(/[^\d+()\-\s]/g, "").replace(/\s+/g, " ").trim();
}

function extractContact(line: string): { email?: string; phone?: string; location?: string; links: string[] } {
  const cleaned = normalizeLine(line);
  const email = cleaned.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i)?.[0];
  const phoneMatch = cleaned.match(/(?:\+?\d[\d\s().-]{7,}\d)/);
  const phone = phoneMatch ? formatPhone(phoneMatch[0]) : undefined;

  // Split by pipe / common separators; also handle icon-glued tokens
  const parts = cleaned
    .split("|")
    .map((p) => normalizeLine(p))
    .map((p) => p.replace(/^[\s•·\-–]+|[\s•·\-–]+$/g, "").trim())
    .filter(Boolean);

  let location: string | undefined;
  const links: string[] = [];
  for (const rawPart of parts) {
    const p = rawPart.trim();
    if (!p) continue;
    if (email && p.toLowerCase().includes(email.toLowerCase())) continue;
    if (phoneMatch && p.replace(/[^\d]/g, "").length >= 8 && p.replace(/[^\d]/g, "") === phoneMatch[0].replace(/[^\d]/g, "")) continue;

    // linkedin / github / portfolio tokens (often glued)
    if (/linkedin|github|glbe|http|www\.|\.com|\.io|portfolio|moreqasse/i.test(p)) {
      const link = cleanLinkToken(p);
      if (link && !links.includes(link) && link.length > 2) links.push(link);
      continue;
    }

    // plain location-like token (e.g. Morocco, Maroc, Birjdid, Morocco)
    if (/^[A-Za-zÀ-ÿ\s,.-]{2,40}$/.test(p) && !/\d/.test(p)) {
      // prefer the last/most specific-looking location token
      location = p.replace(/\s+/g, " ").trim();
      continue;
    }
  }
  return { email, phone, location, links };
}

function cleanContentLines(lines: string[]): string[] {
  const out: string[] = [];
  for (const raw of lines) {
    const s = repairSpacing(normalizeLine(raw));
    if (!s) {
      if (out.length && out[out.length - 1] !== "") out.push("");
      continue;
    }
    // skip standalone page numbers
    if (/^\d{1,2}\s*\/\s*\d{1,2}$/.test(s) || /^page\s+\d+$/i.test(s)) continue;
    out.push(s);
  }
  // trim leading/trailing blanks
  while (out[0] === "") out.shift();
  while (out[out.length - 1] === "") out.pop();
  return out;
}

function splitGluedBullet(line: string): string[] {
  // Split cases like "... tables).•Automated ..." into separate bullet lines
  const parts = line
    .split(/(?<=\S)\s*[•]\s*(?=\S)/g)
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length <= 1) return [line];
  return parts.map((p, i) => (i === 0 ? p : (p.startsWith("•") ? p : `• ${p}`)));
}

function joinSection(lines: string[]): string {
  const cleaned = cleanContentLines(lines).flatMap(splitGluedBullet);
  // Merge lines that look like wrapped continuations (no bullet, previous doesn't end a block)
  const merged: string[] = [];
  for (const line of cleaned) {
    if (line === "") { merged.push(""); continue; }
    const isBullet = /^[•\-\*\u2022]/.test(line);
    const isHeadingLike = /^(profile|education|experience|projects|skills|languages|certifications|activities)/i.test(normalizeForMatch(line));
    if (isBullet || isHeadingLike || merged.length === 0 || merged[merged.length - 1] === "") {
      merged.push(line);
      continue;
    }
    const prev = merged[merged.length - 1];
    // merge wrapped sentence fragments
    if (/[,:;\-(/]$/.test(prev) || /^[a-zà-ÿ(]/.test(line) || (/^[A-Z]{2,}/.test(line) && prev.length > 60)) {
      merged[merged.length - 1] = (prev + " " + line).replace(/\s+/g, " ").trim();
    } else {
      merged.push(line);
    }
  }
  // collapse excess blank lines
  return merged.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

function formatExperience(lines: string[]): string {
  return joinSection(lines)
    .replace(/\n•/g, "\n• ")
    .replace(/^•\s*/gm, "• ")
    .replace(/(\p{L})-\s+(?=\p{Lu})/gu, "$1 - ")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function splitEducationEntries(text: string): string {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const out: string[] = [];
  for (const line of lines) {
    if (line.startsWith("•")) { out.push(line); continue; }
    let s = line;

    // insert line break before date ranges glued to school/location text
    s = s.replace(/([A-Za-zÀ-ÿ\)])\s*(\d{2}\/\d{4}\s*[-–]\s*(?:\d{2}\/\d{4}|Present|Présent|Current|Aujourd'hui))/g, "$1\n$2");

    // split "School Name Engineering Cycle / Preparatory Cycle ..." (space or glued)
    s = s.replace(/([A-Za-zÀ-ÿ])\s*((?:Engineering Cycle|Preparatory Cycle|Cycle d'ingénieur|Cycle préparatoire|Cycle ingenieur|Cycle preparatoire|Master|Bachelor|Licence|Doctorat|PhD|DUT|BTS|DEUG|Classes Préparatoires Intégrées|Integrated Preparatory Classes)\b)/gi, "$1\n$2");

    // split location glued to school name: "High School Birjdid, Morocco" / "Lycée ... Birjdid, Maroc"
    s = s.replace(/(\b(?:School|University|Université|Institute|Institut|Academy|Ecole|École|College|Lycée|Lycee|Faculty|Faculté)\b[A-Za-zÀ-ÿ\s'’-]{0,60}?)\s+([A-ZÀ-Ÿ][A-Za-zÀ-ÿ'’-]+,\s*(?:Morocco|Maroc|France|USA|US|Canada|UK|Tunisia|Algérie|Algeria|Spain|Germany)\b)/g, "$1\n$2");

    // split degree names glued to next institution name
    s = s.replace(/((?:Engineering|Classes|Sciences|Telecommunications|Informatique|Réseaux|Computer Science|Physiques|Mathematics|Mathématiques)[A-Za-zÀ-ÿ\s]{0,50}?)(National School|University|Université|Institute|Institut|Ecole|École|Okba|Faculty|Faculté|Lycée|Lycee)/g, "$1\n$2");

    const parts = s.split("\n").map((p) => p.trim()).filter(Boolean);
    for (const p of parts) out.push(p);
  }

  // de-duplicate adjacent identical lines
  const dedup: string[] = [];
  for (const l of out) {
    if (dedup[dedup.length - 1]?.toLowerCase() === l.toLowerCase()) continue;
    dedup.push(l);
  }

  // If a date ended up on its own line, join it back to the previous line (school/degree line)
  const joined: string[] = [];
  for (const l of dedup) {
    if (/^\d{2}\/\d{4}\s*[-–]\s*(?:\d{2}\/\d{4}|Present|Présent|Current|Aujourd'hui)$/.test(l) && joined.length > 0) {
      joined[joined.length - 1] = joined[joined.length - 1] + "  " + l;
    } else {
      joined.push(l);
    }
  }

  return joined.join("\n").trim();
}

function formatEducation(lines: string[]): string {
  const joined = joinSection(lines);
  return splitEducationEntries(joined);
}

function formatSkills(lines: string[]): string {
  const raw = joinSection(lines);
  const linesOut = raw.split("\n").map((l) => l.trim()).filter(Boolean);
  const formatted: string[] = [];

  const knownCategories = [
    "Systems / Tools",
    "Systèmes / Outils",
    "Data & AI",
    "Données & IA",
    "Données et IA",
    "Agentic AI",
    "IA Agentique",
    "Soft Skills",
    "Networking",
    "Telecom",
    "Telecommunications",
    "Télécommunications",
    "Réseaux",
    "Leadership",
    "Design",
    "Conception",
    "Protocoles",
    "Programming",
    "Cloud",
    "Security",
    "Web",
    "DevOps",
    "Tools",
    "Data",
    "AI",
  ];

  // Sort longest-first so "Données et IA" matches before "Données"
  knownCategories.sort((a, b) => b.length - a.length);

  for (const line of linesOut) {
    if (line.startsWith("•")) { formatted.push(line); continue; }
    let s = line;
    // Try to split "CategorySkill..." where a known category is glued to the next token
    let matched = false;
    for (const cat of knownCategories) {
      const re = new RegExp("^(" + cat.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s*") + ")\\s*[:\\-]?\\s*", "i");
      const m = s.match(re);
      if (m) {
        const rest = s.slice(m[0].length).trim();
        if (rest) {
          // avoid matching a category that is just the prefix of a longer word (e.g. "AI" in "AISQL")
          const boundaryChar = s.slice(m[0].length, m[0].length + 1);
          // if the category ends with a letter and the rest starts immediately with a letter that got glued (no space/punct),
          // it's fine as long as the category is a known full label.
          formatted.push(`• ${cat}: ${rest}`);
          matched = true;
          break;
        }
      }
    }
    if (matched) continue;

    // Generic fallback: "WordWord..." split at first lowercase->Uppercase boundary when line starts with a short label
    // Use Unicode property escapes to avoid accented-char range bugs.
    const generic = s.match(/^(\p{Lu}[\p{L}&\/ ]{2,28}?)(\p{Lu}[\p{Ll}].*)$/u);
    if (generic && !s.includes(":") && !s.startsWith("•") && generic[1].trim().split(/\s+/).length <= 4) {
      formatted.push(`• ${generic[1].trim()}: ${generic[2].trim()}`);
      continue;
    }

    formatted.push(s);
  }

  return formatted.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

function formatLanguages(lines: string[]): string {
  const raw = joinSection(lines);
  if (!raw) return "";
  const parts: string[] = [];

  // Split by bullets/newlines first
  const candidates = raw
    .split(/\n|•/)
    .map((s) => s.trim())
    .filter(Boolean);

  for (const c of candidates) {
    // Try to parse "ArabicNativeEnglishC1+FrenchB2" or "Arabic Native English C1+ French B2"
    const re = /([A-Za-zÀ-ÿ]+)\s*(?:[:\-]\s*)?(Native|Natif|Nationale|Maternelle|Maternel|Fluent|Courant|Bilingual|Bilingue|[ABC][12](?:\+)?|C1\+|C2|B1|B2|A1|A2|Beginner|Intermediate|Advanced|Débutant|Intermédiaire|Avancé)/gi;
    let m: RegExpExecArray | null;
    let found = false;
    while ((m = re.exec(c)) !== null) {
      found = true;
      const lang = m[1].trim();
      const level = m[2].trim();
      // avoid false positives like "Languages Native"
      if (/^(languages?|langues?)$/i.test(lang)) continue;
      parts.push(`${lang}: ${level}`);
    }
    if (!found) {
      // maybe "English - C1+" or just a line
      const m2 = c.match(/^([A-Za-zÀ-ÿ\s]+?)\s*[-:]\s*(.+)$/);
      if (m2) parts.push(`${m2[1].trim()}: ${m2[2].trim()}`);
      else if (c.length < 60) parts.push(c);
    }
  }

  // de-dup
  const seen = new Set<string>();
  const unique: string[] = [];
  for (const p of parts) {
    const k = p.toLowerCase();
    if (seen.has(k)) continue;
    seen.add(k);
    unique.push(p);
  }
  return unique.length ? unique.map((p) => `• ${p}`).join("\n") : raw;
}

function formatCertifications(lines: string[]): string {
  const raw = joinSection(lines);
  if (!raw) return "";
  // split glued certs if multiple cert names got merged into one line
  const linesOut = raw
    .split("\n")
    .flatMap((l) => l.split(/(?<=\S)\s*•\s*(?=\S)/g))
    .map((l) => l.replace(/^[•\-\*]\s*/, "").trim())
    .filter(Boolean);

  const cleaned = linesOut.map((l) => {
    // "Computer Networking Fundamentals and Data TransmissionUdemy" -> split provider at end
    return l.replace(/([a-zà-ÿ\)])(Udemy|Coursera|Cisco|Huawei|Google|Microsoft|AWS|IBM|Oracle|LinkedIn Learning|CyberProStudy Ltd\.?)$/i, "$1 — $2");
  });

  return cleaned.map((l) => `• ${l}`).join("\n").trim();
}

function uniqueNonEmpty(parts: string[]): string {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const p of parts) {
    const v = p.trim();
    if (!v) continue;
    const k = v.toLowerCase();
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(v);
  }
  return out.join("\n\n");
}

export function parseResumeText(raw: string): ResumeImport {
  const text = (raw || "").replace(/\r\n?/g, "\n").trim();
  if (!text) return {};

  const lines = splitLines(text);
  // First pass: find sections and header
  const sections: Record<SectionKey, string[]> = {
    profile: [],
    education: [],
    experience: [],
    projects: [],
    skills: [],
    languages: [],
    certifications: [],
    activities: [],
    other: [],
  };

  let name = "";
  let location = "";
  const contactParts: string[] = [];
  let current: SectionKey | "header" = "header";

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const line = normalizeLine(rawLine);
    if (!line) {
      if (current !== "header") sections[current].push("");
      continue;
    }

    const section = detectSection(line);
    if (section) {
      current = section;
      continue;
    }

    if (current === "header") {
      // first non-empty line that looks like a name
      if (!name && isLikelyName(line)) {
        name = line.replace(/\s+/g, " ").trim();
        continue;
      }
      // contact line
      if (/@|\+?\d{7,}|linkedin|github|http|www\.|glbe|moreqasse/i.test(line)) {
        const c = extractContact(line);
        if (!location && c.location) location = c.location;
        const bits = [c.email, c.phone, ...c.links].filter(Boolean) as string[];
        for (const b of bits) if (!contactParts.includes(b)) contactParts.push(b);
        // don't drop the raw line; keep a readable contact line too
        continue;
      }
      // If we already got a name and this is a short location line
      if (name && !location && /^[A-Za-zÀ-ÿ\s,-]{2,40}$/.test(line) && line.split(/\s+/).length <= 4) {
        location = line;
        continue;
      }
      // If header contains stray text before first section, treat as summary/profile
      if (name) {
        sections.profile.push(line);
        current = "profile";
      }
      continue;
    }

    sections[current].push(rawLine);
  }

  const summary = joinSection(sections.profile);
  const education = formatEducation(sections.education);
  const experience = formatExperience(sections.experience);
  const projects = formatExperience(sections.projects);
  const skills = formatSkills(sections.skills);
  const languages = formatLanguages(sections.languages);
  const certifications = formatCertifications(sections.certifications);
  const activities = formatExperience(sections.activities);
  const other = joinSection(sections.other);

  // Infer a sensible target role from the profile headline/objective if explicit.
  let target_role = "";
  const roleMatch = summary.match(/(?:seeking|looking for|recherche|à la recherche d['’]un|à la recherche d'une)\s+(?:a\s+|an\s+|un\s+|une\s+)?([^.;\n]{10,90})/i);
  if (roleMatch) {
    target_role = normalizeLine(roleMatch[1]).replace(/^(?:a|an|un|une)\s+/i, "");
    // trim trailing clauses
    target_role = target_role.split(/\b(?:to|pour|where|afin)\b/i)[0].trim().replace(/[,\s]+$/, "");
    if (target_role.length > 70) target_role = "";
  }

  // Build custom notes from everything that doesn't have a dedicated field.
  const notesParts: string[] = [];
  if (contactParts.length) {
    notesParts.push("Contact: " + contactParts.join(" | "));
  }
  if (certifications) notesParts.push("Certifications:\n" + certifications);
  if (languages) notesParts.push("Languages:\n" + languages);
  if (activities) notesParts.push("Activities:\n" + activities);
  if (other) notesParts.push(other);

  const custom_notes = uniqueNonEmpty(notesParts);

  const result: ResumeImport = {};
  if (name) result.full_name = name;
  if (target_role) result.target_role = target_role;
  if (location) result.location = location;
  if (education) result.education = education;
  if (experience) result.work_experience = experience;
  if (projects) result.projects = projects;
  if (skills) result.skills = skills;
  if (summary) result.summary = summary;
  if (custom_notes) result.custom_notes = custom_notes;

  return result;
}

export function mergeResumeImport(current: Profile, imported: ResumeImport, onlyEmpty: boolean): Profile {
  const next = { ...current };
  const keys: (keyof ResumeImport)[] = [
    "full_name",
    "target_role",
    "location",
    "education",
    "work_experience",
    "projects",
    "skills",
    "summary",
    "custom_notes",
  ];
  for (const k of keys) {
    const val = imported[k];
    if (typeof val !== "string" || !val.trim()) continue;
    const cur = (next[k] || "").trim();
    if (onlyEmpty && cur) continue;
    next[k] = val.trim();
  }
  return next;
}

export function resumeImportPreview(imported: ResumeImport): Array<{ key: keyof ResumeImport; label: string; value: string }> {
  const labels: Record<keyof ResumeImport, string> = {
    full_name: "Full name",
    target_role: "Target role",
    location: "Location",
    education: "Education",
    work_experience: "Work experience",
    projects: "Projects",
    skills: "Skills",
    summary: "Summary",
    custom_notes: "Notes (contact, certs, languages, activities)",
  };
  const order: (keyof ResumeImport)[] = [
    "full_name",
    "target_role",
    "location",
    "summary",
    "education",
    "work_experience",
    "projects",
    "skills",
    "custom_notes",
  ];
  return order
    .map((key) => ({ key, label: labels[key], value: (imported[key] || "").trim() }))
    .filter((r) => r.value);
}
