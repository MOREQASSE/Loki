//! Pinned Questions: persisted, user-authored Q&A entries (up to five).
//!
//! Each entry has a question, a Markdown answer, and a curated icon id. The
//! storage layer is deliberately lenient on load (corrupt files become empty,
//! unknown icons fall back, oversized lists are clamped) and strict on save.

use crate::context;
use crate::{build_system_prompt_with_modes, Mode, Profile};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const MAX_PINNED_QUESTIONS: usize = 5;
pub const MAX_PINNED_QUESTION_CHARS: usize = 240;
pub const MAX_PINNED_ANSWER_CHARS: usize = 12_000;
pub const DEFAULT_PINNED_ICON: &str = "sparkles";

/// Curated icon catalog shared with the frontend (`src/components/PinnedIcon.tsx`).
/// Unknown ids are normalised to `sparkles` instead of failing a save.
pub const PINNED_ICONS: &[&str] = &[
    "sparkles",
    "user",
    "briefcase",
    "code",
    "layers",
    "lightbulb",
    "target",
    "award",
    "heart-handshake",
    "message-circle",
    "rocket",
    "puzzle",
    "shield",
    "chart",
    "clock",
    "globe",
    "compass",
    "zap",
    "book-open",
    "users",
    "flag",
    "star",
    "quote",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedQuestion {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub icon: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedAnswerDraft {
    pub answer: String,
    pub source: String,
}

pub fn normalize_pinned_icon(raw: &str) -> String {
    let key = raw.trim().to_ascii_lowercase();
    if PINNED_ICONS.contains(&key.as_str()) {
        key
    } else {
        DEFAULT_PINNED_ICON.to_string()
    }
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn take_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        text.chars().take(max).collect::<String>().trim_end().to_string()
    }
}

/// Validate an entry coming from the editor. The id may be empty (new entry);
/// the command assigns a unique id when needed.
pub fn validate_pinned_question(input: PinnedQuestion) -> Result<PinnedQuestion, String> {
    let question = collapse_ws(&input.question);
    if question.is_empty() {
        return Err("Add a question before saving.".into());
    }
    if question.chars().count() > MAX_PINNED_QUESTION_CHARS {
        return Err(format!(
            "Keep the question under {MAX_PINNED_QUESTION_CHARS} characters."
        ));
    }
    let answer = input.answer.trim().to_string();
    if answer.is_empty() {
        return Err("Add an answer before saving.".into());
    }
    if answer.chars().count() > MAX_PINNED_ANSWER_CHARS {
        return Err(format!(
            "Keep the answer under {MAX_PINNED_ANSWER_CHARS} characters."
        ));
    }
    let mut id: String = input.id.trim().chars().take(80).collect();
    id = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    Ok(PinnedQuestion {
        id,
        question,
        answer,
        icon: normalize_pinned_icon(&input.icon),
    })
}

fn fresh_id(used: &HashSet<String>, seed: usize) -> String {
    let mut n = seed.max(1);
    loop {
        let candidate = format!("pinned-{n}");
        if !used.contains(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// Lenient loader: drops empty/corrupt entries, clamps to five, repairs or
/// regenerates missing/duplicate ids, truncates oversized text, and falls back
/// to the default icon for unknown ids.
pub fn sanitize_pinned_questions(raw: Vec<PinnedQuestion>) -> Vec<PinnedQuestion> {
    let mut out: Vec<PinnedQuestion> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    for (idx, item) in raw.into_iter().enumerate() {
        if out.len() >= MAX_PINNED_QUESTIONS {
            break;
        }
        let question = take_chars(&collapse_ws(&item.question), MAX_PINNED_QUESTION_CHARS);
        let answer = take_chars(item.answer.trim(), MAX_PINNED_ANSWER_CHARS);
        if question.is_empty() || answer.is_empty() {
            continue;
        }
        let cleaned_id: String = item
            .id
            .trim()
            .chars()
            .take(80)
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        let id = if !cleaned_id.is_empty() && !used.contains(&cleaned_id) {
            cleaned_id
        } else {
            fresh_id(&used, idx + 1)
        };
        used.insert(id.clone());
        out.push(PinnedQuestion {
            id,
            question,
            answer,
            icon: normalize_pinned_icon(&item.icon),
        });
    }
    out
}

pub fn next_pinned_id(existing: &[PinnedQuestion], seed: u128) -> String {
    let used: HashSet<String> = existing.iter().map(|p| p.id.clone()).collect();
    let mut candidate = format!("pin-{seed}");
    let mut n = 1usize;
    while used.contains(&candidate) {
        candidate = format!("pin-{seed}-{n}");
        n += 1;
    }
    candidate
}

/// Insert or replace one entry, enforcing the 5-item cap for new entries.
pub fn upsert_pinned(
    list: &[PinnedQuestion],
    input: PinnedQuestion,
    new_id_seed: u128,
) -> Result<Vec<PinnedQuestion>, String> {
    let mut normalized = validate_pinned_question(input)?;
    let mut next = list.to_vec();
    if normalized.id.is_empty() {
        if next.len() >= MAX_PINNED_QUESTIONS {
            return Err(format!(
                "You can pin up to {MAX_PINNED_QUESTIONS} questions. Delete one before adding another."
            ));
        }
        normalized.id = next_pinned_id(&next, new_id_seed);
        next.push(normalized);
        return Ok(next);
    }
    if let Some(slot) = next.iter_mut().find(|p| p.id == normalized.id) {
        *slot = normalized;
        return Ok(next);
    }
    if next.len() >= MAX_PINNED_QUESTIONS {
        return Err(format!(
            "You can pin up to {MAX_PINNED_QUESTIONS} questions. Delete one before adding another."
        ));
    }
    next.push(normalized);
    Ok(next)
}

pub fn delete_pinned(list: &[PinnedQuestion], id: &str) -> Vec<PinnedQuestion> {
    list.iter()
        .filter(|p| p.id != id)
        .cloned()
        .collect::<Vec<_>>()
}

/// Reorder entries to match `ids`. The id list must be an exact permutation of
/// the saved entries; otherwise the request is rejected instead of dropping or
/// duplicating an entry.
pub fn reorder_pinned(
    list: &[PinnedQuestion],
    ids: &[String],
) -> Result<Vec<PinnedQuestion>, String> {
    if ids.len() != list.len() {
        return Err("Reorder request did not include every pinned question.".into());
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<PinnedQuestion> = Vec::with_capacity(list.len());
    for id in ids {
        if !seen.insert(id.as_str()) {
            return Err("Reorder request contained a duplicate id.".into());
        }
        let found = list
            .iter()
            .find(|p| p.id == *id)
            .ok_or_else(|| "Reorder request referenced an unknown pinned question.".to_string())?;
        out.push(found.clone());
    }
    Ok(out)
}

/// Dedicated system prompt for drafting a saved, reusable pinned answer. Uses
/// the saved profile, resume, selected mode and (when enabled) session context.
pub fn build_pinned_system_prompt(
    profile: &Profile,
    mode: &str,
    modes: &[Mode],
    context_text: &str,
) -> String {
    let mut prompt = build_system_prompt_with_modes(profile, mode, modes);
    prompt.push_str(
        "\n\nPINNED ANSWER TASK (controls format and purpose): Draft a polished, reusable answer \
         to the PINNED QUESTION that the candidate will save and may read aloud in an interview. \
         Return only the final answer in Markdown — no preface, no notes about these instructions, \
         and no mention of Loki, AI, pinned questions, the profile, the resume, or session \
         context. Make the answer complete, well-organised, and ready to deliver. For personal \
         or behavioural questions, write naturally in the first person in roughly 70–160 words, \
         using only facts documented in the candidate profile or resume; if a required fact is \
         missing, give an honest, general answer without inventing details. For technical, \
         theoretical, coding, or explanatory questions, answer directly in a neutral voice with \
         a clear structure (short paragraphs, bullets, or a compact table) and do not invent \
         personal experience. Apply the selected mode's style when it does not conflict with \
         the grounding rules. Turn profile facts into natural prose instead of copying fields \
         verbatim.",
    );
    if !context_text.trim().is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(context::CONTEXT_PROMPT_RULES);
        prompt.push_str(
            " For this pinned-answer draft, use SESSION CONTEXT only when it helps answer the \
             pinned question accurately (for example, a project or detail discussed earlier). \
             The saved answer must be standalone and still make sense on its own, without \
             referring to the conversation.",
        );
    }
    prompt
}

pub fn build_pinned_user_message(context_text: &str, question: &str) -> String {
    let q = question.trim();
    if context_text.trim().is_empty() {
        format!("PINNED QUESTION TO ANSWER:\n{q}")
    } else {
        format!(
            "SESSION CONTEXT — earlier turns, oldest to newest, newest kept first:\n{}\n\n\
             PINNED QUESTION TO ANSWER (write a standalone saved answer, not a follow-up):\n{}",
            context_text.trim(),
            q
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin(id: &str, q: &str, a: &str, icon: &str) -> PinnedQuestion {
        PinnedQuestion {
            id: id.into(),
            question: q.into(),
            answer: a.into(),
            icon: icon.into(),
        }
    }

    fn profile() -> Profile {
        Profile {
            full_name: "Alex Rahman".into(),
            target_role: "Frontend Developer Intern".into(),
            target_company: "Nimbus Labs".into(),
            tone: "confident".into(),
            years_experience: "2 years".into(),
            location: String::new(),
            education: "BSc CSE".into(),
            work_experience: String::new(),
            projects: "Built ShopSphere, a React storefront.".into(),
            skills: "React, TypeScript, Rust".into(),
            summary: "I build fast web apps.".into(),
            custom_notes: String::new(),
            resume_text: "ShopSphere reduced load time by 40%.".into(),
            resume_name: "cv.pdf".into(),
        }
    }

    #[test]
    fn empty_or_unknown_icons_fall_back_safely() {
        assert_eq!(normalize_pinned_icon(""), "sparkles");
        assert_eq!(normalize_pinned_icon("not-a-real-icon"), "sparkles");
        assert_eq!(normalize_pinned_icon("  CODE "), "code");
    }

    #[test]
    fn sanitize_clamps_oversized_and_repairs_duplicate_ids_and_icons() {
        let raw: Vec<PinnedQuestion> = (0..8)
            .map(|i| pin(if i < 2 { "same" } else { "" }, &format!("Q{i}"), "A", "bogus"))
            .collect();
        let out = sanitize_pinned_questions(raw);
        assert_eq!(out.len(), MAX_PINNED_QUESTIONS);
        let mut ids = HashSet::new();
        for p in &out {
            assert!(ids.insert(p.id.clone()), "duplicate id {}", p.id);
            assert_eq!(p.icon, "sparkles");
        }
        // Empty answers/questions are dropped on load.
        let out = sanitize_pinned_questions(vec![
            pin("a", "", "answer", "user"),
            pin("b", "question", "   ", "user"),
            pin("c", "ok", "yes", "target"),
        ]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "c");
        assert_eq!(out[0].icon, "target");
    }

    #[test]
    fn save_validation_requires_question_answer_and_limits_length() {
        assert!(validate_pinned_question(pin("", "  ", "answer", "user")).is_err());
        assert!(validate_pinned_question(pin("", "question", "  ", "user")).is_err());
        assert!(validate_pinned_question(pin(
            "",
            &"q".repeat(MAX_PINNED_QUESTION_CHARS + 1),
            "answer",
            "user"
        ))
        .is_err());
        let ok = validate_pinned_question(pin("", "  Tell   me\tabout yourself ", " **Hi** ", "USER"));
        let ok = ok.unwrap();
        assert_eq!(ok.question, "Tell me about yourself");
        assert_eq!(ok.answer, "**Hi**");
        assert_eq!(ok.icon, "user");
    }

    #[test]
    fn upsert_enforces_the_five_item_cap_but_updates_existing() {
        let mut list = Vec::new();
        for i in 0..MAX_PINNED_QUESTIONS {
            list = upsert_pinned(&list, pin("", &format!("Q{i}"), "A", "user"), 100 + i as u128).unwrap();
        }
        assert_eq!(list.len(), 5);
        // Sixth new item is rejected.
        assert!(upsert_pinned(&list, pin("", "One too many", "A", "user"), 999).is_err());
        // Editing an existing item is still allowed at the cap.
        let id = list[0].id.clone();
        let updated = upsert_pinned(&list, pin(&id, "Updated", "B", "code"), 0).unwrap();
        assert_eq!(updated.len(), 5);
        assert_eq!(updated[0].question, "Updated");
        assert_eq!(updated[0].icon, "code");
    }

    #[test]
    fn delete_and_reorder_keep_exact_items() {
        let list = vec![
            pin("a", "Q1", "A1", "user"),
            pin("b", "Q2", "A2", "code"),
            pin("c", "Q3", "A3", "target"),
        ];
        let reordered = reorder_pinned(
            &list,
            &["c".to_string(), "a".to_string(), "b".to_string()],
        )
        .unwrap();
        assert_eq!(
            reordered.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            vec!["c", "a", "b"]
        );
        assert!(reorder_pinned(&list, &["a".to_string(), "a".to_string(), "b".to_string()]).is_err());
        assert!(reorder_pinned(&list, &["a".to_string(), "b".to_string()]).is_err());
        let after = delete_pinned(&list, "b");
        assert_eq!(
            after.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            vec!["a", "c"]
        );
    }

    #[test]
    fn pinned_prompt_uses_grounding_mode_and_optional_session_context() {
        let modes = crate::default_modes();
        let without = build_pinned_system_prompt(&profile(), "interview", &modes, "");
        assert!(without.contains("Alex Rahman"));
        assert!(without.contains("ShopSphere"));
        assert!(without.contains("PINNED ANSWER TASK"));
        assert!(without.contains("session context"));
        assert!(!without.contains("SESSION CONTEXT RULES"));

        let with = build_pinned_system_prompt(
            &profile(),
            "coding",
            &modes,
            "Q: Tell me about the load-time project\nA draft: ShopSphere cut load time by 40%.",
        );
        assert!(with.contains("SESSION CONTEXT RULES"));
        assert!(with.contains("standalone"));
        let user = build_pinned_user_message(
            "Q: Tell me about the load-time project",
            "Tell me about a challenging project.",
        );
        assert!(user.contains("SESSION CONTEXT"));
        assert!(user.contains("PINNED QUESTION TO ANSWER"));
        assert!(user.contains("Tell me about a challenging project."));
        let plain = build_pinned_user_message("", "Why this role?");
        assert!(plain.contains("Why this role?"));
        assert!(!plain.contains("SESSION CONTEXT"));
    }
}
