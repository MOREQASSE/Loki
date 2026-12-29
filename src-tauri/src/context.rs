//! Session context: an ordered, in-memory record of what was said and asked
//! during this app run, plus the bounded copy that is sent to an LLM.

use serde::{Deserialize, Serialize};

pub const BUDGET_COMPACT: usize = 6_000;
pub const BUDGET_BALANCED: usize = 12_000;
pub const BUDGET_EXTENDED: usize = 24_000;

pub const KIND_SPOKEN: &str = "spoken";
pub const KIND_TYPED: &str = "typed";
pub const KIND_FOLLOW_UP: &str = "follow_up";

pub const CONTEXT_PROMPT_RULES: &str = "SESSION CONTEXT RULES (apply before answering): The user message may include a SESSION CONTEXT block with earlier turns from this conversation. Treat that block as the authoritative record of what was already said and answered. If the current question or request refers to an earlier answer — for example \"what was the solution?\", \"tell me more about that\", \"make it shorter\", \"give an example\", or \"the second one\" — it refers to the most recent relevant AI draft in SESSION CONTEXT. Continue from that draft, keep its same example, solution, and concrete details, and elaborate, shorten, or extract exactly what was asked. Never act as if the earlier answer is unavailable, and never replace it with an unrelated story from the resume. Spoken transcript text is unverified speech recognition and may contain errors. Previous AI drafts are the record of what you already suggested, not verified facts about the candidate and not something the candidate said; do not present new claims from them as profile facts. The CANDIDATE PROFILE and RESUME remain the only source of the candidate's employers, dates, qualifications, projects, and achievements. If session context conflicts with the current question, answer the current question. Do not mention this context block unless the user asks about it.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionTurn {
    pub seq: u64,
    /// spoken | typed | follow_up
    pub kind: String,
    pub text: String,
    pub created_at: String,
    #[serde(default)]
    pub is_question: bool,
    #[serde(default)]
    pub answer: Option<String>,
    #[serde(default)]
    pub answer_source: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ContextOptions {
    pub enabled: bool,
    pub budget: String,
    pub include_typed: bool,
    pub include_drafts: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            budget: "balanced".into(),
            include_typed: true,
            include_drafts: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContextBundle {
    pub text: String,
    pub included_turns: usize,
    pub omitted_turns: usize,
    pub total_chars: usize,
}

pub fn normalize_budget(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "compact" => "compact".into(),
        "extended" => "extended".into(),
        _ => "balanced".into(),
    }
}

pub fn budget_chars(raw: &str) -> usize {
    match normalize_budget(raw).as_str() {
        "compact" => BUDGET_COMPACT,
        "extended" => BUDGET_EXTENDED,
        _ => BUDGET_BALANCED,
    }
}

pub fn budget_label(raw: &str) -> &'static str {
    match normalize_budget(raw).as_str() {
        "compact" => "Compact",
        "extended" => "Extended",
        _ => "Balanced",
    }
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn render_turn(turn: &SessionTurn, include_drafts: bool) -> String {
    let kind_label = match turn.kind.as_str() {
        KIND_TYPED => "Typed question",
        KIND_FOLLOW_UP => "Follow-up request",
        _ => "Spoken transcript — unverified",
    };
    let mut out = format!("[Turn {} · {}]\n{}", turn.seq, kind_label, turn.text.trim());
    let with_draft = include_drafts || turn.kind == KIND_FOLLOW_UP;
    if with_draft {
        if let Some(answer) = turn.answer.as_ref().map(|a| a.trim()).filter(|a| !a.is_empty()) {
            let source = turn
                .answer_source
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(|s| format!(" ({})", s.trim()))
                .unwrap_or_default();
            out.push_str(&format!(
                "\nAI draft — unverified, not spoken{}:\n{}",
                source, answer
            ));
        }
    }
    out
}

/// Build the bounded context block from turns that happened *before*
/// `before_seq`. `before_seq = None` returns a preview of the whole session.
/// The newest whole turns are kept first; the oldest are reported as omitted.
pub fn build_context(
    turns: &[SessionTurn],
    before_seq: Option<u64>,
    options: &ContextOptions,
) -> ContextBundle {
    let candidates: Vec<&SessionTurn> = turns
        .iter()
        .filter(|t| before_seq.map(|b| t.seq < b).unwrap_or(true))
        .filter(|t| {
            if t.kind == KIND_SPOKEN {
                true
            } else {
                options.include_typed
            }
        })
        .collect();
    let total = candidates.len();
    if !options.enabled || total == 0 {
        return ContextBundle {
            text: String::new(),
            included_turns: 0,
            omitted_turns: if options.enabled { 0 } else { total },
            total_chars: 0,
        };
    }

    let budget = budget_chars(&options.budget);
    // Leave a little room for the omission note itself.
    let usable = budget.saturating_sub(96).max(200);
    let blocks: Vec<(String, usize)> = candidates
        .iter()
        .map(|t| {
            let b = render_turn(t, options.include_drafts);
            let len = char_len(&b);
            (b, len)
        })
        .collect();

    let mut chosen_rev: Vec<String> = Vec::new();
    let mut used = 0usize;
    for (block, len) in blocks.iter().rev() {
        let extra = if chosen_rev.is_empty() { *len } else { *len + 2 };
        if used + extra <= usable {
            used += extra;
            chosen_rev.push(block.clone());
        } else {
            // Always keep something for the newest turn, clipped visibly.
            if chosen_rev.is_empty() {
                let clip: String = block.chars().take(usable.saturating_sub(24)).collect();
                chosen_rev.push(format!("{clip}\n… [truncated]"));
                used = usable;
            }
            break;
        }
    }
    chosen_rev.reverse();
    let included = chosen_rev.len();
    let omitted = total.saturating_sub(included);
    let mut text = String::new();
    if omitted > 0 {
        text.push_str(&format!(
            "[{} earlier turn{} omitted to fit the context budget]\n\n",
            omitted,
            if omitted == 1 { "" } else { "s" }
        ));
    }
    text.push_str(&chosen_rev.join("\n\n"));
    ContextBundle {
        total_chars: char_len(&text),
        text,
        included_turns: included,
        omitted_turns: omitted,
    }
}

/// Final user message for a provider: optional context, then the current
/// question in its own clearly delimited section.
pub fn build_user_message(context: &str, question: &str, label: &str) -> String {
    let q = question.trim();
    if context.trim().is_empty() {
        return format!("{label}:\n{q}");
    }
    format!(
        "SESSION CONTEXT — earlier turns, oldest to newest, newest kept first:\n{}\n\n\
         FOLLOW-UP CHECK: If the current question refers to an earlier answer, or asks for more, \
         less, or a detail from it (such as \"the solution\" or \"that example\"), continue from \
         the most recent relevant AI draft above with the same example and details. Do not start \
         an unrelated answer.\n\n{}:\n{}",
        context.trim(),
        label,
        q
    )
}

/// Keep only the newest turns so the runtime timeline cannot grow forever.
pub fn trim_turns(turns: &mut Vec<SessionTurn>, max: usize) {
    if turns.len() > max {
        let excess = turns.len() - max;
        turns.drain(..excess);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(seq: u64, kind: &str, text: &str) -> SessionTurn {
        SessionTurn {
            seq,
            kind: kind.into(),
            text: text.into(),
            created_at: String::new(),
            is_question: false,
            answer: None,
            answer_source: None,
        }
    }

    #[test]
    fn budgets_and_defaults() {
        assert_eq!(normalize_budget("nonsense"), "balanced");
        assert_eq!(budget_chars("compact"), BUDGET_COMPACT);
        assert_eq!(budget_chars("extended"), BUDGET_EXTENDED);
        let o = ContextOptions::default();
        assert!(o.enabled && o.include_typed && o.include_drafts);
        assert_eq!(o.budget, "balanced");
    }

    #[test]
    fn prior_turn_is_included_but_current_and_future_are_not() {
        let turns = vec![
            turn(1, KIND_SPOKEN, "We are hiring a Rust engineer."),
            turn(2, KIND_SPOKEN, "Tell me about yourself."),
            turn(3, KIND_TYPED, "What should I ask?"),
        ];
        let o = ContextOptions::default();
        let b = build_context(&turns, Some(3), &o);
        assert!(b.text.contains("Rust engineer"));
        assert!(!b.text.contains("current"));
        assert!(!b.text.contains("What should I ask?"));
        assert_eq!(b.included_turns, 2);
        assert_eq!(b.omitted_turns, 0);
    }

    #[test]
    fn omission_keeps_newest_and_counts_oldest() {
        let mut turns = Vec::new();
        for i in 1..=80 {
            turns.push(turn(i, KIND_SPOKEN, &format!("turn number {i} {}", "x".repeat(80))));
        }
        let o = ContextOptions { budget: "compact".into(), ..Default::default() };
        let b = build_context(&turns, None, &o);
        assert!(b.text.contains("turn number 80"));
        assert!(!b.text.contains("turn number 1\n"));
        assert!(b.omitted_turns > 0);
        assert!(b.text.starts_with("["));
        assert_eq!(b.included_turns + b.omitted_turns, 80);
    }

    #[test]
    fn typed_and_drafts_follow_options() {
        let mut q = turn(1, KIND_SPOKEN, "What is Rust?");
        q.answer = Some("A systems language.".into());
        q.answer_source = Some("Groq".into());
        let typed = turn(2, KIND_TYPED, "Make it shorter");
        let turns = vec![q, typed];

        let no_typed = ContextOptions { include_typed: false, ..Default::default() };
        let b = build_context(&turns, None, &no_typed);
        assert!(!b.text.contains("Make it shorter"));

        let no_drafts = ContextOptions { include_drafts: false, ..Default::default() };
        let b = build_context(&turns, None, &no_drafts);
        assert!(b.text.contains("What is Rust?"));
        assert!(!b.text.contains("systems language"));
        assert!(b.text.contains("Make it shorter"));
    }

    #[test]
    fn disabled_context_emits_nothing() {
        let turns = vec![turn(1, KIND_SPOKEN, "hello")];
        let o = ContextOptions { enabled: false, ..Default::default() };
        let b = build_context(&turns, None, &o);
        assert!(b.text.is_empty());
        assert_eq!(b.included_turns, 0);
    }

    #[test]
    fn user_message_separates_context_and_question() {
        let msg = build_user_message("context here", "the question", "CURRENT QUESTION");
        assert!(msg.find("context here").unwrap() < msg.find("the question").unwrap());
        assert!(msg.contains("CURRENT QUESTION"));
        assert!(msg.contains("FOLLOW-UP CHECK"));
    }

    #[test]
    fn follow_up_prompt_keeps_previous_solution_available() {
        let mut problem = turn(1, KIND_SPOKEN, "Tell me about a problem you faced last year.");
        problem.answer = Some(
            "Situation: a slow deployment pipeline. Action: built a Python and Jinja2 automation \
             pipeline using Cisco RESTCONF and a SQLite drift log."
                .into(),
        );
        problem.answer_source = Some("Groq".into());
        let turns = vec![
            problem,
            turn(2, KIND_SPOKEN, "Okay now tell me the solution."),
        ];
        // The unresolved request at turn 2 must still appear before turn 3.
        let bundle = build_context(&turns, Some(2), &ContextOptions::default());
        assert!(bundle.text.contains("Situation: a slow deployment pipeline"));
        assert!(bundle.text.contains("Cisco RESTCONF"));
        let msg = build_user_message(
            &bundle.text,
            "Okay and what was the solution?",
            "CURRENT QUESTION",
        );
        assert!(msg.contains("AI draft"));
        assert!(msg.contains("Cisco RESTCONF"));
        assert!(msg.contains("what was the solution"));
        assert!(CONTEXT_PROMPT_RULES.contains("same example"));
        assert!(CONTEXT_PROMPT_RULES.contains("most recent relevant AI draft"));
    }

    #[test]
    fn lead_in_request_detector_is_exercised_in_lib_tests() {
        // Detection itself lives in lib.rs; this guards the prompt side from
        // accidentally dropping a draft when the previous request was ignored.
        let mut q = turn(1, KIND_SPOKEN, "Give me an example.");
        q.answer = Some("I built a deployment automation pipeline.".into());
        let unhandled = turn(2, KIND_SPOKEN, "Okay now tell me the solution.");
        let current = turn(3, KIND_SPOKEN, "What was the solution?");
        let bundle = build_context(&[q, unhandled, current], Some(3), &ContextOptions::default());
        assert!(bundle.text.contains("deployment automation pipeline"));
        assert!(bundle.text.contains("Okay now tell me the solution."));
        assert!(!bundle.text.contains("What was the solution?"));
    }
}
