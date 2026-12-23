//! The effort of one conversation, without any engine (`chat::effort`).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use nexus_claude::agent::{AgentEvent, ModelInfo, ProviderError};
use serde_json::{json, Value};

use super::agent_runtime::fake::FakeProvider;
use super::effort::{
    ends_on_a_question, EffortAnswer, EffortCatalog, EffortChoice, EffortControl, EffortLevel,
    EffortOrder, EffortSource, EffortStallRow, SessionEffortError, StallReport,
};
use super::types::ChatEvent;
use EffortLevel::{High, Low, Max, Medium, Xhigh};

/// Opens a segment at `high`: a long debugging request.
const PROBLEM: &str = "Debug the deadlock in the session pool: the runtime hangs after a \
    provider crash, the watchdog never fires, and the stack trace shows two locks taken in \
    opposite orders across the close path and the resume path. Find the root cause of this bug, \
    fix the race condition, and explain why the previous fix did not hold in production.";

/// The same with its details: long enough to count as complex.
fn complex() -> String {
    PROBLEM.repeat(3)
}

fn node(effort: Option<&str>, applied: Option<&str>) -> crate::neo4j::models::ChatSessionNode {
    let mut node = crate::test_helpers::test_chat_session(None);
    node.model = "m".into();
    node.effort = effort.map(str::to_owned);
    node.effort_applied = applied.map(str::to_owned);
    node
}

fn model(id: &str, efforts: Option<&[EffortLevel]>) -> ModelInfo {
    let mut model = ModelInfo::new(id);
    model.supported_efforts = efforts.map(<[EffortLevel]>::to_vec);
    model
}

/// The control of a session whose model takes `efforts` (`None`: unknown).
fn control(choice: Option<&str>, efforts: Option<&[EffortLevel]>) -> EffortControl {
    let catalog = Arc::new(EffortCatalog::default());
    catalog.keep("p", &[model("m", efforts)]);
    EffortControl::new(catalog, None, "p", &node(choice, None), None)
}

fn level_of(order: Option<EffortOrder>) -> Option<EffortLevel> {
    match order {
        Some(EffortOrder::Set { level, .. }) => level,
        other => panic!("an effort is set: {other:?}"),
    }
}

/// What the clients are told, as they read it.
fn said(event: Option<ChatEvent>) -> Value {
    serde_json::to_value(event).unwrap()
}

#[test]
fn a_choice_is_read_from_the_wire_and_anything_else_is_invalid() {
    let read = |body: Value| EffortChoice::from_body(&body);
    assert_eq!(read(json!({})), Ok(None));
    assert_eq!(read(json!({"effort": null})), Ok(None));
    assert_eq!(
        read(json!({"effort": "auto"})),
        Ok(Some(EffortChoice::Auto))
    );
    for level in EffortLevel::ALL {
        let choice = read(json!({"effort": level.as_str()})).unwrap().unwrap();
        assert_eq!(choice, EffortChoice::Level(level));
        assert_eq!(choice.as_str(), level.as_str());
    }
    for bad in [
        json!("minimal"),
        json!("HIGH"),
        json!(""),
        json!(3),
        json!({}),
    ] {
        let refused = read(json!({"effort": bad})).unwrap_err();
        assert_eq!(refused.code(), "invalid_effort");
        let body = refused.to_json();
        assert_eq!(body["code"], "invalid_effort");
        assert_eq!(body["retryable"], false);
        assert!(body.get("supported").is_none());
    }
    // What is quoted back is bounded.
    let long = EffortChoice::of_request(Some(&"x".repeat(5000))).unwrap_err();
    assert!(long.to_string().len() < 200);
}

#[test]
fn a_refused_level_names_the_levels_the_model_takes() {
    let refused = SessionEffortError::NotSupported {
        level: "max".into(),
        supported: vec![Low, High],
    };
    let body = refused.to_json();
    assert_eq!(body["code"], "effort_not_supported");
    assert_eq!(body["supported"], json!(["low", "high"]));
    assert!(body["error"].as_str().unwrap().contains("low, high"));
    let none = SessionEffortError::NotSupported {
        level: "low".into(),
        supported: vec![],
    };
    assert_eq!(none.to_json()["supported"], json!([]));
    assert!(none.to_string().contains("has no reasoning effort"));
    assert_eq!(SessionEffortError::NotFound.code(), "session_not_found");
    assert_eq!(
        SessionEffortError::NotFound.to_string(),
        "session not found"
    );
}

#[test]
fn without_a_choice_nothing_is_asked_nor_said() {
    let control = control(None, Some(&EffortLevel::ALL));
    assert_eq!(control.next_turn(&complex(), true), None);
    assert!(control
        .answered(EffortAnswer::Applied(Some(High)))
        .is_none());
    assert!(!control.stalled());
    assert_eq!(control.to_save(), None);
    let turn = control.record(2, false);
    assert_eq!(
        (turn.effort.as_str(), turn.source.as_str(), turn.tool_calls),
        ("not_set", "default", 2)
    );
}

#[test]
fn a_level_is_clamped_to_the_model_and_the_difference_is_said_once() {
    let control = control(Some("max"), Some(&[Low, Medium, High]));
    assert_eq!(level_of(control.next_turn("hi", true)), Some(High));
    let told = json!({
        "type": "effort_changed", "effort": "high", "requested": "max",
        "source": "user", "reason": "not_supported",
    });
    assert_eq!(
        said(control.answered(EffortAnswer::Applied(Some(High)))),
        told
    );
    // The engine repeats it: nothing new to say.
    control.next_turn("hi", true);
    assert!(control
        .answered(EffortAnswer::Applied(Some(High)))
        .is_none());
    // Another request with the same outcome is another thing to say.
    control.follow(Some(EffortChoice::Level(Xhigh)), "m");
    control.next_turn("hi", true);
    assert_eq!(
        said(control.answered(EffortAnswer::Applied(Some(High))))["requested"],
        "xhigh"
    );
    // Below everything the model has: its lowest.
    let above = self::control(Some("low"), Some(&[High, Max]));
    assert_eq!(level_of(above.next_turn("hi", true)), Some(High));
}

#[test]
fn an_applied_level_that_was_asked_is_said_without_a_reason() {
    let control = control(Some("low"), None);
    // Unknown support: the level goes as it is, the engine's answer decides.
    assert_eq!(level_of(control.next_turn("hi", true)), Some(Low));
    assert_eq!(
        said(control.answered(EffortAnswer::Applied(Some(Low)))),
        json!({"type": "effort_changed", "effort": "low", "requested": "low",
               "source": "user", "reason": null})
    );
    assert_eq!(control.record(0, false).effort, "low");
}

#[test]
fn a_model_without_effort_is_sent_nothing_and_said_not_supported() {
    let control = control(Some("high"), Some(&[]));
    assert_eq!(
        control.next_turn("hi", true),
        Some(EffortOrder::NotSupported)
    );
    let event = said(control.answered(EffortAnswer::NotSupported));
    assert_eq!(event["effort"], Value::Null);
    assert_eq!(event["reason"], "not_supported");
    assert_eq!(control.record(0, false).effort, "unknown");
}

#[test]
fn an_effort_nobody_confirmed_is_said_unknown_without_inventing_why() {
    let control = control(Some("high"), None);
    control.next_turn("hi", true);
    let event = said(control.answered(EffortAnswer::Applied(None)));
    assert_eq!(event["effort"], Value::Null);
    assert_eq!(event["requested"], "high");
    assert_eq!(event["reason"], Value::Null);
    assert!(
        control.answered(EffortAnswer::Failed).is_none(),
        "said already"
    );
}

#[test]
fn a_withdrawn_choice_takes_the_effort_back_and_is_the_default_s() {
    let control = control(Some("low"), None);
    control.next_turn("hi", true);
    control.answered(EffortAnswer::Applied(Some(Low)));
    control.follow(None, "m");
    assert_eq!(level_of(control.next_turn("hi", true)), None);
    let event = said(control.answered(EffortAnswer::Applied(Some(High))));
    assert_eq!(event["source"], "default");
    assert_eq!(event["requested"], Value::Null);
    assert_eq!(event["effort"], "high");
    assert_eq!(event["reason"], Value::Null);
    // The same after a restart: what the node kept says an effort is still in force.
    let catalog = Arc::new(EffortCatalog::default());
    let reopened = EffortControl::new(catalog, None, "p", &node(None, Some("low")), None);
    assert_eq!(level_of(reopened.next_turn("hi", true)), None);
}

#[test]
fn auto_is_decided_when_a_segment_starts_never_below_medium() {
    for (text, level, reason) in [
        ("thanks", Medium, "segment_simple"),
        ("plan the next release", Medium, "segment_ordinary"),
        (complex().as_str(), High, "segment_complex"),
    ] {
        let control = control(Some("auto"), None);
        assert_eq!(
            level_of(control.next_turn(text, true)),
            Some(level),
            "{text}"
        );
        let event = said(control.answered(EffortAnswer::Applied(Some(level))));
        assert_eq!(event["source"], "auto");
        assert_eq!(event["reason"], reason, "{text}");
    }
    // Clamped to the model as any level.
    let small = control(Some("auto"), Some(&[Low, Medium]));
    assert_eq!(level_of(small.next_turn(&complex(), true)), Some(Medium));
}

#[test]
fn auto_never_selects_low_even_on_a_sparse_catalogue() {
    let sparse = control(Some("auto"), Some(&[Low, High, Max]));
    assert_eq!(level_of(sparse.next_turn("thanks", true)), Some(High));
    assert!(sparse.stalled());
    assert_eq!(level_of(sparse.next_turn("reminder", false)), Some(Max));
    let low_only = control(Some("auto"), Some(&[Low]));
    assert_eq!(
        low_only.next_turn("hi", true),
        Some(EffortOrder::NotSupported)
    );
    assert!(!low_only.stalled());
    let manual = control(Some("low"), Some(&[Low]));
    assert_eq!(level_of(manual.next_turn("hi", true)), Some(Low));
}

#[test]
fn auto_explains_its_request_even_when_the_engine_has_no_readback() {
    let control = control(Some("auto"), None);
    control.next_turn("thanks", true);
    let event = said(control.answered(EffortAnswer::Applied(None)));
    assert_eq!(event["requested"], "medium");
    assert_eq!(event["effort"], Value::Null);
    assert_eq!(event["reason"], "segment_simple");
}

#[test]
fn a_machine_reminder_cannot_seed_the_first_segment() {
    let effort = control(Some("auto"), None);
    assert_eq!(level_of(effort.next_turn(&complex(), false)), Some(Medium));
    assert_eq!(effort.to_save(), None);
    assert!(!effort.stalled());
    assert_eq!(level_of(effort.next_turn(&complex(), true)), Some(High));
}

#[test]
fn auto_holds_its_level_during_the_segment_and_the_machine_never_opens_one() {
    let control = control(Some("auto"), None);
    assert_eq!(level_of(control.next_turn(&complex(), true)), Some(High));
    assert_eq!(
        level_of(control.next_turn("thanks", true)),
        Some(High),
        "one short message does not end the segment"
    );
    for _ in 0..12 {
        assert_eq!(
            level_of(control.next_turn("Continue with the pending objectives.", false)),
            Some(High)
        );
    }
}

#[test]
fn another_problem_opens_a_segment_with_its_own_level() {
    let control = control(Some("auto"), None);
    assert_eq!(level_of(control.next_turn("hello", true)), Some(Medium));
    let mut last = Some(Medium);
    for _ in 0..4 {
        last = level_of(control.next_turn(&complex(), true));
    }
    assert_eq!(last, Some(High), "the new problem was decided on its own");
}

#[test]
fn a_stalled_turn_raises_auto_one_step_once_per_segment() {
    let control = control(Some("auto"), Some(&[Low, Medium, High, Max]));
    assert!(!control.stalled(), "nothing was decided yet");
    control.next_turn("thanks", true);
    control.answered(EffortAnswer::Applied(Some(Medium)));
    assert!(control.stalled());
    assert!(!control.stalled(), "once per segment");
    assert_eq!(level_of(control.next_turn("go on", false)), Some(High));
    let event = said(control.answered(EffortAnswer::Applied(Some(High))));
    assert_eq!(event["reason"], "stalled_turn");
    // The next step is the model's own.
    let sparse = self::control(Some("auto"), Some(&[Low, Medium, High, Max]));
    sparse.next_turn(&complex(), true);
    assert!(sparse.stalled());
    assert_eq!(level_of(sparse.next_turn("go on", false)), Some(Max));
}

#[test]
fn a_stalled_turn_changes_nothing_at_the_top_nor_outside_auto() {
    let level = control(Some("low"), Some(&EffortLevel::ALL));
    level.next_turn("thanks", true);
    assert!(!level.stalled(), "the person's level is the person's");
    // Unknown support: `high` is as far as a guess goes.
    let unknown = control(Some("auto"), None);
    unknown.next_turn(&complex(), true);
    assert!(!unknown.stalled());
    let top = control(Some("auto"), Some(&[Low, Medium]));
    top.next_turn(&complex(), true);
    assert!(!top.stalled());
    let none = control(Some("auto"), Some(&[]));
    none.next_turn(&complex(), true);
    assert!(!none.stalled());
}

#[test]
fn what_auto_holds_survives_a_reopening_and_leaves_with_auto() {
    let first = control(Some("auto"), Some(&EffortLevel::ALL));
    first.next_turn("thanks", true);
    assert!(first.stalled());
    let saved = first.to_save().expect("something to keep").expect("held");
    assert_eq!(first.to_save(), None, "kept already");

    let catalog = Arc::new(EffortCatalog::default());
    catalog.keep("p", &[model("m", Some(&EffortLevel::ALL))]);
    let reopened = EffortControl::new(
        Arc::clone(&catalog),
        None,
        "p",
        &node(Some("auto"), Some("high")),
        Some(saved.clone()),
    );
    assert_eq!(
        level_of(reopened.next_turn("thanks", true)),
        Some(High),
        "the same segment goes on"
    );
    assert!(!reopened.stalled(), "raised already in this segment");

    // A level named since: what auto held is dropped from the store.
    let named = EffortControl::new(catalog, None, "p", &node(Some("low"), None), Some(saved));
    assert_eq!(level_of(named.next_turn("thanks", true)), Some(Low));
    assert_eq!(named.to_save(), Some(None));
    assert_eq!(named.to_save(), None);

    // Something unreadable is as nothing.
    let broken = EffortControl::new(
        Arc::new(EffortCatalog::default()),
        None,
        "p",
        &node(Some("auto"), None),
        Some("{".into()),
    );
    assert_eq!(level_of(broken.next_turn("thanks", true)), Some(Medium));
}

#[test]
fn the_model_in_force_decides_what_a_level_becomes() {
    let catalog = Arc::new(EffortCatalog::default());
    catalog.keep(
        "p",
        &[
            model("Big", Some(&EffortLevel::ALL)),
            model("small", Some(&[Low])),
        ],
    );
    let control = EffortControl::new(catalog, None, "p", &node(Some("max"), None), None);
    control.model_changed("big[1m]");
    assert_eq!(control.supported(), Some(EffortLevel::ALL.to_vec()));
    assert_eq!(level_of(control.next_turn("hi", true)), Some(Max));
    control.model_changed("small");
    assert_eq!(level_of(control.next_turn("hi", true)), Some(Low));
    control.model_changed("unheard");
    assert_eq!(control.supported(), None);
    assert_eq!(control.record(0, true).model, "unheard");
}

#[test]
fn the_engine_s_answers_are_read_from_its_notices() {
    let notice = |kind: &str, data: Value| {
        EffortAnswer::of(&AgentEvent::ProviderNotice {
            kind: kind.into(),
            data,
        })
    };
    assert_eq!(
        notice("reasoning_effort_applied", json!({"applied": "xhigh"})),
        Some(EffortAnswer::Applied(Some(Xhigh)))
    );
    for unread in [
        json!({"applied": null}),
        json!({}),
        json!({"applied": "minimal"}),
    ] {
        assert_eq!(
            notice("reasoning_effort_applied", unread),
            Some(EffortAnswer::Applied(None))
        );
    }
    assert_eq!(
        notice("reasoning_effort_ignored", json!({})),
        Some(EffortAnswer::NotSupported)
    );
    assert_eq!(notice("model_retry", json!({})), None);
    assert_eq!(
        EffortAnswer::of(&AgentEvent::ModelChanged { model: "m".into() }),
        None
    );
    assert_eq!(
        EffortAnswer::refused(&ProviderError::unsupported("reasoning_effort")),
        EffortAnswer::NotSupported
    );
    assert_eq!(
        EffortAnswer::refused(&ProviderError::TurnInProgress),
        EffortAnswer::Failed
    );
}

#[test]
fn an_engine_without_effort_says_so_for_a_level_and_for_auto() {
    let level = said(Some(EffortChoice::Level(High).not_supported()));
    assert_eq!(level["requested"], "high");
    assert_eq!(level["source"], "user");
    assert_eq!(level["reason"], "not_supported");
    let auto = said(Some(EffortChoice::Auto.not_supported()));
    assert_eq!(auto["requested"], Value::Null);
    assert_eq!(auto["source"], EffortSource::Auto.as_str());
}

#[tokio::test(start_paused = true)]
async fn a_catalogue_is_asked_once_and_a_silent_one_leaves_the_efforts_unknown() {
    let provider = FakeProvider::new();
    let catalog = EffortCatalog::default();
    // Nothing listed yet: unknown, and asked again only later.
    catalog.learn("p", &provider, "m").await;
    assert_eq!(catalog.supported("p", "m"), None);
    *provider.catalog.lock().unwrap() = vec![model("m", Some(&[Low]))];
    catalog.learn("p", &provider, "m").await;
    assert_eq!(catalog.supported("p", "m"), None, "asked a moment ago");

    let fresh = EffortCatalog::default();
    fresh.learn("p", &provider, "m").await;
    assert_eq!(fresh.supported("p", "m"), Some(vec![Low]));
    // A catalogue that says nothing of the efforts erases nothing.
    fresh.keep("p", &[model("m", None)]);
    assert_eq!(fresh.supported("p", "m"), Some(vec![Low]));

    *provider.fail_catalog.lock().unwrap() = Some(ProviderError::unsupported("catalog"));
    let refused = EffortCatalog::default();
    refused.learn("p", &provider, "m").await;
    assert_eq!(refused.supported("p", "m"), None);

    provider
        .hang_catalog
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let silent = EffortCatalog::default();
    silent.learn("p", &provider, "m").await;
    assert_eq!(silent.supported("p", "m"), None);
}

#[test]
fn a_question_to_the_person_is_told_from_a_statement() {
    for question in [
        "Shall I go on?",
        "Done.\n\n**Which one?**  \n",
        "On y va ?\u{a0}",
    ] {
        assert!(ends_on_a_question(question), "{question}");
    }
    for statement in ["", "Why? Because the lock is held.", "I will go on."] {
        assert!(!ends_on_a_question(statement), "{statement}");
    }
}

#[test]
fn the_report_gives_rates_and_says_what_they_do_not_prove() {
    let row = |turns, stalled| EffortStallRow {
        effort: "low".into(),
        source: "user".into(),
        model: "m".into(),
        turns,
        turns_without_tools: stalled,
        stalled,
    };
    let report = serde_json::to_value(StallReport::new(vec![row(4, 1), row(0, 0)])).unwrap();
    assert_eq!(report["rows"][0]["stall_rate"], 0.25);
    assert_eq!(report["rows"][0]["effort"], "low");
    assert_eq!(report["rows"][1]["stall_rate"], 0.0);
    assert!(report["note"].as_str().unwrap().contains("Hypothesis"));
}
