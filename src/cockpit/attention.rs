//! Contract of `GET /api/attention` — the cross-workspace "Today" cockpit.
//!
//! What goes on the wire is in `po_contract::attention`, that the screens read
//! too. Here is what a response must hold, whatever produced it.
//!
//! Rules of the contract:
//! - every struct and enum is `snake_case` on the wire, explicitly
//!   (`#[serde(rename_all = "snake_case")]`) — no PascalCase leaks;
//! - unknown fields are rejected on deserialization (`deny_unknown_fields`),
//!   so a field added on one side only fails the shared-fixture tests;
//! - `Option` fields are always emitted (`null`), never skipped: the shape of
//!   the JSON does not depend on the data;
//! - every list is sorted by **waiting age, oldest first** (not by priority);
//!   [`AttentionResponse::sort_by_age`] enforces it;
//! - timestamps are RFC 3339 UTC; `age_secs` is computed server-side against
//!   `generated_at`, so clients never need a synchronised clock.
//!
//! The shared fixtures live in `tests/fixtures/attention/*.json` and are
//! byte-identical copies of the frontend's
//! `src/services/__fixtures__/attention/*.json` (see `MANIFEST.sha256`).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use uuid::Uuid;

pub use po_contract::attention::*;

/// Invariants of the contract that a response must hold, whatever produced it
/// (a fixture or the aggregator). Returns one message per violation; empty
/// means conformant. The fixture tests and the aggregator tests share it.
pub fn contract_violations(r: &AttentionResponse) -> Vec<String> {
    use std::collections::HashSet;
    let mut v = Vec::new();
    let slugs: HashSet<&str> = r.lanes.iter().map(|l| l.slug.as_str()).collect();
    let mut thread_ids = HashSet::new();
    let mut attached: HashSet<Uuid> = HashSet::new();
    for t in &r.threads {
        if !thread_ids.insert(t.id) {
            v.push(format!("thread {} appears twice (two bands)", t.id));
        }
        if !slugs.contains(t.workspace.as_str()) {
            v.push(format!("thread {}: unknown lane {}", t.id, t.workspace));
        }
        if t.stuck_reason.is_some() != (t.band == Band::Stuck) {
            v.push(format!("thread {}: stuck_reason iff stuck", t.id));
        }
        let ids: Vec<Uuid> = t.sessions.iter().map(|s| s.id).collect();
        if ids != t.session_ids {
            v.push(format!("thread {}: session_ids != sessions[].id", t.id));
        }
        for s in &t.sessions {
            if !attached.insert(s.id) {
                v.push(format!("session {} in two threads", s.id));
            }
            if s.links.is_empty() {
                v.push(format!("session {}: attached without link", s.id));
            }
            let uniq: HashSet<&SessionLink> = s.links.iter().collect();
            if uniq.len() != s.links.len() {
                v.push(format!("session {}: duplicated link", s.id));
            }
        }
    }
    if r.runner.busy_with.is_some() != (r.runner.status == RunnerStatus::Busy) {
        v.push("runner: busy_with iff busy".into());
    }
    for u in &r.unattached {
        if attached.contains(&u.id) {
            v.push(format!("session {}: unattached AND attached", u.id));
        }
        if !slugs.contains(u.workspace_slug.as_str()) {
            v.push(format!("unattached {}: unknown lane", u.id));
        }
        for p in &u.pending {
            if p.session_id != u.id || p.thread_id.is_some() || p.workspace != u.workspace_slug {
                v.push(format!(
                    "unattached {}: inconsistent pending {}",
                    u.id, p.request_id
                ));
            }
        }
    }
    let unattached_ids: HashSet<Uuid> = r.unattached.iter().map(|u| u.id).collect();
    let check = |thread_id: Option<Uuid>, session_id: Uuid, rid: &str, v: &mut Vec<String>| {
        if unattached_ids.contains(&session_id) {
            v.push(format!("request {rid}: repeated outside `unattached`"));
        }
        if let Some(tid) = thread_id {
            match r.threads.iter().find(|t| t.id == tid) {
                Some(t) if t.session_ids.contains(&session_id) => {}
                _ => v.push(format!("request {rid}: not in its thread")),
            }
        }
    };
    for w in &r.waiting {
        check(w.thread_id, w.session_id, &w.request_id, &mut v);
        // A thread holding a live request is in band 1 and nowhere else.
        if let Some(t) = w
            .thread_id
            .and_then(|id| r.threads.iter().find(|t| t.id == id))
        {
            if t.band != Band::Waiting {
                v.push(format!(
                    "request {}: its thread is not in band waiting",
                    w.request_id
                ));
            }
        }
    }
    for w in &r.orphans {
        check(w.thread_id, w.session_id, &w.request_id, &mut v);
        if let Some(t) = w
            .thread_id
            .and_then(|id| r.threads.iter().find(|t| t.id == id))
        {
            if t.band == Band::Waiting && r.waiting.iter().all(|x| x.thread_id != Some(t.id)) {
                v.push(format!(
                    "orphan {}: thread in band waiting without live request",
                    w.request_id
                ));
            }
        }
    }
    for t in &r.threads {
        if t.band == Band::Waiting && r.waiting.iter().all(|w| w.thread_id != Some(t.id)) {
            v.push(format!(
                "thread {}: band waiting without a live request",
                t.id
            ));
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use serde::Serialize;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attention")
    }

    /// The data sets (file stems): the 7 original ones, then the 3 of the
    /// session-link amendment.
    const DATASETS: [&str; 10] = [
        "empty",
        "one_band",
        "four_bands",
        "runner_busy",
        "orphan",
        "blocked_task",
        "forty_threads",
        "multi_link",
        "unattached_waiting",
        "resumed_run",
    ];

    fn ser<T: Serialize>(v: T) -> Value {
        serde_json::to_value(v).unwrap()
    }

    // ---- one serialization test per enum: the wire form is snake_case ----

    #[test]
    fn band_serializes_snake_case() {
        let all = [Band::Waiting, Band::Running, Band::Stuck, Band::Thinking];
        assert_eq!(ser(all), json!(["waiting", "running", "stuck", "thinking"]));
    }

    #[test]
    fn wave_point_status_serializes_snake_case() {
        use WavePointStatus::*;
        let got = ser([Done, Running, Pending, Waiting, Failed, Blocked]);
        assert_eq!(
            got,
            json!(["done", "running", "pending", "waiting", "failed", "blocked"])
        );
    }

    #[test]
    fn run_status_serializes_snake_case() {
        use RunStatus::*;
        let got = ser([Running, Completed, Failed, BudgetExceeded, Cancelled]);
        assert_eq!(
            got,
            json!([
                "running",
                "completed",
                "failed",
                "budget_exceeded",
                "cancelled"
            ])
        );
    }

    #[test]
    fn stuck_reason_serializes_snake_case() {
        use StuckReason::*;
        let got = ser([
            Failed,
            BudgetExceeded,
            TaskBlocked,
            SessionError,
            OrphanRequest,
        ]);
        assert_eq!(
            got,
            json!([
                "failed",
                "budget_exceeded",
                "task_blocked",
                "session_error",
                "orphan_request"
            ])
        );
    }

    #[test]
    fn request_kind_serializes_snake_case() {
        assert_eq!(
            ser([RequestKind::Permission, RequestKind::Question]),
            json!(["permission", "question"])
        );
    }

    #[test]
    fn link_via_serializes_snake_case() {
        use LinkVia::*;
        assert_eq!(
            ser([RunnerRun, SpawnedByJson, TaskAssociation, PlanAssociation]),
            json!([
                "runner_run",
                "spawned_by_json",
                "task_association",
                "plan_association"
            ])
        );
    }

    #[test]
    fn session_state_serializes_snake_case() {
        assert_eq!(
            ser([SessionState::Live, SessionState::Dead]),
            json!(["live", "dead"])
        );
    }

    #[test]
    fn runner_status_serializes_snake_case() {
        assert_eq!(
            ser([RunnerStatus::Free, RunnerStatus::Busy]),
            json!(["free", "busy"])
        );
    }

    #[test]
    fn thinking_kind_serializes_snake_case() {
        use ThinkingKind::*;
        assert_eq!(
            ser([Rfc, Decision, NoteReview, Alert]),
            json!(["rfc", "decision", "note_review", "alert"])
        );
    }

    /// The enum vocabulary is shared with the frontend through `enums.json`.
    #[test]
    fn enums_match_shared_vocabulary() {
        use WavePointStatus as W;
        let shared: Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures_dir().join("enums.json")).unwrap(),
        )
        .unwrap();
        let expected = json!({
            "band": ser([Band::Waiting, Band::Running, Band::Stuck, Band::Thinking]),
            "wave_point_status": ser([W::Done, W::Running, W::Pending, W::Waiting, W::Failed, W::Blocked]),
            "run_status": ser([RunStatus::Running, RunStatus::Completed, RunStatus::Failed, RunStatus::BudgetExceeded, RunStatus::Cancelled]),
            "stuck_reason": ser([StuckReason::Failed, StuckReason::BudgetExceeded, StuckReason::TaskBlocked, StuckReason::SessionError, StuckReason::OrphanRequest]),
            "request_kind": ser([RequestKind::Permission, RequestKind::Question]),
            "runner_status": ser([RunnerStatus::Free, RunnerStatus::Busy]),
            "thinking_kind": ser([ThinkingKind::Rfc, ThinkingKind::Decision, ThinkingKind::NoteReview, ThinkingKind::Alert]),
            "link_via": ser([LinkVia::RunnerRun, LinkVia::SpawnedByJson, LinkVia::TaskAssociation, LinkVia::PlanAssociation]),
            "session_state": ser([SessionState::Live, SessionState::Dead]),
        });
        assert_eq!(shared, expected, "enums.json diverges from the Rust enums");
    }

    #[test]
    fn struct_fields_are_snake_case_and_options_always_emitted() {
        let r = RunnerState {
            status: RunnerStatus::Free,
            busy_with: None,
        };
        assert_eq!(ser(&r), json!({"status": "free", "busy_with": null}));
        let resp = AttentionResponse {
            generated_at: "2026-10-01T08:00:00Z".parse().unwrap(),
            lanes: vec![],
            threads: vec![],
            waiting: vec![],
            orphans: vec![],
            runner: r,
            thinking: vec![],
            unattached: vec![],
            source_errors: vec![],
        };
        let v = ser(&resp);
        for key in v.as_object().unwrap().keys() {
            assert!(
                key.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "non snake_case key {key}"
            );
        }
        assert_eq!(v["generated_at"], json!("2026-10-01T08:00:00Z"));
    }

    #[test]
    fn unknown_field_is_rejected() {
        let bad = json!({"status": "free", "busy_with": null, "extra": 1});
        assert!(serde_json::from_value::<RunnerState>(bad).is_err());
    }

    #[test]
    fn link_fields_are_always_emitted_and_unknown_ones_rejected() {
        let l = SessionLink {
            via: LinkVia::TaskAssociation,
            run_id: None,
            task_id: Some(Uuid::nil()),
            plan_id: None,
        };
        assert_eq!(
            ser(&l),
            json!({"via": "task_association", "run_id": null,
                   "task_id": "00000000-0000-0000-0000-000000000000", "plan_id": null})
        );
        let bad = json!({"via": "runner_run", "run_id": null, "task_id": null,
                         "plan_id": null, "extra": 1});
        assert!(serde_json::from_value::<SessionLink>(bad).is_err());
        assert!(serde_json::from_value::<LinkVia>(json!("RunnerRun")).is_err());
        assert!(serde_json::from_value::<SessionState>(json!("Live")).is_err());
    }

    #[test]
    fn pascal_case_enum_is_rejected() {
        assert!(serde_json::from_value::<Band>(json!("Waiting")).is_err());
        assert!(serde_json::from_value::<RunStatus>(json!("BudgetExceeded")).is_err());
    }

    // ---- shared fixtures: deserialize + exact round-trip ----

    fn load(name: &str) -> (String, AttentionResponse) {
        let raw = std::fs::read_to_string(fixtures_dir().join(format!("{name}.json")))
            .unwrap_or_else(|e| panic!("fixture {name}: {e}"));
        let parsed: AttentionResponse = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("fixture {name} does not deserialize: {e}"));
        (raw, parsed)
    }

    #[test]
    fn every_fixture_deserializes_and_round_trips_exactly() {
        for name in DATASETS {
            let (raw, parsed) = load(name);
            let original: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(
                serde_json::to_value(&parsed).unwrap(),
                original,
                "fixture {name}: Rust output differs from the shared JSON"
            );
        }
    }

    #[test]
    fn fixtures_are_sorted_by_waiting_age() {
        for name in DATASETS {
            let (_, parsed) = load(name);
            let mut sorted = parsed.clone();
            sorted.sort_by_age();
            assert_eq!(
                parsed, sorted,
                "fixture {name} is not in canonical (age desc) order"
            );
        }
    }

    /// Half a second apart, two items have the same age or not, according to when one reads: their order
    /// must not change with it.
    #[test]
    fn two_items_of_the_same_second_keep_their_order() {
        let item = |id: &str, since: &str, age: u64| {
            json!({ "id": id, "kind": "alert", "title": id, "workspace": null, "status": "open",
                "thread_id": null, "since": since, "age_secs": age })
        };
        let (_, mut read) = load("empty");
        for ages in [(10, 10), (11, 10)] {
            let later = item("a", "2026-12-23T10:00:00.700Z", ages.1);
            let earlier = item("b", "2026-12-23T10:00:00.200Z", ages.0);
            read.thinking = serde_json::from_value(json!([later, earlier])).unwrap();
            read.sort_by_age();
            let order: Vec<&str> = read.thinking.iter().map(|t| t.id.as_str()).collect();
            assert_eq!(order, ["b", "a"], "{ages:?}");
        }
    }

    #[test]
    fn fixtures_cover_the_required_scenarios() {
        let (_, empty) = load("empty");
        assert!(empty.lanes.is_empty() && empty.threads.is_empty() && empty.waiting.is_empty());
        assert_eq!(empty.runner.status, RunnerStatus::Free);

        let (_, one) = load("one_band");
        let bands: std::collections::HashSet<_> = one.threads.iter().map(|t| t.band).collect();
        assert_eq!(bands.len(), 1);

        let (_, four) = load("four_bands");
        let bands: std::collections::HashSet<_> = four.threads.iter().map(|t| t.band).collect();
        assert_eq!(bands.len(), 4);
        assert!(!four.waiting.is_empty() && !four.thinking.is_empty());

        let (_, busy) = load("runner_busy");
        assert_eq!(busy.runner.status, RunnerStatus::Busy);
        assert!(busy.runner.busy_with.is_some());

        let (_, orphan) = load("orphan");
        assert!(!orphan.orphans.is_empty());
        assert!(orphan.waiting.is_empty());

        let (_, blocked) = load("blocked_task");
        assert!(blocked.threads.iter().any(
            |t| !t.blocked_tasks.is_empty() && t.stuck_reason == Some(StuckReason::TaskBlocked)
        ));

        let (_, forty) = load("forty_threads");
        assert_eq!(forty.threads.len(), 40);

        // amendment: session links / unattached sessions
        let (_, multi) = load("multi_link");
        let counts: Vec<usize> = multi.threads[0]
            .sessions
            .iter()
            .map(|s| s.links.len())
            .collect();
        assert!(counts.iter().any(|&n| n >= 2), "a session linked twice");
        let (_, un) = load("unattached_waiting");
        assert!(un
            .unattached
            .iter()
            .any(|s| s.state == SessionState::Live && !s.pending.is_empty()));
        assert!(un.unattached.iter().any(|s| s.state == SessionState::Dead));
        let (_, res) = load("resumed_run");
        let t = &res.threads[0];
        let new_run = t.run.as_ref().unwrap().id;
        let run_ids: std::collections::HashSet<_> = t
            .sessions
            .iter()
            .flat_map(|s| s.links.iter().filter_map(|l| l.run_id))
            .collect();
        assert!(run_ids.contains(&new_run) && run_ids.len() == 2);
        let plan_ids: std::collections::HashSet<_> = t
            .sessions
            .iter()
            .flat_map(|s| s.links.iter().filter_map(|l| l.plan_id))
            .collect();
        assert_eq!(plan_ids.len(), 1, "same plan before and after the resume");
    }

    #[test]
    fn fixtures_are_internally_consistent() {
        for name in DATASETS {
            let (_, r) = load(name);
            let slugs: Vec<&str> = r.lanes.iter().map(|l| l.slug.as_str()).collect();
            for t in &r.threads {
                assert!(
                    slugs.contains(&t.workspace.as_str()),
                    "{name}: unknown lane {}",
                    t.workspace
                );
                assert_eq!(
                    t.stuck_reason.is_some(),
                    t.band == Band::Stuck,
                    "{name}: stuck_reason iff stuck"
                );
            }
            assert_eq!(
                r.runner.busy_with.is_some(),
                r.runner.status == RunnerStatus::Busy,
                "{name}: busy_with iff busy"
            );
        }
    }

    /// The validator the aggregator tests rely on agrees with every shared
    /// fixture, and a healthy response carries no `source_errors` key.
    #[test]
    fn contract_validator_accepts_every_fixture() {
        for name in DATASETS {
            let (raw, r) = load(name);
            assert_eq!(contract_violations(&r), Vec::<String>::new(), "{name}");
            assert!(!raw.contains("source_errors"), "{name}");
        }
    }

    #[test]
    fn source_errors_are_emitted_only_when_present() {
        let (_, mut r) = load("empty");
        assert!(ser(&r).get("source_errors").is_none());
        r.source_errors.push(SourceError {
            source: "runs".into(),
            bands: vec![Band::Running, Band::Stuck],
            message: "boom".into(),
        });
        assert_eq!(
            ser(&r)["source_errors"],
            json!([{"source": "runs", "bands": ["running", "stuck"], "message": "boom"}])
        );
        assert_eq!(
            serde_json::from_value::<AttentionResponse>(ser(&r)).unwrap(),
            r
        );
    }

    /// Session-link rules (note 07909b4a): every session of a thread carries
    /// at least one link, de-duplicated, with the id its mechanism needs; a
    /// session without link is in `unattached` only, with its own requests.
    #[test]
    fn session_links_are_consistent() {
        for name in DATASETS {
            let (_, r) = load(name);
            let mut attached = std::collections::HashSet::new();
            for t in &r.threads {
                let ids: Vec<Uuid> = t.sessions.iter().map(|s| s.id).collect();
                assert_eq!(ids, t.session_ids, "{name}: session_ids == sessions[].id");
                for s in &t.sessions {
                    assert!(attached.insert(s.id), "{name}: session in two threads");
                    assert!(!s.links.is_empty(), "{name}: attached session without link");
                    let uniq: std::collections::HashSet<_> = s.links.iter().collect();
                    assert_eq!(uniq.len(), s.links.len(), "{name}: duplicated link");
                    for l in &s.links {
                        let ok = match l.via {
                            LinkVia::RunnerRun => l.run_id.is_some(),
                            LinkVia::SpawnedByJson => l.run_id.is_some() || l.plan_id.is_some(),
                            LinkVia::TaskAssociation => l.task_id.is_some(),
                            LinkVia::PlanAssociation => l.plan_id.is_some(),
                        };
                        assert!(ok, "{name}: link {:?} lacks its id", l.via);
                    }
                }
            }
            let slugs: Vec<&str> = r.lanes.iter().map(|l| l.slug.as_str()).collect();
            for u in &r.unattached {
                assert!(!attached.contains(&u.id), "{name}: unattached AND attached");
                assert!(slugs.contains(&u.workspace_slug.as_str()), "{name}: lane");
                for p in &u.pending {
                    assert_eq!(p.session_id, u.id, "{name}: pending of another session");
                    assert_eq!(p.thread_id, None, "{name}: unattached request has a thread");
                    assert_eq!(p.workspace, u.workspace_slug);
                }
            }
            // a request attached to a thread points at one of its sessions
            for w in &r.waiting {
                if let Some(tid) = w.thread_id {
                    let t = r.threads.iter().find(|t| t.id == tid).expect("thread");
                    assert!(
                        t.session_ids.contains(&w.session_id),
                        "{name}: {}",
                        w.request_id
                    );
                }
            }
            for w in &r.orphans {
                if let Some(tid) = w.thread_id {
                    let t = r.threads.iter().find(|t| t.id == tid).expect("thread");
                    assert!(
                        t.session_ids.contains(&w.session_id),
                        "{name}: {}",
                        w.request_id
                    );
                }
            }
        }
    }

    #[test]
    fn sort_by_age_dedups_links_and_groups_unattached_by_lane() {
        let (_, mut r) = load("multi_link");
        let s = &mut r.threads[0].sessions[0];
        let dup = s.links[0].clone();
        s.links.push(dup);
        s.links.reverse();
        r.sort_by_age();
        assert_eq!(r.threads[0].sessions[0].links.len(), 3);
        assert_eq!(r.threads[0].sessions[0].links[0].via, LinkVia::RunnerRun);

        let (_, mut u) = load("unattached_waiting");
        u.unattached.reverse();
        u.sort_by_age();
        let lanes: Vec<&str> = u
            .unattached
            .iter()
            .map(|x| x.workspace_slug.as_str())
            .collect();
        assert_eq!(
            lanes,
            ["acme-freelance", "project-orchestrator", "studio-site"]
        );
    }

    // ---- byte-identity of the two copies of the fixtures ----

    fn digest_listing(dir: &std::path::Path) -> String {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".json"))
            .collect();
        names.sort();
        names
            .iter()
            .map(|n| {
                let bytes = std::fs::read(dir.join(n)).unwrap();
                format!("{}  {}\n", hex::encode(Sha256::digest(&bytes)), n)
            })
            .collect()
    }

    /// `MANIFEST.sha256` is copied identically in both repos. A fixture that
    /// is edited here without refreshing the manifest (and copying both to the
    /// frontend) fails here; the frontend runs the same check on its side.
    ///
    /// Refresh: `(cd tests/fixtures/attention && shasum -a 256 *.json > MANIFEST.sha256)`
    /// then copy the `.json` files and the manifest verbatim to the frontend.
    #[test]
    fn fixtures_match_manifest() {
        let dir = fixtures_dir();
        let manifest = std::fs::read_to_string(dir.join("MANIFEST.sha256")).unwrap();
        assert_eq!(
            digest_listing(&dir),
            manifest,
            "fixtures changed without refreshing MANIFEST.sha256 (and the frontend copy)"
        );
    }

    /// When the frontend checkout is reachable (sibling `frontend/` directory,
    /// or `ATTENTION_FRONTEND_FIXTURES`), the two copies must be byte-equal.
    #[test]
    fn fixtures_are_byte_identical_to_frontend_copy_when_reachable() {
        let candidate = std::env::var_os("ATTENTION_FRONTEND_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../frontend/src/services/__fixtures__/attention")
            });
        if !candidate.is_dir() {
            eprintln!("frontend fixtures not reachable at {candidate:?}: skipped");
            return;
        }
        let mine = fixtures_dir();
        assert_eq!(digest_listing(&mine), digest_listing(&candidate));
        assert_eq!(
            std::fs::read(mine.join("MANIFEST.sha256")).unwrap(),
            std::fs::read(candidate.join("MANIFEST.sha256")).unwrap()
        );
    }
}
