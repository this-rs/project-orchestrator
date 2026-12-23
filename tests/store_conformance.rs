//! One conformance suite for every `GraphStore` backend (P0.1 of the storage
//! abstraction plan).
//!
//! The checks of [`conformance`] take a `&dyn GraphStore` and know nothing of
//! the backend. A [`StoreFactory`] opens a store; the [`conformance_suite!`]
//! macro instantiates every check once per factory, so the same tests run
//! against the in-memory [`MockGraphStore`] and against a real [`Neo4jClient`]
//! (and, later, against an obrain store: one more factory, one more macro call).
//! Only methods already in the trait (src/neo4j/traits.rs) are exercised. The
//! twelve subjects of P0.1 are fifteen checks: the CAS and the sorting each
//! have their race (concurrent creation, paging across a tie) as a check of
//! their own, so the deterministic part stays green on its own merit, and the
//! vector ranking has a second check for the recall of the project filter. Three
//! more stand on their own: the type a number keeps, the instant a timestamp
//! keeps, and the page boundaries a tie does not move.
//!
//! Neo4j is the reference: a check asserts what Neo4j does, including where that
//! is lossy (an absent description reads back as `""`), and the mock converges
//! towards it, never the reverse (sibling task P0.2). A divergence found here is
//! NOT hidden and does NOT bend Neo4j: it is listed in [`EXPECTED_DIVERGENCES`]
//! with its reason and backend, the check runs on that backend anyway, its
//! failure is printed as `EXPECTED DIVERGENCE` and does not fail the suite, and
//! the day the backend conforms a deterministic entry turns red until it is
//! removed (a ratchet, not an `#[ignore]`). Three entries are Neo4j's own: gaps
//! in the Neo4j layer that this suite found, where the mock is right.
//!
//! Neo4j: `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`, default
//! `bolt://localhost:17687` (never the 7687 of a developer's live instance).
//! Without a reachable Neo4j the `neo4j::*` tests print a notice and pass;
//! `HARNESS_NEO4J_REQUIRED=1` (the CI) turns that into a failure. Every check
//! works on fresh UUIDs and deletes what it created, so the suite can share a
//! throwaway instance with the other suites and run in parallel. Alerts have no
//! delete in the trait and are left behind (scoped to deleted projects).
//!
//! ```text
//! NEO4J_URI=bolt://127.0.0.1:17687 NEO4J_PASSWORD=... cargo test --test store_conformance
//! ```
mod common;

#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;

use async_trait::async_trait;
use futures::future::BoxFuture;
use futures::FutureExt;
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::{GraphStore, Neo4jClient};
use std::sync::Arc;

/// The backend-agnostic checks. Each one is `async fn check_x(store: &dyn GraphStore)`,
/// panics on the first violated expectation, and cleans up after itself.
pub mod conformance {
    use chrono::{DateTime, Duration, TimeZone, Utc};
    use futures::future::join_all;
    use project_orchestrator::ingress::{ExternalEvent, IngressOutcome};
    use project_orchestrator::neo4j::models::{
        AlertNode, AlertSeverity, DecisionNode, DecisionStatus, FileNode, PlanNode, PlanStatus,
        ProjectNode, StepNode, StepStatus, TaskDeletion, TaskNode, TaskStatus,
    };
    use project_orchestrator::neo4j::GraphStore;
    use project_orchestrator::notes::{Note, NoteFilters, NoteStatus, NoteType};
    use project_orchestrator::plan::models::UpdateTaskRequest;
    use project_orchestrator::protocol::{Protocol, ProtocolRun, RunStatus};
    use std::collections::HashSet;
    use uuid::Uuid;

    // ------------------------------------------------------------------
    // Fixtures: fresh ids, distinctive names, every field set explicitly.
    // ------------------------------------------------------------------

    pub fn a_project(label: &str) -> ProjectNode {
        let id = Uuid::new_v4();
        ProjectNode {
            id,
            name: format!("conformance {label} {id}"),
            slug: format!("conformance-{label}-{id}"),
            root_path: String::new(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: false,
            profile: Default::default(),
        }
    }

    pub fn a_plan(
        project_id: Uuid,
        title: &str,
        priority: i32,
        created_at: DateTime<Utc>,
    ) -> PlanNode {
        PlanNode {
            id: Uuid::new_v4(),
            title: title.to_string(),
            description: "conformance plan".to_string(),
            status: PlanStatus::Draft,
            created_at,
            created_by: "conformance".to_string(),
            priority,
            project_id: Some(project_id),
            execution_context: None,
            persona: None,
        }
    }

    pub fn a_task(title: Option<&str>) -> TaskNode {
        TaskNode {
            id: Uuid::new_v4(),
            title: title.map(str::to_string),
            description: "conformance task".to_string(),
            status: TaskStatus::Pending,
            assigned_to: None,
            interrupted_at: None,
            interrupted_reason: None,
            priority: Some(1),
            tags: vec![],
            acceptance_criteria: vec![],
            affected_files: vec![],
            estimated_complexity: None,
            due_date: None,
            estimated_minutes: None,
            actual_complexity: None,
            created_at: Utc::now(),
            updated_at: None,
            started_at: None,
            completed_at: None,
            frustration_score: 0.0,
            execution_context: None,
            persona: None,
            prompt_cache: None,
        }
    }

    pub fn a_file(path: &str, project_id: Option<Uuid>, hash: &str) -> FileNode {
        FileNode {
            path: path.to_string(),
            language: "rust".to_string(),
            hash: hash.to_string(),
            last_parsed: Utc::now(),
            project_id,
        }
    }

    pub fn a_note(project_id: Option<Uuid>, content: &str) -> Note {
        Note::new(
            project_id,
            NoteType::Observation,
            content.to_string(),
            "conformance".to_string(),
        )
    }

    pub fn a_run(
        protocol: &Protocol,
        parent: Option<&ProtocolRun>,
        started_at: DateTime<Utc>,
    ) -> ProtocolRun {
        let mut run = ProtocolRun::new(protocol.id, protocol.entry_state, "start");
        run.parent_run_id = parent.map(|p| p.id);
        run.depth = parent.map(|p| p.depth + 1).unwrap_or(0);
        run.started_at = started_at;
        run
    }

    fn ids<T>(items: &[T], id: impl Fn(&T) -> Uuid) -> Vec<Uuid> {
        items.iter().map(id).collect()
    }

    fn id_set<T>(items: &[T], id: impl Fn(&T) -> Uuid) -> HashSet<Uuid> {
        items.iter().map(id).collect()
    }

    fn at(seconds: i64) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap() + Duration::seconds(seconds)
    }

    // ------------------------------------------------------------------
    // 1. Uniqueness: File.path is global, Alert.dedup_key collapses.
    // ------------------------------------------------------------------

    /// A path names one `File` whatever project writes it (the last writer wins),
    /// and two alerts with one `dedup_key` are one node whose `occurrence_count`
    /// counts both and whose message is the latest one.
    pub async fn check_uniqueness(store: &dyn GraphStore) {
        let a = a_project("unique-a");
        let b = a_project("unique-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();

        let path = format!("conformance/{}/unique.rs", Uuid::new_v4());
        store
            .upsert_file(&a_file(&path, Some(a.id), "h1"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&path, Some(b.id), "h2"))
            .await
            .unwrap();
        let got = store
            .get_file(&path)
            .await
            .unwrap()
            .expect("the file exists");
        assert_eq!(got.hash, "h2", "last writer wins on the same path");
        assert_eq!(got.project_id, Some(b.id), "the path now belongs to b");
        let hits = store.find_files_by_path_suffix(&path, 10).await.unwrap();
        assert_eq!(hits.len(), 1, "one node per path: {hits:?}");
        assert_eq!(
            store.list_project_files(b.id).await.unwrap().len(),
            1,
            "b contains the file"
        );

        let first = AlertNode::new_for_subject(
            "conformance".to_string(),
            AlertSeverity::Warning,
            "first wording".to_string(),
            Some(a.id),
            "the-condition",
        );
        let mut second = AlertNode::new_for_subject(
            "conformance".to_string(),
            AlertSeverity::Warning,
            "second wording".to_string(),
            Some(a.id),
            "the-condition",
        );
        second.id = Uuid::new_v4();
        assert_eq!(first.dedup_key, second.dedup_key);
        store.create_alert(&first).await.unwrap();
        store.create_alert(&second).await.unwrap();
        let (alerts, total) = store.list_alerts(Some(a.id), None, 10, 0).await.unwrap();
        assert_eq!(total, 1, "one dedup_key, one alert: {alerts:?}");
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].id, first.id, "the first id is the node's id");
        assert_eq!(alerts[0].occurrence_count, 2, "both observations counted");
        assert_eq!(
            alerts[0].message, "second wording",
            "the message is the latest"
        );
        let kept = store
            .get_alert(first.id)
            .await
            .unwrap()
            .expect("first id kept");
        assert_eq!(kept.occurrence_count, 2);
        assert!(
            store.get_alert(second.id).await.unwrap().is_none(),
            "the second id never became a node"
        );

        store.delete_file(&path).await.unwrap();
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 2. MERGE idempotence.
    // ------------------------------------------------------------------

    /// Repeating a MERGE-based write changes nothing: files (single and batch),
    /// the project-file link, a task dependency, a protocol upsert.
    pub async fn check_merge_idempotence(store: &dyn GraphStore) {
        let p = a_project("merge");
        store.create_project(&p).await.unwrap();
        let f1 = format!("conformance/{}/one.rs", p.id);
        let f2 = format!("conformance/{}/two.rs", p.id);

        store
            .upsert_file(&a_file(&f1, Some(p.id), "h"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&f1, Some(p.id), "h"))
            .await
            .unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 1);

        let batch = vec![
            a_file(&f1, Some(p.id), "h"),
            a_file(&f2, Some(p.id), "h"),
            a_file(&f2, Some(p.id), "h"),
        ];
        store.batch_upsert_files(&batch).await.unwrap();
        store.batch_upsert_files(&batch).await.unwrap();
        assert_eq!(
            store.count_project_files(p.id).await.unwrap(),
            2,
            "a batch with a duplicate, applied twice, is two files"
        );
        store.link_file_to_project(&f1, p.id).await.unwrap();
        store.link_file_to_project(&f1, p.id).await.unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 2);
        let mut paths = store.get_project_file_paths(p.id).await.unwrap();
        paths.sort();
        assert_eq!(paths, vec![f1.clone(), f2.clone()]);
        assert_eq!(store.list_project_files(p.id).await.unwrap().len(), 2);

        let plan = a_plan(p.id, "merge plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let t1 = a_task(Some("t1"));
        let t2 = a_task(Some("t2"));
        store.create_task(plan.id, &t1).await.unwrap();
        store.create_task(plan.id, &t2).await.unwrap();
        store.add_task_dependency(t1.id, t2.id).await.unwrap();
        store.add_task_dependency(t1.id, t2.id).await.unwrap();
        let deps = store.get_task_dependencies(t1.id).await.unwrap();
        assert_eq!(ids(&deps, |t| t.id), vec![t2.id], "one DEPENDS_ON edge");
        let blockers = store.get_task_blockers(t1.id).await.unwrap();
        assert_eq!(ids(&blockers, |t| t.id), vec![t2.id]);

        let proto = Protocol::new(Some(p.id), "merge protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        store.upsert_protocol(&proto).await.unwrap();
        // A project's listing is its OWN protocols plus the instance's transverse ones
        // (`project_id IS NULL`), and the instance seeds some of those: `total` counts
        // both, so it is not this project's count. The check is about the upsert, so it
        // is read on the rows of this project (the just-upserted one is the freshest, so
        // the first page always holds it).
        let (listed, _total) = store
            .list_protocols(Some(p.id), None, 100, 0)
            .await
            .unwrap();
        let mine: Vec<&Protocol> = listed
            .iter()
            .filter(|listed| listed.project_id == Some(p.id))
            .collect();
        assert_eq!(mine.len(), 1, "one protocol after two upserts");
        assert_eq!(mine[0].id, proto.id, "the row left is the one upserted");

        assert!(store.delete_protocol(proto.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.unwrap();
        store.delete_file(&f1).await.unwrap();
        store.delete_file(&f2).await.unwrap();
    }

    /// The scope rule of the transverse library, on protocols — the one skills follow:
    /// a project's listing holds that project's protocols PLUS the instance's transverse
    /// ones (`project_id IS NULL`), and never another project's; a listing with no
    /// project is the transverse set alone.
    ///
    /// This is the rule [`check_merge_idempotence`] used to trip over: `total` counts the
    /// transverse protocols, and an instance that seeded some reads more than the
    /// project's own count. Nothing pinned the rule until this check.
    pub async fn check_protocol_scope_rule(store: &dyn GraphStore) {
        let a = a_project("scope-a");
        let b = a_project("scope-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();

        let shared = Protocol::new(None, "scope transverse", Uuid::new_v4());
        let own_a = Protocol::new(Some(a.id), "scope own a", Uuid::new_v4());
        let own_b = Protocol::new(Some(b.id), "scope own b", Uuid::new_v4());
        for protocol in [&shared, &own_a, &own_b] {
            store.upsert_protocol(protocol).await.unwrap();
        }

        let (listed_a, _) = store
            .list_protocols(Some(a.id), None, 100, 0)
            .await
            .unwrap();
        let seen_a = ids(&listed_a, |p| p.id);
        assert!(
            seen_a.contains(&own_a.id),
            "a project sees its own protocol"
        );
        assert!(
            seen_a.contains(&shared.id),
            "a project sees the transverse protocol"
        );
        assert!(
            !seen_a.contains(&own_b.id),
            "a project never sees another project's protocol"
        );

        let (listed_none, _) = store.list_protocols(None, None, 100, 0).await.unwrap();
        let seen_none = ids(&listed_none, |p| p.id);
        assert!(
            seen_none.contains(&shared.id),
            "the transverse scope lists the transverse protocol"
        );
        assert!(
            !seen_none.contains(&own_a.id),
            "the transverse scope lists no project's protocol"
        );

        for protocol in [&shared, &own_a, &own_b] {
            assert!(store.delete_protocol(protocol.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 3. Compare-and-swap on protocol runs, under concurrency.
    // ------------------------------------------------------------------

    /// One running root run per protocol (children exempt, a completed run frees
    /// the slot) and `update_protocol_run` refuses a stale version — the
    /// compare-and-swap, one caller at a time. The race is
    /// [`check_concurrent_create_protocol_run`].
    pub async fn check_cas_protocol_run(store: &dyn GraphStore) {
        let p = a_project("cas");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "cas protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        let root = a_run(&proto, None, at(0));
        store.create_protocol_run(&root).await.unwrap();
        let second = a_run(&proto, None, at(1));
        let refused = store.create_protocol_run(&second).await;
        assert!(refused.is_err(), "a second running root run is refused");
        assert!(
            store.get_protocol_run(second.id).await.unwrap().is_none(),
            "the refused run left nothing behind"
        );
        let child = a_run(&proto, Some(&root), at(2));
        store.create_protocol_run(&child).await.unwrap();

        let mut done = store.get_protocol_run(root.id).await.unwrap().unwrap();
        assert_eq!(done.version, 0);
        done.status = RunStatus::Completed;
        done.completed_at = Some(at(3));
        store.update_protocol_run(&mut done).await.unwrap();
        assert_eq!(done.version, 1, "the version is bumped in place");
        let third = a_run(&proto, None, at(4));
        store
            .create_protocol_run(&third)
            .await
            .expect("the slot is free once the root completed");

        let mut fresh = store.get_protocol_run(third.id).await.unwrap().unwrap();
        let mut stale = fresh.clone();
        fresh.status = RunStatus::Failed;
        store.update_protocol_run(&mut fresh).await.unwrap();
        assert_eq!(fresh.version, 1);
        stale.status = RunStatus::Cancelled;
        assert!(
            store.update_protocol_run(&mut stale).await.is_err(),
            "a stale version loses the CAS"
        );
        let stored = store.get_protocol_run(third.id).await.unwrap().unwrap();
        assert_eq!(
            stored.status,
            RunStatus::Failed,
            "the first writer's update stands"
        );
        assert_eq!(stored.version, 1);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in [&root, &child, &third] {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The same compare-and-swap under contention: of 8 root runs created at
    /// once for one protocol, exactly one wins and the store holds one running
    /// run. (Neo4j's `WHERE NOT EXISTS { running root } CREATE ...` reads before
    /// it locks, so concurrent transactions all pass the check: see
    /// `EXPECTED_DIVERGENCES`.)
    pub async fn check_concurrent_create_protocol_run(store: &dyn GraphStore) {
        let p = a_project("cas-race");
        store.create_project(&p).await.unwrap();
        let racing = Protocol::new(Some(p.id), "cas race", Uuid::new_v4());
        store.upsert_protocol(&racing).await.unwrap();
        let runs: Vec<ProtocolRun> = (0..8).map(|i| a_run(&racing, None, at(10 + i))).collect();
        let outcomes = join_all(runs.iter().map(|r| store.create_protocol_run(r))).await;
        let created = outcomes.iter().filter(|o| o.is_ok()).count();
        let (_, running) = store
            .list_protocol_runs(racing.id, Some(RunStatus::Running), 100, 0)
            .await
            .unwrap();

        assert!(store.delete_protocol(racing.id).await.unwrap());
        for r in &runs {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            created, 1,
            "exactly one of 8 concurrent root creations wins: {outcomes:?}"
        );
        assert_eq!(running, 1, "and the store holds exactly one running run");
    }

    // ------------------------------------------------------------------
    // 3b. External events: journal and delivery claim (ingress, PR 1/5).
    // ------------------------------------------------------------------

    fn an_external_event(trigger_id: Uuid, outcome: IngressOutcome, seconds: i64) -> ExternalEvent {
        ExternalEvent {
            id: Uuid::new_v4(),
            trigger_id,
            source: "github".to_string(),
            outcome,
            reason: None,
            delivery_id: Some(format!("delivery-{seconds}")),
            event_type: Some("push".to_string()),
            action: None,
            body_bytes: 42,
            received_at: at(seconds),
        }
    }

    /// The journal of one trigger lists newest first by `received_at` (not by
    /// insertion order: the events are written 2, 3, 1), honours the limit, never
    /// shows another trigger's events, and reads back every field it was given,
    /// the absent optional ones as `None` (never `Some("")`). There is no delete
    /// in the trait: the events are scoped to fresh trigger ids and left behind.
    pub async fn check_external_event_journal(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        let mut rejected = an_external_event(a, IngressOutcome::Rejected, 2);
        rejected.reason = Some("invalid_signature".to_string());
        rejected.delivery_id = None;
        rejected.event_type = None;
        rejected.body_bytes = 0;
        let mut accepted = an_external_event(a, IngressOutcome::Accepted, 3);
        accepted.action = Some("opened".to_string());
        accepted.body_bytes = 1_048_576;
        let oldest = an_external_event(a, IngressOutcome::Accepted, 1);
        let foreign = an_external_event(b, IngressOutcome::Accepted, 4);
        for e in [&rejected, &accepted, &oldest, &foreign] {
            store.record_external_event(e).await.unwrap();
        }

        let listed = store.list_external_events(a, 10).await.unwrap();
        assert_eq!(
            ids(&listed, |e| e.id),
            vec![accepted.id, rejected.id, oldest.id],
            "newest received_at first, and b's event does not leak into a's journal"
        );
        assert_eq!(listed[0], accepted, "every field reads back");
        assert_eq!(
            listed[1], rejected,
            "absent optional fields read back as None"
        );
        assert_eq!(listed[2], oldest);

        let limited = store.list_external_events(a, 2).await.unwrap();
        assert_eq!(
            ids(&limited, |e| e.id),
            vec![accepted.id, rejected.id],
            "the limit keeps the newest"
        );
        let only_b = store.list_external_events(b, 10).await.unwrap();
        assert_eq!(ids(&only_b, |e| e.id), vec![foreign.id]);
        assert!(
            store
                .list_external_events(Uuid::new_v4(), 10)
                .await
                .unwrap()
                .is_empty(),
            "a trigger with no event has an empty journal"
        );
    }

    /// A delivery is claimed once per trigger: the first claim wins, a replay of
    /// the same key on the same trigger is refused (however often), while the same
    /// key on another trigger and another key on the same trigger are both free.
    /// The claims have no delete in the trait and are left behind (fresh ids).
    pub async fn check_external_delivery_claim(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        assert!(store
            .claim_external_delivery(a, "github:d-1")
            .await
            .unwrap());
        assert!(
            !store
                .claim_external_delivery(a, "github:d-1")
                .await
                .unwrap(),
            "a replay on the same trigger is refused"
        );
        assert!(
            !store
                .claim_external_delivery(a, "github:d-1")
                .await
                .unwrap(),
            "and stays refused"
        );
        assert!(
            store
                .claim_external_delivery(b, "github:d-1")
                .await
                .unwrap(),
            "the same key on another trigger is a different delivery"
        );
        assert!(
            store
                .claim_external_delivery(a, "github:d-2")
                .await
                .unwrap(),
            "another key on the same trigger is a different delivery"
        );
        assert!(!store
            .claim_external_delivery(b, "github:d-1")
            .await
            .unwrap());
    }

    /// A released claim is free again (the ingress route releases its claims when
    /// the journal write fails, so the sender's redelivery is not refused as a
    /// replay); releasing an absent claim is `false` and harmless; a release never
    /// touches another trigger's claim of the same key.
    pub async fn check_external_delivery_release(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        assert!(store.claim_external_delivery(a, "body:x").await.unwrap());
        assert!(store.claim_external_delivery(b, "body:x").await.unwrap());
        assert!(
            store.release_external_delivery(a, "body:x").await.unwrap(),
            "an existing claim is released"
        );
        assert!(
            !store.release_external_delivery(a, "body:x").await.unwrap(),
            "releasing twice finds nothing"
        );
        assert!(
            store.claim_external_delivery(a, "body:x").await.unwrap(),
            "a released delivery can be claimed again"
        );
        assert!(
            !store.claim_external_delivery(b, "body:x").await.unwrap(),
            "b's claim was not released by a's release"
        );
    }

    /// Retention: the purge deletes the events received strictly before the cutoff,
    /// of every trigger, and keeps the others. The timestamps (year 2000) sit far
    /// below every other check's (`at()`, 2026), so a concurrent check never loses
    /// its events to this purge.
    pub async fn check_external_event_purge(store: &dyn GraphStore) {
        let (a, b) = (Uuid::new_v4(), Uuid::new_v4());
        let when = |y, m| Utc.with_ymd_and_hms(y, m, 1, 0, 0, 0).unwrap();
        let mut old_a = an_external_event(a, IngressOutcome::Accepted, 0);
        old_a.received_at = when(2000, 1);
        let mut old_b = an_external_event(b, IngressOutcome::Rejected, 0);
        old_b.received_at = when(2000, 6);
        let mut kept = an_external_event(a, IngressOutcome::Accepted, 0);
        kept.received_at = when(2001, 6);
        let mut at_cutoff = an_external_event(b, IngressOutcome::Accepted, 0);
        at_cutoff.received_at = when(2001, 1);
        for e in [&old_a, &old_b, &kept, &at_cutoff] {
            store.record_external_event(e).await.unwrap();
        }
        let purged = store
            .purge_external_events_before(when(2001, 1))
            .await
            .unwrap();
        assert!(purged >= 2, "both old events are counted: {purged}");
        assert_eq!(
            ids(&store.list_external_events(a, 10).await.unwrap(), |e| e.id),
            vec![kept.id],
            "a keeps only its recent event"
        );
        assert_eq!(
            ids(&store.list_external_events(b, 10).await.unwrap(), |e| e.id),
            vec![at_cutoff.id],
            "an event received exactly at the cutoff is kept"
        );
        assert_eq!(
            store
                .purge_external_events_before(when(2001, 1))
                .await
                .unwrap(),
            0,
            "a second purge finds nothing"
        );
    }

    /// The claim under contention: of 8 concurrent claims of one delivery,
    /// exactly one wins.
    pub async fn check_concurrent_external_delivery_claim(store: &dyn GraphStore) {
        let trigger = Uuid::new_v4();
        let outcomes =
            join_all((0..8).map(|_| store.claim_external_delivery(trigger, "github:race"))).await;
        let won = outcomes.iter().filter(|o| matches!(o, Ok(true))).count();
        assert_eq!(
            won, 1,
            "exactly one of 8 concurrent claims wins: {outcomes:?}"
        );
        assert!(
            outcomes.iter().all(|o| o.is_ok()),
            "no claim errors: {outcomes:?}"
        );
    }

    // ------------------------------------------------------------------
    // 4. Atomic increments with a cap and a floor.
    // ------------------------------------------------------------------

    /// Concurrent `increment_frustration` calls lose nothing (8 × 0.1 = 0.8 and
    /// the returned values are the eight partial sums), the score caps at 1.0
    /// and floors at 0.0.
    pub async fn check_atomic_increments(store: &dyn GraphStore) {
        let p = a_project("increment");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "increment plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("counter"));
        store.create_task(plan.id, &task).await.unwrap();
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 0.0);

        let mut seen: Vec<f64> =
            join_all((0..8).map(|_| store.increment_frustration(task.id, 0.1)))
                .await
                .into_iter()
                .map(|r| r.unwrap())
                .collect();
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (i, v) in seen.iter().enumerate() {
            let expected = 0.1 * (i as f64 + 1.0);
            assert!(
                (v - expected).abs() < 1e-9,
                "returned partial sums are 0.1..=0.8 with no lost update: {seen:?}"
            );
        }
        let total = store.get_frustration(task.id).await.unwrap();
        assert!((total - 0.8).abs() < 1e-9, "8 × 0.1 = {total}");

        assert_eq!(
            store.increment_frustration(task.id, 0.5).await.unwrap(),
            1.0,
            "cap"
        );
        assert_eq!(
            store.increment_frustration(task.id, 0.1).await.unwrap(),
            1.0,
            "stays capped"
        );
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 1.0);

        let after: Vec<f64> = join_all((0..12).map(|_| store.decrement_frustration(task.id, 0.1)))
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        assert!(after.iter().all(|v| (0.0..=1.0).contains(v)), "{after:?}");
        assert_eq!(store.get_frustration(task.id).await.unwrap(), 0.0, "floor");
        assert_eq!(
            store.decrement_frustration(task.id, 0.1).await.unwrap(),
            0.0,
            "stays floored"
        );

        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 5. The "entity absent" matrix.
    // ------------------------------------------------------------------

    /// What is to hang on an item that does not exist is refused, and is not written: the caller
    /// would hold an id that names nothing.
    pub async fn check_creation_needs_its_parent(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{ConstraintNode, ConstraintType, StepNode};
        let ghost = Uuid::new_v4();
        let constraint = ConstraintNode::new(ConstraintType::Style, "no plan".into(), None);
        assert!(store.create_constraint(ghost, &constraint).await.is_err());
        assert!(store.get_constraint(constraint.id).await.unwrap().is_none());
        let task = a_task(Some("no plan"));
        assert!(store.create_task(ghost, &task).await.is_err());
        assert!(store.get_task(task.id).await.unwrap().is_none());
        let step = StepNode::new(0, "no task".into(), None);
        assert!(store.create_step(ghost, &step).await.is_err());
        assert!(store.get_step(step.id).await.unwrap().is_none());
    }

    /// For an id nobody created: reads say `None`, updates and deletes are a
    /// silent no-op (or `false`) where the trait returns a flag, an increment
    /// reports 0.0, and the optimistic-lock update is the one call that errs.
    pub async fn check_absent_entity_matrix(store: &dyn GraphStore) {
        let id = Uuid::new_v4();

        assert!(store.get_project(id).await.unwrap().is_none());
        store
            .update_project(id, Some("ghost".into()), None, None, None)
            .await
            .unwrap();
        store.delete_project(id, "ghost").await.unwrap();

        assert!(store.get_plan(id).await.unwrap().is_none());
        store.delete_plan(id).await.unwrap();

        assert!(store.get_task(id).await.unwrap().is_none());
        store
            .update_task(
                id,
                &UpdateTaskRequest {
                    title: Some("ghost".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            store.delete_task(id).await.unwrap(),
            TaskDeletion::default(),
            "deleting no task reports nothing deleted"
        );
        assert!(store.get_task_dependencies(id).await.unwrap().is_empty());
        assert_eq!(store.increment_frustration(id, 0.3).await.unwrap(), 0.0);
        assert_eq!(store.decrement_frustration(id, 0.3).await.unwrap(), 0.0);
        assert_eq!(store.get_frustration(id).await.unwrap(), 0.0);

        assert!(store.get_note(id).await.unwrap().is_none());
        assert!(store
            .update_note(id, Some("ghost".into()), None, None, None, None)
            .await
            .unwrap()
            .is_none());
        assert!(!store.delete_note(id).await.unwrap());

        assert!(store
            .get_file("conformance/absent/nowhere.rs")
            .await
            .unwrap()
            .is_none());
        store
            .delete_file("conformance/absent/nowhere.rs")
            .await
            .unwrap();

        assert!(store.get_alert(id).await.unwrap().is_none());
        store.acknowledge_alert(id, "ghost").await.unwrap();

        assert!(store.get_protocol_run(id).await.unwrap().is_none());
        let mut run = ProtocolRun::new(id, id, "start");
        assert!(
            store.update_protocol_run(&mut run).await.is_err(),
            "the CAS update of an absent run is an error, not a silent no-op"
        );
        assert!(!store.delete_protocol_run(id).await.unwrap());
        assert!(!store.delete_protocol(id).await.unwrap());
    }

    // ------------------------------------------------------------------
    // 6. Cascade of delete_project.
    // ------------------------------------------------------------------

    /// Deleting a project removes its plans, tasks and files, and ARCHIVES its
    /// notes (status `archived`, detached from the project) instead of deleting
    /// them; the project's note listing is then empty.
    pub async fn check_cascade_delete_project(store: &dyn GraphStore) {
        let p = a_project("cascade");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "cascade plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("cascade task"));
        store.create_task(plan.id, &task).await.unwrap();
        let path = format!("conformance/{}/cascade.rs", p.id);
        store
            .upsert_file(&a_file(&path, Some(p.id), "h"))
            .await
            .unwrap();
        let note = a_note(Some(p.id), "a note of the project");
        store.create_note(&note).await.unwrap();
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 1);
        assert_eq!(
            store
                .list_notes(Some(p.id), None, &NoteFilters::default())
                .await
                .unwrap()
                .1,
            1
        );

        store.delete_project(p.id, &p.name).await.unwrap();

        assert!(store.get_project(p.id).await.unwrap().is_none());
        assert!(store.get_project_by_slug(&p.slug).await.unwrap().is_none());
        assert!(
            store.get_plan(plan.id).await.unwrap().is_none(),
            "plan cascaded"
        );
        assert!(
            store.get_task(task.id).await.unwrap().is_none(),
            "task cascaded"
        );
        assert!(
            store.get_file(&path).await.unwrap().is_none(),
            "file cascaded"
        );
        assert_eq!(store.count_project_files(p.id).await.unwrap(), 0);
        let archived = store
            .get_note(note.id)
            .await
            .unwrap()
            .expect("the note is archived, not deleted");
        assert_eq!(archived.status, NoteStatus::Archived);
        assert_eq!(archived.project_id, None, "detached from the project");
        assert_eq!(
            store
                .list_notes(Some(p.id), None, &NoteFilters::default())
                .await
                .unwrap()
                .1,
            0,
            "nothing is listed under the deleted project"
        );

        assert!(store.delete_note(note.id).await.unwrap());
    }

    /// Deleting a task deletes its steps and detaches its decisions, and SAYS
    /// so: the report names the decisions it let go, and only those (issue
    /// #1189 — they used to be deleted, silently). A decision of another task,
    /// and a decision attached to no task, are left alone and not reported.
    pub async fn check_task_delete_reports_its_cascade(store: &dyn GraphStore) {
        let a_decision = |label: &str| DecisionNode {
            id: Uuid::new_v4(),
            description: format!("conformance decision {label}"),
            rationale: "r".to_string(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        let a_step = |order: u32| StepNode {
            id: Uuid::new_v4(),
            order,
            description: format!("conformance step {order}"),
            status: StepStatus::Pending,
            verification: None,
            created_at: Utc::now(),
            updated_at: None,
            completed_at: None,
            execution_context: None,
            persona: None,
        };

        let p = a_project("task-delete");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "task delete plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let doomed = a_task(Some("doomed"));
        let bystander = a_task(Some("bystander"));
        store.create_task(plan.id, &doomed).await.unwrap();
        store.create_task(plan.id, &bystander).await.unwrap();

        let (d1, d2) = (a_decision("one"), a_decision("two"));
        let (kept, loose) = (a_decision("kept"), a_decision("loose"));
        store.create_decision(doomed.id, &d1).await.unwrap();
        store.create_decision(doomed.id, &d2).await.unwrap();
        store.create_decision(bystander.id, &kept).await.unwrap();
        store.create_decision_global(&loose, None).await.unwrap();
        for order in 0..3 {
            store.create_step(doomed.id, &a_step(order)).await.unwrap();
        }
        let kept_step = a_step(0);
        store.create_step(bystander.id, &kept_step).await.unwrap();

        let report = store.delete_task(doomed.id).await.unwrap();

        assert_eq!(report.steps_deleted, 3);
        assert!(report.deleted_decision_ids.is_empty(), "{report:?}");
        let reported: HashSet<Uuid> = report.detached_decision_ids.iter().copied().collect();
        assert_eq!(report.detached_decision_ids.len(), 2, "{report:?}");
        assert_eq!(reported, HashSet::from([d1.id, d2.id]));

        // What the report says is what happened — no more, no less.
        assert!(store.get_task(doomed.id).await.unwrap().is_none());
        for stays in [d1.id, d2.id, kept.id, loose.id] {
            assert!(store.get_decision(stays).await.unwrap().is_some());
        }
        assert!(store.get_step(kept_step.id).await.unwrap().is_some());
        assert!(store.get_task_steps(doomed.id).await.unwrap().is_empty());

        // A second delete finds nothing and says so.
        assert_eq!(
            store.delete_task(doomed.id).await.unwrap(),
            TaskDeletion::default()
        );

        for d in [d1.id, d2.id, loose.id] {
            store.delete_decision(d).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// A decision outlives its task (issue #1189): deleting the task removes
    /// the link and nothing else. Read back, the decision is whole, belongs to
    /// no task, and still AFFECTS what it affected.
    pub async fn check_task_delete_detaches_its_decisions(store: &dyn GraphStore) {
        let p = a_project("task-delete-detach");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "task delete detach plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("deleted, its decision is not"));
        store.create_task(plan.id, &task).await.unwrap();
        let decision = DecisionNode {
            id: Uuid::new_v4(),
            description: "conformance decision that outlives its task".to_string(),
            rationale: "why".to_string(),
            alternatives: vec!["other".to_string()],
            chosen_option: Some("this".to_string()),
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            // A status the other checks do not write, to find it in a listing.
            status: DecisionStatus::Deprecated,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        store.create_decision(task.id, &decision).await.unwrap();
        store
            .add_decision_affects(decision.id, "project", &p.id.to_string(), Some("scope"))
            .await
            .unwrap();
        let task_of = |items: &[project_orchestrator::neo4j::models::DecisionListItem]| {
            items
                .iter()
                .find(|i| i.decision.id == decision.id)
                .map(|i| i.task_id)
        };
        let (before, _) = store
            .list_decisions_by_status(DecisionStatus::Deprecated, None, None, 10_000, 0)
            .await
            .unwrap();
        assert_eq!(task_of(&before), Some(Some(task.id)), "linked before");
        assert!(
            in_project(store, p.id, &decision).await,
            "in project before"
        );

        let report = store.delete_task(task.id).await.unwrap();
        assert_eq!(report.detached_decision_ids, vec![decision.id]);
        assert!(report.deleted_decision_ids.is_empty(), "{report:?}");

        let read = store
            .get_decision(decision.id)
            .await
            .unwrap()
            .expect("the decision survives its task");
        assert_eq!(read.description, decision.description);
        assert_eq!(read.rationale, decision.rationale);
        assert_eq!(read.chosen_option, decision.chosen_option);
        let (after, _) = store
            .list_decisions_by_status(DecisionStatus::Deprecated, None, None, 10_000, 0)
            .await
            .unwrap();
        assert_eq!(task_of(&after), Some(None), "it belongs to no task");
        assert!(
            in_project(store, p.id, &decision).await,
            "it is still found by its project, not only by id"
        );
        let affects = store.list_decision_affects(decision.id).await.unwrap();
        assert_eq!(affects.len(), 1, "{affects:?}");
        assert_eq!(affects[0].entity_id, p.id.to_string());

        store.delete_decision(decision.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The decision as a project-scoped read finds it (the project's list, not
    /// the global one nor a lookup by id).
    async fn in_project(store: &dyn GraphStore, project: Uuid, d: &DecisionNode) -> bool {
        let (items, _) = store
            .list_decisions_by_status(d.status.clone(), Some(project), None, 10_000, 0)
            .await
            .unwrap();
        items.iter().any(|i| i.decision.id == d.id)
    }

    fn a_decision_with(description: &str) -> DecisionNode {
        DecisionNode {
            id: Uuid::new_v4(),
            description: description.to_string(),
            rationale: "why".to_string(),
            alternatives: vec![],
            chosen_option: Some("this".to_string()),
            decided_by: "conformance".to_string(),
            decided_at: Utc::now(),
            status: DecisionStatus::Deprecated,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        }
    }

    /// Deleting a PLAN detaches its tasks' decisions like deleting a task
    /// does (issue #1189): they survive, task-less, in the project, with
    /// their AFFECTS.
    pub async fn check_plan_delete_detaches_its_decisions(store: &dyn GraphStore) {
        let p = a_project("plan-delete-detach");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "plan delete detach plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("goes with its plan"));
        store.create_task(plan.id, &task).await.unwrap();
        let d = a_decision_with("conformance decision that outlives its plan");
        store.create_decision(task.id, &d).await.unwrap();
        store
            .add_decision_affects(d.id, "project", &p.id.to_string(), Some("scope"))
            .await
            .unwrap();

        store.delete_plan(plan.id).await.unwrap();

        assert!(store.get_task(task.id).await.unwrap().is_none());
        assert!(
            store.get_decision(d.id).await.unwrap().is_some(),
            "the decision survives its plan"
        );
        let (items, _) = store
            .list_decisions_by_status(d.status, Some(p.id), None, 10_000, 0)
            .await
            .unwrap();
        let item = items
            .iter()
            .find(|i| i.decision.id == d.id)
            .expect("found by its project");
        assert_eq!(item.task_id, None, "it belongs to no task");
        let affects = store.list_decision_affects(d.id).await.unwrap();
        assert_eq!(affects.len(), 1, "{affects:?}");

        store.delete_decision(d.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The timeline has ONE entry per decision, the latest first, whatever hangs on it:
    /// a chain, two decisions superseded at once, two that supersede the same one, a
    /// supersession said twice. The dates bound it, both ends included.
    pub async fn check_decision_timeline_has_one_entry_per_decision(store: &dyn GraphStore) {
        let p = a_project("timeline");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "timeline plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("two of them"));
        store.create_task(plan.id, &task).await.unwrap();
        // A day of its own, in a past no other scenario writes in.
        let days = (Uuid::new_v4().as_u128() % 10_000) as i64;
        let start = DateTime::<Utc>::UNIX_EPOCH + chrono::Duration::days(days);
        let at = |hour: i64| start + chrono::Duration::hours(hour);
        let decided = |name: &str, hour: i64| DecisionNode {
            decided_at: at(hour),
            ..a_decision_with(name)
        };
        let [first, second, other, both, late] = [
            decided("first", 0),
            decided("second", 1),
            decided("other", 2),
            decided("both", 3),
            decided("late", 4),
        ];
        for d in [&first, &second] {
            store.create_decision(task.id, d).await.unwrap();
        }
        for d in [&other, &both, &late] {
            store.create_decision_global(d, Some(p.id)).await.unwrap();
        }
        for (new, old) in [
            (&second, &first),
            (&both, &second),
            (&both, &other),
            (&both, &other),
            (&late, &first),
        ] {
            store.supersede_decision(new.id, old.id).await.unwrap();
        }
        let seen = |task_id: Option<Uuid>, from: String, to: String| async move {
            store
                .get_decision_timeline(task_id, Some(&from), Some(&to))
                .await
                .unwrap()
                .into_iter()
                .map(|e| (e.decision.id, e.supersedes_chain, e.superseded_by))
                .collect::<Vec<_>>()
        };
        let row = |d: &DecisionNode, chain: &[&DecisionNode], by: Option<&DecisionNode>| {
            let chain: Vec<Uuid> = chain.iter().map(|c| c.id).collect();
            (d.id, chain, by.map(|b| b.id))
        };
        let rows = [
            row(&late, &[&first], None),
            row(&both, &[&other, &second, &first], None),
            row(&other, &[], Some(&both)),
            row(&second, &[&first], Some(&both)),
            row(&first, &[], Some(&late)),
        ];
        let (from, to) = (at(0).to_rfc3339(), at(4).to_rfc3339());
        assert_eq!(seen(None, from, to).await, rows);
        let (from, to) = (at(2).to_rfc3339(), at(3).to_rfc3339());
        assert_eq!(seen(None, from, to).await, rows[1..3]);
        // A date alone is its midnight.
        let day = |d: i64| at(24 * d).format("%Y-%m-%d").to_string();
        assert_eq!(seen(Some(task.id), day(0), day(1)).await, rows[3..]);
        assert!(
            store
                .get_decision_timeline(None, Some("last week"), None)
                .await
                .is_err(),
            "a date that is not one is refused"
        );

        for d in [first, second, other, both, late] {
            store.delete_decision(d.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The prompt `task enrich` caches on a task is cleared by writing an
    /// empty string: it reads back as "no cache" (what `PlanManager` relies on
    /// to drop a stale prompt, issue #1189), and the other enrichment fields
    /// are left alone.
    pub async fn check_empty_prompt_cache_reads_as_none(store: &dyn GraphStore) {
        let p = a_project("prompt-cache");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "prompt cache plan", 1, Utc::now());
        store.create_plan(&plan).await.unwrap();
        let task = a_task(Some("cached"));
        store.create_task(plan.id, &task).await.unwrap();

        store
            .update_task_enrichment(task.id, Some("{\"ctx\":1}"), None, Some("CACHED PROMPT"))
            .await
            .unwrap();
        let cached = store.get_task(task.id).await.unwrap().unwrap();
        assert_eq!(cached.prompt_cache.as_deref(), Some("CACHED PROMPT"));

        store
            .update_task_enrichment(task.id, None, None, Some(""))
            .await
            .unwrap();
        let cleared = store.get_task(task.id).await.unwrap().unwrap();
        assert_eq!(cleared.prompt_cache, None, "an empty cache is no cache");
        assert_eq!(
            cleared.execution_context.as_deref(),
            Some("{\"ctx\":1}"),
            "the other enrichment fields are untouched"
        );

        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The project filter of `find_project_files_by_path_suffix` comes before the
    /// limit: files of seven other projects with the same suffix, sorting first,
    /// do not hide the wanted project's own (issue #1189), and another project
    /// does not see them.
    pub async fn check_project_scoped_suffix_lookup_filters_before_limit(store: &dyn GraphStore) {
        let tag = Uuid::new_v4();
        let suffix = format!("/{tag}/src/lib.rs");
        let wanted = a_project("suffix-wanted");
        store.create_project(&wanted).await.unwrap();
        let mut projects = vec![wanted.clone()];
        for i in 0..7 {
            let other = a_project(&format!("suffix-other{i}"));
            store.create_project(&other).await.unwrap();
            store
                .upsert_file(&a_file(
                    &format!("conformance/a{i}{suffix}"),
                    Some(other.id),
                    "h",
                ))
                .await
                .unwrap();
            projects.push(other);
        }
        let wanted_path = format!("conformance/z-wanted{suffix}");
        store
            .upsert_file(&a_file(&wanted_path, Some(wanted.id), "h"))
            .await
            .unwrap();

        let found = store
            .find_project_files_by_path_suffix(wanted.id, &suffix, 2)
            .await
            .unwrap();
        assert_eq!(
            found,
            vec![wanted_path.clone()],
            "filtered before the limit"
        );

        let seen_by_another = store
            .find_project_files_by_path_suffix(projects[1].id, &suffix, 2)
            .await
            .unwrap();
        assert_eq!(seen_by_another, vec![format!("conformance/a0{suffix}")]);

        // Membership is the `CONTAINS` relation: the wanted project contains its
        // file, another project does not.
        assert!(store
            .project_contains_file(wanted.id, &wanted_path)
            .await
            .unwrap());
        assert!(!store
            .project_contains_file(projects[1].id, &wanted_path)
            .await
            .unwrap());

        for p in &projects {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }

    /// Membership is the CONTAINS relation, not the project property, and the
    /// suffix lookup over all projects is ordered by path before its limit (so the
    /// answer is the same on every store). Issue #1189, review of 890609e6.
    pub async fn check_membership_is_the_contains_edge_and_the_suffix_order_is_by_path(
        store: &dyn GraphStore,
    ) {
        let tag = Uuid::new_v4();
        let suffix = format!("/{tag}/src/lib.rs");
        let a = a_project("member-a");
        let b = a_project("member-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let z_path = format!("conformance/z-{tag}{suffix}");
        let a_path = format!("conformance/a-{tag}{suffix}");
        store
            .upsert_file(&a_file(&z_path, Some(a.id), "h"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&a_path, Some(b.id), "h"))
            .await
            .unwrap();

        // Each file is contained by the project it was written with, and by no other.
        assert!(store.project_contains_file(a.id, &z_path).await.unwrap());
        assert!(!store.project_contains_file(b.id, &z_path).await.unwrap());
        assert!(store.project_contains_file(b.id, &a_path).await.unwrap());
        assert!(!store.project_contains_file(a.id, &a_path).await.unwrap());

        // Over all projects, the first page is the first paths in path order, not
        // whichever the store happens to return first.
        let first = store.find_files_by_path_suffix(&suffix, 1).await.unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].0, a_path, "ordered by path before the limit");

        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 7. Sorting of a filtered list.
    // ------------------------------------------------------------------

    /// `list_plans_filtered`: the default order is `created_at DESC`, an unknown
    /// `sort_by` falls back to it, `priority`/`title` sort both ways, and paging
    /// one by one across a tie yields every row exactly once.
    pub async fn check_sorting(store: &dyn GraphStore) {
        let p = a_project("sorting");
        store.create_project(&p).await.unwrap();
        let a = a_plan(p.id, "b", 1, at(0));
        let b = a_plan(p.id, "a", 3, at(1));
        let c = a_plan(p.id, "c", 2, at(2));
        let d = a_plan(p.id, "d", 3, at(3));
        for plan in [&a, &b, &c, &d] {
            store.create_plan(plan).await.unwrap();
        }
        let list = |sort_by: Option<&'static str>,
                    order: &'static str,
                    limit: usize,
                    offset: usize| async move {
            let (plans, total) = store
                .list_plans_filtered(
                    Some(p.id),
                    None,
                    None,
                    None,
                    None,
                    None,
                    limit,
                    offset,
                    sort_by,
                    order,
                )
                .await
                .unwrap();
            assert_eq!(total, 4, "the total ignores sorting and paging");
            ids(&plans, |x| x.id)
        };

        assert_eq!(
            list(None, "desc", 10, 0).await,
            vec![d.id, c.id, b.id, a.id],
            "default: created_at DESC"
        );
        assert_eq!(
            list(None, "asc", 10, 0).await,
            vec![a.id, b.id, c.id, d.id],
            "created_at ASC"
        );
        assert_eq!(
            list(Some("no_such_field"), "desc", 10, 0).await,
            vec![d.id, c.id, b.id, a.id],
            "unknown sort_by: default order"
        );
        assert_eq!(
            list(Some("title"), "asc", 10, 0).await,
            vec![b.id, a.id, c.id, d.id]
        );
        assert_eq!(
            list(Some("title"), "desc", 10, 0).await,
            vec![d.id, c.id, a.id, b.id]
        );

        let asc = list(Some("priority"), "asc", 10, 0).await;
        assert_eq!(&asc[..2], &[a.id, c.id], "priority ASC: 1, 2, then the tie");
        assert_eq!(
            asc[2..].iter().copied().collect::<HashSet<_>>(),
            HashSet::from([b.id, d.id])
        );
        let desc = list(Some("priority"), "desc", 10, 0).await;
        assert_eq!(
            desc[..2].iter().copied().collect::<HashSet<_>>(),
            HashSet::from([b.id, d.id])
        );
        assert_eq!(
            &desc[2..],
            &[c.id, a.id],
            "priority DESC: the tie, then 2, 1"
        );

        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The tie-break: sorted by `priority` with two plans at the same priority,
    /// paging one row at a time yields every plan exactly once. That needs a
    /// deterministic secondary key; without one, SKIP/LIMIT across the tie can
    /// repeat a row and skip another (Neo4j today: see `EXPECTED_DIVERGENCES`).
    pub async fn check_sorting_tie_break_paging(store: &dyn GraphStore) {
        let p = a_project("tie-break");
        store.create_project(&p).await.unwrap();
        let plans = [
            a_plan(p.id, "b", 1, at(0)),
            a_plan(p.id, "a", 3, at(1)),
            a_plan(p.id, "c", 2, at(2)),
            a_plan(p.id, "d", 3, at(3)),
        ];
        for plan in &plans {
            store.create_plan(plan).await.unwrap();
        }
        let mut paged = Vec::new();
        for offset in 0..plans.len() {
            let (page, total) = store
                .list_plans_filtered(
                    Some(p.id),
                    None,
                    None,
                    None,
                    None,
                    None,
                    1,
                    offset,
                    Some("priority"),
                    "asc",
                )
                .await
                .unwrap();
            assert_eq!(total, plans.len());
            paged.extend(ids(&page, |x| x.id));
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(paged.len(), plans.len());
        assert_eq!(
            paged.iter().copied().collect::<HashSet<_>>(),
            id_set(&plans, |x| x.id),
            "paging one by one across the tie sees every plan once: {paged:?}"
        );
    }

    // ------------------------------------------------------------------
    // 8. Pagination.
    // ------------------------------------------------------------------

    /// `list_notes`: the total never depends on `limit`/`offset`, consecutive pages
    /// partition the set in the default `created_at DESC` order, an offset past
    /// the end (or a zero limit) is an empty page with the same total.
    pub async fn check_pagination(store: &dyn GraphStore) {
        let p = a_project("pagination");
        store.create_project(&p).await.unwrap();
        let mut notes = Vec::new();
        for i in 0..5 {
            let mut n = a_note(Some(p.id), &format!("page note {i}"));
            n.created_at = at(i);
            store.create_note(&n).await.unwrap();
            notes.push(n);
        }
        let newest_first: Vec<Uuid> = notes.iter().rev().map(|n| n.id).collect();
        let page = |limit: i64, offset: i64| async move {
            let filters = NoteFilters {
                limit: Some(limit),
                offset: Some(offset),
                ..Default::default()
            };
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(
                total, 5,
                "the total is independent of limit {limit} / offset {offset}"
            );
            ids(&page, |n| n.id)
        };

        assert_eq!(page(100, 0).await, newest_first);
        assert_eq!(page(2, 0).await, newest_first[0..2]);
        assert_eq!(page(2, 2).await, newest_first[2..4]);
        assert_eq!(
            page(2, 4).await,
            newest_first[4..5],
            "the last page is short"
        );
        assert!(page(2, 5).await.is_empty(), "offset at the end");
        assert!(page(2, 50).await.is_empty(), "offset past the end");
        assert!(page(0, 0).await.is_empty(), "a zero limit is an empty page");

        for n in &notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 9. Note filters.
    // ------------------------------------------------------------------

    /// `list_notes` filters: the content search ignores case (Unicode included)
    /// and a blank search is no filter; tags are exact and combine with AND; the
    /// staleness bounds are inclusive; filters combine.
    pub async fn check_note_filters(store: &dyn GraphStore) {
        let p = a_project("filters");
        store.create_project(&p).await.unwrap();
        let mut n1 = a_note(Some(p.id), "Déjà vu in the PARSER");
        n1.tags = vec!["rust".into(), "parser".into()];
        n1.staleness_score = 0.2;
        let mut n2 = a_note(Some(p.id), "nothing to see");
        n2.tags = vec!["rust".into()];
        n2.staleness_score = 0.5;
        let mut n3 = a_note(Some(p.id), "déjà vu again");
        n3.tags = vec!["parser".into(), "go".into()];
        n3.staleness_score = 0.8;
        let mut n4 = a_note(Some(p.id), "Unicode: naïve café");
        n4.staleness_score = 1.0;
        for n in [&n1, &n2, &n3, &n4] {
            store.create_note(n).await.unwrap();
        }
        let found = |filters: NoteFilters| async move {
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(page.len(), total, "no paging here");
            id_set(&page, |n| n.id)
        };
        let search = |s: &str| NoteFilters {
            search: Some(s.to_string()),
            ..Default::default()
        };
        let tags = |t: &[&str]| NoteFilters {
            tags: Some(t.iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        let staleness = |min: Option<f64>, max: Option<f64>| NoteFilters {
            min_staleness: min,
            max_staleness: max,
            ..Default::default()
        };

        assert_eq!(
            found(search("parser")).await,
            HashSet::from([n1.id]),
            "case-insensitive on the content"
        );
        assert_eq!(
            found(search("DÉJÀ")).await,
            HashSet::from([n1.id, n3.id]),
            "case-insensitive beyond ASCII"
        );
        assert_eq!(found(search("naïve")).await, HashSet::from([n4.id]));
        assert_eq!(
            found(search("   ")).await,
            HashSet::from([n1.id, n2.id, n3.id, n4.id]),
            "a blank search is no filter"
        );
        assert_eq!(found(search("absent")).await, HashSet::new());

        assert_eq!(found(tags(&["rust"])).await, HashSet::from([n1.id, n2.id]));
        assert_eq!(
            found(tags(&["rust", "parser"])).await,
            HashSet::from([n1.id]),
            "tags combine with AND"
        );
        assert_eq!(
            found(tags(&["Rust"])).await,
            HashSet::new(),
            "tags are exact"
        );
        assert_eq!(
            found(tags(&[])).await,
            HashSet::from([n1.id, n2.id, n3.id, n4.id]),
            "no tag is no filter"
        );

        assert_eq!(
            found(staleness(Some(0.5), None)).await,
            HashSet::from([n2.id, n3.id, n4.id]),
            "min is inclusive"
        );
        assert_eq!(
            found(staleness(None, Some(0.5))).await,
            HashSet::from([n1.id, n2.id]),
            "max is inclusive"
        );
        assert_eq!(
            found(staleness(Some(0.5), Some(0.8))).await,
            HashSet::from([n2.id, n3.id])
        );

        let combined = NoteFilters {
            tags: Some(vec!["parser".into()]),
            search: Some("déjà".into()),
            max_staleness: Some(0.5),
            ..Default::default()
        };
        assert_eq!(
            found(combined).await,
            HashSet::from([n1.id]),
            "filters combine"
        );

        for n in [&n1, &n2, &n3, &n4] {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 10. NULL versus the empty string, and timestamps, through a roundtrip.
    // ------------------------------------------------------------------

    /// What the reference store gives back for an absent value against an empty
    /// one: a project's `description` reads `Some("")` for both; a task's `title`
    /// reads `None` for both; a task's `assigned_to` reads `None` when never set
    /// and `Some("")` once set to `""`; a note's `last_confirmed_at` defaults to
    /// `created_at` and its `last_confirmed_by` to `""`. Timestamps roundtrip to
    /// the nanosecond, whether stored as a datetime or as text.
    pub async fn check_null_vs_empty_and_timestamp_roundtrip(store: &dyn GraphStore) {
        let created =
            Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap() + Duration::nanoseconds(678_901_234);

        let mut p = a_project("null");
        p.created_at = created;
        store.create_project(&p).await.unwrap();
        let read = store.get_project(p.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "project.created_at roundtrips exactly"
        );
        assert_eq!(
            read.description,
            Some(String::new()),
            "an absent description reads as empty"
        );
        store
            .update_project(p.id, None, Some(Some("described".into())), None, None)
            .await
            .unwrap();
        assert_eq!(
            store
                .get_project(p.id)
                .await
                .unwrap()
                .unwrap()
                .description
                .as_deref(),
            Some("described")
        );
        store
            .update_project(p.id, None, Some(None), None, None)
            .await
            .unwrap();
        assert_eq!(
            store.get_project(p.id).await.unwrap().unwrap().description,
            Some(String::new()),
            "clearing the description reads as empty again"
        );
        let mut empty = a_project("empty");
        empty.description = Some(String::new());
        store.create_project(&empty).await.unwrap();
        assert_eq!(
            store
                .get_project(empty.id)
                .await
                .unwrap()
                .unwrap()
                .description,
            Some(String::new())
        );

        let plan = a_plan(p.id, "null plan", 1, created);
        store.create_plan(&plan).await.unwrap();
        assert_eq!(
            store.get_plan(plan.id).await.unwrap().unwrap().created_at,
            created
        );
        let mut untitled = a_task(None);
        untitled.created_at = created;
        let blank = a_task(Some(""));
        let titled = a_task(Some("titled"));
        for t in [&untitled, &blank, &titled] {
            store.create_task(plan.id, t).await.unwrap();
        }
        let read = store.get_task(untitled.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "task.created_at roundtrips exactly"
        );
        assert_eq!(read.title, None);
        assert_eq!(read.assigned_to, None, "never set: absent");
        assert_eq!(
            store.get_task(blank.id).await.unwrap().unwrap().title,
            None,
            "an empty title reads as absent"
        );
        assert_eq!(
            store
                .get_task(titled.id)
                .await
                .unwrap()
                .unwrap()
                .title
                .as_deref(),
            Some("titled")
        );
        store
            .update_task(
                titled.id,
                &UpdateTaskRequest {
                    title: Some(String::new()),
                    assigned_to: Some(String::new()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let read = store.get_task(titled.id).await.unwrap().unwrap();
        assert_eq!(read.title, None, "a title cleared to \"\" reads as absent");
        assert_eq!(
            read.assigned_to,
            Some(String::new()),
            "an assignee set to \"\" reads as empty"
        );

        let mut note = a_note(Some(p.id), "timestamps");
        note.created_at = created;
        note.last_confirmed_at = None;
        note.last_confirmed_by = None;
        store.create_note(&note).await.unwrap();
        let read = store.get_note(note.id).await.unwrap().unwrap();
        assert_eq!(
            read.created_at, created,
            "note.created_at roundtrips exactly"
        );
        assert_eq!(
            read.last_confirmed_at,
            Some(created),
            "an absent confirmation defaults to the creation"
        );
        assert_eq!(
            read.last_confirmed_by,
            Some(String::new()),
            "an absent confirmer reads as empty"
        );

        let proto = Protocol::new(Some(p.id), "null protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();
        let run = a_run(&proto, None, created);
        store.create_protocol_run(&run).await.unwrap();
        let read = store.get_protocol_run(run.id).await.unwrap().unwrap();
        assert_eq!(
            read.started_at, created,
            "run.started_at (stored as text) roundtrips exactly"
        );
        assert_eq!(read.completed_at, None);
        assert_eq!(read.error, None);
        assert_eq!(read.parent_run_id, None);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.unwrap();
        store.delete_project(empty.id, &empty.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 11. One traversal on a small fixed graph.
    // ------------------------------------------------------------------

    /// `get_run_tree` on root → {a, b} with a → a1 → a2 → a3 → a4 → a5: the root
    /// first, then descendants by depth then `started_at`, at most five levels
    /// deep (a5 is left out from the root, included from a); an unknown root is
    /// an empty tree; the direct children are listed and counted.
    pub async fn check_traversal_run_tree(store: &dyn GraphStore) {
        let p = a_project("traversal");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "traversal protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        let root = a_run(&proto, None, at(0));
        let a = a_run(&proto, Some(&root), at(1));
        let b = a_run(&proto, Some(&root), at(2));
        let a1 = a_run(&proto, Some(&a), at(3));
        let a2 = a_run(&proto, Some(&a1), at(4));
        let a3 = a_run(&proto, Some(&a2), at(5));
        let a4 = a_run(&proto, Some(&a3), at(6));
        let a5 = a_run(&proto, Some(&a4), at(7));
        let all = [&root, &a, &b, &a1, &a2, &a3, &a4, &a5];
        for r in all {
            store.create_protocol_run(r).await.unwrap();
        }
        assert_eq!(a5.depth, 6);

        let tree = store.get_run_tree(root.id).await.unwrap();
        assert_eq!(
            ids(&tree, |r| r.id),
            vec![root.id, a.id, b.id, a1.id, a2.id, a3.id, a4.id],
            "root, then by depth and started_at, five levels deep"
        );
        let from_a = store.get_run_tree(a.id).await.unwrap();
        assert_eq!(
            ids(&from_a, |r| r.id),
            vec![a.id, a1.id, a2.id, a3.id, a4.id, a5.id]
        );
        assert!(store.get_run_tree(Uuid::new_v4()).await.unwrap().is_empty());
        let leaf = store.get_run_tree(a5.id).await.unwrap();
        assert_eq!(ids(&leaf, |r| r.id), vec![a5.id], "a leaf is its own tree");

        let children = store.list_child_runs(root.id).await.unwrap();
        assert_eq!(ids(&children, |r| r.id), vec![a.id, b.id]);
        assert_eq!(store.count_child_runs(root.id).await.unwrap(), 2);
        assert_eq!(store.count_child_runs(a4.id).await.unwrap(), 1);
        assert_eq!(store.count_child_runs(b.id).await.unwrap(), 0);

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in all {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    // ------------------------------------------------------------------
    // 12. One vector ranking under a project filter.
    // ------------------------------------------------------------------

    /// Three notes of project A at cosine 1.0, 0.9 and 0.2 from the query, an
    /// identical note in project B and an archived identical note in A:
    /// `vector_search_notes(.., Some(A), ..)` ranks A's three by score, excludes
    /// B's and the archived one, honours `limit`, and `min_similarity` applies to
    /// the score the store returns — Neo4j's cosine index scores `(1 + cos) / 2`,
    /// so the exact match scores 1.0 and cosine 0.2 scores 0.6, above 0.5.
    ///
    /// The query direction is drawn at random for each run: notes of other
    /// runs or suites in a shared database are then near-orthogonal to it
    /// (score ~0.5, below every note here) and cannot enter the ranking.
    pub async fn check_vector_ranking_with_project_filter(store: &dyn GraphStore) {
        let (query, _) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64);
        let (_, u) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64 ^ 0x9e37);
        let u = orthogonalise(&u, &query);
        let mix = |cos: f32| mix(&query, &u, cos);

        let a = a_project("vector-a");
        let b = a_project("vector-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let exact = a_note(Some(a.id), "exact match");
        let close = a_note(Some(a.id), "cosine 0.9");
        let far = a_note(Some(a.id), "cosine 0.2");
        let other = a_note(Some(b.id), "exact match of another project");
        let archived = a_note(Some(a.id), "exact match, archived");
        let notes = [&exact, &close, &far, &other, &archived];
        for n in notes {
            store.create_note(n).await.unwrap();
        }
        store
            .update_note(
                archived.id,
                None,
                None,
                Some(NoteStatus::Archived),
                None,
                None,
            )
            .await
            .unwrap()
            .expect("archived");
        for (n, v) in [
            (&exact, query.clone()),
            (&close, mix(0.9)),
            (&far, mix(0.2)),
            (&other, query.clone()),
            (&archived, query.clone()),
        ] {
            store
                .set_note_embedding(n.id, &v, "conformance")
                .await
                .unwrap();
        }
        let stored_len = store
            .get_note_embedding(close.id)
            .await
            .unwrap()
            .map(|e| e.len());

        // Every query first, the cleanup second, the assertions last: a failed
        // assertion must not leave notes behind in a shared database.
        let query = &query;
        let search = |limit: usize, project: Uuid, min: Option<f64>| async move {
            store
                .vector_search_notes(query, limit, Some(project), None, min)
                .await
                .unwrap()
        };
        let ranked = search(10, a.id, None).await;
        let top2 = search(2, a.id, None).await;
        let above_half = search(10, a.id, Some(0.5)).await;
        let above_nine = search(10, a.id, Some(0.9)).await;
        let of_b = search(10, b.id, None).await;

        for n in notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();

        assert_eq!(stored_len, Some(DIM));
        assert_eq!(
            ids(&ranked, |(n, _)| n.id),
            vec![exact.id, close.id, far.id],
            "A's active notes by descending score, nothing else: {:?}",
            ranked
                .iter()
                .map(|(n, s)| (n.content.clone(), *s))
                .collect::<Vec<_>>()
        );
        let scores: Vec<f64> = ranked.iter().map(|(_, s)| *s).collect();
        assert!(
            scores.windows(2).all(|w| w[0] > w[1]),
            "strictly descending: {scores:?}"
        );
        // Neo4j's index computes in float32 and lands within 1e-2 of the formula
        // (measured 2026-10-20: [1.0, 0.949, 0.608] for cosines 1.0, 0.9, 0.2).
        assert!(
            (scores[0] - 1.0).abs() < 1e-2,
            "the exact match scores 1.0: {scores:?}"
        );
        assert!(
            (scores[1] - 0.95).abs() < 1e-2,
            "cosine 0.9 scores (1 + 0.9) / 2: {scores:?}"
        );
        assert!(
            (scores[2] - 0.6).abs() < 1e-2,
            "cosine 0.2 scores (1 + 0.2) / 2: {scores:?}"
        );
        assert_eq!(ids(&top2, |(n, _)| n.id), vec![exact.id, close.id], "limit");
        assert_eq!(
            ids(&above_half, |(n, _)| n.id),
            vec![exact.id, close.id, far.id],
            "min_similarity 0.5 keeps the score 0.6"
        );
        assert_eq!(
            ids(&above_nine, |(n, _)| n.id),
            vec![exact.id, close.id],
            "min_similarity 0.9 drops it"
        );
        assert_eq!(
            ids(&of_b, |(n, _)| n.id),
            vec![other.id],
            "the filter isolates B"
        );
    }

    /// The project filter must not lose a project's notes to another project's:
    /// with ten notes of project B at cosine 1.0 and two of project A at 0.9 and
    /// 0.8, `vector_search_notes(.., 2, Some(A), ..)` is A's two. (Neo4j today
    /// fetches `3 × limit` index candidates and filters by project afterwards,
    /// so B's ten fill the six candidates and A gets nothing: see
    /// `EXPECTED_DIVERGENCES`.)
    pub async fn check_vector_project_filter_recall(store: &dyn GraphStore) {
        let (query, _) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64);
        let (_, u) = random_orthonormal_pair(Uuid::new_v4().as_u128() as u64 ^ 0x9e37);
        let u = orthogonalise(&u, &query);

        let a = a_project("recall-a");
        let b = a_project("recall-b");
        store.create_project(&a).await.unwrap();
        store.create_project(&b).await.unwrap();
        let a1 = a_note(Some(a.id), "A, cosine 0.9");
        let a2 = a_note(Some(a.id), "A, cosine 0.8");
        let crowd: Vec<Note> = (0..10)
            .map(|i| a_note(Some(b.id), &format!("B, exact match {i}")))
            .collect();
        for n in [&a1, &a2].into_iter().chain(crowd.iter()) {
            store.create_note(n).await.unwrap();
        }
        store
            .set_note_embedding(a1.id, &mix(&query, &u, 0.9), "conformance")
            .await
            .unwrap();
        store
            .set_note_embedding(a2.id, &mix(&query, &u, 0.8), "conformance")
            .await
            .unwrap();
        for n in &crowd {
            store
                .set_note_embedding(n.id, &query, "conformance")
                .await
                .unwrap();
        }
        let of_a = store
            .vector_search_notes(&query, 2, Some(a.id), None, None)
            .await
            .unwrap();

        for n in [&a1, &a2].into_iter().chain(crowd.iter()) {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(a.id, &a.name).await.unwrap();
        store.delete_project(b.id, &b.name).await.unwrap();

        assert_eq!(
            ids(&of_a, |(n, _)| n.id),
            vec![a1.id, a2.id],
            "A's own notes, whatever B holds near the query"
        );
    }

    const DIM: usize = 768;

    /// Two unit vectors of a pseudo-random dense direction (xorshift, seeded):
    /// one for the query, one to build the other cosines from.
    fn random_orthonormal_pair(seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
        };
        let q = normalise((0..DIM).map(|_| next()).collect());
        let r: Vec<f32> = (0..DIM).map(|_| next()).collect();
        (q.clone(), orthogonalise(&r, &q))
    }

    fn normalise(v: Vec<f32>) -> Vec<f32> {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    }

    /// The unit vector of `v` minus its projection on the unit vector `q`.
    fn orthogonalise(v: &[f32], q: &[f32]) -> Vec<f32> {
        let dot: f32 = v.iter().zip(q).map(|(a, b)| a * b).sum();
        normalise(v.iter().zip(q).map(|(a, b)| a - dot * b).collect())
    }

    /// The unit vector at cosine `cos` from `q`, in the plane of `q` and `u`
    /// (`q` and `u` orthonormal).
    fn mix(q: &[f32], u: &[f32], cos: f32) -> Vec<f32> {
        let sin = (1.0 - cos * cos).sqrt();
        q.iter().zip(u).map(|(a, b)| cos * a + sin * b).collect()
    }

    // ------------------------------------------------------------------
    // 13. Numbers keep their type.
    // ------------------------------------------------------------------

    /// A counter written as an integer reads back as an integer, a decimal as a
    /// decimal, and a total the store counts itself counts what is there.
    ///
    /// Every read of these numbers in the storage layer is typed and falls back
    /// in silence when the property does not come back as the expected type:
    /// `get::<i64>("activation_count").unwrap_or(0)` answers 0 for a counter,
    /// `get("staleness_score").unwrap_or(0.0)` answers 0.0 for a decimal,
    /// `get("energy").unwrap_or(1.0)` answers 1.0, `get::<i64>("total_steps")
    /// .unwrap_or(0)` answers 0 for a total, and `get::<i64>("priority").ok()`
    /// quietly drops an integer it could not read. None of that raises an error,
    /// so a number that changed type is visible here or nowhere.
    pub async fn check_numeric_typing_preserved(store: &dyn GraphStore) {
        let p = a_project("numbers");
        store.create_project(&p).await.unwrap();

        let mut note = a_note(Some(p.id), "a counted note");
        note.activation_count = 7; // an integer counter
        note.staleness_score = 0.375; // a decimal, exactly representable
        note.energy = 0.625; // another one, with a fallback of its own (1.0)
        store.create_note(&note).await.unwrap();

        let plan = a_plan(p.id, "numbers plan", 7, at(0));
        store.create_plan(&plan).await.unwrap();
        let mut task = a_task(Some("counted"));
        task.priority = Some(7);
        task.estimated_minutes = Some(45);
        store.create_task(plan.id, &task).await.unwrap();
        // Three steps, two of them completed: totals the store computes itself.
        for order in 0..3 {
            let step = StepNode {
                id: Uuid::new_v4(),
                order,
                description: format!("step {order}"),
                status: if order < 2 {
                    StepStatus::Completed
                } else {
                    StepStatus::Pending
                },
                verification: None,
                created_at: at(i64::from(order)),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            };
            store.create_step(task.id, &step).await.unwrap();
        }

        // Every read first, the cleanup second, the assertions last: a failed
        // assertion must not leave rows behind in a shared database.
        let read_note = store
            .get_note(note.id)
            .await
            .unwrap()
            .expect("the note exists");
        let read_task = store
            .get_task(task.id)
            .await
            .unwrap()
            .expect("the task exists");
        let counted = store
            .get_task_enrichment_counts(&[task.id.to_string()])
            .await
            .unwrap();
        let progress = store.get_task_step_progress(task.id).await.unwrap();

        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            read_note.activation_count, 7,
            "an integer counter stays an integer: written 7, read {} — a counter \
             stored as a float reads back through \
             get::<i64>(\"activation_count\").unwrap_or(0) as 0, with no error",
            read_note.activation_count
        );
        assert_eq!(
            read_note.staleness_score, 0.375,
            "a decimal stays a decimal: written 0.375, read {} — a score stored \
             as an integer reads back through unwrap_or(0.0) as 0.0",
            read_note.staleness_score
        );
        assert_eq!(
            read_note.energy, 0.625,
            "and so does the second decimal of the same note: written 0.625, \
             read {} (its fallback is 1.0, a wrong value that is not even zero)",
            read_note.energy
        );
        let counts = counted
            .get(&task.id.to_string())
            .expect("the counted task is in the map");
        assert_eq!(
            (counts.step_count, counts.completed_step_count),
            (3, 2),
            "a total the store counts is 3 steps and 2 completed, read {} and {} \
             — a count read through get::<i64>(\"total_steps\").unwrap_or(0) \
             silently answers 0 when its type is not an integer",
            counts.step_count,
            counts.completed_step_count
        );
        assert_eq!(
            progress,
            (2, 3),
            "the (completed, total) pair of the same steps is (2, 3), read {progress:?}"
        );
        assert_eq!(
            (read_task.priority, read_task.estimated_minutes),
            (Some(7), Some(45)),
            "integers read back as integers: read ({:?}, {:?}) — an integer \
             stored as a float is dropped by get::<i64>(..).ok(), without an error",
            read_task.priority,
            read_task.estimated_minutes
        );
    }

    // ------------------------------------------------------------------
    // 14. Timestamps: the instant, its rank, and a deadline.
    // ------------------------------------------------------------------

    /// What the graph of a plan says of each task: its notes and the decisions taken in it, as
    /// well as its steps. A task with none counts zero, an unknown id has no entry.
    pub async fn check_task_enrichment_counts_notes_and_decisions(store: &dyn GraphStore) {
        let p = a_project("task-enrichment");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "counted", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        let (busy, bare) = (a_task(Some("busy")), a_task(Some("bare")));
        for task in [&busy, &bare] {
            store.create_task(plan.id, task).await.unwrap();
        }
        for description in ["conformance: first of the task", "conformance: second"] {
            let decision = a_decision_with(description);
            store.create_decision(busy.id, &decision).await.unwrap();
        }
        let note = a_note(Some(p.id), "conformance: linked to the task");
        store.create_note(&note).await.unwrap();
        store
            .link_note_to_entity(note.id, &EntityType::Task, &busy.id.to_string(), None, None)
            .await
            .unwrap();

        let ids = [busy.id, bare.id, Uuid::new_v4()].map(|id| id.to_string());
        let counts = store.get_task_enrichment_counts(&ids).await.unwrap();
        let data = store.get_task_enrichment_data(&ids).await.unwrap();
        assert!(store.delete_note(note.id).await.unwrap());
        store.delete_project(p.id, &p.name).await.unwrap();

        let read = |id: &String| counts.get(id).map(|c| (c.note_count, c.decision_count));
        assert_eq!(ids.each_ref().map(read), [Some((1, 2)), Some((0, 0)), None]);
        let whole = &data[&ids[0]].counts;
        assert_eq!((whole.note_count, whole.decision_count), (1, 2));
    }

    /// A run's `started_at` is written as RFC 3339 text: it must read back as the
    /// instant it was, to the nanosecond; three encodings of one second must rank
    /// chronologically, which is not what the characters of a text sort say; and a
    /// deadline computed by adding a duration to a stored instant must fall
    /// between the stored instants that sit 250 ms on either side of it.
    ///
    /// The values are chosen so that a truncation to the whole second, a shift of
    /// the offset, or a comparison of two different RFC 3339 encodings moves one
    /// of them across the deadline. The trait only accepts instants, so the
    /// offset is always the one the store writes; the axis that varies here is
    /// the precision of the encoding.
    pub async fn check_datetime_roundtrip_and_arithmetic(store: &dyn GraphStore) {
        let p = a_project("datetime");
        store.create_project(&p).await.unwrap();
        let proto = Protocol::new(Some(p.id), "datetime protocol", Uuid::new_v4());
        store.upsert_protocol(&proto).await.unwrap();

        // One second, three encodings: no fraction, milliseconds, nanoseconds.
        let second = Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();
        let root = a_run(&proto, None, second - Duration::hours(1));
        let bare = a_run(&proto, Some(&root), second);
        let millis = a_run(&proto, Some(&root), second + Duration::milliseconds(400));
        let nanos = a_run(
            &proto,
            Some(&root),
            second + Duration::milliseconds(900) + Duration::nanoseconds(999),
        );
        // A deadline computed from `bare` by adding a duration, straddled by
        // 250 ms on both sides.
        let deadline = second + Duration::seconds(30);
        let just_before = a_run(&proto, Some(&root), deadline - Duration::milliseconds(250));
        let just_after = a_run(&proto, Some(&root), deadline + Duration::milliseconds(250));
        let runs = [&root, &bare, &millis, &nanos, &just_before, &just_after];
        for r in runs {
            store.create_protocol_run(r).await.unwrap();
        }

        let read = |id: Uuid| async move {
            store
                .get_protocol_run(id)
                .await
                .unwrap()
                .expect("the run was created")
        };
        let stored_bare = read(bare.id).await;
        let stored_millis = read(millis.id).await;
        let stored_nanos = read(nanos.id).await;
        let stored_before = read(just_before.id).await;
        let stored_after = read(just_after.id).await;
        let newest_first = store
            .list_protocol_runs(proto.id, None, 10, 0)
            .await
            .unwrap()
            .0;
        let by_depth = store.get_run_tree(root.id).await.unwrap();

        assert!(store.delete_protocol(proto.id).await.unwrap());
        for r in runs {
            store.delete_protocol_run(r.id).await.unwrap();
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        assert_eq!(
            stored_bare.started_at, second,
            "a run whose instant falls on a whole second reads back as that \
             second, not as the moment of the read: {}",
            stored_bare.started_at
        );
        assert_eq!(
            stored_millis.started_at,
            second + Duration::milliseconds(400),
            "a millisecond fraction survives the text form: {}",
            stored_millis.started_at
        );
        assert_eq!(
            stored_nanos.started_at,
            second + Duration::milliseconds(900) + Duration::nanoseconds(999),
            "and so does a nanosecond one: {} — a store that keeps the second \
             alone makes these three runs one and the same instant",
            stored_nanos.started_at
        );
        assert_eq!(
            ids(&by_depth, |r| r.id),
            vec![
                root.id,
                bare.id,
                millis.id,
                nanos.id,
                just_before.id,
                just_after.id
            ],
            "the run tree ranks by the instant: in RFC 3339 text, \
             \"...03:04:05+00:00\" precedes \"...03:04:05.400+00:00\" only because \
             '+' sorts before '.', and a text sort of two encodings is a guess"
        );
        assert_eq!(
            ids(&newest_first, |r| r.id),
            vec![
                just_after.id,
                just_before.id,
                nanos.id,
                millis.id,
                bare.id,
                root.id
            ],
            "the listing is newest first by the instant, every instant distinct"
        );
        let from_store = stored_bare.started_at + Duration::seconds(30);
        assert!(
            stored_before.started_at < from_store,
            "a stored instant 250 ms before the deadline computed from a stored \
             instant is before it: {} vs {from_store}",
            stored_before.started_at
        );
        assert!(
            stored_after.started_at > from_store,
            "and the one 250 ms after is after it: {} vs {from_store}",
            stored_after.started_at
        );
        assert_eq!(
            stored_after.started_at - stored_before.started_at,
            Duration::milliseconds(500),
            "the two straddlers are exactly 500 ms apart"
        );
    }

    // ------------------------------------------------------------------
    // 15. Paging is deterministic across a tie.
    // ------------------------------------------------------------------

    /// Seven notes on three written instants, so the default `created_at DESC`
    /// key has ties (three at t, two at t + 1 s, two at t + 2 s): three walks of
    /// the same pages, and the whole list asked for at once, must agree on every
    /// boundary — each note seen once, none skipped. The instants are given
    /// explicitly and never come from `now()`, so the tie is the same tie on
    /// every run of the suite.
    pub async fn check_ordering_is_deterministic_across_pages(store: &dyn GraphStore) {
        let p = a_project("paging-ties");
        store.create_project(&p).await.unwrap();
        let t = Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();
        let mut notes = Vec::new();
        for (i, seconds) in [0i64, 0, 0, 1, 1, 2, 2].into_iter().enumerate() {
            let mut n = a_note(Some(p.id), &format!("tied note {i}"));
            n.created_at = t + Duration::seconds(seconds);
            store.create_note(&n).await.unwrap();
            notes.push(n);
        }
        let total_expected = notes.len();
        let page = |limit: i64, offset: i64| async move {
            let filters = NoteFilters {
                limit: Some(limit),
                offset: Some(offset),
                ..Default::default()
            };
            let (page, total) = store.list_notes(Some(p.id), None, &filters).await.unwrap();
            assert_eq!(total, total_expected, "the total ignores paging");
            ids(&page, |n| n.id)
        };

        let mut walks: Vec<Vec<Uuid>> = Vec::new();
        for _pass in 0..3 {
            let mut walk: Vec<Uuid> = Vec::new();
            let mut offset = 0;
            loop {
                let batch = page(2, offset).await;
                if batch.is_empty() {
                    break;
                }
                walk.extend(batch);
                offset += 2;
            }
            walks.push(walk);
        }
        let whole = page(total_expected as i64, 0).await;

        for n in &notes {
            assert!(store.delete_note(n.id).await.unwrap());
        }
        store.delete_project(p.id, &p.name).await.unwrap();

        let all: HashSet<Uuid> = notes.iter().map(|n| n.id).collect();
        assert_eq!(
            walks[0].len(),
            total_expected,
            "a walk of pages of 2 sees every note once: {:?}",
            walks[0]
        );
        assert_eq!(
            walks[0].iter().copied().collect::<HashSet<_>>(),
            all,
            "no note is skipped or seen twice across the pages: {:?}",
            walks[0]
        );
        for (pass, walk) in walks.iter().enumerate().skip(1) {
            assert_eq!(
                walk, &walks[0],
                "pass {pass} draws its page boundaries elsewhere than the first \
                 walk, so a tie is broken differently on each query: {walk:?} vs {:?}",
                walks[0]
            );
        }
        assert_eq!(
            &whole, &walks[0],
            "the pages follow the order the whole list gives, page after page: \
             whole {whole:?} vs paged {:?}",
            walks[0]
        );
    }

    // ------------------------------------------------------------------
    // Epistemic: consultations (RFC 2026-12 « agents d'espace », §3.4).
    // Nodes of the epistemic layer and ConsultRun have no delete in the
    // trait: they are left behind, on fresh ids, like alerts.
    // ------------------------------------------------------------------

    use project_orchestrator::epistemic::model::{
        CitedNode, ConsultBudget, ConsultOutcome, ConsultRun, ConsultRunUpdate, ConsultScope,
        ConsultStatus, ScopeEntities, VoiceSpend,
    };
    use project_orchestrator::epistemic::{
        Deduction, EpistemicStatus, Ingestion, Observation, Source, SourceKind, Standing,
        TemporalFrame,
    };
    use project_orchestrator::neo4j::models::{
        ChatSessionNode, FunctionNode, PersonaNode, Visibility, WorkspaceNode,
    };
    use project_orchestrator::notes::EntityType;

    pub fn a_chat_session() -> ChatSessionNode {
        let now = Utc::now();
        serde_json::from_value(serde_json::json!({
            "id": Uuid::new_v4(),
            "cli_session_id": null,
            "project_slug": null,
            "cwd": "/tmp/conformance",
            "title": "conformance consult",
            "model": "conformance-model",
            "created_at": now,
            "updated_at": now,
        }))
        .expect("a minimal chat session")
    }

    pub fn a_persona(project_id: Option<Uuid>, label: &str) -> PersonaNode {
        let id = Uuid::new_v4();
        serde_json::from_value(serde_json::json!({
            "id": id,
            "project_id": project_id,
            "name": format!("conformance-{label}-{id}"),
            "status": "active",
            "energy": 0.5,
            "success_rate": 0.5,
            "activation_count": 0,
            "created_at": Utc::now(),
        }))
        .expect("a minimal persona")
    }

    pub fn a_workspace(label: &str) -> WorkspaceNode {
        let id = Uuid::new_v4();
        WorkspaceNode {
            id,
            name: format!("conformance {label} {id}"),
            slug: format!("conformance-{label}-{id}"),
            description: None,
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        }
    }

    pub fn a_function(file_path: &str, name: &str) -> FunctionNode {
        FunctionNode {
            name: name.to_string(),
            visibility: Visibility::Public,
            params: vec![],
            return_type: None,
            generics: vec![],
            is_async: false,
            is_unsafe: false,
            complexity: 1,
            file_path: file_path.to_string(),
            line_start: 1,
            line_end: 2,
            docstring: None,
            owner: None,
        }
    }

    pub fn a_consult_run(scope: ConsultScope, parent: Uuid) -> ConsultRun {
        ConsultRun {
            id: Uuid::new_v4(),
            question: "où vit la politique de permissions ?".to_string(),
            scope,
            scope_reason: "question sans fichier : repli au projet".to_string(),
            status: ConsultStatus::Launched,
            budget: ConsultBudget {
                max_voices: 1,
                max_tokens_per_voice: Some(20_000),
                max_duration_secs: Some(120),
            },
            spent: vec![],
            digest: None,
            motivated_by: parent,
            created_at: at(0),
            completed_at: None,
        }
    }

    fn a_frame() -> TemporalFrame {
        TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: at(1),
            requested_at: None,
        }
    }

    /// An observation drawn from a cited graph node: source, ingestion, observation.
    async fn observe_node(
        store: &dyn GraphStore,
        entity_type: &str,
        entity_id: &str,
        content_hash: &str,
    ) -> Observation {
        let source = Source {
            id: Uuid::new_v4(),
            kind: SourceKind::GraphNode {
                entity_type: entity_type.to_string(),
                entity_id: entity_id.to_string(),
            },
            url: None,
            sha256: content_hash.to_string(),
            retrieved_at: at(1),
            motivated_by: None,
        };
        store.create_epistemic_source(&source).await.unwrap();
        let ingestion = Ingestion::new(&source, "consult:conformance", at(1));
        store.create_ingestion(&ingestion).await.unwrap();
        let observation = Observation::new(
            &ingestion,
            format!("{entity_type} {entity_id} tel que lu"),
            EpistemicStatus::Relu,
            a_frame(),
        )
        .unwrap();
        store.create_observation(&observation).await.unwrap();
        observation
    }

    /// A run is created against its parent session and its scope, refused
    /// without either, converges on a retry, records its tree and voices, and
    /// never leaves a final status.
    pub async fn check_consult_run_lifecycle(store: &dyn GraphStore) {
        let project = a_project("consult");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let tree = project_orchestrator::reasoning::ReasoningTree::new(
            "conformance consult",
            Some(project.id),
        );
        store
            .persist_reasoning_tree(&tree, None, None)
            .await
            .unwrap();

        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        let orphan = a_consult_run(ConsultScope::Project(project.id), Uuid::new_v4());
        assert!(
            store.create_consult_run(&orphan).await.is_err(),
            "a run without its parent session is refused"
        );
        let nowhere = a_consult_run(ConsultScope::Persona(Uuid::new_v4()), parent.id);
        assert!(
            store.create_consult_run(&nowhere).await.is_err(),
            "a run on an absent scope is refused"
        );
        assert!(store.get_consult_trace(orphan.id).await.unwrap().is_none());
        assert!(store.get_consult_trace(nowhere.id).await.unwrap().is_none());

        store.create_consult_run(&run).await.unwrap();
        let mut replay = run.clone();
        replay.question = "réécrite".to_string();
        store.create_consult_run(&replay).await.unwrap();

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.run, run, "a retry writes nothing over the run");
        assert_eq!(trace.parent_session, Some(parent.id), "MOTIVATED_BY");
        assert_eq!(
            trace.consulted,
            Some(ConsultScope::Project(project.id)),
            "CONSULTED"
        );
        assert_eq!(trace.activated_tree, None);
        assert!(trace.voices.is_empty());
        assert!(trace.deductions.is_empty());

        // Nothing is linked to what is not there, and nothing is written.
        let bad_tree = ConsultRunUpdate {
            status: Some(ConsultStatus::Deliberating),
            activated_tree: Some(Uuid::new_v4()),
            ..Default::default()
        };
        assert!(store.update_consult_run(run.id, &bad_tree).await.is_err());
        let bad_voice = ConsultRunUpdate {
            status: Some(ConsultStatus::Deliberating),
            add_voices: vec![Uuid::new_v4()],
            ..Default::default()
        };
        assert!(store.update_consult_run(run.id, &bad_voice).await.is_err());
        let unchanged = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(unchanged.run.status, ConsultStatus::Launched);
        assert!(unchanged.voices.is_empty());
        assert!(store
            .update_consult_run(Uuid::new_v4(), &ConsultRunUpdate::default())
            .await
            .is_err());

        let deliberating = store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    status: Some(ConsultStatus::Deliberating),
                    activated_tree: Some(tree.id),
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(deliberating.status, ConsultStatus::Deliberating);
        assert_eq!(deliberating.completed_at, None);
        // Adding the same voice twice keeps one edge.
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let spent = vec![VoiceSpend {
            session_id: voice.id,
            provider: "anthropic".to_string(),
            model: "conformance-model".to_string(),
            input_tokens: 1_234,
            output_tokens: 567,
            cost_usd: 0.0125,
        }];
        let digest = serde_json::json!({"conclusion": "dans policy.rs", "claims": []});
        let completed = store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    status: Some(ConsultStatus::Completed),
                    spent: Some(spent.clone()),
                    digest: Some(digest.clone()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(completed.status, ConsultStatus::Completed);
        assert!(
            completed.completed_at.is_some(),
            "a final status is stamped"
        );

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.run, completed);
        assert_eq!(trace.run.spent, spent);
        assert_eq!(trace.run.digest, Some(digest));
        assert_eq!(trace.run.question, run.question);
        assert_eq!(trace.run.budget, run.budget);
        assert_eq!(trace.activated_tree, Some(tree.id), "ACTIVATED");
        assert_eq!(trace.voices, vec![voice.id], "VOICED_BY");

        assert!(
            store
                .update_consult_run(
                    run.id,
                    &ConsultRunUpdate {
                        status: Some(ConsultStatus::Failed),
                        ..Default::default()
                    },
                )
                .await
                .is_err(),
            "a final status is never left"
        );
        assert_eq!(
            store
                .get_consult_trace(run.id)
                .await
                .unwrap()
                .unwrap()
                .run
                .status,
            ConsultStatus::Completed
        );

        // The edges go with the nodes: a deleted parent or voice is no longer read back.
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        let orphaned = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(
            orphaned.parent_session, None,
            "MOTIVATED_BY went with the parent"
        );
        assert!(orphaned.voices.is_empty(), "VOICED_BY went with the voice");
        assert_eq!(
            orphaned.run.motivated_by, parent.id,
            "the run keeps its own record"
        );
        store
            .delete_project(project.id, &project.name)
            .await
            .unwrap();
    }

    /// A spend that is not a finite number is refused before anything is
    /// written: JSON cannot hold it, and the run would no longer read back.
    pub async fn check_consult_run_refuses_non_finite_spend(store: &dyn GraphStore) {
        let project = a_project("consult-finite");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        let spend = |cost: f64| VoiceSpend {
            session_id: parent.id,
            provider: "p".to_string(),
            model: "m".to_string(),
            input_tokens: 1,
            output_tokens: 1,
            cost_usd: cost,
        };

        let mut bad = a_consult_run(ConsultScope::Project(project.id), parent.id);
        bad.spent = vec![spend(f64::NAN)];
        assert!(store.create_consult_run(&bad).await.is_err());
        assert!(store.get_consult_trace(bad.id).await.unwrap().is_none());

        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        for cost in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(store
                .update_consult_run(
                    run.id,
                    &ConsultRunUpdate {
                        status: Some(ConsultStatus::Deliberating),
                        spent: Some(vec![spend(cost)]),
                        ..Default::default()
                    },
                )
                .await
                .is_err());
        }
        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(
            trace.run, run,
            "nothing was written, the run still reads back"
        );

        store.delete_chat_session(parent.id).await.unwrap();
        store
            .delete_project(project.id, &project.name)
            .await
            .unwrap();
    }

    /// A graph node cited by a voice becomes an observation whose source is
    /// that node and its content hash; the trace reads it back.
    pub async fn check_observation_sourced_from_a_graph_node(store: &dyn GraphStore) {
        let project = a_project("consult-node");
        store.create_project(&project).await.unwrap();
        let note = a_note(Some(project.id), "la politique vit dans policy.rs");
        store.create_note(&note).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let cited = observe_node(store, "note", &note.id.to_string(), "sha-of-the-note-v1").await;
        assert_eq!(
            store.epistemic_standing(cited.id).await.unwrap(),
            Standing::Valid
        );
        let claim = Deduction::new(
            "la politique de permissions vit dans policy.rs",
            "consult:anthropic/conformance-model",
            1,
            vec![cited.id],
        )
        .unwrap()
        .produced_by(voice.id);
        store.create_deduction(&claim).await.unwrap();

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        assert_eq!(trace.deductions.len(), 1);
        assert_eq!(
            trace.deductions[0].cited,
            vec![CitedNode {
                observation_id: cited.id,
                entity_type: "note".to_string(),
                entity_id: note.id.to_string(),
                content_hash: "sha-of-the-note-v1".to_string(),
            }]
        );

        store.delete_note(note.id).await.unwrap();
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        store
            .delete_project(project.id, &project.name)
            .await
            .unwrap();
    }

    /// A deduction names the voice that produced it (`PRODUCED_BY`), the trace
    /// finds it through that edge, a deduction without provenance stays valid
    /// and outside the trace, and an absent producer refuses the write.
    pub async fn check_deduction_provenance_produced_by(store: &dyn GraphStore) {
        let project = a_project("consult-provenance");
        store.create_project(&project).await.unwrap();
        let parent = a_chat_session();
        let voice = a_chat_session();
        store.create_chat_session(&parent).await.unwrap();
        store.create_chat_session(&voice).await.unwrap();
        let run = a_consult_run(ConsultScope::Project(project.id), parent.id);
        store.create_consult_run(&run).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![voice.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let premise = observe_node(store, "decision", &Uuid::new_v4().to_string(), "h").await;

        let voiced = Deduction::new("A", "consult:p/m", 2, vec![premise.id])
            .unwrap()
            .produced_by(voice.id);
        store.create_deduction(&voiced).await.unwrap();
        let unvoiced = Deduction::new("B", "sum", 1, vec![premise.id]).unwrap();
        store.create_deduction(&unvoiced).await.unwrap();
        assert_eq!(
            store.epistemic_standing(unvoiced.id).await.unwrap(),
            Standing::Valid,
            "a deduction without provenance stays valid"
        );
        let stray = Deduction::new("C", "consult:p/m", 1, vec![premise.id])
            .unwrap()
            .produced_by(Uuid::new_v4());
        assert!(
            store.create_deduction(&stray).await.is_err(),
            "a deduction produced by an absent session is refused"
        );
        assert!(
            store.epistemic_standing(stray.id).await.is_err(),
            "the refused deduction was not written"
        );

        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        let found: Vec<&Deduction> = trace.deductions.iter().map(|t| &t.deduction).collect();
        assert_eq!(
            found,
            vec![&voiced],
            "the trace holds exactly the deduction PRODUCED_BY its voice"
        );
        assert_eq!(found[0].produced_by, Some(voice.id));

        // Replayed with another voice: the provenance is replaced, not doubled.
        let second = a_chat_session();
        store.create_chat_session(&second).await.unwrap();
        store
            .update_consult_run(
                run.id,
                &ConsultRunUpdate {
                    add_voices: vec![second.id],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let revoiced = voiced.clone().produced_by(second.id);
        store.create_deduction(&revoiced).await.unwrap();
        let trace = store.get_consult_trace(run.id).await.unwrap().unwrap();
        let found: Vec<&Deduction> = trace.deductions.iter().map(|t| &t.deduction).collect();
        assert_eq!(found, vec![&revoiced], "one deduction, one producer");

        store.delete_chat_session(second.id).await.unwrap();
        store.delete_chat_session(parent.id).await.unwrap();
        store.delete_chat_session(voice.id).await.unwrap();
        store
            .delete_project(project.id, &project.name)
            .await
            .unwrap();
    }

    /// Two projects in one workspace, a persona on each, files, a function,
    /// notes and decisions linked to them.
    struct ScopeFixture {
        workspace: WorkspaceNode,
        a: project_orchestrator::neo4j::models::ProjectNode,
        b: project_orchestrator::neo4j::models::ProjectNode,
        persona_a: PersonaNode,
        persona_b: PersonaNode,
        files: Vec<String>,
        /// Notes of A: linked to the file, linked to the function, unlinked.
        notes_a: [Uuid; 3],
        /// The note of B, linked to B's file.
        note_b: Uuid,
        /// Decisions of A: affecting the file, affecting nothing.
        decisions_a: [Uuid; 2],
        /// The decision of B, affecting B's file.
        decision_b: Uuid,
    }

    async fn scope_fixture(store: &dyn GraphStore) -> ScopeFixture {
        let workspace = a_workspace("consult-scope");
        store.create_workspace(&workspace).await.unwrap();
        let a = a_project("consult-scope-a");
        let b = a_project("consult-scope-b");
        for p in [&a, &b] {
            store.create_project(p).await.unwrap();
            store
                .add_project_to_workspace(workspace.id, p.id)
                .await
                .unwrap();
        }
        let root = format!("/conformance/consult/{}", Uuid::new_v4());
        let file_a = format!("{root}/a/policy.rs");
        let file_b = format!("{root}/b/store.rs");
        store
            .upsert_file(&a_file(&file_a, Some(a.id), "ha"))
            .await
            .unwrap();
        store
            .upsert_file(&a_file(&file_b, Some(b.id), "hb"))
            .await
            .unwrap();
        let function = a_function(&file_a, "decide");
        store.upsert_function(&function).await.unwrap();
        let function_id = format!(
            "{}:{}:{}",
            function.file_path, function.name, function.line_start
        );

        let persona_a = a_persona(Some(a.id), "a");
        let persona_b = a_persona(Some(b.id), "b");
        store.create_persona(&persona_a).await.unwrap();
        store.create_persona(&persona_b).await.unwrap();
        store
            .add_persona_file(persona_a.id, &file_a, 0.6)
            .await
            .unwrap();
        store
            .add_persona_function(persona_a.id, &function_id, 0.3)
            .await
            .unwrap();
        store
            .add_persona_file(persona_b.id, &file_b, 0.9)
            .await
            .unwrap();
        store
            .add_persona_file(persona_b.id, &file_a, 0.1)
            .await
            .unwrap();

        let mut notes_a = [Uuid::nil(); 3];
        for (i, slot) in notes_a.iter_mut().enumerate() {
            let note = a_note(Some(a.id), &format!("note {i} de A"));
            store.create_note(&note).await.unwrap();
            *slot = note.id;
        }
        store
            .link_note_to_entity(notes_a[0], &EntityType::File, &file_a, None, None)
            .await
            .unwrap();
        store
            .link_note_to_entity(notes_a[1], &EntityType::Function, &function_id, None, None)
            .await
            .unwrap();
        let note_b = a_note(Some(b.id), "note de B");
        store.create_note(&note_b).await.unwrap();
        store
            .link_note_to_entity(note_b.id, &EntityType::File, &file_b, None, None)
            .await
            .unwrap();

        let mut decisions_a = [Uuid::nil(); 2];
        for (i, slot) in decisions_a.iter_mut().enumerate() {
            let mut d = a_decision_with(&format!("décision {i} de A"));
            d.status = DecisionStatus::Accepted;
            store.create_decision_global(&d, Some(a.id)).await.unwrap();
            *slot = d.id;
        }
        store
            .add_decision_affects(decisions_a[0], "file", &file_a, None)
            .await
            .unwrap();
        // Accepted, not the Deprecated that two checks list database-wide:
        // these decisions come and go while those checks read.
        let mut decision_b = a_decision_with("décision de B");
        decision_b.status = DecisionStatus::Accepted;
        store
            .create_decision_global(&decision_b, Some(b.id))
            .await
            .unwrap();
        store
            .add_decision_affects(decision_b.id, "file", &file_b, None)
            .await
            .unwrap();

        ScopeFixture {
            workspace,
            a,
            b,
            persona_a,
            persona_b,
            files: vec![file_a, file_b],
            notes_a,
            note_b: note_b.id,
            decisions_a,
            decision_b: decision_b.id,
        }
    }

    async fn drop_scope_fixture(store: &dyn GraphStore, f: ScopeFixture) {
        for id in f.notes_a.iter().chain([&f.note_b]) {
            store.delete_note(*id).await.unwrap();
        }
        for id in f.decisions_a.iter().chain([&f.decision_b]) {
            store.delete_decision(*id).await.unwrap();
        }
        store.delete_persona(f.persona_a.id).await.unwrap();
        store.delete_persona(f.persona_b.id).await.unwrap();
        for path in &f.files {
            store.delete_file(path).await.unwrap();
        }
        store.delete_project(f.a.id, &f.a.name).await.unwrap();
        store.delete_project(f.b.id, &f.b.name).await.unwrap();
        store.delete_workspace(f.workspace.id).await.unwrap();
    }

    fn sorted<const N: usize>(ids: [Uuid; N]) -> Vec<Uuid> {
        let mut v = ids.to_vec();
        v.sort();
        v
    }

    /// Persona: what is linked to what it knows, at distance ≤ 1. Project:
    /// its notes and decisions. An excluded project yields nothing.
    pub async fn check_scope_entities_persona_and_project(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let persona = store
            .scope_entities(&ConsultScope::Persona(f.persona_a.id), &[])
            .await
            .unwrap();
        assert_eq!(
            persona,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.notes_a[1]]),
                decisions: vec![f.decisions_a[0]],
            },
            "the notes LINKED_TO and the decisions AFFECTS what persona A KNOWS"
        );

        let project = store
            .scope_entities(&ConsultScope::Project(f.a.id), &[])
            .await
            .unwrap();
        assert_eq!(
            project,
            ScopeEntities {
                notes: sorted(f.notes_a),
                decisions: sorted(f.decisions_a),
            }
        );

        let excluded = store
            .scope_entities(&ConsultScope::Project(f.a.id), &[f.a.id])
            .await
            .unwrap();
        assert_eq!(excluded, ScopeEntities::default(), "consent excludes A");
        // Persona B knows A's file too: A's entities drop when A is excluded.
        let persona_b = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[f.a.id])
            .await
            .unwrap();
        assert_eq!(
            persona_b,
            ScopeEntities {
                notes: vec![f.note_b],
                decisions: vec![f.decision_b],
            }
        );
        assert_eq!(
            store
                .scope_entities(&ConsultScope::Persona(Uuid::new_v4()), &[])
                .await
                .unwrap(),
            ScopeEntities::default()
        );

        drop_scope_fixture(store, f).await;
    }

    /// Workspace: the union of its projects, minus the projects the parent
    /// session's consent excludes.
    pub async fn check_scope_entities_workspace_consent_exclusion(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let all = store
            .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[])
            .await
            .unwrap();
        assert_eq!(
            all,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.notes_a[1], f.notes_a[2], f.note_b]),
                decisions: sorted([f.decisions_a[0], f.decisions_a[1], f.decision_b]),
            },
            "a workspace is the union of its projects"
        );

        let without_b = store
            .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[f.b.id])
            .await
            .unwrap();
        assert_eq!(
            without_b,
            ScopeEntities {
                notes: sorted(f.notes_a),
                decisions: sorted(f.decisions_a),
            },
            "an excluded project never enters a workspace scope"
        );

        drop_scope_fixture(store, f).await;
    }

    /// Consent holds on every project an entity is attached to: a note without
    /// project that reached the scope through a file of an excluded project
    /// stays out, so does a decision of two projects when either is excluded,
    /// and so does an entity linked to a file of an excluded project, in
    /// every scope and whether or not the persona knows that file.
    pub async fn check_scope_entities_consent_on_every_attached_project(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        // A note of no project, linked to B's file (which persona B knows).
        let loose = a_note(None, "note sans projet sur store.rs");
        store.create_note(&loose).await.unwrap();
        store
            .link_note_to_entity(loose.id, &EntityType::File, &f.files[1], None, None)
            .await
            .unwrap();
        // A decision of a task whose plan belongs to A and to B, on A's file.
        let plan = a_plan(f.a.id, "plan partagé", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        store.link_plan_to_project(plan.id, f.a.id).await.unwrap();
        store.link_plan_to_project(plan.id, f.b.id).await.unwrap();
        let task = a_task(Some("tâche partagée"));
        store.create_task(plan.id, &task).await.unwrap();
        let mut shared = a_decision_with("décision de A et de B");
        shared.status = DecisionStatus::Accepted;
        store.create_decision(task.id, &shared).await.unwrap();
        store
            .add_decision_affects(shared.id, "file", &f.files[0], None)
            .await
            .unwrap();

        let open = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[])
            .await
            .unwrap();
        assert_eq!(
            open,
            ScopeEntities {
                notes: sorted([f.notes_a[0], f.note_b, loose.id]),
                decisions: sorted([f.decisions_a[0], f.decision_b, shared.id]),
            },
            "a note without project stays in scope when nothing excludes it"
        );
        let without_b = store
            .scope_entities(&ConsultScope::Persona(f.persona_b.id), &[f.b.id])
            .await
            .unwrap();
        assert_eq!(
            without_b,
            ScopeEntities {
                notes: vec![f.notes_a[0]],
                decisions: vec![f.decisions_a[0]],
            },
            "excluding B drops the loose note on B's file and the decision shared with B"
        );
        for excluded in [f.a.id, f.b.id] {
            let persona_a = store
                .scope_entities(&ConsultScope::Persona(f.persona_a.id), &[excluded])
                .await
                .unwrap();
            assert!(
                !persona_a.decisions.contains(&shared.id),
                "the shared decision leaves when {excluded} is excluded: {persona_a:?}"
            );
            let workspace = store
                .scope_entities(&ConsultScope::Workspace(f.workspace.id), &[excluded])
                .await
                .unwrap();
            assert!(
                !workspace.decisions.contains(&shared.id),
                "the shared decision leaves the workspace when {excluded} is excluded"
            );
        }
        // One entity, one verdict (decided on 22/12/2026, PR #1465): consent
        // reads every file an entity is linked to, known to the persona or
        // not, and the same way in the three scopes. A note and a decision of
        // A, each also on B's file (which persona A does not know), are in
        // every scope of A while nothing is excluded, and leave all three
        // when B is.
        let straddling = a_note(Some(f.a.id), "note de A liée aussi au fichier de B");
        store.create_note(&straddling).await.unwrap();
        let mut on_b_too = a_decision_with("décision de A, aussi sur le fichier de B");
        on_b_too.status = DecisionStatus::Accepted;
        store
            .create_decision_global(&on_b_too, Some(f.a.id))
            .await
            .unwrap();
        for path in &f.files {
            store
                .link_note_to_entity(straddling.id, &EntityType::File, path, None, None)
                .await
                .unwrap();
            store
                .add_decision_affects(on_b_too.id, "file", path, None)
                .await
                .unwrap();
        }
        for scope in [
            ConsultScope::Persona(f.persona_a.id),
            ConsultScope::Project(f.a.id),
            ConsultScope::Workspace(f.workspace.id),
        ] {
            let unrestricted = store.scope_entities(&scope, &[]).await.unwrap();
            assert!(
                unrestricted.notes.contains(&straddling.id),
                "nothing excluded, the note is in {scope:?}: {unrestricted:?}"
            );
            assert!(
                unrestricted.decisions.contains(&on_b_too.id),
                "nothing excluded, the decision is in {scope:?}: {unrestricted:?}"
            );
            let b_excluded = store.scope_entities(&scope, &[f.b.id]).await.unwrap();
            assert!(
                !b_excluded.notes.contains(&straddling.id),
                "a note linked to a file of excluded B leaves {scope:?}: {b_excluded:?}"
            );
            assert!(
                !b_excluded.decisions.contains(&on_b_too.id),
                "a decision on a file of excluded B leaves {scope:?}: {b_excluded:?}"
            );
        }
        store.delete_decision(on_b_too.id).await.unwrap();
        store.delete_note(straddling.id).await.unwrap();

        for project in [f.a.id, f.b.id] {
            let scoped = store
                .scope_entities(&ConsultScope::Project(project), &[])
                .await
                .unwrap();
            assert!(
                scoped.decisions.contains(&shared.id),
                "the shared decision belongs to {project}"
            );
        }

        store.delete_plan(plan.id).await.unwrap();
        store.delete_decision(shared.id).await.unwrap();
        store.delete_note(loose.id).await.unwrap();
        drop_scope_fixture(store, f).await;
    }

    /// From notes and decisions up to the personas that know what they touch,
    /// ranked by cumulated KNOWS weight.
    pub async fn check_personas_for_entities(store: &dyn GraphStore) {
        let f = scope_fixture(store).await;

        let ranked = store
            .personas_for_entities(&[f.notes_a[0], f.decisions_a[0], f.note_b, Uuid::new_v4()])
            .await
            .unwrap();
        let ids: Vec<Uuid> = ranked.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![f.persona_a.id, f.persona_b.id]);
        // A: note→file 0.6 + decision→file 0.6; B: 0.1 + 0.1 + note B→file B 0.9.
        assert!((ranked[0].1 - 1.2).abs() < 1e-9, "{ranked:?}");
        assert!((ranked[1].1 - 1.1).abs() < 1e-9, "{ranked:?}");
        // Through a function, too.
        let via_function = store.personas_for_entities(&[f.notes_a[1]]).await.unwrap();
        assert_eq!(via_function.len(), 1);
        assert_eq!(via_function[0].0, f.persona_a.id);
        assert!((via_function[0].1 - 0.3).abs() < 1e-9);
        assert!(store
            .personas_for_entities(&[f.notes_a[2]])
            .await
            .unwrap()
            .is_empty());

        // Two notes linked to the same file are two paths; an id given twice
        // counts once.
        let twin = a_note(Some(f.a.id), "seconde note sur policy.rs");
        store.create_note(&twin).await.unwrap();
        store
            .link_note_to_entity(twin.id, &EntityType::File, &f.files[0], None, None)
            .await
            .unwrap();
        let ranked = store
            .personas_for_entities(&[f.notes_a[0], twin.id, f.notes_a[0]])
            .await
            .unwrap();
        let ids: Vec<Uuid> = ranked.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![f.persona_a.id, f.persona_b.id], "{ranked:?}");
        assert!((ranked[0].1 - 1.2).abs() < 1e-9, "A: 0.6 + 0.6, {ranked:?}");
        assert!((ranked[1].1 - 0.2).abs() < 1e-9, "B: 0.1 + 0.1, {ranked:?}");
        store.delete_note(twin.id).await.unwrap();

        drop_scope_fixture(store, f).await;
    }

    /// The effort chosen and the effort applied are kept apart, each cleared alone; a turn
    /// is recorded on its `result` event only, and the stalls are counted by effort.
    pub async fn check_effort_of_a_session_and_its_turns(store: &dyn GraphStore) {
        use project_orchestrator::chat::effort::TurnEffort;
        use project_orchestrator::neo4j::models::ChatEventRecord;
        // The report covers the whole store: this model names this run's rows.
        let model = format!("conformance-{}", Uuid::new_v4());
        let session = project_orchestrator::neo4j::models::ChatSessionNode {
            effort: None,
            effort_applied: None,
            id: Uuid::new_v4(),
            cli_session_id: None,
            project_slug: None,
            workspace_slug: None,
            cwd: "/tmp/conformance".to_string(),
            title: None,
            model: model.clone(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            message_count: 0,
            total_cost_usd: None,
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: None,
            spawned_by: None,
            provider_id: None,
            routed_by: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: Default::default(),
            project_inferred: false,
            access: Default::default(),
            owner: None,
            file_scope_lifted: false,
            mirror_of: None,
            routing_pool: None,
            routing_mode: None,
        };
        let id = session.id;
        store.create_chat_session(&session).await.unwrap();
        let read = || async {
            let node = store.get_chat_session(id).await.unwrap().unwrap();
            (node.effort, node.effort_applied)
        };
        assert_eq!(read().await, (None, None));
        assert!(store
            .update_chat_session_effort(id, Some("auto"))
            .await
            .unwrap());
        store
            .set_chat_session_effort_applied(id, Some("medium"))
            .await
            .unwrap();
        assert_eq!(
            read().await,
            (Some("auto".to_string()), Some("medium".to_string()))
        );
        assert!(store.update_chat_session_effort(id, None).await.unwrap());
        assert_eq!(read().await, (None, Some("medium".to_string())));
        store
            .set_chat_session_effort_applied(id, None)
            .await
            .unwrap();
        assert_eq!(read().await, (None, None), "cleared reads as absent");
        assert!(
            !store
                .update_chat_session_effort(Uuid::new_v4(), Some("low"))
                .await
                .unwrap(),
            "an unknown session is said"
        );

        let events = ["result", "assistant_text", "result", "result"]
            .iter()
            .zip(1..)
            .map(|(event_type, seq)| ChatEventRecord {
                id: Uuid::new_v4(),
                session_id: id,
                seq,
                event_type: event_type.to_string(),
                data: "{}".to_string(),
                created_at: Utc::now(),
            })
            .collect();
        store.store_chat_events(id, events).await.unwrap();
        for (seq, effort, tool_calls, stalled) in [
            (1, "low", 0, true),
            (2, "low", 0, true),
            (3, "low", 2, false),
            (4, "high", 0, false),
        ] {
            let turn = TurnEffort {
                effort: effort.to_string(),
                source: "auto".to_string(),
                model: model.clone(),
                tool_calls,
                stalled,
            };
            store.record_turn_effort(id, seq, &turn).await.unwrap();
        }
        let rows: Vec<_> = store
            .turn_effort_stalls()
            .await
            .unwrap()
            .into_iter()
            .filter(|row| row.model == model)
            .map(|row| {
                assert_eq!(row.source, "auto");
                (row.effort, row.turns, row.turns_without_tools, row.stalled)
            })
            .collect();
        assert_eq!(
            rows,
            vec![("high".to_string(), 1, 1, 0), ("low".to_string(), 2, 1, 1)],
            "the event that is not a `result` records nothing"
        );
        store.delete_chat_session(id).await.unwrap();
    }

    /// An outcome moves energy and success rate, both bounded in [0, 1], and
    /// counts one activation.
    pub async fn check_record_persona_outcome(store: &dyn GraphStore) {
        let mut persona = a_persona(None, "outcome");
        persona.energy = 0.95;
        persona.success_rate = 0.5;
        persona.activation_count = 3;
        store.create_persona(&persona).await.unwrap();

        let (energy, rate) = store
            .record_persona_outcome(persona.id, ConsultOutcome::Success)
            .await
            .unwrap();
        assert_eq!(energy, 1.0, "energy is capped at 1");
        assert!((rate - 0.6).abs() < 1e-9);
        let (energy, rate) = store
            .record_persona_outcome(persona.id, ConsultOutcome::Failure)
            .await
            .unwrap();
        assert!((energy - 0.9).abs() < 1e-9);
        assert!((rate - 0.48).abs() < 1e-9);

        let stored = store.get_persona(persona.id).await.unwrap().unwrap();
        assert!((stored.energy - 0.9).abs() < 1e-9);
        assert!((stored.success_rate - 0.48).abs() < 1e-9);
        assert_eq!(stored.activation_count, 5);
        let recent = |at: Option<DateTime<Utc>>| {
            at.is_some_and(|at| (Utc::now() - at).num_seconds().abs() < 300)
        };
        assert!(
            recent(stored.last_activated),
            "last_activated reads back: {:?}",
            stored.last_activated
        );
        assert!(
            recent(stored.updated_at),
            "updated_at reads back: {:?}",
            stored.updated_at
        );

        for _ in 0..12 {
            store
                .record_persona_outcome(persona.id, ConsultOutcome::Failure)
                .await
                .unwrap();
        }
        let stored = store.get_persona(persona.id).await.unwrap().unwrap();
        assert_eq!(stored.energy, 0.0, "energy is floored at 0");
        assert!((0.0..=1.0).contains(&stored.success_rate));

        assert!(store
            .record_persona_outcome(Uuid::new_v4(), ConsultOutcome::Success)
            .await
            .is_err());
        store.delete_persona(persona.id).await.unwrap();
    }

    // ------------------------------------------------------------------
    // Progress: what a milestone and a project count.
    // ------------------------------------------------------------------

    /// The tasks of a milestone are those it includes and those of the plans that target it. A
    /// task reached both ways is ONE task: in the details, the progress, the lists and the
    /// steps, for a milestone of a project and for one of a workspace. Linking twice changes
    /// nothing, and a plan taken off the milestone leaves only what is included directly.
    pub async fn check_milestone_counts_a_task_reached_twice_once(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{
            MilestoneNode, MilestoneStatus, TaskWithPlan, WorkspaceMilestoneNode,
        };
        let p = a_project("milestone-once");
        store.create_project(&p).await.unwrap();
        let targeting = a_plan(p.id, "targets the milestone", 1, at(0));
        let other = a_plan(p.id, "targets nothing", 1, at(1));
        store.create_plan(&targeting).await.unwrap();
        store.create_plan(&other).await.unwrap();
        let task = |title: &str, status: TaskStatus, age: i64| TaskNode {
            status,
            created_at: at(age),
            ..a_task(Some(title))
        };
        // The first is reached twice; the last is in no milestone.
        let both = task("included, and in the plan", TaskStatus::Completed, 0);
        let waiting = task("in the plan", TaskStatus::Pending, 1);
        let stuck = task("in the plan, blocked", TaskStatus::Blocked, 2);
        let direct = task("included only", TaskStatus::InProgress, 3);
        let outside = task("elsewhere", TaskStatus::Pending, 4);
        for t in [&both, &waiting, &stuck] {
            store.create_task(targeting.id, t).await.unwrap();
        }
        for t in [&direct, &outside] {
            store.create_task(other.id, t).await.unwrap();
        }
        for order in 0..2 {
            let step = StepNode {
                id: Uuid::new_v4(),
                order,
                description: format!("conformance step {order}"),
                status: StepStatus::Pending,
                verification: None,
                created_at: Utc::now(),
                updated_at: None,
                completed_at: None,
                execution_context: None,
                persona: None,
            };
            store.create_step(both.id, &step).await.unwrap();
        }

        let own = MilestoneNode {
            id: Uuid::new_v4(),
            title: "of the project".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            project_id: p.id,
        };
        store.create_milestone(&own).await.unwrap();
        let w = a_workspace("milestone-once");
        store.create_workspace(&w).await.unwrap();
        let shared = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: w.id,
            title: "of the workspace".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            tags: vec![],
        };
        store.create_workspace_milestone(&shared).await.unwrap();
        for t in [&both, &direct, &both] {
            store.add_task_to_milestone(own.id, t.id).await.unwrap();
            store
                .add_task_to_workspace_milestone(shared.id, t.id)
                .await
                .unwrap();
        }
        for _ in 0..2 {
            store
                .link_plan_to_milestone(targeting.id, own.id)
                .await
                .unwrap();
            store
                .link_plan_to_workspace_milestone(targeting.id, shared.id)
                .await
                .unwrap();
        }

        // Every task has the same priority: the lists go by age.
        let expected = [both.id, waiting.id, stuck.id, direct.id];
        let plans_of = |tasks: &[TaskWithPlan]| -> Vec<(Uuid, Uuid)> {
            tasks.iter().map(|t| (t.task.id, t.plan_id)).collect()
        };
        let with_plans = vec![
            (both.id, targeting.id),
            (waiting.id, targeting.id),
            (stuck.id, targeting.id),
            (direct.id, other.id),
        ];
        let (_, details) = store.get_milestone_details(own.id).await.unwrap().unwrap();
        assert_eq!(details.len(), 4, "the details repeat a task");
        assert_eq!(id_set(&details, |t| t.id), HashSet::from(expected));
        assert_eq!(
            store.get_milestone_progress(own.id).await.unwrap(),
            (4, 1, 1, 1),
            "project milestone: (total, completed, in progress, pending)"
        );
        let listed = store.get_milestone_tasks(own.id).await.unwrap();
        assert_eq!(ids(&listed, |t| t.id), expected);
        let listed = store.get_milestone_tasks_with_plans(own.id).await.unwrap();
        assert_eq!(plans_of(&listed), with_plans);
        let steps = store.get_milestone_steps_batch(own.id).await.unwrap();
        assert_eq!(steps.len(), 1, "a task without steps is not a key");
        let orders: Vec<u32> = steps[&both.id].iter().map(|s| s.order).collect();
        assert_eq!(orders, [0, 1]);

        assert_eq!(
            store
                .get_workspace_milestone_progress(shared.id)
                .await
                .unwrap(),
            (4, 1, 1, 1),
            "workspace milestone: (total, completed, in progress, pending)"
        );
        let listed = store
            .get_workspace_milestone_tasks(shared.id)
            .await
            .unwrap();
        assert_eq!(plans_of(&listed), with_plans);
        let steps = store
            .get_workspace_milestone_steps(shared.id)
            .await
            .unwrap();
        assert_eq!(steps.len(), 1);
        let orders: Vec<u32> = steps[&both.id].iter().map(|s| s.order).collect();
        assert_eq!(orders, [0, 1], "a step is repeated");

        // Off the milestone, the plan takes its tasks with it, but not the included one.
        store
            .unlink_plan_from_milestone(targeting.id, own.id)
            .await
            .unwrap();
        store
            .unlink_plan_from_workspace_milestone(targeting.id, shared.id)
            .await
            .unwrap();
        assert_eq!(
            store.get_milestone_progress(own.id).await.unwrap(),
            (2, 1, 1, 0)
        );
        assert_eq!(
            store
                .get_workspace_milestone_progress(shared.id)
                .await
                .unwrap(),
            (2, 1, 1, 0)
        );

        store.delete_workspace(w.id).await.unwrap();
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The progress of a project counts, after the total, the tasks completed, in progress and
    /// PENDING: a blocked task is in the total only, as for a milestone.
    pub async fn check_project_progress_counts_the_pending_tasks(store: &dyn GraphStore) {
        let p = a_project("project-progress");
        store.create_project(&p).await.unwrap();
        for (k, statuses) in [
            vec![TaskStatus::Completed, TaskStatus::Pending],
            vec![TaskStatus::InProgress, TaskStatus::Pending],
            vec![TaskStatus::Blocked, TaskStatus::Pending],
        ]
        .into_iter()
        .enumerate()
        {
            let plan = a_plan(p.id, "progress plan", 1, at(k as i64));
            store.create_plan(&plan).await.unwrap();
            for status in statuses {
                let task = TaskNode {
                    status,
                    ..a_task(Some("counted"))
                };
                store.create_task(plan.id, &task).await.unwrap();
            }
        }
        assert_eq!(
            store.get_project_progress(p.id).await.unwrap(),
            (6, 1, 1, 3),
            "(total, completed, in progress, pending)"
        );
        assert_eq!(
            store.get_project_progress(Uuid::new_v4()).await.unwrap(),
            (0, 0, 0, 0)
        );
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// The dependencies of a project are those with both ends in it: inside one of its plans as
    /// well as from one plan to another. One with an end in another project is left out.
    pub async fn check_project_dependencies_have_both_ends_in_the_project(store: &dyn GraphStore) {
        let p = a_project("project-dependencies");
        let elsewhere = a_project("project-dependencies-outside");
        store.create_project(&p).await.unwrap();
        store.create_project(&elsewhere).await.unwrap();
        let one = a_plan(p.id, "one", 1, at(0));
        let two = a_plan(p.id, "two", 1, at(1));
        let outside = a_plan(elsewhere.id, "outside", 1, at(2));
        for plan in [&one, &two, &outside] {
            store.create_plan(plan).await.unwrap();
        }
        let first = a_task(Some("first of the plan"));
        let second = a_task(Some("second of the same plan"));
        let third = a_task(Some("of the other plan"));
        let foreign = a_task(Some("of the other project"));
        for (plan, task) in [(&one, &first), (&one, &second), (&two, &third)] {
            store.create_task(plan.id, task).await.unwrap();
        }
        store.create_task(outside.id, &foreign).await.unwrap();
        for (task, on) in [
            (&second, &first),
            (&third, &second),
            (&third, &foreign),
            (&foreign, &first),
        ] {
            store.add_task_dependency(task.id, on.id).await.unwrap();
        }

        let edges = store.get_project_task_dependencies(p.id).await.unwrap();
        let mut expected = vec![(second.id, first.id), (third.id, second.id)];
        expected.sort();
        assert_eq!(edges, expected, "in the order of the ids");
        assert!(store
            .get_project_task_dependencies(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty());

        store.delete_project(p.id, &p.name).await.unwrap();
        store
            .delete_project(elsewhere.id, &elsewhere.name)
            .await
            .unwrap();
    }

    /// The counters of many entities at once give each status its own: interrupted work is not
    /// pending. An unknown id counts nothing.
    pub async fn check_progress_batch_gives_each_status_its_counter(store: &dyn GraphStore) {
        use project_orchestrator::neo4j::models::{
            MilestoneNode, MilestoneStatus, ProgressKind, TaskCounts,
        };
        let p = a_project("progress-batch");
        store.create_project(&p).await.unwrap();
        let plan = a_plan(p.id, "one task per status", 1, at(0));
        store.create_plan(&plan).await.unwrap();
        for status in [
            TaskStatus::Completed,
            TaskStatus::InProgress,
            TaskStatus::Blocked,
            TaskStatus::Pending,
            TaskStatus::Failed,
            TaskStatus::Interrupted,
        ] {
            let task = TaskNode {
                status,
                ..a_task(Some("counted"))
            };
            store.create_task(plan.id, &task).await.unwrap();
        }
        let milestone = MilestoneNode {
            id: Uuid::new_v4(),
            title: "of the batch".to_string(),
            description: None,
            status: MilestoneStatus::Open,
            target_date: None,
            closed_at: None,
            created_at: at(0),
            project_id: p.id,
        };
        store.create_milestone(&milestone).await.unwrap();
        store
            .link_plan_to_milestone(plan.id, milestone.id)
            .await
            .unwrap();
        let one_each = TaskCounts {
            total: 6,
            completed: 1,
            in_progress: 1,
            blocked: 1,
            pending: 1,
            failed: 1,
            interrupted: 1,
        };
        let unknown = Uuid::new_v4();
        for (kind, id) in [
            (ProgressKind::Plan, plan.id),
            (ProgressKind::Project, p.id),
            (ProgressKind::Milestone, milestone.id),
        ] {
            let counts = store
                .get_progress_batch(kind, &[id, unknown])
                .await
                .unwrap();
            assert_eq!(counts[&id], one_each, "{kind:?}");
            assert_eq!(counts[&unknown], TaskCounts::default(), "{kind:?}");
        }
        store.delete_project(p.id, &p.name).await.unwrap();
    }

    /// A plan can belong to several projects of one workspace. The lists of that workspace show
    /// the plan, and its tasks, once; and nothing of a project outside it.
    pub async fn check_a_workspace_lists_a_shared_plan_and_its_tasks_once(store: &dyn GraphStore) {
        let w = a_workspace("shared-plan");
        store.create_workspace(&w).await.unwrap();
        let (one, two) = (a_project("shared-one"), a_project("shared-two"));
        let outside = a_project("shared-outside");
        for p in [&one, &two, &outside] {
            store.create_project(p).await.unwrap();
        }
        for p in [&one, &two] {
            store.add_project_to_workspace(w.id, p.id).await.unwrap();
        }
        let shared = a_plan(one.id, "in both projects", 1, at(0));
        store.create_plan(&shared).await.unwrap();
        store.link_plan_to_project(shared.id, one.id).await.unwrap();
        store.link_plan_to_project(shared.id, two.id).await.unwrap();
        let foreign = a_plan(outside.id, "outside the workspace", 1, at(1));
        store.create_plan(&foreign).await.unwrap();
        let task = a_task(Some("of the shared plan"));
        store.create_task(shared.id, &task).await.unwrap();
        let elsewhere = a_task(Some("of the plan outside"));
        store.create_task(foreign.id, &elsewhere).await.unwrap();

        let slug = Some(w.slug.as_str());
        let (plans, total) = store
            .list_plans_filtered(None, slug, None, None, None, None, 10, 0, None, "desc")
            .await
            .unwrap();
        assert_eq!((ids(&plans, |p| p.id), total), (vec![shared.id], 1));
        let (tasks, total) = store
            .list_all_tasks_filtered(
                None, None, slug, None, None, None, None, None, 10, 0, None, "desc",
            )
            .await
            .unwrap();
        assert_eq!((ids(&tasks, |t| t.task.id), total), (vec![task.id], 1));

        store.delete_workspace(w.id).await.unwrap();
        for p in [&one, &two, &outside] {
            store.delete_project(p.id, &p.name).await.unwrap();
        }
    }
}

// ======================================================================
// Factories: one per backend.
// ======================================================================

/// Opens a store for one check. `None` means the backend is unavailable here:
/// the check is skipped (the factory decides whether that is allowed).
#[async_trait]
pub trait StoreFactory: Send + Sync {
    fn backend(&self) -> &'static str;
    async fn open(&self) -> Option<Arc<dyn GraphStore>>;
}

/// A fresh in-memory store per check.
pub struct MockFactory;

#[async_trait]
impl StoreFactory for MockFactory {
    fn backend(&self) -> &'static str {
        "mock"
    }
    async fn open(&self) -> Option<Arc<dyn GraphStore>> {
        Some(Arc::new(MockGraphStore::new()))
    }
}

/// The Neo4j named by the environment (see the module doc). A connection per
/// check, schema initialised by `Neo4jClient::new`.
pub struct Neo4jFactory;

#[async_trait]
impl StoreFactory for Neo4jFactory {
    fn backend(&self) -> &'static str {
        "neo4j"
    }
    async fn open(&self) -> Option<Arc<dyn GraphStore>> {
        let common::harness::Neo4jTarget {
            uri,
            user,
            password,
        } = common::harness::neo4j_target();
        match Neo4jClient::new(&uri, &user, &password).await {
            Ok(client) => Some(Arc::new(client)),
            Err(err) => {
                assert!(
                    std::env::var("HARNESS_NEO4J_REQUIRED").is_err(),
                    "HARNESS_NEO4J_REQUIRED is set but no Neo4j answers at {uri}: {err}"
                );
                eprintln!("skipping the Neo4j conformance check: no Neo4j at {uri} ({err})");
                None
            }
        }
    }
}

// ======================================================================
// Expected divergences (P0.2 fixes them; the mock converges towards Neo4j).
// ======================================================================

/// A known gap between a backend and the contract the checks state.
pub struct Divergence {
    pub backend: &'static str,
    pub check: &'static str,
    /// What differs, precisely enough to fix it.
    pub why: &'static str,
    /// `true`: the check fails every time on this backend, so a pass means the
    /// gap is closed and this entry must go (the ratchet). `false`: the gap is
    /// a race the check only sometimes catches; a pass proves nothing.
    pub deterministic: bool,
}

const fn mock(check: &'static str, why: &'static str) -> Divergence {
    Divergence {
        backend: "mock",
        check,
        why,
        deterministic: true,
    }
}

const fn neo4j(check: &'static str, why: &'static str, deterministic: bool) -> Divergence {
    Divergence {
        backend: "neo4j",
        check,
        why,
        deterministic,
    }
}

/// The check still runs on that backend; its failure is printed as expected and
/// does not fail the suite. The `mock` entries are what P0.2 fixes (the mock
/// converges towards Neo4j). The `neo4j` entries are races of the Neo4j layer
/// itself, found by this suite, where the mock is right and Neo4j is not; they
/// are not for P0.2 and are not hidden either.
const EXPECTED_DIVERGENCES: &[Divergence] = &[
    mock(
        "check_uniqueness",
        "upsert_file does not link the file to its project (list_project_files/count_project_files see nothing); \
         create_alert inserts by id without the dedup_key MERGE (two alerts, occurrence_count 1 each, both ids readable)",
    ),
    mock(
        "check_creation_needs_its_parent",
        "create_task and create_step do not look for the plan or the task they hang on: many unit tests seed one alone \
         (Neo4j: refused, nothing written; the API answers 404 on every backend)",
    ),
    mock(
        "check_merge_idempotence",
        "upsert_file/batch_upsert_files do not link the file to its project (count_project_files 0 after an upsert); \
         add_task_dependency pushes a duplicate edge on repeat",
    ),
    mock(
        "check_absent_entity_matrix",
        "increment_frustration/decrement_frustration/get_frustration on an unknown task are Err(\"Task not found\") where Neo4j answers Ok(0.0)",
    ),
    mock(
        "check_cascade_delete_project",
        "files upserted with a project_id are not counted under it (count_project_files 0 before the delete); \
         delete_project neither removes the File nodes by path nor archives the project's notes (status archived, project_id None)",
    ),
    mock(
        "check_sorting",
        "list_plans_filtered ignores sort_by and sort_order (HashMap order) where Neo4j sorts by created_at DESC by default, priority/title/status on request",
    ),
    mock(
        "check_pagination",
        "list_notes pages over HashMap order where Neo4j pages over created_at DESC (the pages are right-sized but not in order)",
    ),
    mock(
        "check_note_filters",
        "a blank search (\"   \") filters on the literal whitespace where Neo4j ignores a search that is empty once trimmed",
    ),
    mock(
        "check_null_vs_empty_and_timestamp_roundtrip",
        "the mock stores what it is given: Project.description None reads None (Neo4j: Some(\"\")), and the same for Task.title \"\" (Neo4j: None), \
         Note.last_confirmed_at None (Neo4j: created_at) and Note.last_confirmed_by None (Neo4j: Some(\"\"))",
    ),
    mock(
        "check_vector_ranking_with_project_filter",
        "vector_search_notes returns the raw cosine (orthogonal = 0.0) where Neo4j's index scores (1 + cosine) / 2 (orthogonal = 0.5); \
         the same min_similarity keeps different notes on the two backends",
    ),
    neo4j(
        "check_concurrent_create_protocol_run",
        "create_protocol_run checks `NOT EXISTS { running root run }` and CREATEs without a lock on the Protocol node first, \
         so concurrent transactions all pass the check (6 of 8, then 8 of 8 won on 2026-10-20); the mock takes the write lock across check and insert",
        false,
    ),
    neo4j(
        "check_sorting_tie_break_paging",
        "list_plans_filtered orders by one key with no tie-break (ORDER BY priority alone), so SKIP/LIMIT pages across equal \
         priorities repeat a plan and skip another (seen on 2026-10-20); the mock pages a stable list",
        false,
    ),
    neo4j(
        "check_vector_project_filter_recall",
        "vector_search_notes fetches 3 × limit index candidates and filters by project_id afterwards, so a project's notes are \
         lost whenever another project holds 3 × limit closer notes (A gets nothing for limit 2 behind ten notes of B); the mock filters first",
        true,
    ),
];

/// Runs one check against one backend, applying [`EXPECTED_DIVERGENCES`].
async fn run(
    factory: &dyn StoreFactory,
    check: &str,
    body: for<'a> fn(&'a dyn GraphStore) -> BoxFuture<'a, ()>,
) {
    let Some(store) = factory.open().await else {
        return;
    };
    let backend = factory.backend();
    let expected = EXPECTED_DIVERGENCES
        .iter()
        .find(|d| d.backend == backend && d.check == check);
    let outcome = std::panic::AssertUnwindSafe(body(&*store))
        .catch_unwind()
        .await;
    match (outcome, expected) {
        (Ok(()), None) => {}
        (Err(panic), None) => std::panic::resume_unwind(panic),
        (Err(_), Some(d)) => {
            eprintln!("EXPECTED DIVERGENCE on {backend}::{check}: {}", d.why);
        }
        (Ok(()), Some(d)) if d.deterministic => panic!(
            "{backend}::{check} now conforms (listed divergence: {}); \
             remove it from EXPECTED_DIVERGENCES",
            d.why
        ),
        (Ok(()), Some(_)) => {
            eprintln!(
                "listed race on {backend}::{check} did not show this time (a pass proves nothing)"
            );
        }
    }
}

/// One `#[tokio::test]` per check for the given backend, in a module named
/// after it: `mock::check_sorting`, `neo4j::check_sorting`, ...
macro_rules! conformance_suite {
    ($backend:ident, $factory:ident, [ $( $check:ident ),* $(,)? ]) => {
        mod $backend {
            $(
                #[tokio::test]
                async fn $check() {
                    fn body<'a>(s: &'a dyn $crate::GraphStore) -> $crate::BoxFuture<'a, ()> {
                        Box::pin($crate::conformance::$check(s))
                    }
                    $crate::run(&$crate::$factory, stringify!($check), body).await;
                }
            )*
        }
    };
}

macro_rules! all_checks {
    ($backend:ident, $factory:ident) => {
        conformance_suite!(
            $backend,
            $factory,
            [
                check_uniqueness,
                check_creation_needs_its_parent,
                check_merge_idempotence,
                check_protocol_scope_rule,
                check_cas_protocol_run,
                check_concurrent_create_protocol_run,
                check_external_event_journal,
                check_external_delivery_claim,
                check_concurrent_external_delivery_claim,
                check_external_delivery_release,
                check_external_event_purge,
                check_atomic_increments,
                check_absent_entity_matrix,
                check_cascade_delete_project,
                check_task_delete_reports_its_cascade,
                check_task_delete_detaches_its_decisions,
                check_plan_delete_detaches_its_decisions,
                check_decision_timeline_has_one_entry_per_decision,
                check_empty_prompt_cache_reads_as_none,
                check_project_scoped_suffix_lookup_filters_before_limit,
                check_membership_is_the_contains_edge_and_the_suffix_order_is_by_path,
                check_sorting,
                check_sorting_tie_break_paging,
                check_pagination,
                check_note_filters,
                check_null_vs_empty_and_timestamp_roundtrip,
                check_traversal_run_tree,
                check_vector_ranking_with_project_filter,
                check_vector_project_filter_recall,
                check_numeric_typing_preserved,
                check_task_enrichment_counts_notes_and_decisions,
                check_datetime_roundtrip_and_arithmetic,
                check_ordering_is_deterministic_across_pages,
                check_consult_run_lifecycle,
                check_consult_run_refuses_non_finite_spend,
                check_scope_entities_consent_on_every_attached_project,
                check_observation_sourced_from_a_graph_node,
                check_deduction_provenance_produced_by,
                check_scope_entities_persona_and_project,
                check_scope_entities_workspace_consent_exclusion,
                check_personas_for_entities,
                check_record_persona_outcome,
                check_effort_of_a_session_and_its_turns,
                check_milestone_counts_a_task_reached_twice_once,
                check_project_progress_counts_the_pending_tasks,
                check_project_dependencies_have_both_ends_in_the_project,
                check_progress_batch_gives_each_status_its_counter,
                check_a_workspace_lists_a_shared_plan_and_its_tasks_once,
            ]
        );
    };
}

all_checks!(mock, MockFactory);
all_checks!(neo4j, Neo4jFactory);
