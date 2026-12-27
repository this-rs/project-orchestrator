//! The real Neo4j → obrain copy (`storage::migrator::Neo4jToObrain`) behind the
//! startup switch, against a THROWAWAY Neo4j.
//!
//! These tests need a Neo4j that is not PO's: they WIPE it (`MATCH (n) DETACH
//! DELETE n`) before seeding. They refuse the live port outright, and are
//! `#[ignore]`d so a plain `cargo test` never looks for one:
//!
//! ```text
//! docker run -d --rm --name po-migrateur-jetable -p 27688:7687 -e NEO4J_AUTH=none neo4j:5.26.20-community
//! PO_MIGRATION_TEST_NEO4J=bolt://127.0.0.1:27688 \
//!   cargo test --features obrain-backend --test obrain_migrateur -- --ignored --test-threads=1
//! ```
//!
//! What they prove: (1) per-type counts equal, and a project seeded through PO's
//! own Neo4j client is READ BACK by PO's obrain store; (2) the switch happens
//! once — a restart serves the target on its marker without calling the
//! migrator; (3) an injected discrepancy leaves PO on the source with the cause
//! named, and writes no marker; (4) what was written since the switch goes back
//! to an empty Neo4j, where PO's own client reads what obrain read.

#![cfg(feature = "obrain-backend")]

use neo4rs::{query, ConfigBuilder, Graph};
use project_orchestrator::neo4j::client::Neo4jClient;
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{EntityType, Note, NoteType};
use project_orchestrator::obrain::{etiquettes, Creation, ObrainGraphStore, RapportOuverture};
use project_orchestrator::storage::migrate::{
    run_return, run_startup_migration, MigrationRequest, Migrator, PerTypeCounts, ReadOnlyGate,
    ReadOnlyScope, StartupOutcome, DONE_MARKER, RETURNED_MARKER,
};
use project_orchestrator::storage::migrator::Neo4jToObrain;
use project_orchestrator::storage::StorageBackend;
use project_orchestrator::Config;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use uuid::Uuid;

/// The ONLY sources these tests accept: a loopback Neo4j on a port dedicated to
/// throwaway containers (17687: the harness of `tests/common/harness.rs`; 27688:
/// the read-only/throwaway copy). Anything else — the live 7687, a URI with no
/// port, a remote host — is refused BEFORE any write: the tests wipe their source.
const DISPOSABLE_PORTS: [u16; 2] = [17687, 27688];

fn check_disposable(uri: &str) -> Result<(), String> {
    let rest = uri
        .strip_prefix("bolt://")
        .ok_or_else(|| format!("{uri}: only bolt:// URIs are accepted"))?;
    let (host, port) = rest
        .rsplit_once(':')
        .ok_or_else(|| format!("{uri}: no explicit port (a default port may be the live base)"))?;
    if host != "127.0.0.1" && host != "localhost" {
        return Err(format!("{uri}: host {host} is not loopback"));
    }
    let port: u16 = port
        .trim_end_matches('/')
        .parse()
        .map_err(|_| format!("{uri}: unreadable port"))?;
    if !DISPOSABLE_PORTS.contains(&port) {
        return Err(format!(
            "{uri}: port {port} is not a throwaway port {DISPOSABLE_PORTS:?}: these tests wipe their source"
        ));
    }
    Ok(())
}

fn uri() -> String {
    let uri = std::env::var("PO_MIGRATION_TEST_NEO4J")
        .expect("PO_MIGRATION_TEST_NEO4J = the bolt URI of a THROWAWAY Neo4j");
    if let Err(why) = check_disposable(&uri) {
        panic!("refused before any write: {why}");
    }
    uri
}

#[test]
fn the_wipe_guard_accepts_only_the_dedicated_throwaway_ports() {
    for ok in ["bolt://127.0.0.1:27688", "bolt://localhost:17687"] {
        assert_eq!(check_disposable(ok), Ok(()), "{ok}");
    }
    for refused in [
        "bolt://127.0.0.1:7687",
        "bolt://localhost",
        "bolt://127.0.0.1",
        "bolt://neo4j.example.com:27688",
        "neo4j://127.0.0.1:27688",
        "bolt://127.0.0.1:7688",
        "bolt://127.0.0.1:17687abc",
    ] {
        assert!(
            check_disposable(refused).is_err(),
            "{refused} must be refused"
        );
    }
}

async fn graph() -> Graph {
    Graph::connect(
        ConfigBuilder::new()
            .uri(uri())
            .user("")
            .password("")
            .build()
            .unwrap(),
    )
    .await
    .unwrap()
}

async fn run(g: &Graph, cypher: &str) {
    g.run(query(cypher)).await.unwrap();
}

/// Wipe the source, after proving it is throwaway: a base with thousands of
/// nodes is somebody's data, whatever its port.
async fn wipe(g: &Graph) {
    let mut f = g
        .execute(query("MATCH (n) RETURN count(n) AS c"))
        .await
        .unwrap();
    let n: i64 = f.next().await.unwrap().unwrap().get("c").unwrap();
    assert!(
        n < 5000,
        "{n} nodes: this is not a throwaway base, nothing wiped"
    );
    run(g, "MATCH (n) DETACH DELETE n").await;
}

/// A wiped source holding a PO project (through PO's own client, so the shape is
/// the production one) plus data that stresses the conversion.
async fn seed() -> ProjectNode {
    let g = graph().await;
    wipe(&g).await;
    let client = Neo4jClient::new(&uri(), "", "").await.unwrap();
    let id = Uuid::new_v4();
    let project = ProjectNode {
        id,
        name: "migrated project".into(),
        slug: format!("mig-{id}"),
        root_path: String::new(),
        description: Some("seeded through the Neo4j client".into()),
        // To the nanosecond, which Neo4j keeps.
        created_at: chrono::DateTime::from_timestamp(1_790_000_000, 123_456_789).unwrap(),
        last_synced: None,
        analytics_computed_at: None,
        last_co_change_computed_at: None,
        default_note_energy: None,
        scaffolding_override: None,
        sharing_policy: None,
        watch_enabled: false,
        profile: ProjectProfile::Software,
    };
    client.create_project(&project).await.unwrap();
    run(
        &g,
        "CREATE (a:Probe {k: 'a', neg: -1, small: -16, big: 9007199254740993, f: -0.5, \
                  when: datetime('2026-11-20T10:00:00.123456+01:00'), \
                  exact: datetime('2026-11-20T10:00:00.123456789+01:00'), day: date('2026-11-20'), \
                  l: [1, -2, 3], vec: [0.5, 0.25]}) \
         CREATE (b:Probe {k: 'b', note: 'é\u{1F600}', exact: '2026-11-20T10:00:00.123456789+01:00'}) \
         CREATE (c:Other {k: 'c'}) \
         CREATE (a)-[:LINKS {w: -7, tag: 'x', at: datetime('2026-11-20T10:00:00Z')}]->(b) \
         CREATE (b)-[:LINKS {w: 1, tag: 'y', at: '2026-11-20T10:00:00Z'}]->(c) \
         CREATE (b)-[:LINKS]->(c)",
    )
    .await;
    project
}

fn config(dir: &Path, base: &Path) -> Config {
    for v in [
        "STORAGE_BACKEND",
        "STORAGE_OBRAIN_PATH",
        "STORAGE_MIGRATION_FROM",
        "NEO4J_URI",
    ] {
        assert!(std::env::var_os(v).is_none(), "{v} would override the YAML");
    }
    let file = dir.join("config.yaml");
    std::fs::write(
        &file,
        format!(
            "setup_completed: true\nneo4j:\n  uri: \"{}\"\n  user: \"\"\n  password: \"\"\n\
             storage:\n  backend: obrain\n  obrain_path: \"{}\"\n  migration:\n    from: default\n",
            uri(),
            base.display()
        ),
    )
    .unwrap();
    Config::from_yaml_and_env(Some(&file)).unwrap()
}

/// Counts the calls the startup makes to the real migrator, which repairs nothing here: the source is copied
/// as the test wrote it.
struct Counting {
    inner: Neo4jToObrain,
    calls: AtomicUsize,
}
#[async_trait::async_trait]
impl Migrator for Counting {
    async fn source_counts(&self) -> anyhow::Result<PerTypeCounts> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.source_counts().await
    }
    async fn copy(&self, dest: &Path) -> anyhow::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.copy(dest).await
    }
    async fn target_counts(&self, dest: &Path) -> anyhow::Result<PerTypeCounts> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.target_counts(dest).await
    }
}

fn migrator() -> Neo4jToObrain {
    Neo4jToObrain::new(&uri(), "", "")
}

fn request(base: &Path) -> MigrationRequest {
    MigrationRequest {
        source: "default".into(),
        target: "obrain".into(),
        rollback: false,
        disposable: false,
        configured_dest: Some(base.to_path_buf()),
    }
}

#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn counts_equal_switch_once_and_restart_without_a_copy() {
    let project = seed().await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let config = config(dir.path(), &base);
    let gate = ReadOnlyGate::new();

    // (1) first start: copy, verify, marker, serve the obrain base.
    let source = migrator().source_counts().await.unwrap();
    println!("SOURCE per type: {source:?}");
    assert_eq!(source.nodes["Probe"], 2);
    assert_eq!(source.relationships["LINKS"], 3);
    let first = Counting {
        inner: migrator(),
        calls: AtomicUsize::new(0),
    };
    let backend = StorageBackend::from_config_in(&config, &first, &gate)
        .await
        .unwrap();
    assert!(
        first.calls.load(Ordering::SeqCst) >= 3,
        "source read, copy, target read"
    );
    assert!(base.join(DONE_MARKER).is_file());
    let read = backend
        .graph
        .get_project(project.id)
        .await
        .unwrap()
        .expect("the project seeded in Neo4j is served by the obrain store");
    assert_eq!(read.name, project.name);
    assert_eq!(read.slug, project.slug);
    drop(backend);

    // G7: zero quarantine — PO's own open of the migrated base repairs nothing.
    let b = base.clone();
    let store = tokio::task::spawn_blocking(move || ObrainGraphStore::open(b, Creation::Interdite))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        *store.rapport_d_ouverture(),
        RapportOuverture::default(),
        "nothing quarantined or repaired at open"
    );
    drop(store);

    // The neo4rs defect: -1 and -16 must come out negative, not 255 and 240.
    let probe = {
        let db = obrain_engine::ObrainDB::open_read_only(&base).unwrap();
        let total = source.nodes.values().sum::<usize>() as u64;
        (1..=total)
            .filter_map(|slot| db.store().get_node(obrain_common::types::NodeId(slot)))
            .find(|n| {
                n.properties.iter().any(|(k, v)| {
                    k.as_str() == "k"
                        && matches!(v, obrain_common::types::Value::String(s) if s.as_str() == "a")
                })
            })
            .expect("the Probe 'a' is in the target")
    };
    let int = |key: &str| {
        probe
            .properties
            .iter()
            .find(|(k, _)| k.as_str() == key)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(int("neg"), Some(obrain_common::types::Value::Int64(-1)));
    assert_eq!(int("small"), Some(obrain_common::types::Value::Int64(-16)));
    assert_eq!(
        int("big"),
        Some(obrain_common::types::Value::Int64(9007199254740993))
    );

    // Dates: datetimes as Neo4j says them (+01:00, to the microsecond and to the nanosecond), a date, and
    // the project's `created_at` read back through PO's own store.
    use obrain_common::types::Value;
    let when = "2026-11-20T10:00:00.123456+01:00";
    assert_eq!(int("when"), Some(Value::from(when)));
    let exact = "2026-11-20T10:00:00.123456789+01:00";
    assert_eq!(int("exact"), Some(Value::from(exact)));
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    let day = chrono::NaiveDate::from_ymd_opt(2026, 11, 20).unwrap();
    match int("day") {
        Some(Value::Date(d)) => {
            assert_eq!(
                i64::from(d.as_days()),
                day.signed_duration_since(epoch).num_days()
            )
        }
        other => panic!("`day` read back as {other:?}"),
    }
    assert_eq!(read.created_at, project.created_at);

    // The target counts (engine counters) equal the source, type by type.
    let target = migrator().target_counts(&base).await.unwrap();
    println!("TARGET per type: {target:?}");
    for (label, n) in &source.nodes {
        assert_eq!(target.nodes.get(label), Some(n), "label {label}");
    }
    for (kind, n) in &source.relationships {
        assert_eq!(target.relationships.get(kind), Some(n), "type {kind}");
    }

    // (2) restart: the marker is served, the migrator is never called.
    let second = Counting {
        inner: migrator(),
        calls: AtomicUsize::new(0),
    };
    let again = StorageBackend::from_config_in(&config, &second, &gate)
        .await
        .unwrap();
    assert_eq!(second.calls.load(Ordering::SeqCst), 0, "no copy on restart");
    let again = again.graph.get_project(project.id).await.unwrap().unwrap();
    assert_eq!(again.created_at, project.created_at);
}

#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn a_node_with_two_labels_leaves_po_on_the_source_with_the_cause() {
    seed().await;
    let g = graph().await;
    run(&g, "CREATE (:Probe:Other {k: 'two'})").await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let outcome = run_startup_migration(&request(&base), &migrator(), &scope)
        .await
        .unwrap();
    let StartupOutcome::StayOnSource { reason } = outcome else {
        panic!("a two-label node must keep PO on the source");
    };
    println!("REASON: {reason}");
    assert!(reason.contains("2 labels"), "{reason}");
    assert!(!base.join(DONE_MARKER).exists());
}

/// The source moves between the per-type read and the copy: the copy is
/// faithful to what it read (its own fingerprint passes), but the switch compares
/// it with the counts read BEFORE, and refuses by naming the label.
#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn an_injected_discrepancy_leaves_po_on_the_source_with_the_label_named() {
    seed().await;
    struct Drifting(Neo4jToObrain);
    #[async_trait::async_trait]
    impl Migrator for Drifting {
        async fn source_counts(&self) -> anyhow::Result<PerTypeCounts> {
            let counts = self.0.source_counts().await?;
            // The injected discrepancy: a node appears after the counts were read.
            run(&graph().await, "CREATE (:Probe {k: 'late'})").await;
            Ok(counts)
        }
        async fn copy(&self, dest: &Path) -> anyhow::Result<()> {
            self.0.copy(dest).await
        }
        async fn target_counts(&self, dest: &Path) -> anyhow::Result<PerTypeCounts> {
            self.0.target_counts(dest).await
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let outcome = run_startup_migration(&request(&base), &Drifting(migrator()), &scope)
        .await
        .unwrap();
    let StartupOutcome::StayOnSource { reason } = outcome else {
        panic!("a discrepancy must keep PO on the source");
    };
    println!("REASON: {reason}");
    assert!(reason.contains("Probe"), "the label is named: {reason}");
    assert!(!base.join(DONE_MARKER).exists(), "no marker was written");
    assert!(
        std::fs::read_dir(&base)
            .map(|mut d| d.next().is_none())
            .unwrap_or(true),
        "what the failed copy wrote was removed"
    );
}

#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn an_empty_source_migrates_to_an_empty_target() {
    let g = graph().await;
    wipe(&g).await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let as_it_is = Counting {
        inner: migrator(),
        calls: AtomicUsize::new(0),
    };
    let outcome = run_startup_migration(&request(&base), &as_it_is, &scope)
        .await
        .unwrap();
    assert!(
        matches!(outcome, StartupOutcome::ServeTarget { .. }),
        "{outcome:?}"
    );
}

/// What PO repairs in Neo4j each time it starts is repaired in the copy: an archived skill that holds nothing
/// is gone, a function has its stable key. On obrain, nothing makes these repairs.
#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn what_po_repairs_when_it_starts_is_repaired_in_the_copy() {
    seed().await;
    run(
        &graph().await,
        "CREATE (:Skill {id: 'gone', name: 'gone', status: 'archived'}) \
         CREATE (:Function {id: '/x/f.rs::f::3', name: 'f', file_path: '/x/f.rs', params: [], \
                            line_start: 3, line_end: 4})",
    )
    .await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let outcome = run_startup_migration(&request(&base), &migrator(), &scope).await;
    assert!(
        matches!(outcome, Ok(StartupOutcome::ServeTarget { .. })),
        "{outcome:?}"
    );
    let db = obrain_engine::ObrainDB::open_read_only(&base).unwrap();
    assert!(etiquettes::noeuds(&db, "Skill").is_empty());
    let functions = etiquettes::noeuds(&db, "Function");
    assert_eq!(functions.len(), 1);
    let function = db.get_node(functions[0]).unwrap();
    let key = function.get_property("stable_key").and_then(|k| k.as_str());
    assert!(key.is_some_and(|k| k.contains("f")), "{key:?}");
    assert!(!etiquettes::noeuds(&db, "DataMigration").is_empty());
}

/// The fingerprint layer alone: the copy is faithful, then the written base is
/// altered (same counts, one value changed). The per-type counts cannot see it;
/// the read-back must, and must name the label.
#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn a_tampered_target_fails_the_copy_on_the_fingerprint_with_the_label_named() {
    seed().await;
    let tamper: project_orchestrator::storage::migrator::AfterWrite = std::sync::Arc::new(|dest| {
        use obrain_common::types::{NodeId, Value};
        let db = obrain_engine::ObrainDB::open(dest).map_err(|e| anyhow::anyhow!("{e}"))?;
        let total = db.node_count() as u64;
        let slot = (1..=total)
            .find(|s| {
                db.store().get_node(NodeId(*s)).is_some_and(|n| {
                    n.properties.iter().any(|(k, v)| {
                        k.as_str() == "k" && matches!(v, Value::String(x) if x.as_str() == "a")
                    })
                })
            })
            .ok_or_else(|| anyhow::anyhow!("no Probe 'a' to tamper with"))?;
        db.set_node_property(NodeId(slot), "k", Value::from("tampered"));
        db.close().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(())
    });
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let m = migrator().with_after_write(tamper);
    let outcome = run_startup_migration(&request(&base), &m, &scope)
        .await
        .unwrap();
    let StartupOutcome::StayOnSource { reason } = outcome else {
        panic!("a tampered target must keep PO on the source");
    };
    println!("REASON: {reason}");
    assert!(reason.contains("fingerprint mismatch"), "{reason}");
    assert!(reason.contains("label 'Probe'"), "{reason}");
    assert!(!base.join(DONE_MARKER).exists());
}

/// A node deleted from the source between the identifiers read (phase A) and the
/// properties read (phase D) fails the copy by name; it is never written empty.
#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn a_node_deleted_during_the_copy_fails_it_by_name() {
    seed().await;
    let hook: project_orchestrator::storage::migrator::BeforeProperties =
        std::sync::Arc::new(|| {
            Box::pin(async {
                run(&graph().await, "MATCH (n:Other) DETACH DELETE n").await;
            })
        });
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let scope = gate.enter();
    let m = migrator().with_before_properties(hook);
    let outcome = run_startup_migration(&request(&base), &m, &scope)
        .await
        .unwrap();
    let StartupOutcome::StayOnSource { reason } = outcome else {
        panic!("a node deleted during the copy must keep PO on the source");
    };
    println!("REASON: {reason}");
    assert!(
        reason.contains("deleted from the source during the copy"),
        "{reason}"
    );
    assert!(!base.join(DONE_MARKER).exists());
}

async fn opened(base: &Path) -> ObrainGraphStore {
    let base = base.to_path_buf();
    let open = move || ObrainGraphStore::open(base, Creation::Interdite);
    tokio::task::spawn_blocking(open).await.unwrap().unwrap()
}

/// What is written on obrain after the switch: things of the project that came from Neo4j, tied to it by a
/// link here and by a name there.
struct Since {
    project: Uuid,
    plan: PlanNode,
    note: Note,
    vector: Vec<f32>,
    release: ReleaseNode,
    milestone: MilestoneNode,
}

impl Since {
    fn new(project: Uuid) -> Self {
        let at = chrono::DateTime::from_timestamp(1_790_000_000, 123_456_789).unwrap();
        let of = |what: serde_json::Value| {
            let common =
                serde_json::json!({"id": Uuid::new_v4(), "project_id": project, "created_at": at});
            let mut all = common.as_object().unwrap().clone();
            all.extend(what.as_object().unwrap().clone());
            serde_json::Value::Object(all)
        };
        let plan = serde_json::json!({"title": "since", "description": "written on obrain", "priority": 3,
            "status": "draft", "created_by": "someone"});
        let release = serde_json::json!({"version": "2.0", "title": "since", "status": "planned"});
        let milestone = serde_json::json!({"title": "since", "status": "open"});
        let mut note = Note::new(
            Some(project),
            NoteType::Tip,
            "said since".into(),
            "someone".into(),
        );
        note.created_at = at;
        Self {
            project,
            plan: serde_json::from_value(of(plan)).unwrap(),
            note,
            vector: (0..768).map(|n| 1.0 / (n + 3) as f32).collect(),
            release: serde_json::from_value(of(release)).unwrap(),
            milestone: serde_json::from_value(of(milestone)).unwrap(),
        }
    }

    async fn write(&self, store: &dyn GraphStore) {
        store.create_plan(&self.plan).await.unwrap();
        store.create_note(&self.note).await.unwrap();
        let project = self.project.to_string();
        store
            .link_note_to_entity(self.note.id, &EntityType::Project, &project, None, None)
            .await
            .unwrap();
        store
            .set_note_embedding(self.note.id, &self.vector, "a model")
            .await
            .unwrap();
        store.create_release(&self.release).await.unwrap();
        store.create_milestone(&self.milestone).await.unwrap();
        store
            .link_plan_to_project(self.plan.id, self.project)
            .await
            .unwrap();
    }

    /// All of it, as PO reads it.
    async fn read(&self, store: &dyn GraphStore) -> serde_json::Value {
        serde_json::json!({
            "project": store.get_project(self.project).await.unwrap(),
            "plan": store.get_plan(self.plan.id).await.unwrap(),
            "plans of the project": store.list_project_plans(self.project).await.unwrap(),
            "note": store.get_note(self.note.id).await.unwrap(),
            "anchors": store.get_note_anchors(self.note.id).await.unwrap(),
            "vector": store.get_note_embedding(self.note.id).await.unwrap(),
            "release": store.get_release(self.release.id).await.unwrap(),
            "releases of the project": store.list_project_releases(self.project).await.unwrap(),
            "milestones of the project": store.list_project_milestones(self.project).await.unwrap(),
        })
    }
}

/// What PO knows nothing of: each value as Neo4j says it, with its type.
async fn unknown_to_po(g: &Graph) -> Vec<String> {
    let mut said = Vec::new();
    for cypher in [
        "MATCH (n) WHERE n:Probe OR n:Other UNWIND keys(n) AS k \
         RETURN n.k + ' ' + k + ' ' + valueType(n[k]) + ' ' + toStringOrNull(n[k]) AS s ORDER BY s",
        "MATCH (n:Probe) RETURN n.k + ' ' + reduce(s = '', x IN n.l + n.vec | s + ' ' + toString(x)) AS s ORDER BY s",
        "MATCH (a)-[r:LINKS]->(b) RETURN a.k + b.k + coalesce(toString(r.w) + r.tag + valueType(r.at) \
         + toString(r.at), '') AS s ORDER BY s",
        "MATCH (p:Project)-[r:HAS_RELEASE]->(n) WHERE r.kept IS NOT NULL RETURN n.version + ' ' + r.kept AS s",
    ] {
        let mut rows = g.execute(query(cypher)).await.unwrap();
        while let Some(row) = rows.next().await.unwrap() {
            said.extend(row.get::<Option<String>>("s").unwrap());
        }
    }
    said
}

/// Copies the seeded Neo4j into a new base.
async fn switch(base: &Path, held: &ReadOnlyScope) {
    let switched = run_startup_migration(&request(base), &migrator(), held).await;
    let switched = switched.unwrap();
    assert!(
        matches!(switched, StartupOutcome::ServeTarget { .. }),
        "{switched:?}"
    );
}

#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn what_was_written_since_the_switch_goes_back_to_an_empty_neo4j() {
    let project = seed().await.id;
    let (since, mut before) = (Since::new(project), Since::new(project));
    before.release.version = "1.0".into();
    let g = graph().await;
    // A link that obrain keeps as a name, with something on it that PO does not write.
    let client = Neo4jClient::new(&uri(), "", "").await.unwrap();
    client.create_release(&before.release).await.unwrap();
    run(
        &g,
        "MATCH (:Project)-[r:HAS_RELEASE]->() SET r.kept = 'as it was'",
    )
    .await;
    let unknown = unknown_to_po(&g).await;
    assert!(
        unknown.len() > 15 && unknown.iter().any(|said| said.ends_with(" as it was")),
        "{unknown:?}"
    );
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let held = gate.enter();
    switch(&base, &held).await;
    let store = opened(&base).await;
    since.write(&store).await;
    let read = since.read(&store).await;
    store.close().await.unwrap();

    // Neo4j still has what it had at the switch: nothing is written over it.
    let refused = run_return(&base, &migrator(), &held).await.unwrap_err();
    assert!(
        format!("{refused:#}").contains("goes into an empty one"),
        "{refused:#}"
    );
    assert!(!base.join(RETURNED_MARKER).exists());
    wipe(&g).await;
    run_return(&base, &migrator(), &held).await.unwrap();
    assert!(base.join(RETURNED_MARKER).exists());

    assert_eq!(unknown_to_po(&g).await, unknown);
    assert_eq!(since.read(&client).await, read);

    // Given back once: this Neo4j is served again as it is, and no other in its place.
    run_return(&base, &migrator(), &held).await.unwrap();
    let marker = std::fs::read_to_string(base.join(RETURNED_MARKER)).unwrap();
    let mut marker: serde_json::Value = serde_json::from_str(&marker).unwrap();
    marker["given_to"]["neo4j"] = "another".into();
    std::fs::write(base.join(RETURNED_MARKER), marker.to_string()).unwrap();
    let refused = run_return(&base, &migrator(), &held).await.unwrap_err();
    assert!(
        format!("{refused:#}").contains("that one was another"),
        "{refused:#}"
    );
    // Removing migration.from must not skip the receiver check on restart.
    let mut plain = config(dir.path(), &base);
    plain.storage_backend = "default".into();
    plain.storage_migration.from = None;
    for _ in 0..2 {
        let start = StorageBackend::from_config_in(&plain, &migrator(), &gate).await;
        let error = start.err().expect("the receiving Neo4j must match");
        assert!(
            format!("{error:#}").contains("that one was another"),
            "{error:#}"
        );
    }
    assert_eq!(unknown_to_po(&g).await, unknown);
    assert_eq!(since.read(&client).await, read);
}

/// A way back that stops, wherever it does, leaves the base as it was: PO serves it again, or gives it back once
/// Neo4j is emptied of what it was given.
#[tokio::test]
#[ignore = "needs a throwaway Neo4j: PO_MIGRATION_TEST_NEO4J"]
async fn a_way_back_that_stops_is_made_again_from_the_same_base() {
    let since = Since::new(seed().await.id);
    let g = graph().await;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let gate = ReadOnlyGate::new();
    let held = gate.enter();
    switch(&base, &held).await;
    let store = opened(&base).await;
    since.write(&store).await;
    let read = since.read(&store).await;
    store.close().await.unwrap();
    wipe(&g).await;

    for stop in [
        "a batch of nodes",
        "a batch of links",
        "the comparison",
        "the documents",
    ] {
        let hook = Arc::new(move |step: &str| {
            anyhow::ensure!(step != stop, "stopped after {step}");
            Ok(())
        });
        let stopping = migrator().with_during_return(hook);
        let stopped = run_return(&base, &stopping, &held).await.unwrap_err();
        assert!(
            format!("{stopped:#}").contains(&format!("stopped after {stop}")),
            "{stopped:#}"
        );
        assert!(!base.join(RETURNED_MARKER).exists(), "{stop}");
        let again = run_return(&base, &migrator(), &held).await.unwrap_err();
        assert!(
            format!("{again:#}").contains("goes into an empty one"),
            "{stop}: {again:#}"
        );
        let store = opened(&base).await;
        assert_eq!(since.read(&store).await, read, "{stop}");
        store.close().await.unwrap();
        wipe(&g).await;
    }
    run_return(&base, &migrator(), &held).await.unwrap();
    let client = Neo4jClient::new(&uri(), "", "").await.unwrap();
    assert_eq!(since.read(&client).await, read);
}
