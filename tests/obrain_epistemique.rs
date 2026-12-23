//! The epistemic layer on obrain (`src/obrain/epistemique.rs`): what only this backend does. The
//! shared contract is in `tests/store_conformance.rs` (`obrain_epistemic`,
//! `obrain_consultation`). Here: the reopen, every write cut at every engine write then sent
//! again, what an unreadable node makes refuse, the far ends that leave with their own domain,
//! and the scopes on a base whose files, functions and the edges to them were drawn in the engine,
//! as a migration leaves them.
#![cfg(feature = "obrain-backend")]

use std::path::Path;

use chrono::{DateTime, TimeZone, Utc};
use obrain_common::types::{NodeId, Timestamp, Value, ZonedDatetime};
use obrain_core::graph::Direction;
use obrain_engine::ObrainDB;
use project_orchestrator::epistemic::model::{
    persona_after_outcome, CitedNode, ConsultBudget, ConsultOutcome, ConsultRun, ConsultRunUpdate,
    ConsultScope, ConsultStatus, ConsultTrace, ScopeEntities, VoiceSpend,
};
use project_orchestrator::epistemic::{
    Change, Deduction, EpistemicStatus, Ingestion, Observation, Source, SourceKind, Standing,
    TemporalFrame,
};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::models::NoteType;
use project_orchestrator::notes::{EntityType, Note};
use project_orchestrator::obrain::{
    methodes_qui_servent, refusees_note, refusees_protocolrun, Creation, Durabilite, Interruption,
    ObrainGraphStore, RapportOuverture, ValeurBrute, MARQUEUR_PO, SCHEMA_PO,
};
use project_orchestrator::protocol::{Protocol, ProtocolRun};
use project_orchestrator::reasoning::ReasoningTree;
use uuid::Uuid;

async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

async fn close(store: ObrainGraphStore) {
    store.close().await.unwrap();
}

/// Open the closed base with the engine itself, run `f`, and put PO's marker back.
async fn with_engine<T: Send + 'static>(
    base: &Path,
    f: impl FnOnce(&ObrainDB) -> T + Send + 'static,
) -> T {
    let base = base.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        let out = f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
        out
    })
    .await
    .unwrap()
}

fn node_of(db: &ObrainDB, label: &str, id: Uuid) -> NodeId {
    let voulu = id.to_string();
    db.store()
        .nodes_by_label(label)
        .into_iter()
        .find(|n| {
            db.get_node(*n)
                .and_then(|nd| {
                    nd.get_property("id")
                        .and_then(|v| v.as_str().map(String::from))
                })
                .as_deref()
                == Some(voulu.as_str())
        })
        .unwrap_or_else(|| panic!("no {label} {id}"))
}

/// The far ends of the edges of `type_` leaving the `label` node of this id.
fn targets(db: &ObrainDB, label: &str, id: Uuid, type_: &str) -> Vec<NodeId> {
    db.store()
        .edges_from(node_of(db, label, id), Direction::Outgoing)
        .into_iter()
        .filter(|(_, a)| db.get_edge(*a).is_some_and(|e| &*e.edge_type == type_))
        .map(|(cible, _)| cible)
        .collect()
}

fn copy_base(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_base(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_760_000_000 + seconds, 0).unwrap()
}

fn a_project(label: &str) -> ProjectNode {
    let id = Uuid::new_v4();
    ProjectNode {
        id,
        name: format!("{label} {id}"),
        slug: format!("{label}-{id}"),
        root_path: String::new(),
        description: None,
        created_at: at(0),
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

fn a_session(id: Uuid) -> ChatSessionNode {
    serde_json::from_value(serde_json::json!({
        "id": id,
        "cli_session_id": null,
        "project_slug": null,
        "cwd": "/tmp",
        "title": null,
        "model": "m",
        "created_at": at(0),
        "updated_at": at(0),
    }))
    .expect("a minimal session")
}

fn a_persona(project: Option<Uuid>, name: &str) -> PersonaNode {
    serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(),
        "project_id": project,
        "name": name,
        "status": "active",
        "energy": 0.5,
        "success_rate": 0.5,
        "activation_count": 0,
        "created_at": at(0),
    }))
    .expect("a minimal persona")
}

fn a_note(project: Option<Uuid>, content: &str) -> Note {
    Note::new(
        project,
        NoteType::Context,
        content.to_string(),
        "test".to_string(),
    )
}

fn a_decision(text: &str) -> DecisionNode {
    DecisionNode {
        id: Uuid::new_v4(),
        description: text.to_string(),
        rationale: "r".to_string(),
        alternatives: vec![],
        chosen_option: None,
        decided_by: "me".to_string(),
        decided_at: at(0),
        status: DecisionStatus::Accepted,
        embedding: None,
        embedding_model: None,
        scar_intensity: 0.0,
        sharing_consent: Default::default(),
    }
}

fn a_source(kind: SourceKind, motivated_by: Option<Uuid>) -> Source {
    Source {
        id: Uuid::new_v4(),
        kind,
        url: Some("https://example.org/a".to_string()),
        sha256: "sha".to_string(),
        retrieved_at: at(1),
        motivated_by,
    }
}

fn an_observation(ingestion: &Ingestion, statement: &str) -> Observation {
    let time = TemporalFrame {
        event_time: None,
        published_at: Some(at(1)),
        ingested_at: at(2),
        requested_at: None,
    };
    Observation::new(ingestion, statement, EpistemicStatus::Relu, time)
        .unwrap()
        .with_locator("§3")
}

fn a_run(scope: ConsultScope, parent: Uuid) -> ConsultRun {
    ConsultRun {
        id: Uuid::new_v4(),
        question: "où vit la politique ?".to_string(),
        scope,
        scope_reason: "repli".to_string(),
        status: ConsultStatus::Launched,
        budget: ConsultBudget {
            max_voices: 2,
            max_tokens_per_voice: Some(1_000),
            max_duration_secs: None,
        },
        spent: vec![],
        digest: None,
        motivated_by: parent,
        created_at: at(3),
        completed_at: None,
    }
}

fn spend(voice: Uuid, cost_usd: f64) -> VoiceSpend {
    VoiceSpend {
        session_id: voice,
        provider: "p".to_string(),
        model: "m".to_string(),
        input_tokens: 10,
        output_tokens: 5,
        cost_usd,
    }
}

// ============================================================================
// A small world, written one step at a time
// ============================================================================

/// The writes of this domain, in an order where each finds what it needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Source,
    Ingest,
    Old,
    New,
    Claim,
    Alert,
    Consult,
    Tree,
    Deliberate,
    Revoice,
    Contest,
    Settle,
    Withdraw,
    Restore,
    Finish,
}

const STEPS: [Step; 15] = [
    Step::Source,
    Step::Ingest,
    Step::Old,
    Step::New,
    Step::Claim,
    Step::Alert,
    Step::Consult,
    Step::Tree,
    Step::Deliberate,
    Step::Revoice,
    Step::Contest,
    Step::Settle,
    Step::Withdraw,
    Step::Restore,
    Step::Finish,
];

struct World {
    project: ProjectNode,
    parent: Uuid,
    voice: Uuid,
    second: Uuid,
    protocol: Protocol,
    protocol_run: ProtocolRun,
    source: Source,
    ingestion: Ingestion,
    old: Observation,
    new: Observation,
    claim: Deduction,
    alert: Deduction,
    run: ConsultRun,
    tree: ReasoningTree,
}

impl World {
    fn new() -> Self {
        let project = a_project("epistemique");
        let (parent, voice, second) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        let protocol = Protocol::new(Some(project.id), "p", Uuid::new_v4());
        let protocol_run = ProtocolRun::new(protocol.id, protocol.entry_state, "start");
        let cited = SourceKind::GraphNode {
            entity_type: "note".to_string(),
            entity_id: "n-1".to_string(),
        };
        let source = a_source(cited, Some(parent));
        let ingestion = Ingestion::new(&source, "test", at(2));
        let old = an_observation(&ingestion, "le seuil est 3");
        let new = an_observation(&ingestion, "le seuil est 5");
        let claim = Deduction::new("atteint à 3", "consult:p/m", 7, vec![old.id])
            .unwrap()
            .produced_by(voice);
        let alert = Deduction::new("alerte à 3", "notify", 1, vec![claim.id]).unwrap();
        let run = a_run(ConsultScope::Project(project.id), parent);
        let tree = ReasoningTree::new("pourquoi", Some(project.id));
        Self {
            project,
            parent,
            voice,
            second,
            protocol,
            protocol_run,
            source,
            ingestion,
            old,
            new,
            claim,
            alert,
            run,
            tree,
        }
    }

    /// What the domain stands on, written by the others.
    async fn found(&self, store: &ObrainGraphStore) {
        store.create_project(&self.project).await.unwrap();
        for s in [self.parent, self.voice, self.second] {
            store.create_chat_session(&a_session(s)).await.unwrap();
        }
        store.upsert_protocol(&self.protocol).await.unwrap();
        store.create_protocol_run(&self.protocol_run).await.unwrap();
    }

    async fn write(&self, store: &ObrainGraphStore, step: Step) -> anyhow::Result<()> {
        match step {
            Step::Source => store.create_epistemic_source(&self.source).await,
            Step::Ingest => store.create_ingestion(&self.ingestion).await,
            Step::Old => store.create_observation(&self.old).await,
            Step::New => store.create_observation(&self.new).await,
            Step::Claim => store.create_deduction(&self.claim).await,
            Step::Alert => store.create_deduction(&self.alert).await,
            Step::Consult => store.create_consult_run(&self.run).await,
            Step::Tree => store
                .persist_reasoning_tree(&self.tree, Some("ProtocolRun"), Some(self.protocol_run.id))
                .await
                .map(|_| ()),
            Step::Deliberate => {
                let update = ConsultRunUpdate {
                    status: Some(ConsultStatus::Deliberating),
                    spent: Some(vec![spend(self.voice, 0.25)]),
                    digest: Some(serde_json::json!({"conclusion": "partielle"})),
                    activated_tree: Some(self.tree.id),
                    add_voices: vec![self.voice, self.second],
                };
                self.update(store, &update).await
            }
            Step::Revoice => {
                let revoiced = self.claim.clone().produced_by(self.second);
                store.create_deduction(&revoiced).await
            }
            Step::Contest => self.contradict(store, true).await,
            Step::Settle => self.contradict(store, false).await,
            Step::Withdraw => store
                .set_retracted(self.old.id, true, "page retirée")
                .await
                .map(|_| ()),
            Step::Restore => store
                .set_retracted(self.old.id, false, "page revenue")
                .await
                .map(|_| ()),
            Step::Finish => {
                let update = ConsultRunUpdate {
                    status: Some(ConsultStatus::Completed),
                    spent: Some(vec![spend(self.voice, 0.25), spend(self.second, 0.5)]),
                    digest: Some(serde_json::json!({"conclusion": "dans policy.rs"})),
                    ..Default::default()
                };
                self.update(store, &update).await
            }
        }
    }

    async fn update(
        &self,
        store: &ObrainGraphStore,
        update: &ConsultRunUpdate,
    ) -> anyhow::Result<()> {
        store
            .update_consult_run(self.run.id, update)
            .await
            .map(|_| ())
    }

    async fn contradict(&self, store: &ObrainGraphStore, open: bool) -> anyhow::Result<()> {
        let cause = if open { "mesure" } else { "tranché" };
        store
            .set_contradiction(self.old.id, self.new.id, open, cause)
            .await
            .map(|_| ())
    }

    async fn picture(&self, store: &ObrainGraphStore) -> Picture {
        let mut standings = Vec::new();
        let mut journals = Vec::new();
        for id in [self.old.id, self.new.id, self.claim.id, self.alert.id] {
            standings.push(store.epistemic_standing(id).await.ok());
            journals.push(
                store
                    .revision_journal(id)
                    .await
                    .unwrap()
                    .into_iter()
                    .map(|e| (e.change, e.cause))
                    .collect(),
            );
        }
        let mut trace = store.get_consult_trace(self.run.id).await.unwrap();
        if let Some(t) = &mut trace {
            // Stamped by the clock: only its presence is comparable.
            t.run.completed_at = t.run.completed_at.map(|_| at(0));
        }
        let labels = [
            "Source",
            "Ingestion",
            "Observation",
            "Deduction",
            "RevisionEntry",
            "ConsultRun",
            "PersistedReasoningTree",
        ];
        Picture {
            standings,
            journals,
            trace,
            tree: store
                .get_run_reasoning_tree_id(self.protocol_run.id)
                .await
                .unwrap(),
            nodes: labels.map(|l| (l, store.noeuds_de_label_pour_test(l))),
        }
    }
}

/// Everything the domain answers about the world, and how many nodes it holds.
#[derive(Debug, Clone, PartialEq)]
struct Picture {
    standings: Vec<Option<Standing>>,
    journals: Vec<Vec<(Change, String)>>,
    trace: Option<ConsultTrace>,
    tree: Option<Uuid>,
    nodes: [(&'static str, usize); 7],
}

impl Picture {
    fn status(&self) -> Option<ConsultStatus> {
        self.trace.as_ref().map(|t| t.run.status)
    }
}

/// Each step is on disk as it was served; at the end, the world is the one that was written.
#[tokio::test]
async fn every_step_reads_the_same_after_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let mut store = open(&base).await;
    world.found(&store).await;
    for step in STEPS {
        world.write(&store, step).await.unwrap();
        let before = world.picture(&store).await;
        close(store).await;
        store = open(&base).await;
        assert_eq!(
            store.rapport_d_ouverture(),
            &RapportOuverture::default(),
            "{step:?}: nothing to repair"
        );
        assert_eq!(world.picture(&store).await, before, "{step:?}");
    }

    let last = world.picture(&store).await;
    assert_eq!(last.standings, vec![Some(Standing::Valid); 4]);
    assert_eq!(last.tree, Some(world.tree.id));
    assert_eq!(
        last.nodes.map(|(_, n)| n),
        [1, 1, 2, 2, 6, 1, 1],
        "two entries per contradiction change, one per withdrawal or restoration"
    );
    let trace = last.trace.unwrap();
    assert_eq!(trace.run.status, ConsultStatus::Completed);
    assert_eq!(trace.run.spent.len(), 2);
    assert_eq!(trace.run.question, world.run.question);
    assert_eq!(trace.parent_session, Some(world.parent));
    assert_eq!(
        trace.consulted,
        Some(ConsultScope::Project(world.project.id))
    );
    assert_eq!(trace.activated_tree, Some(world.tree.id));
    let mut voices = vec![world.voice, world.second];
    voices.sort();
    assert_eq!(trace.voices, voices);
    assert_eq!(trace.deductions.len(), 1, "the claim, not the alert");
    let told = &trace.deductions[0];
    assert_eq!(
        told.deduction,
        world.claim.clone().produced_by(world.second)
    );
    assert_eq!(
        told.cited,
        vec![CitedNode {
            observation_id: world.old.id,
            entity_type: "note".to_string(),
            entity_id: "n-1".to_string(),
            content_hash: "sha".to_string(),
        }]
    );
}

/// Every write of the domain, cut before each of its engine writes, reopened, sent again.
/// - A creation and a revision are on disk whole or not at all, their edges and both their
///   journal entries included.
/// - A rewrite may leave some of the new values, but a run is never final without the digest and
///   the spend it was closed with, and a deduction never has two producers.
/// - Sent again, each ends where the uninterrupted one does, and leaves nothing to repair.
#[tokio::test]
async fn every_write_cut_anywhere_is_whole_absent_or_can_be_sent_again() {
    let dir = tempfile::tempdir().unwrap();
    let world = World::new();
    // The picture after each step, on a base nothing interrupts.
    let store = open(&dir.path().join("reference")).await;
    world.found(&store).await;
    let mut pictures = vec![world.picture(&store).await];
    for step in STEPS {
        world.write(&store, step).await.unwrap();
        pictures.push(world.picture(&store).await);
    }
    close(store).await;

    let prepared = dir.path().join("prepared");
    let mut store = open(&prepared).await;
    world.found(&store).await;
    for (i, step) in STEPS.into_iter().enumerate() {
        close(store).await;
        let (before, after) = (&pictures[i], &pictures[i + 1]);
        let revision = matches!(
            step,
            Step::Contest | Step::Settle | Step::Withdraw | Step::Restore
        );
        let mut cuts = 0;
        for k in 1..100 {
            let base = dir.path().join(format!("{step:?}-{k}"));
            copy_base(&prepared, &base);
            let store = open(&base).await;
            store.interrompre_au_prochain(Interruption::AvantEtape(k));
            let whole = world.write(&store, step).await.is_ok();
            drop(store);
            if whole {
                break;
            }
            cuts += 1;

            let store = open(&base).await;
            let quoi = format!("{step:?} cut before its engine write {k}");
            assert_eq!(
                store.rapport_d_ouverture().en_quarantaine,
                Vec::<String>::new(),
                "{quoi}"
            );
            let left = world.picture(&store).await;
            match step {
                Step::Deliberate | Step::Finish => {
                    assert_eq!(left.status(), before.status(), "{quoi}: the status is last");
                    assert_eq!(left.nodes, before.nodes, "{quoi}");
                }
                Step::Revoice => {
                    let told = &left.trace.as_ref().unwrap().deductions;
                    assert!(told.len() <= 1, "{quoi}: {told:?}");
                    assert_eq!(left.standings, before.standings, "{quoi}");
                }
                _ => assert!(
                    left == *before || left == *after,
                    "{quoi}: neither whole nor absent\n{left:#?}"
                ),
            }
            // A revision already whole is not sent again: that would be a second revision.
            if !(revision && left == *after) {
                world.write(&store, step).await.unwrap();
            }
            assert_eq!(world.picture(&store).await, *after, "{quoi}: sent again");
            close(store).await;
            let store = open(&base).await;
            assert_eq!(
                store.rapport_d_ouverture(),
                &RapportOuverture::default(),
                "{quoi}: nothing left to repair"
            );
            assert_eq!(world.picture(&store).await, *after, "{quoi}: reopened");
            close(store).await;
            std::fs::remove_dir_all(&base).unwrap();
        }
        let least = match step {
            Step::Contest | Step::Settle => 17,
            Step::Revoice => 6,
            Step::Deliberate => 6,
            Step::Finish => 4,
            _ => 7,
        };
        assert!(cuts >= least, "{step:?}: only {cuts} cuts were reached");
        store = open(&prepared).await;
        world.write(&store, step).await.unwrap();
    }
    close(store).await;
}

/// A date as the migrator writes it.
fn zoned(d: DateTime<Utc>) -> Value {
    let micros = Timestamp::from_micros(d.timestamp_micros());
    Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(micros, 0))
}

/// Every date of the domain turned into the migrator's: the base reads the same.
#[tokio::test]
async fn a_base_with_the_dates_of_the_migrator_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    for step in STEPS {
        world.write(&store, step).await.unwrap();
    }
    let written = world.picture(&store).await;
    close(store).await;
    let labels: Vec<&str> = written.nodes.iter().map(|(l, _)| *l).collect();
    let turned = with_engine(&base, move |db| {
        let mut turned = 0;
        for n in labels.iter().flat_map(|l| db.store().nodes_by_label(l)) {
            for key in [
                "retrieved_at",
                "at",
                "published_at",
                "ingested_at",
                "created_at",
                "completed_at",
                "persisted_at",
            ] {
                let text = db.get_node(n).and_then(|nd| {
                    nd.get_property(key)
                        .and_then(|v| v.as_str().map(String::from))
                });
                if let Some(d) = text.and_then(|t| t.parse::<DateTime<Utc>>().ok()) {
                    db.set_node_property(n, key, zoned(d));
                    turned += 1;
                }
            }
        }
        turned
    })
    .await;
    assert_eq!(
        turned,
        1 + 1 + 2 * 2 + 6 + 2 + 2,
        "source, ingestion, observations, journal, run, tree"
    );
    let store = open(&base).await;
    assert_eq!(store.rapport_d_ouverture(), &RapportOuverture::default());
    assert_eq!(world.picture(&store).await, written);
}

/// Opening finishes a change that carries the mark, and nothing else: the entries of a migrated
/// base are read (their dates are the migrator's zoned ones), never acted upon, whatever the flag
/// or the edges say.
#[tokio::test]
async fn an_unmarked_entry_of_a_migrated_base_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    for step in &STEPS[..4] {
        world.write(&store, *step).await.unwrap();
    }
    close(store).await;
    // Two entries whose clock went backwards, and a lone side of a contradiction.
    let (old, new) = (world.old.id, world.new.id);
    with_engine(&base, move |db| {
        for (change, other, when) in [
            ("restored", None, at(50)),
            ("retracted", None, at(40)),
            ("contradiction_opened", Some(new), at(60)),
        ] {
            let e = db.create_node(&["RevisionEntry"]);
            db.set_node_property(e, "node_id", Value::from(old.to_string()));
            db.set_node_property(e, "change", Value::from(change));
            db.set_node_property(e, "cause", Value::from("migrée"));
            db.set_node_property(e, "at", zoned(when));
            if let Some(o) = other {
                db.set_node_property(e, "other_id", Value::from(o.to_string()));
            }
        }
    })
    .await;
    let store = open(&base).await;
    assert_eq!(store.rapport_d_ouverture(), &RapportOuverture::default());
    assert_eq!(
        store.epistemic_standing(old).await.unwrap(),
        Standing::Valid
    );
    let told: Vec<Change> = store
        .revision_journal(old)
        .await
        .unwrap()
        .into_iter()
        .map(|e| e.change)
        .collect();
    assert_eq!(
        told,
        vec![
            Change::Retracted,
            Change::Restored,
            Change::ContradictionOpened { with: new }
        ],
        "read in the order of their dates"
    );
    assert!(store.revision_journal(new).await.unwrap().is_empty());
}

// ============================================================================
// What an unreadable node makes refuse
// ============================================================================

fn refused(e: anyhow::Error, needle: &str) {
    let text = format!("{e:#}");
    assert!(text.contains(needle), "expected « {needle} » in: {text}");
}

/// A deduction that does not decode: what rests on it is not called valid, it is still named
/// among the deductions a revision reaches, its id is not taken again, and the trace of its
/// voice refuses rather than leave it out.
#[tokio::test]
async fn an_unreadable_deduction_is_never_passed_over_in_silence() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    for step in &STEPS[..9] {
        world.write(&store, *step).await.unwrap();
    }
    let (claim, alert) = (world.claim.id, world.alert.id);
    assert!(store.ecrire_propriete_brute_pour_test("Deduction", claim, "rule_version", None));
    close(store).await;

    let store = open(&base).await;
    let report = store.rapport_d_ouverture().en_quarantaine.join("\n");
    assert!(report.contains("rule_version"), "{report}");
    refused(
        store.epistemic_standing(claim).await.unwrap_err(),
        "réservé",
    );
    refused(
        store.epistemic_standing(alert).await.unwrap_err(),
        "n'a pas pu être lue",
    );
    refused(
        store.create_deduction(&world.claim).await.unwrap_err(),
        "réservé",
    );
    refused(
        store.get_consult_trace(world.run.id).await.unwrap_err(),
        "illisible",
    );
    let mut reached = store
        .set_retracted(world.old.id, true, "page retirée")
        .await
        .unwrap();
    reached.sort();
    let mut expected = vec![claim, alert];
    expected.sort();
    assert_eq!(reached, expected, "named, readable or not");
    // What does not depend on the unreadable premise is answered.
    store.set_retracted(alert, true, "x").await.unwrap();
    assert_eq!(
        store.epistemic_standing(alert).await.unwrap(),
        Standing::Retracted
    );
    store.set_retracted(alert, false, "y").await.unwrap();
    store
        .set_contradiction(alert, world.new.id, true, "z")
        .await
        .unwrap();
    assert_eq!(
        store.epistemic_standing(alert).await.unwrap(),
        Standing::ToRevalidate
    );
}

/// An unreadable journal entry makes the journal of its node refuse, and only that. An
/// unreadable run refuses its trace, its update and its id. A source that does not decode is
/// not a source to ingest.
#[tokio::test]
async fn an_unreadable_entry_run_or_source_refuses_what_it_would_shorten() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    for step in &STEPS[..11] {
        world.write(&store, *step).await.unwrap();
    }
    assert!(store.ecrire_propriete_brute_pour_test(
        "ConsultRun",
        world.run.id,
        "status",
        Some(ValeurBrute::Texte("rêveuse")),
    ));
    assert!(store.ecrire_propriete_brute_pour_test(
        "Source",
        world.source.id,
        "kind",
        Some(ValeurBrute::Entier(3)),
    ));
    close(store).await;
    let old = world.old.id;
    with_engine(&base, move |db| {
        for e in db.store().nodes_by_label("RevisionEntry") {
            let of = db.get_node(e).unwrap();
            if of.get_property("node_id").and_then(|v| v.as_str()) == Some(&old.to_string()) {
                db.set_node_property(e, "at", Value::from("hier"));
            }
        }
    })
    .await;

    let store = open(&base).await;
    assert_eq!(store.rapport_d_ouverture().en_quarantaine.len(), 3);
    refused(
        store.revision_journal(old).await.unwrap_err(),
        "journal serait incomplet",
    );
    assert_eq!(store.revision_journal(world.new.id).await.unwrap().len(), 1);
    assert_eq!(
        store.epistemic_standing(old).await.unwrap(),
        Standing::ToRevalidate
    );
    refused(
        store.get_consult_trace(world.run.id).await.unwrap_err(),
        "réservé",
    );
    refused(
        store.create_consult_run(&world.run).await.unwrap_err(),
        "réservé",
    );
    refused(
        store
            .update_consult_run(world.run.id, &ConsultRunUpdate::default())
            .await
            .unwrap_err(),
        "réservé",
    );
    refused(
        store.create_ingestion(&world.ingestion).await.unwrap_err(),
        "réservé",
    );
}

/// A far end its own domain quarantined is on disk: the trace that would lose it refuses, a
/// write that names it refuses by name. Once it is deleted, the edge went with it: the answer is
/// whole again, and a node written later under the same id is not the one the run named.
#[tokio::test]
async fn a_far_end_is_followed_until_its_domain_deletes_it() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    let persona = a_persona(Some(world.project.id), "consultée");
    store.create_persona(&persona).await.unwrap();
    let run = a_run(ConsultScope::Persona(persona.id), world.parent);
    store.create_consult_run(&run).await.unwrap();
    let voices = ConsultRunUpdate {
        add_voices: vec![world.voice],
        ..Default::default()
    };
    store.update_consult_run(run.id, &voices).await.unwrap();
    let whole = store.get_consult_trace(run.id).await.unwrap().unwrap();
    assert_eq!(whole.consulted, Some(ConsultScope::Persona(persona.id)));

    // The persona becomes unreadable.
    assert!(store.ecrire_propriete_brute_pour_test("Persona", persona.id, "status", None));
    close(store).await;
    let store = open(&base).await;
    refused(
        store.get_consult_trace(run.id).await.unwrap_err(),
        "illisibles",
    );
    refused(
        store
            .create_consult_run(&a_run(ConsultScope::Persona(persona.id), world.parent))
            .await
            .unwrap_err(),
        "réservé",
    );
    refused(
        store
            .record_persona_outcome(persona.id, ConsultOutcome::Success)
            .await
            .unwrap_err(),
        "réservé",
    );
    assert!(store.ecrire_propriete_brute_pour_test(
        "Persona",
        persona.id,
        "status",
        Some(ValeurBrute::Texte("active")),
    ));
    close(store).await;

    let store = open(&base).await;
    assert_eq!(
        store.get_consult_trace(run.id).await.unwrap().unwrap(),
        whole
    );
    store.delete_persona(persona.id).await.unwrap();
    assert!(store.delete_chat_session(world.voice).await.unwrap());
    let expect_gone = |t: ConsultTrace| {
        assert_eq!((t.consulted, t.voices), (None, vec![]));
        assert_eq!(t.parent_session, Some(world.parent));
        assert_eq!(t.run, whole.run, "the run keeps its own record");
    };
    expect_gone(store.get_consult_trace(run.id).await.unwrap().unwrap());
    store.create_persona(&persona).await.unwrap();
    store
        .create_chat_session(&a_session(world.voice))
        .await
        .unwrap();
    expect_gone(store.get_consult_trace(run.id).await.unwrap().unwrap());
    close(store).await;
    let store = open(&base).await;
    expect_gone(store.get_consult_trace(run.id).await.unwrap().unwrap());
}

/// An observation and a deduction do not share an id (Neo4j would write both nodes, and match
/// both under it).
#[tokio::test]
async fn an_id_is_an_observation_or_a_deduction() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let source = a_source(SourceKind::Page, None);
    let ingestion = Ingestion::new(&source, "test", at(2));
    let read = an_observation(&ingestion, "lu");
    store.create_epistemic_source(&source).await.unwrap();
    store.create_ingestion(&ingestion).await.unwrap();
    store.create_observation(&read).await.unwrap();
    let mut twin = Deduction::new("conclu", "r", 1, vec![read.id]).unwrap();
    twin.id = read.id;
    refused(
        store.create_deduction(&twin).await.unwrap_err(),
        "déjà celui d'une observation",
    );
    let concluded = Deduction::new("conclu", "r", 1, vec![read.id]).unwrap();
    store.create_deduction(&concluded).await.unwrap();
    let mut twin = an_observation(&ingestion, "lu aussi");
    twin.id = concluded.id;
    refused(
        store.create_observation(&twin).await.unwrap_err(),
        "déjà celui d'une déduction",
    );
}

// ============================================================================
// Reasoning trees
// ============================================================================

/// A tree is written once (`ON CREATE SET`): persisted again, it keeps its properties and its
/// date, and gets the link it lacked. An entity of another kind is skipped, the tree is kept.
/// The link goes with the run.
#[tokio::test]
async fn a_tree_is_written_once_and_linked_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let world = World::new();
    let store = open(&base).await;
    world.found(&store).await;
    let run = world.protocol_run.id;
    let note = a_note(None, "n");
    store.create_note(&note).await.unwrap();

    let first = ReasoningTree::new("premier", None);
    let second = ReasoningTree::new("second", None);
    store
        .persist_reasoning_tree(&first, Some("Plan"), Some(run))
        .await
        .unwrap();
    assert_eq!(store.get_run_reasoning_tree_id(run).await.unwrap(), None);
    store
        .persist_reasoning_tree(&second, Some("run"), Some(run))
        .await
        .unwrap();
    // `first` is older: linked now, it is not the last one persisted.
    let mut again = first.clone();
    again.request = "réécrit".to_string();
    for (kind, id) in [("ProtocolRun", run), ("note", note.id), ("note", note.id)] {
        store
            .persist_reasoning_tree(&again, Some(kind), Some(id))
            .await
            .unwrap();
    }
    assert_eq!(
        store.get_run_reasoning_tree_id(run).await.unwrap(),
        Some(second.id)
    );
    close(store).await;

    let (first_id, second_id) = (first.id, second.id);
    let (request, links) = with_engine(&base, move |db| {
        let n = db
            .get_node(node_of(db, "PersistedReasoningTree", first_id))
            .unwrap();
        (
            n.get_property("request")
                .and_then(|v| v.as_str().map(String::from)),
            [first_id, second_id]
                .map(|t| targets(db, "PersistedReasoningTree", t, "REASONING_FOR").len()),
        )
    })
    .await;
    assert_eq!(request.as_deref(), Some("premier"));
    assert_eq!(links, [2, 1], "the run and the note, each once; the run");

    let store = open(&base).await;
    assert_eq!(
        store.get_run_reasoning_tree_id(run).await.unwrap(),
        Some(second.id)
    );
    assert!(store.delete_protocol_run(run).await.unwrap());
    assert_eq!(store.get_run_reasoning_tree_id(run).await.unwrap(), None);
    assert_eq!(store.noeuds_de_label_pour_test("PersistedReasoningTree"), 2);
}

// ============================================================================
// Scopes
// ============================================================================

/// Two projects in one workspace, a persona on each, notes and decisions; the files, the
/// function and every edge to them drawn in the engine, as a migration leaves them. The numbers
/// are those of `scope_fixture` in `tests/store_conformance.rs`.
struct Scopes {
    workspace: Uuid,
    a: Uuid,
    b: Uuid,
    persona_a: Uuid,
    persona_b: Uuid,
    /// Of A: linked to its file, to its function, to nothing.
    notes_a: [Uuid; 3],
    note_b: Uuid,
    /// Of A: on its file, on nothing.
    decisions_a: [Uuid; 2],
    decision_b: Uuid,
    /// Of no project, on B's file.
    loose: Uuid,
    /// Of A by a task whose plan is A's and B's, on A's file.
    shared: Uuid,
    /// Of A, each on A's file and on B's.
    straddling_note: Uuid,
    straddling_decision: Uuid,
}

/// A task of a new plan of this project.
async fn a_task_of(store: &ObrainGraphStore, project: Uuid) -> Uuid {
    let plan = PlanNode {
        id: Uuid::new_v4(),
        title: "plan".to_string(),
        description: String::new(),
        status: PlanStatus::Draft,
        created_at: at(0),
        created_by: "test".to_string(),
        priority: 1,
        project_id: Some(project),
        execution_context: None,
        persona: None,
    };
    store.create_plan(&plan).await.unwrap();
    let task: TaskNode = serde_json::from_value(serde_json::json!({
        "id": Uuid::new_v4(),
        "title": "tâche",
        "description": "t",
        "status": "pending",
        "assigned_to": null,
        "priority": 1,
        "tags": [],
        "acceptance_criteria": [],
        "affected_files": [],
        "created_at": at(0),
    }))
    .expect("a minimal task");
    store.create_task(plan.id, &task).await.unwrap();
    task.id
}

async fn scopes(base: &Path) -> Scopes {
    let store = open(base).await;
    let workspace = WorkspaceNode {
        id: Uuid::new_v4(),
        name: "w".to_string(),
        slug: "w".to_string(),
        description: None,
        created_at: at(0),
        updated_at: None,
        metadata: serde_json::json!({}),
    };
    store.create_workspace(&workspace).await.unwrap();
    let (a, b) = (a_project("a"), a_project("b"));
    for p in [&a, &b] {
        store.create_project(p).await.unwrap();
        store
            .add_project_to_workspace(workspace.id, p.id)
            .await
            .unwrap();
    }
    let personas = [a_persona(Some(a.id), "a"), a_persona(Some(b.id), "b")];
    for p in &personas {
        store.create_persona(p).await.unwrap();
    }
    let mut notes = Vec::new();
    for (project, text) in [
        (Some(a.id), "fichier"),
        (Some(a.id), "fonction"),
        (Some(a.id), "rien"),
        (Some(b.id), "de B"),
        (None, "sans projet"),
        (Some(a.id), "à cheval"),
    ] {
        let n = a_note(project, text);
        store.create_note(&n).await.unwrap();
        notes.push(n.id);
    }
    let mut decisions = Vec::new();
    for (project, text) in [
        (Some(a.id), "fichier"),
        (Some(a.id), "rien"),
        (Some(b.id), "de B"),
        (Some(a.id), "à cheval"),
    ] {
        let d = a_decision(text);
        store.create_decision_global(&d, project).await.unwrap();
        decisions.push(d.id);
    }
    // Linked to A last: the plan names A in its property, and B by its edge alone.
    let task = a_task_of(&store, b.id).await;
    let plan = store.get_plan_id_for_task(task).await.unwrap().unwrap();
    store.link_plan_to_project(plan, a.id).await.unwrap();
    let shared = a_decision("partagée");
    store.create_decision(task, &shared).await.unwrap();
    decisions.insert(3, shared.id);
    close(store).await;

    let s = Scopes {
        workspace: workspace.id,
        a: a.id,
        b: b.id,
        persona_a: personas[0].id,
        persona_b: personas[1].id,
        notes_a: [notes[0], notes[1], notes[2]],
        note_b: notes[3],
        decisions_a: [decisions[0], decisions[1]],
        decision_b: decisions[2],
        loose: notes[4],
        shared: decisions[3],
        straddling_note: notes[5],
        straddling_decision: decisions[4],
    };
    with_engine(base, move |db| {
        let code = |label: &str, project: Uuid| {
            let n = db.create_node(&[label]);
            db.set_node_property(n, "project_id", Value::from(project.to_string()));
            n
        };
        let file_a = code("File", a.id);
        let file_b = code("File", b.id);
        for (n, path) in [(file_a, "/a/policy.rs"), (file_b, "/b/store.rs")] {
            db.set_node_property(n, "path", Value::from(path));
            db.set_node_property(n, "language", Value::from("rust"));
            db.set_node_property(n, "hash", Value::from("h"));
            db.set_node_property(n, "last_parsed", Value::from(at(0).to_rfc3339()));
        }
        // A function carries no project here, as one parsed before it was stamped.
        let function = db.create_node(&["Function"]);
        db.set_node_property(function, "id", Value::from("/a/policy.rs:decide:1"));
        for (persona, x, weight) in [
            (personas[0].id, file_a, Some(0.6)),
            (personas[0].id, function, Some(0.3)),
            (personas[1].id, file_b, Some(0.9)),
            (personas[1].id, file_a, Some(0.1)),
        ] {
            let e = db.create_edge(node_of(db, "Persona", persona), x, "KNOWS");
            if let Some(w) = weight {
                db.set_edge_property(e, "weight", Value::from(w));
            }
        }
        for (note, x) in [
            (notes[0], file_a),
            (notes[1], function),
            (notes[3], file_b),
            (notes[4], file_b),
            (notes[5], file_a),
            (notes[5], file_b),
        ] {
            db.create_edge(node_of(db, "Note", note), x, "LINKED_TO");
        }
        for (decision, x) in [
            (decisions[0], file_a),
            (decisions[2], file_b),
            (decisions[3], file_a),
            (decisions[4], file_a),
            (decisions[4], file_b),
        ] {
            db.create_edge(node_of(db, "Decision", decision), x, "AFFECTS");
        }
    })
    .await;
    s
}

fn found<const N: usize, const D: usize>(notes: [Uuid; N], decisions: [Uuid; D]) -> ScopeEntities {
    let sorted = |mut v: Vec<Uuid>| {
        v.sort();
        v
    };
    ScopeEntities {
        notes: sorted(notes.to_vec()),
        decisions: sorted(decisions.to_vec()),
    }
}

/// The three scopes, open and with each project excluded: an entity is out as soon as one
/// project it is attached to is, by its own `project_id`, by a task's plan, or by a file it is
/// linked to, known to the persona or not (the rule of PR #1465).
#[tokio::test]
async fn the_scopes_of_a_base_that_holds_code_follow_the_consent_rule() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = scopes(&base).await;
    let store = open(&base).await;
    let scope = |scope: ConsultScope, excluded: Vec<Uuid>| {
        let store = &store;
        async move { store.scope_entities(&scope, &excluded).await.unwrap() }
    };
    let [n_file, n_function, n_none] = s.notes_a;
    let [d_file, d_none] = s.decisions_a;
    let (astride_n, astride_d) = (s.straddling_note, s.straddling_decision);

    // Persona A knows A's file and its function.
    let persona_a = ConsultScope::Persona(s.persona_a);
    assert_eq!(
        scope(persona_a, vec![]).await,
        found(
            [n_file, n_function, astride_n],
            [d_file, s.shared, astride_d]
        )
    );
    assert_eq!(
        scope(persona_a, vec![s.b]).await,
        found([n_file, n_function], [d_file]),
        "what also touches B is out, though persona A does not know B's file"
    );
    assert_eq!(scope(persona_a, vec![s.a]).await, found([], []));

    // Persona B knows both files.
    let persona_b = ConsultScope::Persona(s.persona_b);
    assert_eq!(
        scope(persona_b, vec![]).await,
        found(
            [n_file, s.note_b, s.loose, astride_n],
            [d_file, s.decision_b, s.shared, astride_d]
        ),
        "a note of no project stays while nothing excludes it"
    );
    assert_eq!(
        scope(persona_b, vec![s.a]).await,
        found([s.note_b, s.loose], [s.decision_b])
    );
    assert_eq!(
        scope(persona_b, vec![s.b]).await,
        found([n_file], [d_file]),
        "the note of no project is on a file of B"
    );

    let project_a = ConsultScope::Project(s.a);
    assert_eq!(
        scope(project_a, vec![]).await,
        found(
            [n_file, n_function, n_none, astride_n],
            [d_file, d_none, s.shared, astride_d]
        ),
        "the shared decision belongs to A by its task"
    );
    assert_eq!(
        scope(project_a, vec![s.b]).await,
        found([n_file, n_function, n_none], [d_file, d_none])
    );
    assert_eq!(scope(project_a, vec![s.a]).await, found([], []));
    assert_eq!(
        scope(ConsultScope::Project(s.b), vec![]).await,
        found([s.note_b], [s.decision_b, s.shared])
    );

    let workspace = ConsultScope::Workspace(s.workspace);
    assert_eq!(
        scope(workspace, vec![]).await,
        found(
            [n_file, n_function, n_none, astride_n, s.note_b],
            [d_file, d_none, s.shared, astride_d, s.decision_b]
        )
    );
    assert_eq!(
        scope(workspace, vec![s.b]).await,
        found([n_file, n_function, n_none], [d_file, d_none])
    );
    for unknown in [
        ConsultScope::Persona(Uuid::new_v4()),
        ConsultScope::Project(Uuid::new_v4()),
        ConsultScope::Workspace(Uuid::new_v4()),
    ] {
        assert_eq!(scope(unknown, vec![]).await, found([], []));
    }
}

/// From notes and decisions to the personas that know what they touch, by cumulated weight: two
/// entities on one file are two paths, an id given twice counts once, an unknown id is ignored.
#[tokio::test]
async fn personas_are_ranked_by_what_they_know_of_the_entities() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = scopes(&base).await;
    let store = open(&base).await;
    let near = |ranked: Vec<(Uuid, f64)>, expected: &[(Uuid, f64)]| {
        assert_eq!(ranked.len(), expected.len(), "{ranked:?}");
        for ((id, weight), (e_id, e_weight)) in ranked.iter().zip(expected) {
            assert_eq!(id, e_id, "{ranked:?}");
            assert!((weight - e_weight).abs() < 1e-9, "{ranked:?}");
        }
    };
    let [n_file, n_function, n_none] = s.notes_a;
    let ids = [n_file, s.decisions_a[0], s.note_b, n_file, Uuid::new_v4()];
    near(
        store.personas_for_entities(&ids).await.unwrap(),
        &[(s.persona_a, 1.2), (s.persona_b, 1.1)],
    );
    near(
        store.personas_for_entities(&[n_function]).await.unwrap(),
        &[(s.persona_a, 0.3)],
    );
    near(store.personas_for_entities(&[n_none]).await.unwrap(), &[]);
    near(store.personas_for_entities(&[]).await.unwrap(), &[]);
}

/// A persona that knows nothing of the code has an empty scope, as one that is not there, and nothing leads
/// to it. From the first file it knows, what is linked to this one is in its scope and leads to it. The
/// scope of a project needs no persona.
#[tokio::test]
async fn a_persona_has_a_scope_from_the_first_file_it_knows() {
    let store = ObrainGraphStore::open_temporary().unwrap();
    let project = a_project("p");
    store.create_project(&project).await.unwrap();
    let file = FileNode {
        path: "/p/lib.rs".to_string(),
        language: "rust".to_string(),
        hash: "h".to_string(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    store.upsert_file(&file).await.unwrap();
    let persona = a_persona(Some(project.id), "p");
    store.create_persona(&persona).await.unwrap();
    let note = a_note(Some(project.id), "n");
    store.create_note(&note).await.unwrap();
    store
        .link_note_to_entity(note.id, &EntityType::File, &file.path, None, None)
        .await
        .unwrap();

    let read = |scope: ConsultScope| {
        let store = &store;
        async move {
            let scope = store.scope_entities(&scope, &[]).await.unwrap();
            let led = store
                .personas_for_entities(&[note.id, Uuid::new_v4()])
                .await;
            (scope, led.unwrap())
        }
    };
    let of_the_note = found([note.id], []);
    let nothing = (ScopeEntities::default(), vec![]);
    assert_eq!(read(ConsultScope::Persona(persona.id)).await, nothing);
    let of_the_project = (of_the_note.clone(), vec![]);
    assert_eq!(
        read(ConsultScope::Project(project.id)).await,
        of_the_project
    );
    store
        .add_persona_file(persona.id, &file.path, 0.5)
        .await
        .unwrap();
    let led = vec![(persona.id, 0.5)];
    let known = (of_the_note, led.clone());
    assert_eq!(read(ConsultScope::Persona(persona.id)).await, known);
    let unknown = (ScopeEntities::default(), led);
    assert_eq!(read(ConsultScope::Persona(Uuid::new_v4())).await, unknown);
}

/// What is in quarantine grants nothing, and still attaches: the project B, the plan or the task
/// that ties a decision to B can be unreadable, excluding B leaves that decision out all the same,
/// attached through its task or directly. A project whose very id does not read could be the
/// excluded one: refused, and only when there is a consent to check.
#[tokio::test]
async fn an_excluded_project_excludes_from_quarantine_too() {
    for (label, property) in [
        ("Project", "name"),
        ("Plan", "title"),
        ("Task", "status"),
        ("Project", "id"),
    ] {
        let case = format!("{label}.{property}");
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let s = scopes(&base).await;
        let [n_file, n_function, n_none] = s.notes_a;
        let [d_file, both] = s.decisions_a;
        let (a, b, shared) = (s.a, s.b, s.shared);
        with_engine(&base, move |db| {
            // `shared` is A's directly too, so that a quarantined task or plan does not take it
            // out of the scope; `both` is A's and B's, directly.
            let project_b = node_of(db, "Project", b);
            for (project, decision) in [(node_of(db, "Project", a), shared), (project_b, both)] {
                db.create_edge(project, node_of(db, "Decision", decision), "HAS_DECISION");
            }
            let broken = match label {
                "Project" => vec![project_b],
                _ => db.store().nodes_by_label(label),
            };
            for n in broken {
                db.set_node_property(n, property, Value::from(7i64));
            }
        })
        .await;
        let store = open(&base).await;
        let quarantined = store.rapport_d_ouverture().en_quarantaine.len();
        assert!(quarantined >= 1, "{case}");
        let project = ConsultScope::Project(s.a);
        assert_eq!(
            store.scope_entities(&project, &[]).await.unwrap(),
            found(
                [n_file, n_function, n_none, s.straddling_note],
                [d_file, both, s.shared, s.straddling_decision]
            ),
            "{case}"
        );
        for scope in [project, ConsultScope::Persona(s.persona_a)] {
            let whole = store.scope_entities(&scope, &[s.b]).await;
            if property == "id" {
                refused(
                    whole.unwrap_err(),
                    "le consentement ne peut pas être vérifié",
                );
                continue;
            }
            let notes = match scope {
                ConsultScope::Project(_) => vec![n_file, n_function, n_none],
                _ => vec![n_file, n_function],
            };
            let whole = whole.unwrap();
            assert_eq!(whole.decisions, [d_file], "{case} {scope:?}");
            assert_eq!(whole.notes.len(), notes.len(), "{case} {scope:?}");
            assert!(notes.iter().all(|n| whole.notes.contains(n)), "{case}");
        }
    }
}

/// A plan created in a project names it by a property, not by an edge: a decision of its tasks is
/// left out with that project all the same, and refused when the property does not read.
#[tokio::test]
async fn the_project_a_plan_names_excludes_as_one_it_is_linked_to() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let (a, b) = (a_project("a"), a_project("b"));
    let decision = a_decision("of a task of B");
    let store = open(&base).await;
    for p in [&a, &b] {
        store.create_project(p).await.unwrap();
    }
    let task = a_task_of(&store, b.id).await;
    store.create_decision(task, &decision).await.unwrap();
    // Held by A too, as a base written elsewhere may say.
    let held = ("Decision", decision.id);
    assert!(store.creer_arete_brute_pour_test(("Project", a.id), held, "HAS_DECISION"));
    close(store).await;
    let scope = ConsultScope::Project(a.id);
    for readable in [true, false] {
        if !readable {
            with_engine(&base, |db| {
                for plan in db.store().nodes_by_label("Plan") {
                    db.set_node_property(plan, "project_id", Value::from(7i64));
                }
            })
            .await;
        }
        let store = open(&base).await;
        assert_eq!(
            store.scope_entities(&scope, &[]).await.unwrap(),
            found([], [decision.id])
        );
        let without_b = store.scope_entities(&scope, &[b.id]).await;
        if readable {
            assert_eq!(without_b.unwrap(), found([], []));
        } else {
            refused(
                without_b.unwrap_err(),
                "le consentement ne peut pas être vérifié",
            );
        }
        close(store).await;
    }
}

/// A deletion takes the edges of an entity away, waits for its fsync, then lets the index forget
/// it. An entity that straddles the excluded project is out before and after: it is never seen in
/// between, still indexed and without the edge that excludes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scope_never_sees_half_a_deletion() {
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let s = scopes(&base).await;
    let slow = Durabilite::LenteAPourTest(1_500);
    let opening = move || ObrainGraphStore::open_avec(base, Creation::Permise, slow);
    let store = tokio::task::spawn_blocking(opening).await.unwrap().unwrap();
    let store = std::sync::Arc::new(store);
    let [n_file, n_function, n_none] = s.notes_a;
    let expected = found([n_file, n_function, n_none], s.decisions_a);
    let project = ConsultScope::Project(s.a);
    for note in [true, false] {
        let deletion = tokio::spawn({
            let store = store.clone();
            async move {
                if note {
                    assert!(store.delete_note(s.straddling_note).await.unwrap());
                } else {
                    store.delete_decision(s.straddling_decision).await.unwrap();
                }
            }
        });
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(!deletion.is_finished(), "it must be in its fsync");
        let seen = store.scope_entities(&project, &[s.b]).await.unwrap();
        assert_eq!(seen, expected, "note={note}");
        deletion.await.unwrap();
        let after = store.scope_entities(&project, &[s.b]).await.unwrap();
        assert_eq!(after, expected, "note={note}");
    }
}

// ============================================================================
// The outcome of a persona
// ============================================================================

/// One outcome is ONE change: cut before any of its engine writes, the persona is as it was or as
/// the outcome leaves it, never an energy that moved without its activation. Sent again after
/// that, it is a second outcome, with its own activation.
#[tokio::test]
async fn an_outcome_cut_anywhere_is_whole_or_absent() {
    let outcome = ConsultOutcome::Success;
    let read = |p: PersonaNode| {
        let stamped = p.last_activated.is_some() && p.last_activated == p.updated_at;
        (p.energy, p.success_rate, p.activation_count, stamped)
    };
    for k in 1..=12 {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let persona = a_persona(None, "p");
        let store = open(&base).await;
        store.create_persona(&persona).await.unwrap();
        let before = read(store.get_persona(persona.id).await.unwrap().unwrap());
        let once = persona_after_outcome(before.0, before.1, outcome);
        store.interrompre_au_prochain(Interruption::AvantEtape(k));
        if let Ok(done) = store.record_persona_outcome(persona.id, outcome).await {
            assert_eq!(done, once);
            // The marker, the five properties, the marker removed.
            assert_eq!(k, 8, "engine writes");
            return;
        }
        drop(store);
        let store = open(&base).await;
        let report = store.rapport_d_ouverture().clone();
        assert!(report.en_quarantaine.is_empty(), "k={k}: {report:?}");
        let found = read(store.get_persona(persona.id).await.unwrap().unwrap());
        let whole = (once.0, once.1, before.2 + 1, true);
        assert_eq!(found, if k == 1 { before } else { whole }, "k={k}");
        assert_eq!(report.mises_a_jour_achevees, usize::from(k > 1), "k={k}");

        let again = store.record_persona_outcome(persona.id, outcome).await;
        assert_eq!(
            again.unwrap(),
            persona_after_outcome(found.0, found.1, outcome),
            "k={k}"
        );
        let last = read(store.get_persona(persona.id).await.unwrap().unwrap());
        assert_eq!(last.2, found.2 + 1, "k={k}");
    }
    panic!("the cut never ran out of writes: raise the bound");
}

/// A migrated persona without `success_rate`: it reads 0.0, as Neo4j's decoder reads it, and its
/// first outcome starts from 0.5, as Neo4j's statement does. A rate that is not a number refuses,
/// and moves nothing.
#[tokio::test]
async fn the_first_outcome_of_a_persona_without_a_rate_starts_from_a_half() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let personas = [a_persona(None, "sans taux"), a_persona(None, "illisible")];
    let store = open(&base).await;
    for p in &personas {
        store.create_persona(p).await.unwrap();
    }
    close(store).await;
    let [without, unreadable] = [personas[0].id, personas[1].id];
    with_engine(&base, move |db| {
        db.remove_node_property(node_of(db, "Persona", without), "success_rate");
        for p in [without, unreadable] {
            db.set_node_property(node_of(db, "Persona", p), "energy", Value::from(0.5));
        }
        let broken = node_of(db, "Persona", unreadable);
        db.set_node_property(broken, "success_rate", Value::from("beaucoup"));
    })
    .await;
    let store = open(&base).await;
    let read = store.get_persona(without).await.unwrap().unwrap();
    assert_eq!((read.energy, read.success_rate), (0.5, 0.0));
    let (energy, rate) = store
        .record_persona_outcome(without, ConsultOutcome::Success)
        .await
        .unwrap();
    assert!((energy - 0.6).abs() < 1e-9 && (rate - 0.6).abs() < 1e-9);
    refused(
        store
            .record_persona_outcome(unreadable, ConsultOutcome::Success)
            .await
            .unwrap_err(),
        "success_rate",
    );
    let read = store.get_persona(unreadable).await.unwrap().unwrap();
    assert_eq!((read.energy, read.activation_count), (0.5, 0));
}

/// An update marker that does not read says the persona is half changed, and not into what: it is
/// in quarantine, never served as it stands.
#[tokio::test]
async fn a_persona_with_an_unreadable_marker_is_not_served() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    let whole = a_persona(None, "à moitié changée");
    let persona = whole.id;
    let store = open(&base).await;
    store.create_persona(&whole).await.unwrap();
    close(store).await;
    with_engine(&base, move |db| {
        let n = node_of(db, "Persona", persona);
        db.set_node_property(n, "_maj", Value::from("{ coupé"));
    })
    .await;
    let store = open(&base).await;
    let report = store.rapport_d_ouverture().clone();
    assert_eq!(report.en_quarantaine.len(), 1, "{report:?}");
    assert_eq!(report.mises_a_jour_achevees, 0);
    let outcome = store.record_persona_outcome(persona, ConsultOutcome::Success);
    assert!(outcome.await.is_err());
}

/// The registry says what the methods do.
#[test]
fn the_sixteen_methods_are_counted_as_serving() {
    let serving = methodes_qui_servent();
    for m in [
        "NoteStore::create_epistemic_source",
        "NoteStore::create_ingestion",
        "NoteStore::create_observation",
        "NoteStore::create_deduction",
        "NoteStore::set_retracted",
        "NoteStore::set_contradiction",
        "NoteStore::epistemic_standing",
        "NoteStore::revision_journal",
        "NoteStore::create_consult_run",
        "NoteStore::update_consult_run",
        "NoteStore::get_consult_trace",
        "NoteStore::scope_entities",
        "NoteStore::personas_for_entities",
        "NoteStore::record_persona_outcome",
        "ProtocolRunStore::persist_reasoning_tree",
        "ProtocolRunStore::get_run_reasoning_tree_id",
    ] {
        assert!(serving.contains(&m), "{m}");
        assert!(!refusees_note().contains(&m) && !refusees_protocolrun().contains(&m));
    }
}
