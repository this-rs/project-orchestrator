//! The neurons of the notes: how a thought goes from one to the next, what was useful together, and what is forgotten.
//!
//! - `GET   /api/notes/neurons/search`
//! - `POST  /api/notes/neurons/{reinforce,decay,heal-scars,archive-inactive}`
//! - `POST  /api/notes/{consolidate-memory,purge-auto-observed}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{create, run, serve};
use super::{Create, Domain, Entity, NoFilter, Resource, Result, Run, Served, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::graph::{ActivationResultPayload, PropagatedNote};
use crate::events::{GraphEvent, GraphEventType, GraphLayer, HybridEmitter};
use crate::neo4j::GraphStore;
use crate::neurons::forgetting::{
    archive_inactive_refusal, archive_inactive_synapses, DecayPolicy,
};
use crate::neurons::{ActivatedNote, ActivationSource, SpreadingActivationConfig};
use crate::notes::coactivation::coactivation_ids;
use crate::notes::purge::purge_auto_observed;
use crate::notes::{NoteImportance, NoteType};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "neurons",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let thoughts = Router::new()
        .route("/api/notes/neurons/search", get(think))
        .with_state(serve(state, Thoughts(state.clone())));
    let together = Router::new()
        .route("/api/notes/neurons/reinforce", post(create::<Together>))
        .with_state(serve(state, Together(state.clone())));
    let forgetting = Router::new()
        .route("/api/notes/neurons/decay", post(create::<Forgetting>))
        .with_state(serve(state, Forgetting(state.clone())));
    let scars = Router::new()
        .route("/api/notes/neurons/heal-scars", post(create::<Scars>))
        .with_state(serve(state, Scars(store())));
    let nowhere = Router::new()
        .route(
            "/api/notes/neurons/archive-inactive",
            post(create::<Nowhere>),
        )
        .with_state(serve(state, Nowhere(store())));
    let sleep = Router::new()
        .route("/api/notes/consolidate-memory", post(run::<Sleep>))
        .with_state(serve(state, Sleep(store())));
    let machines = Router::new()
        .route("/api/notes/purge-auto-observed", post(create::<Machines>))
        .with_state(serve(state, Machines(store())));
    let routes = thoughts
        .merge(together)
        .merge(forgetting)
        .merge(scars)
        .merge(nowhere)
        .merge(sleep)
        .merge(machines);
    vec![Entity::new("neuron", "neurons", routes)]
}

// ============================================================================
// Thinking of something
// ============================================================================

struct Thoughts(OrchestratorState);

/// Query parameters for neural search
#[derive(Deserialize)]
struct NeuronSearchQuery {
    query: String,
    project_slug: Option<String>,
    max_results: Option<usize>,
    max_hops: Option<usize>,
    min_score: Option<f64>,
}

/// What came to mind
#[derive(Serialize)]
struct Thought {
    results: Vec<Woken>,
    metadata: HowItSpread,
}

#[derive(Serialize)]
struct Woken {
    id: Uuid,
    content: String,
    note_type: NoteType,
    importance: NoteImportance,
    activation_score: f64,
    source: ActivationSource,
    energy: f64,
    tags: Vec<String>,
    project_id: Option<Uuid>,
}

#[derive(Serialize)]
struct HowItSpread {
    total_activated: usize,
    direct_matches: usize,
    propagated_matches: usize,
    query_time_ms: u64,
    max_hops: usize,
    min_score: f64,
}

fn is_direct(woken: &ActivatedNote) -> bool {
    matches!(woken.source, ActivationSource::Direct)
}

/// `GET` of the notes that a sentence wakes up, and of those that they wake up in turn, through their synapses.
async fn think(
    State(served): State<Served<Thoughts>>,
    Query(asked): Query<NeuronSearchQuery>,
) -> Result<Json<Thought>> {
    let state = &served.resource.0;
    let engine = state.orchestrator.activation_engine().ok_or_else(|| {
        let why = "Spreading activation unavailable: no embedding provider configured";
        AppError::BadRequest(why.into())
    })?;
    let project = match &asked.project_slug {
        Some(slug) => {
            let found = state.orchestrator.neo4j().get_project_by_slug(slug).await?;
            let lost = || AppError::NotFound(format!("Project not found: {slug}"));
            Some(found.ok_or_else(lost)?.id)
        }
        None => None,
    };
    let config = SpreadingActivationConfig {
        max_results: asked.max_results.unwrap_or(10),
        max_hops: asked.max_hops.unwrap_or(2),
        min_activation: asked.min_score.unwrap_or(0.1),
        ..Default::default()
    };

    let start = Instant::now();
    let woken = engine.activate(&asked.query, project, &config).await?;
    let query_time_ms = start.elapsed().as_millis() as u64;
    if let Some(project) = project {
        show_the_thought(served.events.clone(), &woken, asked.query, project);
    }

    let direct = woken.iter().filter(|w| is_direct(w)).count();
    Ok(Json(Thought {
        metadata: HowItSpread {
            total_activated: woken.len(),
            direct_matches: direct,
            propagated_matches: woken.len() - direct,
            query_time_ms,
            max_hops: config.max_hops,
            min_score: config.min_activation,
        },
        results: woken.into_iter().map(Woken::from).collect(),
    }))
}

impl From<ActivatedNote> for Woken {
    fn from(woken: ActivatedNote) -> Self {
        let ActivatedNote {
            note,
            activation_score,
            source,
            ..
        } = woken;
        Self {
            id: note.id,
            content: note.content,
            note_type: note.note_type,
            importance: note.importance,
            activation_score,
            source,
            energy: note.energy,
            tags: note.tags,
            project_id: note.project_id,
        }
    }
}

/// How long the screen has to see one phase of a thought before the next.
const PHASE: Duration = Duration::from_millis(50);

/// Those who look at the graph of the project see the thought go through it: the notes that the words woke up, at once;
/// those that they woke up, with the synapses that it took; then the end of it. The last two come behind the answer.
fn show_the_thought(
    events: Arc<HybridEmitter>,
    woken: &[ActivatedNote],
    query: String,
    project: Uuid,
) {
    let score = |w: &ActivatedNote| (w.note.id.to_string(), w.activation_score);
    let seen = |phase: &str| ActivationResultPayload {
        direct_ids: Vec::new(),
        propagated: Vec::new(),
        scores: HashMap::new(),
        active_edges: Vec::new(),
        query: query.clone(),
        phase: Some(phase.to_string()),
    };
    let direct = || woken.iter().filter(|w| is_direct(w));
    let first = ActivationResultPayload {
        direct_ids: direct().map(|w| w.note.id.to_string()).collect(),
        scores: direct().map(score).collect(),
        ..seen("direct")
    };

    let here: HashSet<Uuid> = woken.iter().map(|w| w.note.id).collect();
    let mut then = ActivationResultPayload {
        scores: woken.iter().map(score).collect(),
        ..seen("propagating")
    };
    for w in woken {
        if let ActivationSource::Propagated { via, .. } = &w.source {
            let id = w.note.id.to_string();
            // A synapse is shown when the thought holds both of its ends.
            if here.contains(via) {
                then.active_edges.push(format!("{via}-{id}"));
            }
            then.propagated.push(PropagatedNote {
                id,
                via: Some(via.to_string()),
                score: w.activation_score,
            });
        }
    }

    let last = seen("done");
    let project = project.to_string();
    events.emit_graph(GraphEvent::activation_result(first, project.clone()));
    tokio::spawn(async move {
        for phase in [then, last] {
            tokio::time::sleep(PHASE).await;
            events.emit_graph(GraphEvent::activation_result(phase, project.clone()));
        }
    });
}

// ============================================================================
// What was useful together
// ============================================================================

struct Together(OrchestratorState);

impl Resource for Together {
    type Parent = ();
    type Id = ();
}

/// Request to strengthen notes that were useful together
#[derive(Deserialize)]
struct ReinforceNeuronsBody {
    note_ids: Vec<Uuid>,
    energy_boost: Option<f64>,
    synapse_boost: Option<f64>,
}

/// All notes must exist and belong to one and the same known project: no
/// synapse (nor energy boost) across projects or with an unknown `project_id`.
/// `entries` holds `(note_id, project_id)` for notes that were found.
pub(crate) fn ensure_single_project(entries: &[(Uuid, Option<Uuid>)]) -> Result<Uuid> {
    let mut project: Option<Uuid> = None;
    for (id, pid) in entries {
        let pid = pid.ok_or_else(|| {
            AppError::BadRequest(format!("note {id} has no project_id: cannot be reinforced"))
        })?;
        match project {
            None => project = Some(pid),
            Some(p) if p == pid => {}
            Some(_) => {
                return Err(AppError::BadRequest(
                    "note_ids span several projects: reinforcement is per project".into(),
                ))
            }
        }
    }
    project.ok_or_else(|| AppError::BadRequest("note_ids is empty".into()))
}

impl Create for Together {
    type Request = ReinforceNeuronsBody;
    type Answer = Value;

    async fn create(&self, _: (), body: ReinforceNeuronsBody) -> Result<Written<Value>> {
        // Each once, in the order that they are told: a note that is told twice was not useful twice.
        let mut seen = HashSet::new();
        let mut notes = body.note_ids;
        notes.retain(|id| seen.insert(*id));
        if notes.len() < 2 {
            return Err(AppError::BadRequest(format!(
                "note_ids must contain at least 2 distinct UUIDs (got {})",
                notes.len()
            )));
        }
        let (energy, synapse) = (
            body.energy_boost.unwrap_or(0.2),
            body.synapse_boost.unwrap_or(0.05),
        );

        // The client chooses them: they are all there, in one project, before any is written.
        let store = self.0.orchestrator.neo4j();
        let mut entries = Vec::with_capacity(notes.len());
        for id in &notes {
            let found = store.get_note(*id).await?;
            let lost = || AppError::NotFound(format!("Note {id} not found"));
            entries.push((*id, found.ok_or_else(lost)?.project_id));
        }
        let project = ensure_single_project(&entries)?;

        for id in &notes {
            store.boost_energy(*id, energy).await?;
        }
        // Cut like every other co-activation: the energy above still reaches every note told.
        let wired = coactivation_ids(&notes);
        let reinforced = store.reinforce_synapses(&wired, synapse).await?;
        for id in &notes {
            let stronger = GraphEvent::reinforcement(id.to_string(), energy, project.to_string());
            self.0.event_bus.emit_graph(stronger);
        }
        Ok(Written::quietly(json!({
            "neurons_boosted": notes.len(),
            "synapses_reinforced": reinforced,
            "notes_wired": wired.len(),
            "energy_boost": energy,
            "synapse_boost": synapse,
        })))
    }
}

// ============================================================================
// What is forgotten
// ============================================================================

struct Forgetting(OrchestratorState);

impl Resource for Forgetting {
    type Parent = ();
    type Id = ();
}

/// Request to let the synapses fade
#[derive(Deserialize)]
struct DecaySynapsesBody {
    decay_amount: Option<f64>,
    prune_threshold: Option<f64>,
}

impl Create for Forgetting {
    type Request = DecaySynapsesBody;
    type Answer = Value;

    async fn create(&self, _: (), body: DecaySynapsesBody) -> Result<Written<Value>> {
        let (decay, prune) = (
            body.decay_amount.unwrap_or(0.01),
            body.prune_threshold.unwrap_or(0.1),
        );
        let policy = DecayPolicy::legacy(decay, prune);
        let report = self.0.orchestrator.neo4j().decay_synapses(&policy).await?;
        let faded = json!({
            "synapses_decayed": report.decayed,
            "synapses_pruned": report.archived,
            "decay_amount": decay,
            "prune_threshold": prune,
        });
        // Which synapses went is not known here: those who look at the graph read its neurons again.
        if report.archived > 0 {
            let changed = GraphEvent::node(
                GraphEventType::CommunityChanged,
                GraphLayer::Neural,
                "decay_synapses",
                "global",
            );
            self.0
                .event_bus
                .emit_graph(changed.with_delta(faded.clone()));
        }
        Ok(Written::quietly(faded))
    }
}

struct Scars(Arc<dyn GraphStore>);

impl Resource for Scars {
    type Parent = ();
    type Id = ();
}

/// Request to heal a note or a decision
#[derive(Deserialize)]
struct HealScarsBody {
    node_id: Uuid,
}

/// Takes its scars from a note or a decision that a bad reasoning was wrongly blamed on.
impl Create for Scars {
    type Request = HealScarsBody;
    type Answer = Value;

    async fn create(&self, _: (), body: HealScarsBody) -> Result<Written<Value>> {
        let healed = self.0.heal_scars(body.node_id).await?;
        Ok(Written::quietly(
            json!({"healed": healed, "node_id": body.node_id}),
        ))
    }
}

/// What a clean-up is about, and whether it only counts.
#[derive(Deserialize)]
struct CleanUp {
    /// Absent: the whole instance.
    project_id: Option<Uuid>,
    /// `true` (the default) reports and writes nothing: a question is not answered with a write.
    dry_run: Option<bool>,
}

/// The synapses that lead nowhere: one end is obsolete or archived, a stale note keeps its own. They are archived as
/// `:FORGOTTEN`, never deleted; those that were reinforced enough to be kept for ever are counted apart. Writing asks for
/// a project: the whole instance is only counted.
struct Nowhere(Arc<dyn GraphStore>);

impl Resource for Nowhere {
    type Parent = ();
    type Id = ();
}

impl Create for Nowhere {
    type Request = CleanUp;
    type Answer = Value;

    async fn create(&self, _: (), body: CleanUp) -> Result<Written<Value>> {
        let (project, dry_run) = (body.project_id, body.dry_run.unwrap_or(true));
        if let Some(refusal) = archive_inactive_refusal(project, dry_run) {
            return Err(AppError::BadRequest(refusal));
        }
        let report = archive_inactive_synapses(self.0.as_ref(), project, dry_run);
        Ok(Written::quietly(report.await?))
    }
}

/// The notes that a heuristic wrote, which the graph cannot tell from those of a person: how many, and, when it is asked
/// to write, those that no person has confirmed are archived.
struct Machines(Arc<dyn GraphStore>);

impl Resource for Machines {
    type Parent = ();
    type Id = ();
}

impl Create for Machines {
    type Request = CleanUp;
    type Answer = Value;

    async fn create(&self, _: (), body: CleanUp) -> Result<Written<Value>> {
        let dry_run = body.dry_run.unwrap_or(true);
        let report = purge_auto_observed(self.0.as_ref(), body.project_id, dry_run);
        Ok(Written::quietly(report.await?))
    }
}

/// What a night does to the memory: what is often used is kept longer (ephemeral, operational, consolidated), and what is
/// ephemeral and was left alone for two days is archived.
struct Sleep(Arc<dyn GraphStore>);

impl Resource for Sleep {
    type Parent = ();
    type Id = ();
}

impl Run for Sleep {
    type Filter = NoFilter;
    type Answer = Value;

    async fn run(&self, _: (), _: NoFilter) -> Result<Value> {
        let (promoted, archived) = self.0.consolidate_memory().await?;
        let all = promoted + archived;
        Ok(json!({"promoted": promoted, "archived": archived, "total_processed": all}))
    }
}
