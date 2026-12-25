//! The decisions: taken during a task or outside any, what each changes, and which it replaces.
//!
//! - `POST              /api/tasks/{task_id}/decisions`
//! - `GET/POST          /api/decisions`
//! - `GET               /api/decisions/search`
//! - `GET               /api/decisions/search-semantic`
//! - `GET               /api/decisions/affecting`
//! - `GET               /api/decisions/timeline`
//! - `GET/PATCH/DELETE  /api/decisions/{decision_id}`
//! - `GET/POST/DELETE   /api/decisions/{decision_id}/affects`
//! - `DELETE            /api/decisions/{decision_id}/affects/{entity_type}/{entity_id}`
//! - `POST              /api/decisions/{new_id}/supersedes/{old_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use super::{act, change, delete, draw, erase, list, read, serve, sign};
use super::{
    Act, Caller, Change, Delete, Domain, Draw, Entity, Erase, List, NoFilter, Read, Resource,
    Result, Sign, Written,
};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::events::graph::{GraphEventType, GraphLayer};
use crate::events::{CrudAction, CrudEvent, EntityType, GraphEvent};
use crate::graph::algorithms::add_thermal_noise;
use crate::neo4j::models::{
    AffectsRelation, DecisionListItem, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use crate::neo4j::GraphStore;
use crate::notes;
use crate::plan::models::{CreateDecisionRequest, CreateGlobalDecisionRequest, DecisionSearchHit};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "decisions",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let of_tasks = Router::new()
        .route("/api/tasks/{task_id}/decisions", post(sign::<OfTask>))
        .with_state(serve(state, OfTask(state.clone())));
    let decisions = Router::new()
        .route(
            "/api/decisions",
            get(list::<Decisions>).post(sign::<Decisions>),
        )
        .route(
            "/api/decisions/{decision_id}",
            get(read::<Decisions>)
                .patch(change::<Decisions>)
                .delete(delete::<Decisions>),
        )
        .with_state(serve(state, Decisions(state.clone())));
    let found = Router::new()
        .route("/api/decisions/search", get(list::<Found>))
        .with_state(serve(state, Found(state.clone())));
    let near = Router::new()
        .route("/api/decisions/search-semantic", get(list::<Near>))
        .with_state(serve(state, Near(state.clone())));
    let affecting = Router::new()
        .route("/api/decisions/affecting", get(list::<Affecting>))
        .with_state(serve(state, Affecting(store())));
    let timeline = Router::new()
        .route("/api/decisions/timeline", get(list::<Timeline>))
        .with_state(serve(state, Timeline(store())));
    let affects = Router::new()
        .route(
            "/api/decisions/{decision_id}/affects",
            get(list::<Affects>)
                .post(draw::<Affects>)
                .delete(erase::<Affects>),
        )
        .with_state(serve(state, Affects(store())));
    let affects_named = Router::new()
        .route(
            "/api/decisions/{decision_id}/affects/{entity_type}/{entity_id}",
            axum::routing::delete(erase::<AffectsNamed>),
        )
        .with_state(serve(state, AffectsNamed(Affects(store()))));
    let supersedes = Router::new()
        .route(
            "/api/decisions/{new_id}/supersedes/{old_id}",
            post(act::<Supersedes>),
        )
        .with_state(serve(state, Supersedes(store())));
    let routes = of_tasks
        .merge(decisions)
        .merge(found)
        .merge(near)
        .merge(affecting)
        .merge(timeline)
        .merge(affects)
        .merge(affects_named)
        .merge(supersedes);
    vec![Entity::new("decision", "decisions", routes)]
}

fn event(id: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Decision, action, id.to_string())
}

// ============================================================================
// Taking one
// ============================================================================

struct OfTask(OrchestratorState);

impl Resource for OfTask {
    type Parent = Uuid;
    type Id = Uuid;
}

impl Sign for OfTask {
    type Request = CreateDecisionRequest;
    type Answer = DecisionNode;

    async fn sign(
        &self,
        task: Uuid,
        req: CreateDecisionRequest,
        by: Caller,
    ) -> Result<Written<DecisionNode>> {
        let (run, author) = (req.run_id, by.author(&self.0, "agent").await);
        let plans = self.0.orchestrator.plan_manager();
        let (answer, event) = plans.add_decision(task, req, &author).await?;

        let store = self.0.orchestrator.neo4j_arc();
        let project = store.get_project_for_task(task).await.ok().flatten();
        let project = project.map(|p| p.id);
        // The run that is told, or else the one that the project is in.
        let run = match (run, project) {
            (None, Some(project)) => store.find_active_run_for_project(project).await.ok(),
            (told, _) => Some(told),
        };
        follow(store, answer.id, project, run.flatten()).await;
        Ok(Written {
            answer,
            events: vec![event],
        })
    }
}

struct Decisions(OrchestratorState);

impl Resource for Decisions {
    type Parent = ();
    type Id = Uuid;
}

/// A choice made outside any plan has no task to go under. It says what project it is about, when it knows: it is then
/// among the decisions of that project, which has to be there.
impl Sign for Decisions {
    type Request = CreateGlobalDecisionRequest;
    type Answer = DecisionNode;

    async fn sign(
        &self,
        _: (),
        req: CreateGlobalDecisionRequest,
        by: Caller,
    ) -> Result<Written<DecisionNode>> {
        let (project, run) = (req.project_id, req.run_id);
        let author = by.author(&self.0, "agent").await;
        let plans = self.0.orchestrator.plan_manager();
        let (answer, event) = plans.add_decision_global(req, &author).await?;
        let store = self.0.orchestrator.neo4j_arc();
        follow(store, answer.id, project, run).await;
        Ok(Written {
            answer,
            events: vec![event],
        })
    }
}

/// What comes with a decision, and cannot undo it: the run that it was taken in, and, behind the answer, the personas
/// that know its project.
async fn follow(
    store: Arc<dyn GraphStore>,
    decision: Uuid,
    project: Option<Uuid>,
    run: Option<Uuid>,
) {
    if let Some(run) = run {
        let produced = store.create_produced_during("Decision", decision, run);
        if let Err(error) = produced.await {
            tracing::warn!(%decision, %run, %error, "Failed to create PRODUCED_DURING relation for decision");
        }
    }
    if let Some(project) = project {
        tokio::spawn(async move { teach_personas(store.as_ref(), decision, project).await });
    }
}

/// Links a decision to the personas that are relevant to it in a project, and says how many. The graph may fail to
/// answer: the decision is made all the same.
pub(crate) async fn teach_personas(store: &dyn GraphStore, decision: Uuid, project: Uuid) -> usize {
    let relevant = store.find_relevant_personas_for_decision(decision, project);
    let relevant = match relevant.await {
        Ok(relevant) => relevant,
        Err(error) => {
            tracing::debug!(%project, %error, "Growth hook: no persona could be found for a decision");
            return 0;
        }
    };
    for (persona, weight) in &relevant {
        let weight = (weight * 0.8).max(0.3);
        let linked = store.auto_link_decision_to_persona(*persona, decision, weight);
        if let Err(error) = linked.await {
            tracing::debug!(%persona, %decision, %error, "Growth hook: a decision could not be linked");
        }
    }
    relevant.len()
}

// ============================================================================
// Reading them, changing one
// ============================================================================

/// Query parameters for listing decisions by status
#[derive(Deserialize)]
struct OfStatus {
    /// Required: proposed, accepted, deprecated or superseded.
    status: Option<String>,
    /// Those of one project: it wins over the workspace.
    project_id: Option<Uuid>,
    /// Those of the projects of one workspace. All of them when it is empty.
    workspace_slug: Option<String>,
    #[serde(flatten)]
    page: PaginationParams,
}

impl List for Decisions {
    type Filter = OfStatus;
    type Answer = PaginatedResponse<DecisionListItem>;

    async fn list(&self, _: (), wanted: OfStatus) -> Result<PaginatedResponse<DecisionListItem>> {
        let refused = |why: String| AppError::BadRequest(why);
        let status = wanted.status.as_deref().map(str::trim);
        let status = status
            .filter(|status| !status.is_empty())
            .ok_or_else(|| refused("status is required (e.g. status=proposed)".into()))?;
        let status: DecisionStatus = status
            .parse()
            .map_err(|_| refused(format!("Invalid decision status: {status}")))?;
        let (limit, offset) = (wanted.page.limit.clamp(1, 200), wanted.page.offset);
        let workspace = normalize_slug(wanted.workspace_slug.as_deref());
        let store = self.0.orchestrator.neo4j();
        let listed =
            store.list_decisions_by_status(status, wanted.project_id, workspace, limit, offset);
        let (items, total) = listed.await?;
        Ok(PaginatedResponse::new(items, total, limit, offset))
    }
}

impl Read for Decisions {
    type Filter = NoFilter;
    type Answer = DecisionNode;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<DecisionNode> {
        let found = self.0.orchestrator.neo4j().get_decision(id).await?;
        found.ok_or_else(not_found)
    }
}

fn not_found() -> AppError {
    AppError::NotFound("Decision not found".into())
}

/// Request to update a decision
#[derive(Deserialize)]
struct UpdateDecisionRequest {
    description: Option<String>,
    rationale: Option<String>,
    chosen_option: Option<String>,
    status: Option<DecisionStatus>,
}

impl Change for Decisions {
    type Request = UpdateDecisionRequest;

    async fn change(&self, id: Uuid, req: UpdateDecisionRequest) -> Result<Vec<CrudEvent>> {
        let plans = self.0.orchestrator.plan_manager();
        let (description, rationale) = (req.description, req.rationale);
        let changed =
            plans.update_decision(id, description, rationale, req.chosen_option, req.status);
        match changed.await? {
            Some(_) => Ok(vec![event(id, CrudAction::Updated)]),
            None => Err(not_found()),
        }
    }
}

impl Delete for Decisions {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        let orchestrator = &self.0.orchestrator;
        orchestrator.neo4j().delete_decision(id).await?;
        // Left there, what is searched of it would take the place of another in what a search finds.
        let document = id.to_string();
        if let Err(error) = orchestrator.meili().delete_decision(&document).await {
            tracing::warn!(decision = %id, %error, "A deleted decision is still in the search");
        }
        Ok(event(id, CrudAction::Deleted))
    }
}

struct Timeline(Arc<dyn GraphStore>);

impl Resource for Timeline {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for the timeline of the decisions
#[derive(Deserialize)]
struct Period {
    task_id: Option<Uuid>,
    from: Option<String>,
    to: Option<String>,
}

impl List for Timeline {
    type Filter = Period;
    type Answer = Vec<DecisionTimelineEntry>;

    async fn list(&self, _: (), of: Period) -> Result<Vec<DecisionTimelineEntry>> {
        let (from, to) = (of.from.as_deref(), of.to.as_deref());
        Ok(self.0.get_decision_timeline(of.task_id, from, to).await?)
    }
}

// ============================================================================
// Looking for them
// ============================================================================

/// By their words.
struct Found(OrchestratorState);

impl Resource for Found {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for searching the decisions
#[derive(Deserialize)]
struct Words {
    q: String,
    limit: Option<usize>,
    /// Those of a project: it wins over the workspace.
    project_slug: Option<String>,
    /// Those of all the projects of a workspace.
    workspace_slug: Option<String>,
}

impl List for Found {
    type Filter = Words;
    type Answer = Vec<DecisionNode>;

    async fn list(&self, _: (), of: Words) -> Result<Vec<DecisionNode>> {
        let limit = of.limit.unwrap_or(10);
        let plans = self.0.orchestrator.plan_manager();
        if let (None, Some(slug)) = (&of.project_slug, &of.workspace_slug) {
            let store = self.0.orchestrator.neo4j();
            let workspace = store.get_workspace_by_slug(slug).await?;
            let workspace = workspace
                .ok_or_else(|| AppError::NotFound(format!("Workspace not found: {slug}")))?;
            let projects = store.list_workspace_projects(workspace.id).await?;
            let slugs: Vec<String> = projects.into_iter().map(|p| p.slug).collect();
            let found = plans.search_decisions_in_workspace(&of.q, limit, &slugs);
            return Ok(found.await?);
        }
        let found = plans.search_decisions(&of.q, limit, of.project_slug.as_deref());
        Ok(found.await?)
    }
}

/// By their meaning.
struct Near(OrchestratorState);

impl Resource for Near {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for searching the decisions by meaning
#[derive(Deserialize)]
struct Meaning {
    query: String,
    limit: Option<usize>,
    project_id: Option<String>,
    /// From 0 to 1: some noise on the scores, to find what is a little further.
    temperature: Option<f64>,
}

impl List for Near {
    type Filter = Meaning;
    type Answer = Vec<DecisionSearchHit>;

    async fn list(&self, _: (), of: Meaning) -> Result<Vec<DecisionSearchHit>> {
        let limit = of.limit.unwrap_or(10);
        let plans = self.0.orchestrator.plan_manager();
        let project = of.project_id.as_deref();
        let found = plans.search_decisions_semantic(&of.query, limit, project);
        let found = found.await?;
        let Some(temperature) = of.temperature.filter(|t| *t > 0.0) else {
            return Ok(found);
        };
        let mut scored: Vec<(DecisionSearchHit, f64)> = found
            .into_iter()
            .map(|hit| {
                let score = hit.score;
                (hit, score)
            })
            .collect();
        add_thermal_noise(&mut scored, temperature);
        let noisy = |(hit, score)| DecisionSearchHit { score, ..hit };
        Ok(scored.into_iter().map(noisy).collect())
    }
}

// ============================================================================
// What they change
// ============================================================================

struct Affecting(Arc<dyn GraphStore>);

impl Resource for Affecting {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for the decisions that change an entity
#[derive(Deserialize)]
struct Affected {
    entity_type: String,
    entity_id: String,
    /// `accepted` when it is not told.
    status: Option<String>,
}

impl List for Affecting {
    type Filter = Affected;
    type Answer = Vec<DecisionNode>;

    async fn list(&self, _: (), of: Affected) -> Result<Vec<DecisionNode>> {
        let (kind, id, status) = (&of.entity_type, &of.entity_id, of.status.as_deref());
        is_a_kind(kind)?;
        Ok(self.0.get_decisions_affecting(kind, id, status).await?)
    }
}

/// An entity is of a kind that the graph has.
fn is_a_kind(said: &str) -> Result<()> {
    let read = said.parse::<notes::EntityType>();
    read.map(|_| ()).map_err(AppError::BadRequest)
}

struct Affects(Arc<dyn GraphStore>);

impl Resource for Affects {
    /// A decision.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Affects {
    type Filter = NoFilter;
    type Answer = Vec<AffectsRelation>;

    async fn list(&self, decision: Uuid, _: NoFilter) -> Result<Vec<AffectsRelation>> {
        Ok(self.0.list_decision_affects(decision).await?)
    }
}

/// Request to say that a decision changes an entity
#[derive(Deserialize)]
struct AddAffectsRequest {
    entity_type: String,
    entity_id: String,
    impact_description: Option<String>,
}

impl Draw for Affects {
    type Edge = AddAffectsRequest;

    async fn draw(&self, decision: Uuid, to: AddAffectsRequest) -> Result<Option<GraphEvent>> {
        let (kind, id, how) = (&to.entity_type, &to.entity_id, to.impact_description);
        is_a_kind(kind)?;
        self.0
            .add_decision_affects(decision, kind, id, how.as_deref())
            .await?;
        Ok(self.told(GraphEventType::EdgeCreated, decision, id).await)
    }
}

/// What a decision no longer changes: the path of a file holds slashes, so that it goes in the query.
#[derive(Deserialize)]
struct NoLongerAffected {
    entity_type: String,
    entity_id: String,
}

impl Erase for Affects {
    type Edge = NoLongerAffected;

    async fn erase(&self, decision: Uuid, to: NoLongerAffected) -> Result<Option<GraphEvent>> {
        let (kind, id) = (&to.entity_type, &to.entity_id);
        is_a_kind(kind)?;
        self.0.remove_decision_affects(decision, kind, id).await?;
        Ok(self.told(GraphEventType::EdgeRemoved, decision, id).await)
    }
}

impl Affects {
    /// Nobody is told of the edge of a decision that no project has.
    async fn told(&self, what: GraphEventType, from: Uuid, to: &str) -> Option<GraphEvent> {
        let project = self.0.get_decision_project_id(from).await.ok().flatten()?;
        let layer = GraphLayer::Knowledge;
        let from = from.to_string();
        Some(GraphEvent::edge(what, layer, from, to, "AFFECTS", project))
    }
}

/// The same, with what it no longer changes in the path.
struct AffectsNamed(Affects);

impl Resource for AffectsNamed {
    type Parent = (Uuid, String, String);
    type Id = Uuid;
}

impl Erase for AffectsNamed {
    type Edge = NoFilter;

    async fn erase(
        &self,
        (decision, entity_type, entity_id): (Uuid, String, String),
        _: NoFilter,
    ) -> Result<Option<GraphEvent>> {
        let to = NoLongerAffected {
            entity_type,
            entity_id,
        };
        self.0.erase(decision, to).await
    }
}

// ============================================================================
// Which they replace
// ============================================================================

struct Supersedes(Arc<dyn GraphStore>);

impl Resource for Supersedes {
    type Parent = ();
    /// The new one, and the one that it replaces.
    type Id = (Uuid, Uuid);
}

impl Act for Supersedes {
    type Answer = StatusCode;

    async fn act(&self, (new, old): (Uuid, Uuid)) -> Result<Written<StatusCode>> {
        if new == old {
            let why = format!("Decision {new} does not replace itself");
            return Err(AppError::BadRequest(why));
        }
        // The store writes nothing when one of them is not there, and does not say so (issue #1189).
        for id in [new, old] {
            if self.0.get_decision(id).await?.is_none() {
                return Err(AppError::NotFound(format!("Decision not found: {id}")));
            }
        }
        self.0.supersede_decision(new, old).await?;
        let now = json!({"status": "superseded", "superseded_by": new});
        Ok(Written {
            answer: StatusCode::NO_CONTENT,
            events: vec![event(old, CrudAction::Updated).with_payload(now)],
        })
    }
}
