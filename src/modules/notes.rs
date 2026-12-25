//! The notes: what was learned, what each is about, and what is known of a file or of a task.
//!
//! - `GET/POST          /api/notes`
//! - `GET               /api/notes/{search,search-semantic,needs-review}`
//! - `GET               /api/notes/{context,propagated,context-knowledge,propagated-knowledge}`
//! - `POST              /api/notes/{update-staleness,update-energy}`
//! - `GET/PATCH/DELETE  /api/notes/{note_id}`
//! - `POST              /api/notes/{note_id}/{scope,confirm,invalidate,supersede,links}`
//! - `DELETE            /api/notes/{note_id}/links/{entity_type}/{entity_id}`
//! - `GET               /api/projects/{project_id}/notes`
//! - `GET               /api/entities/{entity_type}/{entity_id}/notes`
//!
//! Notes are written from everywhere: an RFC, a conversation, a run. So their manager tells what it writes, whoever
//! asks, and the operations here have nothing to add to it.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{add, create, list, read, run, serve, sign, update};
use super::{
    Add, Caller, Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Run, Served, Sign,
    Update, Written,
};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams, SearchFilter};
use crate::auth::jwt::Claims;
use crate::episodes::distill_models::SharingConsent;
use crate::events::CrudEvent;
use crate::graph::algorithms::add_thermal_noise;
use crate::neo4j::GraphStore;
use crate::notes::{
    AssertionRule, ContextKnowledge, CreateAnchorRequest, CreateNoteRequest, EntityType,
    LinkNoteRequest, Note, NoteAuthorKind, NoteContextResponse, NoteFilters, NoteImportance,
    NoteManager, NoteScope, NoteSearchHit, NoteStatus, NoteType, PropagatedKnowledge,
    PropagatedNote, UpdateNoteRequest,
};
use crate::skills::activation::extract_file_paths_from_content;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "notes",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let notes = Router::new()
        .route("/api/notes", get(list::<Notes>).post(sign::<Notes>))
        .route(
            "/api/notes/{note_id}",
            get(read::<Notes>).patch(update::<Notes>).delete(forget),
        )
        .route("/api/notes/{note_id}/confirm", post(confirm))
        .route("/api/notes/search-semantic", get(alike))
        .route("/api/notes/needs-review", get(to_review))
        .route("/api/notes/context", get(context))
        .route("/api/notes/propagated", get(propagated))
        .route("/api/notes/context-knowledge", get(context_knowledge))
        .route("/api/notes/propagated-knowledge", get(propagated_knowledge))
        .route(
            "/api/entities/{entity_type}/{entity_id}/notes",
            get(of_entity),
        )
        .with_state(serve(state, Notes(state.clone())));
    let of_project = Router::new()
        .route("/api/projects/{project_id}/notes", get(list::<OfProject>))
        .with_state(serve(state, OfProject(state.clone())));
    let found = Router::new()
        .route("/api/notes/search", get(list::<Found>))
        .with_state(serve(state, Found(state.clone())));
    let scope = Router::new()
        .route("/api/notes/{note_id}/scope", post(create::<Scope>))
        .with_state(serve(state, Scope(state.clone())));
    let invalid = Router::new()
        .route("/api/notes/{note_id}/invalidate", post(sign::<Invalid>))
        .with_state(serve(state, Invalid(state.clone())));
    let better = Router::new()
        .route("/api/notes/{note_id}/supersede", post(sign::<Better>))
        .with_state(serve(state, Better(state.clone())));
    let links = Router::new()
        .route("/api/notes/{note_id}/links", post(add::<Links>))
        .route(
            "/api/notes/{note_id}/links/{entity_type}/{entity_id}",
            delete(unlink),
        )
        .with_state(serve(state, Links(state.clone())));
    let upkeep = Router::new()
        .route("/api/notes/update-staleness", post(run::<Upkeep>))
        .route("/api/notes/update-energy", post(create::<Upkeep>))
        .with_state(serve(state, Upkeep(state.clone())));
    let routes = notes
        .merge(of_project)
        .merge(found)
        .merge(scope)
        .merge(invalid)
        .merge(better)
        .merge(links)
        .merge(upkeep);
    vec![Entity::new("note", "notes", routes)]
}

/// The one who writes the notes, and tells of it.
fn manager(state: &OrchestratorState) -> &NoteManager {
    state.orchestrator.note_manager()
}

fn lost(id: Uuid) -> AppError {
    AppError::NotFound(format!("Note {id} not found"))
}

// ============================================================================
// Writing one
// ============================================================================

struct Notes(OrchestratorState);

impl Resource for Notes {
    type Parent = ();
    type Id = Uuid;
}

/// Request to create a note
#[derive(Deserialize)]
struct CreateNoteBody {
    project_id: Option<Uuid>,
    note_type: NoteType,
    content: String,
    importance: Option<NoteImportance>,
    scope: Option<NoteScope>,
    tags: Option<Vec<String>>,
    anchors: Option<Vec<CreateAnchorRequest>>,
    assertion_rule: Option<AssertionRule>,
    /// The protocol run that it comes from
    run_id: Option<Uuid>,
    /// Sharing consent persisted at creation (default `not_set`)
    sharing_consent: Option<SharingConsent>,
}

impl From<CreateNoteBody> for CreateNoteRequest {
    fn from(body: CreateNoteBody) -> Self {
        Self {
            project_id: body.project_id,
            note_type: body.note_type,
            content: body.content,
            importance: body.importance,
            scope: body.scope,
            tags: body.tags,
            anchors: body.anchors,
            assertion_rule: body.assertion_rule,
            run_id: None, // drawn once the note is there: `follow`
            sharing_consent: body.sharing_consent,
        }
    }
}

impl Sign for Notes {
    type Request = CreateNoteBody;
    type Answer = Note;
    const SIGNED: StatusCode = StatusCode::CREATED;

    async fn sign(&self, _: (), body: CreateNoteBody, by: Caller) -> Result<Written<Note>> {
        its_project_is_there(&self.0, body.project_id).await?;
        let (run, project) = (body.run_id, body.project_id);
        let (author, kind) = signature(&self.0, &by).await;
        let note = manager(&self.0)
            .create_note_as(body.into(), &author, kind)
            .await?;
        follow(&self.0, &note, project, run).await;
        Ok(Written::quietly(note))
    }
}

/// Who signs what is written: the name that it carries, and what its word is worth. A person vouches for it; the agent
/// of a conversation, or someone who cannot be placed, signs for no one.
async fn signature(state: &OrchestratorState, by: &Caller) -> (String, NoteAuthorKind) {
    let author = by.author(state, "api").await;
    let kind = match by.is_a_person(state) {
        true => NoteAuthorKind::Human,
        false => NoteAuthorKind::infer_from_created_by(&author),
    };
    (author, kind)
}

/// A note of a project that is not there would be found in none, nor among those of all of them.
async fn its_project_is_there(state: &OrchestratorState, project: Option<Uuid>) -> Result<()> {
    let Some(id) = project else {
        return Ok(());
    };
    let found = state.orchestrator.neo4j().get_project(id).await?;
    let lost = || AppError::NotFound(format!("Project {id} not found"));
    found.map(|_| ()).ok_or_else(lost)
}

/// How long a reasoning may have been drawn before the note that comes out of it.
const JUST_REASONED: Duration = Duration::from_secs(60);

/// What comes with a note, and cannot undo it: the run and the reasoning that it comes from, and, behind the answer,
/// the personas that know the files it names.
async fn follow(state: &OrchestratorState, note: &Note, project: Option<Uuid>, run: Option<Uuid>) {
    let (store, id) = (state.orchestrator.neo4j_arc(), note.id);
    // The run that is told, or else the one that the project is in.
    let run = match (run, project) {
        (None, Some(project)) => store.find_active_run_for_project(project).await.ok(),
        (told, _) => Some(told),
    };
    if let Some(run) = run.flatten() {
        if let Err(error) = store.create_produced_during("Note", id, run).await {
            tracing::warn!(note = %id, %run, %error, "Failed to create PRODUCED_DURING relation for note");
        }
    }
    let Some(project) = project else { return };
    if let Some(engine) = state.orchestrator.reasoning_engine() {
        let recent = engine
            .cache()
            .get_recent_for_project(project, JUST_REASONED);
        if let Some(tree) = recent.await {
            let kept = store.persist_reasoning_tree(&tree, Some("Note"), Some(id));
            if let Err(error) = kept.await {
                tracing::debug!(note = %id, %error, "Failed to keep the reasoning that a note comes from");
            }
        }
    }
    let files = extract_file_paths_from_content(&note.content);
    tokio::spawn(async move { teach_personas(store.as_ref(), id, project, &files).await });
}

/// Links a note to the personas that know the files it names. The graph may fail to answer: the note is written all the
/// same.
async fn teach_personas(store: &dyn GraphStore, note: Uuid, project: Uuid, files: &[String]) {
    let relevant = match store.find_relevant_personas_for_note(files, project).await {
        Ok(relevant) => relevant,
        Err(error) => {
            tracing::debug!(%project, %error, "Growth hook: no persona could be found for a note");
            return;
        }
    };
    for (persona, weight) in relevant {
        let weight = (weight * 0.8).max(0.3);
        let linked = store.auto_link_note_to_persona(persona, note, weight);
        if let Err(error) = linked.await {
            tracing::debug!(%persona, %note, %error, "Growth hook: a note could not be linked");
        }
    }
}

// ============================================================================
// Reading them
// ============================================================================

/// Query parameters for listing notes
#[derive(Deserialize)]
struct NotesListQuery {
    #[serde(flatten)]
    pagination: PaginationParams,
    #[serde(flatten)]
    search_filter: SearchFilter,
    note_type: Option<String>,
    status: Option<String>,
    importance: Option<String>,
    project_id: Option<Uuid>,
    min_staleness: Option<f64>,
    max_staleness: Option<f64>,
    tags: Option<String>,
    global_only: Option<bool>,
    /// The slug of a workspace: the notes of its projects
    workspace_slug: Option<String>,
}

/// The notes of a kind, in some states, of an importance: as a query string says them. What cannot be read filters
/// nothing.
fn filters(kind: Option<&str>, status: Option<&str>, importance: Option<&str>) -> NoteFilters {
    let states = |said: &str| {
        said.split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect()
    };
    NoteFilters {
        note_type: kind.and_then(|k| k.parse().ok()).map(|k| vec![k]),
        status: status.map(states),
        importance: importance.and_then(|i| i.parse().ok()).map(|i| vec![i]),
        ..Default::default()
    }
}

impl NotesListQuery {
    fn filters(self) -> NoteFilters {
        let (kind, status) = (self.note_type.as_deref(), self.status.as_deref());
        let named = |tags: String| tags.split(',').map(|t| t.trim().to_string()).collect();
        NoteFilters {
            min_staleness: self.min_staleness,
            max_staleness: self.max_staleness,
            tags: self.tags.map(named),
            search: self.search_filter.search,
            limit: Some(self.pagination.validated_limit() as i64),
            offset: Some(self.pagination.offset as i64),
            global_only: self.global_only,
            sort_by: self.pagination.sort_by,
            sort_order: Some(self.pagination.sort_order),
            ..filters(kind, status, self.importance.as_deref())
        }
    }
}

/// A page of notes: of a project, of a workspace, or of everyone.
async fn page(
    state: &OrchestratorState,
    project: Option<Uuid>,
    workspace: Option<String>,
    asked: NotesListQuery,
) -> Result<PaginatedResponse<Note>> {
    asked.pagination.validate().map_err(AppError::BadRequest)?;
    let (limit, offset) = (asked.pagination.validated_limit(), asked.pagination.offset);
    let (notes, total) = manager(state)
        .list_notes(project, workspace.as_deref(), &asked.filters())
        .await?;
    Ok(PaginatedResponse::new(notes, total, limit, offset))
}

impl List for Notes {
    type Filter = NotesListQuery;
    type Answer = PaginatedResponse<Note>;

    async fn list(&self, _: (), mut asked: NotesListQuery) -> Result<PaginatedResponse<Note>> {
        let (project, workspace) = (asked.project_id, asked.workspace_slug.take());
        page(&self.0, project, workspace, asked).await
    }
}

struct OfProject(OrchestratorState);

impl Resource for OfProject {
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for OfProject {
    type Filter = NotesListQuery;
    type Answer = PaginatedResponse<Note>;

    async fn list(&self, project: Uuid, asked: NotesListQuery) -> Result<PaginatedResponse<Note>> {
        page(&self.0, Some(project), None, asked).await
    }
}

/// `GET` of those that ask to be read again.
async fn to_review(
    State(served): State<Served<Notes>>,
    Query(asked): Query<NotesListQuery>,
) -> Result<Json<Vec<Note>>> {
    let workspace = normalize_slug(asked.workspace_slug.as_deref());
    let notes = manager(&served.resource.0).get_notes_needing_review(asked.project_id, workspace);
    Ok(Json(notes.await?))
}

impl Read for Notes {
    type Filter = NoFilter;
    type Answer = Note;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Note> {
        let found = manager(&self.0).get_note(id).await?;
        found.ok_or_else(|| lost(id))
    }
}

/// What they say, searched word by word.
struct Found(OrchestratorState);

impl Resource for Found {
    type Parent = ();
    type Id = ();
}

/// Query parameters for searching notes
#[derive(Deserialize)]
struct NotesSearchQuery {
    q: String,
    project_slug: Option<String>,
    note_type: Option<String>,
    status: Option<String>,
    importance: Option<String>,
    limit: Option<usize>,
}

impl List for Found {
    type Filter = NotesSearchQuery;
    type Answer = Vec<NoteSearchHit>;

    async fn list(&self, _: (), asked: NotesSearchQuery) -> Result<Vec<NoteSearchHit>> {
        let (kind, status) = (asked.note_type.as_deref(), asked.status.as_deref());
        let filters = NoteFilters {
            search: asked.project_slug, // the project: the words are said apart
            limit: asked.limit.map(|l| l as i64),
            ..filters(kind, status, asked.importance.as_deref())
        };
        Ok(manager(&self.0).search_notes(&asked.q, &filters).await?)
    }
}

/// Query params for semantic note search
#[derive(Deserialize)]
struct SemanticSearchQuery {
    query: String,
    project_id: Option<Uuid>,
    project_slug: Option<String>,
    workspace_slug: Option<String>,
    limit: Option<usize>,
    /// Minimum cosine similarity (0.0 - 1.0): what is below is left out. Default: none.
    min_similarity: Option<f64>,
    /// Thermal noise temperature (0.0 - 1.0) for stochastic exploration, after Langevin dynamics: adds
    /// T × N(0, σ) Gaussian noise to the scores. 0.0 = deterministic (default), 1.0 = maximum exploration.
    temperature: Option<f64>,
    /// Name of an intent-adaptive analysis profile ("debug", "explore", "impact", "plan"), which weighs the results.
    profile: Option<String>,
}

/// `GET` of those that mean the same. Without a project, the search is of all of them, on purpose.
async fn alike(
    State(served): State<Served<Notes>>,
    Query(asked): Query<SemanticSearchQuery>,
) -> Result<Json<Vec<NoteSearchHit>>> {
    let state = &served.resource.0;
    let project = match (asked.project_id, &asked.project_slug) {
        (Some(told), _) => Some(told),
        (None, Some(slug)) => {
            let found = state.orchestrator.neo4j().get_project_by_slug(slug).await?;
            let lost = || AppError::NotFound(format!("Project not found: {slug}"));
            Some(found.ok_or_else(lost)?.id)
        }
        (None, None) => None,
    };
    let mut hits = manager(state)
        .semantic_search_notes(
            &asked.query,
            project,
            asked.workspace_slug.as_deref(),
            asked.limit,
            asked.min_similarity,
            asked.profile.as_deref(),
        )
        .await?;
    if let Some(temperature) = asked.temperature.filter(|t| *t > 0.0) {
        let mut scored: Vec<(NoteSearchHit, f64)> = Vec::new();
        for hit in hits {
            let score = hit.score;
            scored.push((hit, score));
        }
        add_thermal_noise(&mut scored, temperature);
        let shaken = scored
            .into_iter()
            .map(|(hit, score)| NoteSearchHit { score, ..hit });
        hits = shaken.collect();
    }
    Ok(Json(hits))
}

// ============================================================================
// Changing one, and what becomes of it
// ============================================================================

/// Request to update a note
#[derive(Deserialize)]
struct UpdateNoteBody {
    content: Option<String>,
    importance: Option<NoteImportance>,
    status: Option<NoteStatus>,
    tags: Option<Vec<String>>,
}

impl Update for Notes {
    type Request = UpdateNoteBody;
    type Answer = Note;

    async fn update(&self, id: Uuid, body: UpdateNoteBody) -> Result<Written<Note>> {
        let change = UpdateNoteRequest {
            content: body.content,
            importance: body.importance,
            status: body.status,
            tags: body.tags,
        };
        let updated = manager(&self.0).update_note(id, change).await?;
        updated.map(Written::quietly).ok_or_else(|| lost(id))
    }
}

async fn forget(State(served): State<Served<Notes>>, Path(id): Path<Uuid>) -> Result<StatusCode> {
    match manager(&served.resource.0).delete_note(id).await? {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(lost(id)),
    }
}

/// `POST` by someone who says that it still holds.
async fn confirm(
    State(served): State<Served<Notes>>,
    Path(id): Path<Uuid>,
    by: Caller,
) -> Result<Json<Note>> {
    let state = &served.resource.0;
    let author = by.author(state, "api").await;
    let confirmed = manager(state).confirm_note(id, &author).await?;
    let note = confirmed.ok_or_else(|| lost(id))?;
    if confirmed_by_a_person(state.auth_config.is_some(), by.claims.as_ref()) {
        let store = state.orchestrator.neo4j_arc();
        crate::neurons::synaptic_shadow::spawn_human_confirmation_reward(store, id);
    }
    Ok(Json(note))
}

/// Whether a confirmation is the « confirmed by a human » signal of the synaptic
/// layer (T8): a signed-in person — never an agent session, an MCP token, the
/// server's account or the anonymous user. Without authentication there is no
/// person to tell apart from an agent, so there is no such signal.
fn confirmed_by_a_person(auth_enabled: bool, claims: Option<&Claims>) -> bool {
    auth_enabled && claims.is_some_and(|c| c.is_human())
}

/// A note that does not hold any more.
struct Invalid(OrchestratorState);

impl Resource for Invalid {
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to say that a note does not hold any more
#[derive(Deserialize)]
struct InvalidateNoteBody {
    reason: String,
}

impl Sign for Invalid {
    type Request = InvalidateNoteBody;
    type Answer = Note;

    async fn sign(&self, id: Uuid, body: InvalidateNoteBody, by: Caller) -> Result<Written<Note>> {
        let author = by.author(&self.0, "api").await;
        let gone = manager(&self.0).invalidate_note(id, &body.reason, &author);
        gone.await?.map(Written::quietly).ok_or_else(|| lost(id))
    }
}

/// A note that takes the place of another, by the same signature as any other.
struct Better(OrchestratorState);

impl Resource for Better {
    type Parent = Uuid;
    type Id = Uuid;
}

impl Sign for Better {
    type Request = CreateNoteBody;
    type Answer = Note;
    const SIGNED: StatusCode = StatusCode::CREATED;

    async fn sign(&self, old: Uuid, body: CreateNoteBody, by: Caller) -> Result<Written<Note>> {
        // Read first: a note is not written to take the place of one that is not there.
        let store = self.0.orchestrator.neo4j();
        let old = store.get_note(old).await?.ok_or_else(|| lost(old))?;
        its_project_is_there(&self.0, body.project_id).await?;
        let run = body.run_id;
        let (author, kind) = signature(&self.0, &by).await;
        let note = manager(&self.0)
            .supersede_note(&old, body.into(), &author, kind)
            .await?;
        follow(&self.0, &note, note.project_id, run).await;
        Ok(Written::quietly(note))
    }
}

/// Who a note is for: a project, or all of them.
struct Scope(OrchestratorState);

impl Resource for Scope {
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to give a note to a project
#[derive(Deserialize)]
struct RescopeNoteBody {
    /// `null` (or omitted) makes the note global; a uuid gives it that project.
    project_id: Option<Uuid>,
}

impl Create for Scope {
    type Request = RescopeNoteBody;
    type Answer = Value;

    async fn create(&self, id: Uuid, body: RescopeNoteBody) -> Result<Written<Value>> {
        its_project_is_there(&self.0, body.project_id).await?;
        let moved = manager(&self.0).rescope_note(id, body.project_id).await?;
        let note = moved.ok_or_else(|| lost(id))?;
        Ok(Written::quietly(
            json!({"note_id": id, "project_id": note.project_id}),
        ))
    }
}

/// What time does to them.
struct Upkeep(OrchestratorState);

impl Resource for Upkeep {
    type Parent = ();
    type Id = ();
}

/// How many notes changed
#[derive(Serialize)]
struct StalenessUpdateResponse {
    notes_updated: usize,
}

/// `POST` that says again how old each is.
impl Run for Upkeep {
    type Filter = NoFilter;
    type Answer = StalenessUpdateResponse;

    async fn run(&self, _: (), _: NoFilter) -> Result<StalenessUpdateResponse> {
        let notes_updated = manager(&self.0).update_staleness_scores().await?;
        Ok(StalenessUpdateResponse { notes_updated })
    }
}

/// Request to let the energy of the notes fade
#[derive(Deserialize)]
struct UpdateEnergyBody {
    /// In days, 90 when it is not said.
    half_life: Option<f64>,
}

/// `POST` that lets their energy fade.
impl Create for Upkeep {
    type Request = UpdateEnergyBody;
    type Answer = Value;

    async fn create(&self, _: (), body: UpdateEnergyBody) -> Result<Written<Value>> {
        let half_life = body.half_life.unwrap_or(90.0);
        let faded = manager(&self.0).update_energy_scores(half_life).await?;
        let answer = json!({"notes_updated": faded, "half_life_days": half_life});
        Ok(Written::quietly(answer))
    }
}

// ============================================================================
// What each is about
// ============================================================================

struct Links(OrchestratorState);

impl Resource for Links {
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to link a note to an entity
#[derive(Deserialize)]
struct LinkNoteBody {
    entity_type: EntityType,
    entity_id: String,
}

fn read_kind(kind: &str) -> Result<EntityType> {
    let unread = |_| AppError::BadRequest(format!("Invalid entity type: {kind}"));
    kind.parse().map_err(unread)
}

impl Add for Links {
    type Request = LinkNoteBody;
    const ADDED: StatusCode = StatusCode::OK;

    async fn add(&self, id: Uuid, body: LinkNoteBody) -> Result<Vec<CrudEvent>> {
        let store = self.0.orchestrator.neo4j();
        let note = store.get_note(id).await?.ok_or_else(|| lost(id))?;
        let LinkNoteBody {
            entity_type,
            mut entity_id,
        } = body;
        // A file is named from the root of its project: the note follows the project from a machine to another.
        if entity_type == EntityType::File && entity_id.starts_with('/') {
            if let Some(project) = note.project_id {
                if let Some(project) = store.get_project(project).await? {
                    entity_id = crate::utils::paths::relativize(&entity_id, &project.root_path);
                }
            }
        }
        let link = LinkNoteRequest {
            entity_type,
            entity_id,
        };
        match manager(&self.0).link_note_to_entity(id, &link).await? {
            true => Ok(Vec::new()),
            false => {
                let (kind, entity) = (&link.entity_type, &link.entity_id);
                Err(AppError::NotFound(format!("{kind} {entity} not found")))
            }
        }
    }
}

async fn unlink(
    State(served): State<Served<Links>>,
    Path((id, kind, entity)): Path<(Uuid, String, String)>,
) -> Result<StatusCode> {
    let kind = read_kind(&kind)?;
    let notes = manager(&served.resource.0);
    notes.unlink_note_from_entity(id, &kind, &entity).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `GET` of what is said of an entity, and of nothing around it.
async fn of_entity(
    State(served): State<Served<Notes>>,
    Path((kind, entity)): Path<(String, String)>,
) -> Result<Json<Vec<Note>>> {
    let kind = read_kind(&kind)?;
    let store = served.resource.0.orchestrator.neo4j();
    Ok(Json(store.get_notes_for_entity(&kind, &entity).await?))
}

/// Query parameters for what is known of an entity, and of what is around it
#[derive(Deserialize)]
struct ContextNotesQuery {
    entity_type: String,
    entity_id: String,
    max_depth: Option<u32>,
    min_score: Option<f64>,
    /// Comma-separated relation types to follow, "CONTAINS,IMPORTS,CALLS" when it is not said.
    relation_types: Option<String>,
    /// The project whose notes come, with those of all of them. It narrows, and never widens: it has to be the one of
    /// the entity, when that one is known.
    source_project_id: Option<Uuid>,
    /// Deprecated and ignored: cross-project propagation is not available from the API.
    force_cross_project: Option<bool>,
}

/// What is asked, read: the entity, how far around it, and how little may matter.
struct About {
    kind: EntityType,
    entity: String,
    depth: u32,
    least: f64,
    /// `None`: as the store follows them.
    relations: Option<Vec<String>>,
}

impl ContextNotesQuery {
    fn read(self) -> Result<About> {
        let named = |said: String| {
            let relations = said.split(',').map(|r| r.trim().to_string());
            relations.filter(|r| !r.is_empty()).collect()
        };
        Ok(About {
            kind: read_kind(&self.entity_type)?,
            entity: self.entity_id,
            depth: self.max_depth.unwrap_or(3),
            least: self.min_score.unwrap_or(0.1),
            relations: self.relation_types.map(named),
        })
    }

    /// The same, with the project whose notes may come. The API does not say who asks, so `force_cross_project`, which
    /// would widen it, is ignored, and a project that is not the one of the entity is refused.
    async fn scoped(self, state: &OrchestratorState) -> Result<(About, Option<Uuid>)> {
        let project = self.source_project_id;
        if self.force_cross_project == Some(true) {
            let entity = &self.entity_id;
            tracing::warn!(%entity, "force_cross_project ignored on the HTTP API: cross-project propagation is internal-only");
        }
        let about = self.read()?;
        let scope = manager(state).resolve_propagation_scope(&about.kind, &about.entity, project);
        let scope = scope.await.map_err(AppError::BadRequest)?;
        Ok((about, scope))
    }
}

/// `GET` of the notes of an entity, then of those that come to it.
async fn context(
    State(served): State<Served<Notes>>,
    Query(asked): Query<ContextNotesQuery>,
) -> Result<Json<NoteContextResponse>> {
    let on = asked.read()?;
    let notes = manager(&served.resource.0);
    let known = notes.get_context_notes(&on.kind, &on.entity, on.depth, on.least);
    Ok(Json(known.await?))
}

/// [`context`], with the decisions and the commits.
async fn context_knowledge(
    State(served): State<Served<Notes>>,
    Query(asked): Query<ContextNotesQuery>,
) -> Result<Json<ContextKnowledge>> {
    let on = asked.read()?;
    let notes = manager(&served.resource.0);
    let known = notes.get_context_knowledge(&on.kind, &on.entity, on.depth, on.least);
    Ok(Json(known.await?))
}

/// `GET` of the notes that come to an entity through what is around it, within its project.
async fn propagated(
    State(served): State<Served<Notes>>,
    Query(asked): Query<ContextNotesQuery>,
) -> Result<Json<Vec<PropagatedNote>>> {
    let state = &served.resource.0;
    let (on, scope) = asked.scoped(state).await?;
    let relations = on.relations.as_deref();
    let widened = false; // see `scoped`
    let known = manager(state).get_propagated_notes(
        &on.kind, &on.entity, on.depth, on.least, relations, scope, widened,
    );
    Ok(Json(known.await?))
}

/// [`propagated`], with the decisions, and by which relations each came.
async fn propagated_knowledge(
    State(served): State<Served<Notes>>,
    Query(asked): Query<ContextNotesQuery>,
) -> Result<Json<PropagatedKnowledge>> {
    let state = &served.resource.0;
    let (on, scope) = asked.scoped(state).await?;
    let relations = on.relations.as_deref();
    let known = manager(state)
        .get_propagated_knowledge(&on.kind, &on.entity, on.depth, on.least, relations, scope);
    Ok(Json(known.await?))
}

#[cfg(test)]
mod tests {
    use super::confirmed_by_a_person;
    use crate::auth::jwt::{Claims, TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    fn person() -> Claims {
        Claims {
            sub: uuid::Uuid::new_v4().to_string(),
            email: "someone@example.org".into(),
            name: "Someone".into(),
            iat: 0,
            exp: i64::MAX,
            token_type: None,
            scope: None,
            jti: None,
        }
    }

    #[test]
    fn only_a_signed_in_person_gives_the_human_confirmation_signal() {
        assert!(confirmed_by_a_person(true, Some(&person())));
        // Without authentication nobody can be told apart from an agent.
        assert!(!confirmed_by_a_person(false, Some(&person())));
        assert!(!confirmed_by_a_person(true, None));
        assert!(!confirmed_by_a_person(true, Some(&Claims::anonymous())));
        for token_type in [TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP] {
            let agent = Claims {
                token_type: Some(token_type.to_string()),
                ..person()
            };
            assert!(!confirmed_by_a_person(true, Some(&agent)), "{token_type}");
        }
    }
}
