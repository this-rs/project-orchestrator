//! The RFCs: notes that are discussed, and that say where they stand.
//!
//! - `GET/POST          /api/rfcs`
//! - `GET/PATCH/DELETE  /api/rfcs/{rfc_id}`
//! - `POST              /api/rfcs/{rfc_id}/transition`
//!
//! The note holds the title and the sections, as JSON; each RFC goes through its life (`protocol::rfc`) in a run of its
//! own. Two of its tags are not of its author: `rfc-run:` names that run, and `rfc-status:` says where it is, for those
//! who look for the RFCs that stand somewhere. The note manager begins that life with the note, and ends it with it.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::hash_map::{Entry, HashMap};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use po_contract::rfcs::{RfcContent, RfcGoes, RfcSection, RfcSeen, RfcWay};
use serde::Deserialize;
use tokio::sync::Mutex;
use uuid::Uuid;

use super::protocol_runs::{moved, not_moved};
use super::{create, in_a_project, list, read, said, serve, sign, update};
use super::{
    Caller, Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Served, Sign, Update,
    Written,
};
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::api::PaginatedResponse;
use crate::neo4j::GraphStore;
use crate::notes::manager::{told, RFC_RUN, RFC_STATUS};
use crate::notes::{
    CreateNoteRequest, Note, NoteFilters, NoteImportance, NoteManager, NoteType, UpdateNoteRequest,
};
use crate::protocol::rfc::{self, status_of, Life};
use crate::protocol::{engine, ProtocolRun, ProtocolTransition, RunStatus};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "rfcs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let rfcs = Router::new()
        .route("/api/rfcs", get(list::<Rfcs>).post(sign::<Rfcs>))
        .route(
            "/api/rfcs/{rfc_id}",
            get(read::<Rfcs>).patch(update::<Rfcs>).delete(forget),
        )
        .with_state(serve(state, Rfcs(state.clone())));
    let life = Onwards {
        state: state.clone(),
        beginning: Mutex::new(()),
    };
    let life = Router::new()
        .route("/api/rfcs/{rfc_id}/transition", post(create::<Onwards>))
        .with_state(serve(state, life));
    vec![Entity::new("rfc", "rfcs", rfcs.merge(life))]
}

/// The one who writes the notes, and tells of it.
fn notes(state: &OrchestratorState) -> &NoteManager {
    state.orchestrator.note_manager()
}

fn store(state: &OrchestratorState) -> &dyn GraphStore {
    state.orchestrator.neo4j()
}

fn lost(id: Uuid) -> AppError {
    AppError::NotFound(format!("RFC {id} not found"))
}

/// The note of an RFC: another note is none.
async fn named(state: &OrchestratorState, id: Uuid) -> Result<Note> {
    let note = notes(state).get_note(id).await?;
    note.filter(|note| note.note_type == NoteType::Rfc)
        .ok_or_else(|| lost(id))
}

// ============================================================================
// What each says
// ============================================================================

fn written(content: &RfcContent) -> Result<String> {
    serde_json::to_string(content).map_err(|e| AppError::Internal(e.into()))
}

/// `run`: the one that it goes through its life in.
fn seen(note: Note, run: Option<&ProtocolRun>) -> RfcSeen {
    let RfcContent { title, sections } = RfcContent::of(&note.content);
    RfcSeen {
        id: note.id,
        title,
        status: stands(&note, run).into(),
        importance: note.importance,
        sections,
        protocol_run_id: told(&note.tags, RFC_RUN).map(str::to_string),
        current_state: run.and_then(state_of).map(str::to_string),
        available_transitions: None,
        created_at: note.created_at,
        updated_at: None,
        created_by: note.created_by,
        tags: of_its_author(note.tags),
    }
}

fn of_its_author(tags: Vec<String>) -> Vec<String> {
    let of_its_life = |tag: &String| [RFC_RUN, RFC_STATUS].iter().any(|of| tag.starts_with(of));
    tags.into_iter().filter(|tag| !of_its_life(tag)).collect()
}

fn state_of(run: &ProtocolRun) -> Option<&str> {
    run.states_visited
        .last()
        .map(|visit| visit.state_name.as_str())
}

/// Where an RFC stands: where its run is, whoever made it go there.
fn stands(note: &Note, run: Option<&ProtocolRun>) -> String {
    match run.and_then(state_of) {
        Some(state) => status_of(state),
        None => told(&note.tags, RFC_STATUS).unwrap_or("draft").to_string(),
    }
}

/// An RFC and its run. The note says where the run is, but the two are not written at once: one that is behind catches
/// up here. That either fails does not hide the RFC.
async fn settled(state: &OrchestratorState, note: Note) -> (Note, Option<ProtocolRun>) {
    let run = match told(&note.tags, RFC_RUN).and_then(|run| run.parse().ok()) {
        Some(run) => store(state).get_protocol_run(run).await,
        None => Ok(None),
    };
    let run = run.unwrap_or_else(|error| {
        tracing::warn!(rfc = %note.id, %error, "the run of an RFC could not be read");
        None
    });
    let stands = stands(&note, run.as_ref());
    if told(&note.tags, RFC_STATUS) == Some(stands.as_str()) {
        return (note, run);
    }
    match keep(state, &note, told(&note.tags, RFC_RUN), &stands).await {
        Ok(kept) => (kept, run),
        Err(error) => {
            tracing::warn!(rfc = %note.id, ?error, "an RFC could not say where it stands");
            (note, run)
        }
    }
}

/// The note of an RFC says which run it goes through its life in, and where it stands.
async fn keep(
    state: &OrchestratorState,
    note: &Note,
    run: Option<&str>,
    stands: &str,
) -> Result<Note> {
    let mut tags = of_its_author(note.tags.clone());
    tags.extend(run.map(|run| format!("{RFC_RUN}{run}")));
    tags.push(format!("{RFC_STATUS}{stands}"));
    let request = UpdateNoteRequest {
        content: None,
        importance: None,
        status: None,
        tags: Some(tags),
    };
    let kept = notes(state).update_note(note.id, request).await?;
    kept.ok_or_else(|| lost(note.id))
}

/// One RFC, with what can come next.
async fn whole(state: &OrchestratorState, note: Note) -> Result<RfcSeen> {
    let (note, run) = settled(state, note).await;
    let mut lives = Lives::default();
    let next = lives.next(store(state), &note, run.as_ref()).await?;
    let mut rfc = seen(note, run.as_ref());
    rfc.available_transitions = next;
    Ok(rfc)
}

/// The lives that the RFCs of an answer go through, by the id of their protocol, or of the project that would begin one:
/// most often a single one, read once.
#[derive(Default)]
struct Lives(HashMap<Uuid, Option<Life>>);

impl Lives {
    /// What can come after the state that a run is in, or after that where the life of the RFC would begin: a first step
    /// begins it ([`Life`]). None when it is over, or when no project gives it a life.
    async fn next(
        &mut self,
        store: &dyn GraphStore,
        note: &Note,
        run: Option<&ProtocolRun>,
    ) -> Result<Option<Vec<RfcWay>>> {
        if let Some(run) = run {
            if run.status == RunStatus::Completed {
                return Ok(None);
            }
            if let Entry::Vacant(of) = self.0.entry(run.protocol_id) {
                of.insert(Life::of_a_run(store, run).await?);
            }
            if let Some(Some(life)) = self.0.get(&run.protocol_id) {
                return Ok(Some(ways(life, run.current_state)));
            }
        }
        let Some(project) = note.project_id else {
            return Ok(None);
        };
        if let Entry::Vacant(of) = self.0.entry(project) {
            of.insert(Some(Life::to_come(store, project).await?));
        }
        let life = self.0.get(&project).and_then(Option::as_ref);
        let begins = life.and_then(|life| Some((life, life.would_begin(&stands(note, run))?)));
        Ok(begins.map(|(life, from)| ways(life, from)))
    }
}

fn ways(life: &Life, from: Uuid) -> Vec<RfcWay> {
    let way = |(way, target_state): (&ProtocolTransition, String)| RfcWay {
        trigger: way.trigger.clone(),
        target_state,
        guard: way.guard.clone(),
    };
    life.after(from).map(way).collect()
}

// ============================================================================
// The RFCs
// ============================================================================

struct Rfcs(OrchestratorState);

impl Resource for Rfcs {
    type Parent = ();
    type Id = Uuid;
}

/// `low`, `medium`, `high` or `critical`: anything else is refused.
fn importance(said: Option<&str>) -> Result<Option<NoteImportance>> {
    let said = said.filter(|said| !said.is_empty());
    let read = said.map(str::parse).transpose();
    read.map_err(AppError::BadRequest)
}

/// Query parameters for listing RFCs
#[derive(Deserialize)]
struct RfcListQuery {
    status: Option<String>,
    importance: Option<String>,
    /// It goes before the workspace.
    project_id: Option<Uuid>,
    /// The slug of a workspace: the RFCs of its projects
    workspace_slug: Option<String>,
    /// Words of its title, of its sections or of its tags
    search: Option<String>,
    /// Says what can come next of each
    #[serde(default)]
    transitions: bool,
    limit: Option<usize>,
    offset: Option<usize>,
}

impl List for Rfcs {
    type Filter = RfcListQuery;
    type Answer = PaginatedResponse<RfcSeen>;

    async fn list(&self, _: (), asked: RfcListQuery) -> Result<PaginatedResponse<RfcSeen>> {
        let limit = asked.limit.unwrap_or(50).min(200);
        let offset = asked.offset.unwrap_or(0);
        let status = asked.status.filter(|status| !status.is_empty());
        let importance = importance(asked.importance.as_deref())?;
        let words = asked.search.map(|words| words.trim().to_lowercase());
        let words = words.filter(|words| !words.is_empty());
        // The store looks in the note as it is written, where every RFC has a `title` and `sections`: the words are looked
        // for here, in what it says.
        let (at_once, from) = match words {
            Some(_) => (i64::MAX, 0),
            None => (limit as i64, offset as i64),
        };
        let filters = NoteFilters {
            note_type: Some(vec![NoteType::Rfc]),
            importance: importance.map(|importance| vec![importance]),
            tags: status.map(|status| vec![format!("{RFC_STATUS}{status}")]),
            limit: Some(at_once),
            offset: Some(from),
            ..Default::default()
        };
        let workspace = normalize_slug(asked.workspace_slug.as_deref());
        let listed = notes(&self.0).list_notes(asked.project_id, workspace, &filters);
        let (mut notes, mut total) = listed.await?;
        if let Some(words) = words {
            notes.retain(|note| says(note, &words));
            total = notes.len();
            notes = notes.into_iter().skip(offset).take(limit).collect();
        }
        let mut lives = Lives::default();
        let mut rfcs = Vec::with_capacity(notes.len());
        for note in notes {
            let (note, run) = settled(&self.0, note).await;
            let next = match asked.transitions {
                true => lives.next(store(&self.0), &note, run.as_ref()).await?,
                false => None,
            };
            let mut rfc = seen(note, run.as_ref());
            rfc.available_transitions = next;
            rfcs.push(rfc);
        }
        Ok(PaginatedResponse::new(rfcs, total, limit, offset))
    }
}

/// Whether an RFC has these words, in small letters.
fn says(note: &Note, words: &str) -> bool {
    let has = |text: &str| text.to_lowercase().contains(words);
    let RfcContent { title, sections } = RfcContent::of(&note.content);
    let section = |it: &RfcSection| has(&it.title) || has(&it.content);
    has(&title)
        || sections.iter().any(section)
        || of_its_author(note.tags.clone()).iter().any(|tag| has(tag))
}

/// Request to write an RFC
#[derive(Deserialize)]
struct CreateRfcBody {
    title: String,
    sections: Vec<RfcSection>,
    importance: Option<String>,
    tags: Option<Vec<String>>,
    /// Without one, it is discussed but goes through no life.
    project_id: Option<Uuid>,
}

impl Sign for Rfcs {
    type Request = CreateRfcBody;
    type Answer = RfcSeen;
    const SIGNED: StatusCode = StatusCode::CREATED;

    async fn sign(&self, _: (), body: CreateRfcBody, by: Caller) -> Result<Written<RfcSeen>> {
        said("title", &body.title)?;
        in_a_project(store(&self.0), body.project_id).await?;
        let content = RfcContent {
            title: body.title,
            sections: body.sections,
        };
        let request = CreateNoteRequest {
            sharing_consent: None,
            project_id: body.project_id,
            note_type: NoteType::Rfc,
            content: written(&content)?,
            importance: importance(body.importance.as_deref())?,
            scope: None,
            tags: body.tags.map(of_its_author),
            anchors: None,
            assertion_rule: None,
            run_id: None,
        };
        let author = by.author(&self.0, "api").await;
        let note = notes(&self.0).create_note(request, &author).await?;
        Ok(Written::quietly(whole(&self.0, note).await?))
    }
}

impl Read for Rfcs {
    type Filter = NoFilter;
    type Answer = RfcSeen;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<RfcSeen> {
        whole(&self.0, named(&self.0, id).await?).await
    }
}

/// Request to change an RFC: what is told changes, the rest stays
#[derive(Deserialize)]
struct UpdateRfcBody {
    title: Option<String>,
    sections: Option<Vec<RfcSection>>,
    importance: Option<String>,
    /// All of them: those of its life stay beside
    tags: Option<Vec<String>>,
}

impl Update for Rfcs {
    type Request = UpdateRfcBody;
    type Answer = RfcSeen;

    async fn update(&self, id: Uuid, body: UpdateRfcBody) -> Result<Written<RfcSeen>> {
        let before = named(&self.0, id).await?;
        if let Some(title) = &body.title {
            said("title", title)?;
        }
        let importance = importance(body.importance.as_deref())?;
        let content = if body.title.is_some() || body.sections.is_some() {
            let was = RfcContent::of(&before.content);
            let content = RfcContent {
                title: body.title.unwrap_or(was.title),
                sections: body.sections.unwrap_or(was.sections),
            };
            Some(written(&content)?)
        } else {
            None
        };
        let tags = body.tags.map(|tags| {
            let its_life = [RFC_RUN, RFC_STATUS].map(|of| Some((of, told(&before.tags, of)?)));
            let its_life = its_life.into_iter().flatten();
            let its_life = its_life.map(|(of, says)| format!("{of}{says}"));
            its_life.chain(of_its_author(tags)).collect()
        });
        let request = UpdateNoteRequest {
            content,
            importance,
            status: None,
            tags,
        };
        let changed = notes(&self.0).update_note(id, request).await?;
        let note = changed.ok_or_else(|| lost(id))?;
        Ok(Written::quietly(whole(&self.0, note).await?))
    }
}

/// `DELETE` of an RFC.
async fn forget(State(served): State<Served<Rfcs>>, Path(id): Path<Uuid>) -> Result<StatusCode> {
    let state = &served.resource.0;
    named(state, id).await?;
    match notes(state).delete_note(id).await? {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(lost(id)),
    }
}

// ============================================================================
// From a state of its life to the next
// ============================================================================

struct Onwards {
    state: OrchestratorState,
    /// One begins at a time: two first steps at once would give an RFC two lives, or a project two protocols for them.
    beginning: Mutex<()>,
}

impl Resource for Onwards {
    /// An RFC.
    type Parent = Uuid;
    type Id = Uuid;
}

impl Create for Onwards {
    type Request = RfcGoes;
    type Answer = RfcSeen;

    async fn create(&self, id: Uuid, req: RfcGoes) -> Result<Written<RfcSeen>> {
        let store = store(&self.state);
        let note = named(&self.state, id).await?;
        let run = match self.going(&note).await? {
            Some(run) => run,
            None => self.begun(id).await?,
        };
        let went = engine::fire_transition(store, run, &req.action).await;
        let went = went.map_err(not_moved)?;
        if !went.success {
            let why = went.error.unwrap_or_else(|| "Transition failed".into());
            return Err(AppError::BadRequest(why));
        }
        let run = store.get_protocol_run(run).await?;
        let events = match &run {
            Some(run) => vec![moved(store, run).await],
            None => Vec::new(),
        };
        // Its note says where it stands now.
        let answer = whole(&self.state, named(&self.state, id).await?).await?;
        Ok(Written { answer, events })
    }
}

impl Onwards {
    /// The run that an RFC names, when it can go on: one that failed or was cancelled does, from where it was, and one
    /// whose protocol is gone leads nowhere.
    async fn going(&self, note: &Note) -> Result<Option<Uuid>> {
        let store = store(&self.state);
        let Some(run) = told(&note.tags, RFC_RUN).and_then(|run| run.parse().ok()) else {
            return Ok(None);
        };
        let Some(mut run) = store.get_protocol_run(run).await? else {
            return Ok(None);
        };
        if store.get_protocol(run.protocol_id).await?.is_none() {
            return Ok(None);
        }
        if matches!(run.status, RunStatus::Failed | RunStatus::Cancelled) {
            run.status = RunStatus::Running;
            run.error = None;
            run.completed_at = None;
            store.update_protocol_run(&mut run).await?;
        }
        Ok(Some(run.id))
    }

    /// Begins the life of an RFC, where it says that it stands.
    async fn begun(&self, id: Uuid) -> Result<Uuid> {
        let _alone = self.beginning.lock().await;
        let store = store(&self.state);
        let note = named(&self.state, id).await?;
        if let Some(run) = self.going(&note).await? {
            return Ok(run);
        }
        let project = note.project_id.ok_or_else(|| {
            let why = "RFC has no project_id — cannot find rfc-lifecycle protocol";
            AppError::BadRequest(why.into())
        })?;
        let life = rfc::lifecycle_or_new(store, project).await?;
        let stood = told(&note.tags, RFC_STATUS);
        let run = rfc::begin(store, &life, project, stood, "transition").await?;
        let its_own = run.id.to_string();
        keep(
            &self.state,
            &note,
            Some(&its_own),
            &stands(&note, Some(&run)),
        )
        .await?;
        Ok(run.id)
    }
}

/// An RFC says where its run is when that was moved by another way than its own: the list of the RFCs that stand
/// somewhere, and the queue of what waits for someone, are read from what it says.
pub(super) async fn follow(state: &OrchestratorState, run: &ProtocolRun) {
    if !rfc::is_its_run(run) {
        return;
    }
    let its_own = NoteFilters {
        note_type: Some(vec![NoteType::Rfc]),
        tags: Some(vec![format!("{RFC_RUN}{}", run.id)]),
        limit: Some(1),
        ..Default::default()
    };
    match notes(state).list_notes(None, None, &its_own).await {
        Ok((found, _)) => {
            for note in found {
                settled(state, note).await;
            }
        }
        Err(error) => tracing::warn!(run = %run.id, %error, "the RFC of a run could not be found"),
    }
}
