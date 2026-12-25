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

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use serde::{Deserialize, Serialize};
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
use crate::protocol::rfc::{self, status_of};
use crate::protocol::{engine, ProtocolRun, RunStatus};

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
    let life = Life {
        state: state.clone(),
        beginning: Mutex::new(()),
    };
    let life = Router::new()
        .route("/api/rfcs/{rfc_id}/transition", post(create::<Life>))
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

/// A part of an RFC.
#[derive(Serialize, Deserialize)]
struct RfcSection {
    title: String,
    content: String,
}

/// What the note of an RFC holds.
#[derive(Serialize, Deserialize)]
struct RfcContent {
    title: String,
    sections: Vec<RfcSection>,
}

impl RfcContent {
    /// What was written as a note has the title of its first heading, and a single section.
    fn of(note: &str) -> Self {
        serde_json::from_str(note).unwrap_or_else(|_| Self {
            title: heading(note).unwrap_or("Untitled RFC").to_string(),
            sections: vec![RfcSection {
                title: "Content".to_string(),
                content: note.to_string(),
            }],
        })
    }

    fn written(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| AppError::Internal(e.into()))
    }
}

/// The first heading of a note, less what says that it is an RFC.
fn heading(note: &str) -> Option<&str> {
    note.lines().find_map(|line| {
        let line = line.trim();
        let title = line.strip_prefix("## ").or(line.strip_prefix("# "))?;
        let of_an_rfc = title.strip_prefix("RFC");
        let marks = [" — ", " - ", ": "];
        let bare = of_an_rfc.and_then(|rest| marks.iter().find_map(|mark| rest.strip_prefix(mark)));
        Some(bare.unwrap_or(title).trim()).filter(|title| !title.is_empty())
    })
}

/// What can come next.
#[derive(Serialize)]
struct AvailableTransition {
    trigger: String,
    target_state: String,
    guard: Option<String>,
}

#[derive(Serialize)]
struct Rfc {
    id: Uuid,
    title: String,
    status: String,
    importance: NoteImportance,
    sections: Vec<RfcSection>,
    protocol_run_id: Option<String>,
    current_state: Option<String>,
    /// Told of one whose life goes on, not in a list.
    #[serde(skip_serializing_if = "Option::is_none")]
    available_transitions: Option<Vec<AvailableTransition>>,
    created_at: String,
    /// A note does not say it.
    updated_at: Option<String>,
    created_by: String,
    tags: Vec<String>,
}

impl Rfc {
    /// `run`: the one that it goes through its life in.
    fn of(note: Note, run: Option<&ProtocolRun>) -> Self {
        let RfcContent { title, sections } = RfcContent::of(&note.content);
        Self {
            id: note.id,
            title,
            status: stands(&note, run),
            importance: note.importance,
            sections,
            protocol_run_id: told(&note.tags, RFC_RUN).map(str::to_string),
            current_state: run.and_then(state_of).map(str::to_string),
            available_transitions: None,
            created_at: note.created_at.to_rfc3339(),
            updated_at: None,
            created_by: note.created_by,
            tags: of_its_author(note.tags),
        }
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
async fn whole(state: &OrchestratorState, note: Note) -> Result<Rfc> {
    let (note, run) = settled(state, note).await;
    let mut rfc = Rfc::of(note, run.as_ref());
    if let Some(run) = run.filter(ProtocolRun::is_active) {
        rfc.available_transitions = Some(next(store(state), &run).await?);
    }
    Ok(rfc)
}

/// What can come after the state that a run is in.
async fn next(store: &dyn GraphStore, run: &ProtocolRun) -> Result<Vec<AvailableTransition>> {
    let ways = store.get_protocol_transitions(run.protocol_id).await?;
    let states = store.get_protocol_states(run.protocol_id).await?;
    let called = |id: Uuid| {
        let state = states.iter().find(|state| state.id == id);
        state.map_or_else(|| id.to_string(), |state| state.name.clone())
    };
    let here = ways
        .into_iter()
        .filter(|w| w.from_state == run.current_state);
    Ok(here
        .map(|way| AvailableTransition {
            target_state: called(way.to_state),
            trigger: way.trigger,
            guard: way.guard,
        })
        .collect())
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
    limit: Option<usize>,
    offset: Option<usize>,
}

impl List for Rfcs {
    type Filter = RfcListQuery;
    type Answer = PaginatedResponse<Rfc>;

    async fn list(&self, _: (), asked: RfcListQuery) -> Result<PaginatedResponse<Rfc>> {
        let limit = asked.limit.unwrap_or(50).min(200);
        let offset = asked.offset.unwrap_or(0);
        let status = asked.status.filter(|status| !status.is_empty());
        let importance = importance(asked.importance.as_deref())?;
        let filters = NoteFilters {
            note_type: Some(vec![NoteType::Rfc]),
            importance: importance.map(|importance| vec![importance]),
            tags: status.map(|status| vec![format!("{RFC_STATUS}{status}")]),
            limit: Some(limit as i64),
            offset: Some(offset as i64),
            ..Default::default()
        };
        let workspace = normalize_slug(asked.workspace_slug.as_deref());
        let listed = notes(&self.0).list_notes(asked.project_id, workspace, &filters);
        let (notes, total) = listed.await?;
        let mut rfcs = Vec::with_capacity(notes.len());
        for note in notes {
            let (note, run) = settled(&self.0, note).await;
            rfcs.push(Rfc::of(note, run.as_ref()));
        }
        Ok(PaginatedResponse::new(rfcs, total, limit, offset))
    }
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
    type Answer = Rfc;
    const SIGNED: StatusCode = StatusCode::CREATED;

    async fn sign(&self, _: (), body: CreateRfcBody, by: Caller) -> Result<Written<Rfc>> {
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
            content: content.written()?,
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
    type Answer = Rfc;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Rfc> {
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
    type Answer = Rfc;

    async fn update(&self, id: Uuid, body: UpdateRfcBody) -> Result<Written<Rfc>> {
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
            Some(content.written()?)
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

struct Life {
    state: OrchestratorState,
    /// One begins at a time: two first steps at once would give an RFC two lives, or a project two protocols for them.
    beginning: Mutex<()>,
}

impl Resource for Life {
    /// An RFC.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to make an RFC go on
#[derive(Deserialize)]
struct TransitionRfcBody {
    /// What makes it go: `propose`, `accept`, `reject`... as told by `available_transitions`
    action: String,
}

impl Create for Life {
    type Request = TransitionRfcBody;
    type Answer = Rfc;

    async fn create(&self, id: Uuid, req: TransitionRfcBody) -> Result<Written<Rfc>> {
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

impl Life {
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

#[cfg(test)]
mod tests {
    use super::heading;

    #[test]
    fn the_title_of_a_note_is_its_first_heading() {
        for (note, title) in [
            ("intro\n# RFC — Locks", Some("Locks")),
            ("## RFC - Locks", Some("Locks")),
            ("# RFC: Locks\n# Other", Some("Locks")),
            ("# RFCs of the year", Some("RFCs of the year")),
            ("### Deep\n#\n# ", None),
            ("", None),
        ] {
            assert_eq!(heading(note), title, "{note:?}");
        }
    }
}
