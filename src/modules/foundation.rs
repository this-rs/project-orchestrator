//! What every conversation starts from: the notes that a person pins, and what the prompt really carries of them.
//!
//! - `GET/PUT  /api/knowledge/pinned-notes`
//! - `GET      /api/knowledge/self-core`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::routing::get;
use axum::{Extension, Json, Router};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{list, serve, Domain, Entity, List, Resource, Result, Served};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::stages::knowledge_injection::{
    foundation_budget_chars, foundation_entry, foundation_landing, load_pinned_notes,
    pinned_notes_scope, store_pinned_notes, MAX_PINNED_NOTES, PINNED_NOTE_CHARS,
};
use crate::modules::who::who_decides_for_all;
use crate::neo4j::models::ProjectNode;
use crate::neo4j::GraphStore;
use crate::notes::{Note, NoteFilters, NoteImportance, NoteStatus};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "foundation",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let pinned = Router::new()
        .route("/api/knowledge/pinned-notes", get(list::<Pinned>).put(pin))
        .with_state(serve(state, Pinned(state.clone())));
    let core = Router::new()
        .route("/api/knowledge/self-core", get(list::<Core>))
        .with_state(serve(state, Core(state.orchestrator.neo4j_arc())));
    vec![
        Entity::new("pinned_note", "pinned_notes", pinned),
        Entity::new("self_core", "self_cores", core),
    ]
}

/// The project that a request names.
async fn project(store: &dyn GraphStore, slug: &str) -> Result<ProjectNode> {
    let found = store.get_project_by_slug(slug).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Project {slug} not found")))
}

// ============================================================================
// Pinned notes: injected in every turn, whatever the message
// ============================================================================

struct Pinned(OrchestratorState);

impl Resource for Pinned {
    type Parent = ();
    type Id = ();
}

/// `?project=<slug>`: the project's pins; absent: the global pins (every session).
#[derive(Deserialize)]
struct PinnedNotesQuery {
    project: Option<String>,
}

/// The pins of a scope.
#[derive(Serialize)]
struct PinnedNotesView {
    /// `global` or `project:<slug>`.
    scope: String,
    note_ids: Vec<Uuid>,
}

impl List for Pinned {
    type Filter = PinnedNotesQuery;
    type Answer = PinnedNotesView;

    async fn list(&self, _: (), asked: PinnedNotesQuery) -> Result<PinnedNotesView> {
        let project = asked.project.as_deref();
        let note_ids = load_pinned_notes(self.0.orchestrator.neo4j(), project).await?;
        Ok(PinnedNotesView {
            scope: pinned_notes_scope(project),
            note_ids,
        })
    }
}

/// `PUT` body: the whole list, in order.
#[derive(Deserialize)]
struct PinnedNotesBody {
    note_ids: Vec<Uuid>,
}

/// `PUT` replaces the pins of a scope (an empty list removes them).
///
/// A pin reaches EVERY turn of every session of its scope: whoever pins writes into the prompts of all of them. So a
/// person only — never an agent, whose note pinned by itself would be a standing injection (refused by the middleware
/// too, see `is_human_only_mutation`) — and the GLOBAL pins, which reach other people's chats, the root account only.
/// A project pin must be a note of that project or a global note; a global pin must be a global note. At most
/// `MAX_PINNED_NOTES`, each existing.
async fn pin(
    State(served): State<Served<Pinned>>,
    Extension(claims): Extension<Claims>,
    Query(asked): Query<PinnedNotesQuery>,
    Json(body): Json<PinnedNotesBody>,
) -> Result<Json<PinnedNotesView>> {
    let state = &served.resource.0;
    let store = state.orchestrator.neo4j();
    let scope = match asked.project.as_deref() {
        Some(slug) => {
            // A person with their own session token: not an agent, an MCP token, a vault
            // token or the server's account (`may_keep_lasting_approvals`, the same rule).
            if state.auth_config.is_some() && !claims.may_keep_lasting_approvals() {
                return Err(AppError::Forbidden(
                    "pinned_notes_human_only: only a signed-in person pins notes".into(),
                ));
            }
            Some(project(store, slug).await?.id)
        }
        None => {
            who_decides_for_all(state, &claims)?;
            None
        }
    };

    let mut seen = HashSet::new();
    let mut note_ids = body.note_ids;
    note_ids.retain(|id| seen.insert(*id));
    let refused = |why: String| Err(AppError::BadRequest(why));
    if note_ids.len() > MAX_PINNED_NOTES {
        return refused(format!(
            "pinned_notes_too_many: at most {MAX_PINNED_NOTES} notes"
        ));
    }
    for id in &note_ids {
        let Some(note) = store.get_note(*id).await? else {
            return refused(format!("pinned_note_unknown: {id}"));
        };
        if note.project_id.is_some() && note.project_id != scope {
            let global = match scope {
                Some(_) => "",
                None => " (a global pin must be a global note)",
            };
            return refused(format!(
                "pinned_note_out_of_scope: {id} belongs to another project{global}"
            ));
        }
    }
    let project = asked.project.as_deref();
    store_pinned_notes(store, project, &note_ids).await?;
    Ok(Json(PinnedNotesView {
        scope: pinned_notes_scope(project),
        note_ids,
    }))
}

// ============================================================================
// The declared core of the self
// ============================================================================

struct Core(Arc<dyn GraphStore>);

impl Resource for Core {
    type Parent = ();
    type Id = ();
}

/// The tag of the notes that speak of the self.
const SELF_TAG: &str = "self";
const SELF_CORE_MAX_NOTES: usize = 10;
/// The scaffolding level of no project: the strictest.
const STRICTEST: u8 = 4;

/// What a person is asked to declare.
///
/// The declared core is a human act (`pinned_notes_human_only`): this route only READS. It publishes the two things a
/// screen cannot guess and that decide everything: how many characters the foundation really gets
/// (`foundation_budget_chars()`, level-independent — the foundation is never adjusted by the scaffolding level), and how
/// many characters of ONE note the prompt keeps. A core written for 4 000 characters lands as two lines of 300 — saying
/// it is the whole point of this endpoint.
#[derive(Serialize)]
struct SelfCoreView {
    /// Always `global`: the core of the self is not a project's foundation.
    scope: &'static str,
    /// The scaffolding level of the project (informational: the foundation budget is level-independent).
    level: u8,
    /// Characters the foundation section gets.
    budget_chars: usize,
    /// Characters of one note the prompt keeps.
    note_char_cap: usize,
    /// Most notes a foundation may hold — the screen refuses the same bound.
    max_notes: usize,
    /// The declared core, in order, with what lands of it.
    pinned: Vec<SelfCoreNote>,
    /// What is proposed when nothing is declared: global, active, critical notes tagged `self`. A PROPOSAL, never an
    /// injection — the person still declares.
    candidates: Vec<SelfCoreNote>,
    /// How many entries of `pinned` (or of `candidates`, when nothing is declared) land.
    slots_used: usize,
}

/// One note of the foundation, with what the prompt would REALLY carry of it.
#[derive(Serialize)]
struct SelfCoreNote {
    id: Uuid,
    note_type: String,
    importance: String,
    /// Characters of the note as written (the prompt keeps far fewer).
    chars: usize,
    /// The line the prompt carries — already flattened and capped, like the renderer.
    entry: String,
    /// Whether that line fits in the budget, IN THIS ORDER.
    lands: bool,
}

/// The notes as the prompt would carry them, and how many of them land.
fn carried(notes: Vec<Note>, budget_chars: usize) -> (Vec<SelfCoreNote>, usize) {
    let entry = |note: &Note| {
        let (kind, weight) = (note.note_type, note.importance);
        foundation_entry(&format!("{kind:?}"), &format!("{weight:?}"), &note.content)
    };
    let entries: Vec<String> = notes.iter().map(entry).collect();
    let (fits, _) = foundation_landing(&entries, budget_chars);
    let carried = notes.into_iter().zip(entries).enumerate();
    let carried = carried.map(|(rank, (note, entry))| SelfCoreNote {
        id: note.id,
        note_type: format!("{:?}", note.note_type).to_lowercase(),
        importance: format!("{:?}", note.importance).to_lowercase(),
        chars: note.content.chars().count(),
        entry,
        lands: rank < fits,
    });
    (carried.collect(), fits)
}

impl List for Core {
    type Filter = PinnedNotesQuery;
    type Answer = SelfCoreView;

    async fn list(&self, _: (), asked: PinnedNotesQuery) -> Result<SelfCoreView> {
        let store = self.0.as_ref();
        let level = match &asked.project {
            Some(slug) => {
                let project = project(store, slug).await?.id;
                store.compute_scaffolding_level(project, None).await?.level
            }
            None => STRICTEST,
        };
        // The budget the turn will really use. Level-independent: a level-dependent number would promise a room the
        // prompt does not have (or hide the room it does).
        let budget_chars = foundation_budget_chars();

        // The declared core, read exactly as the injection reads it: the GLOBAL pins.
        let mut declared = Vec::new();
        for id in load_pinned_notes(store, None).await? {
            declared.extend(store.get_note(id).await?);
        }
        // Nothing declared: propose the kernel. The shape the subject's own notes have, not a ranking of every note in
        // the graph.
        let mut proposed = Vec::new();
        if declared.is_empty() {
            let kernel = NoteFilters {
                status: Some(vec![NoteStatus::Active]),
                importance: Some(vec![NoteImportance::Critical]),
                tags: Some(vec![SELF_TAG.to_string()]),
                global_only: Some(true),
                limit: Some(SELF_CORE_MAX_NOTES as i64),
                sort_by: Some("energy".to_string()),
                sort_order: Some("desc".to_string()),
                ..NoteFilters::default()
            };
            (proposed, _) = store.list_notes(None, None, &kernel).await?;
        }

        let (pinned, declared_fit) = carried(declared, budget_chars);
        let (candidates, proposed_fit) = carried(proposed, budget_chars);
        Ok(SelfCoreView {
            scope: "global",
            level,
            budget_chars,
            note_char_cap: PINNED_NOTE_CHARS,
            max_notes: SELF_CORE_MAX_NOTES,
            slots_used: declared_fit.max(proposed_fit), // one of the two is empty
            pinned,
            candidates,
        })
    }
}
