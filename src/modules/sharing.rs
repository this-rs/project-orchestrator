//! What may leave a project: what it allows, what is said of each of its notes, what was taken back, and the history of
//! that.
//!
//! - `GET   /api/projects/{slug}/sharing`
//! - `POST  /api/projects/{slug}/sharing/enable`, `/disable`, `/retract`
//! - `GET`, `PUT` `/api/projects/{slug}/sharing/policy`
//! - `GET   /api/projects/{slug}/sharing/preview`, `/suggest`, `/last-report`, `/history`, `/tombstones`
//! - `PUT   /api/notes/{note_id}/sharing/consent`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::str::FromStr;

use axum::extract::{Path, Query, State};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::notes::lost;
use super::projects::project;
use super::{said, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::episodes::distill_models::{
    PrivacyMode, SharingAction, SharingConsent, SharingEvent, SharingMode, SharingPolicy,
};
use crate::events::{EntityType, EventEmitter};
use crate::identity::InstanceIdentity;
use crate::neo4j::models::ProjectNode;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use crate::notes::{Note, NoteFilters, NoteStatus, NoteType};
use crate::reception::anchor::SignedTombstone;
use crate::sharing::consent_gate::{compute_shareability_score, run_consent_gate, ConsentDecision};
use crate::sharing::tombstone::{annotate_tombstone, sign_tombstone, AnnotatedTombstone};
use crate::utils::floor_char_boundary;

/// What the history says of something that was taken back.
const RETRACTED: &str = "retracted";

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "sharing",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let sharing = Router::new()
        .route("/api/projects/{slug}/sharing", get(status))
        .route("/api/projects/{slug}/sharing/enable", post(enable))
        .route("/api/projects/{slug}/sharing/disable", post(disable))
        .route("/api/projects/{slug}/sharing/policy", get(policy).put(set))
        .route("/api/projects/{slug}/sharing/preview", get(preview))
        .route("/api/projects/{slug}/sharing/suggest", get(suggest))
        .route("/api/projects/{slug}/sharing/last-report", get(report))
        .route("/api/projects/{slug}/sharing/retract", post(retract))
        .route("/api/projects/{slug}/sharing/tombstones", get(tombstones))
        .route("/api/projects/{slug}/sharing/history", get(history))
        .route("/api/notes/{note_id}/sharing/consent", put(consent))
        .with_state(state.clone());
    vec![Entity::new("sharing", "sharings", sharing)]
}

// ============================================================================
// What the project allows
// ============================================================================

/// The project, and what it allows: nothing as long as nobody said otherwise.
async fn allowing(store: &dyn GraphStore, slug: &str) -> Result<(ProjectNode, SharingPolicy)> {
    let project = project(store, slug).await?;
    let policy = store.get_sharing_policy(project.id).await?;
    Ok((project, policy.unwrap_or_default()))
}

async fn status(State(state): Server, Path(slug): Path<String>) -> Answer<Value> {
    let (_, policy) = allowing(state.orchestrator.neo4j(), &slug).await?;
    Ok(Json(json!({"enabled": policy.enabled, "policy": policy})))
}

async fn enable(state: Server, slug: Path<String>) -> Answer<Value> {
    turn(state, slug, true).await
}

async fn disable(state: Server, slug: Path<String>) -> Answer<Value> {
    turn(state, slug, false).await
}

async fn turn(State(state): Server, Path(slug): Path<String>, on: bool) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let (project, mut policy) = allowing(store, &slug).await?;
    policy.enabled = on;
    store.update_sharing_policy(project.id, &policy).await?;
    Ok(Json(json!({"enabled": on, "policy": policy})))
}

async fn policy(State(state): Server, Path(slug): Path<String>) -> Answer<SharingPolicy> {
    let (_, policy) = allowing(state.orchestrator.neo4j(), &slug).await?;
    Ok(Json(policy))
}

/// What is not given stays as it is.
#[derive(Deserialize)]
struct Allowed {
    enabled: Option<bool>,
    mode: Option<SharingMode>,
    min_shareability_score: Option<f64>,
    /// Every rule: a type that is not there has none any more.
    type_overrides: Option<HashMap<String, SharingAction>>,
}

async fn set(
    State(state): Server,
    Path(slug): Path<String>,
    Json(asked): Json<Allowed>,
) -> Answer<SharingPolicy> {
    let store = state.orchestrator.neo4j();
    let (project, mut policy) = allowing(store, &slug).await?;
    if let Some(score) = asked.min_shareability_score {
        if !(0.0..=1.0).contains(&score) {
            let why = "min_shareability_score must be between 0.0 and 1.0";
            return Err(AppError::BadRequest(why.into()));
        }
        policy.min_shareability_score = score;
    }
    if let Some(rules) = asked.type_overrides {
        // A rule that names no type would let go what somebody wanted to keep.
        let known = |(of, action): (String, SharingAction)| {
            let of = NoteType::from_str(&of).map_err(AppError::BadRequest)?;
            Ok((of.to_string(), action))
        };
        policy.type_overrides = rules.into_iter().map(known).collect::<Result<_>>()?;
    }
    policy.enabled = asked.enabled.unwrap_or(policy.enabled);
    policy.mode = asked.mode.unwrap_or(policy.mode);
    store.update_sharing_policy(project.id, &policy).await?;
    Ok(Json(policy))
}

// ============================================================================
// What is said of a note
// ============================================================================

async fn note(store: &dyn GraphStore, id: Uuid) -> Result<Note> {
    store.get_note(id).await?.ok_or_else(|| lost(id))
}

#[derive(Deserialize)]
struct Agreed {
    consent: SharingConsent,
}

async fn consent(
    State(state): Server,
    Path(id): Path<Uuid>,
    Json(agreed): Json<Agreed>,
) -> Answer<Value> {
    let note = note(state.orchestrator.neo4j(), id).await?;
    agree(&state, &note, agreed.consent).await?;
    let says = json!({"note_id": id, "consent": agreed.consent, "updated": true});
    Ok(Json(says))
}

async fn agree(state: &OrchestratorState, note: &Note, consent: SharingConsent) -> Result<()> {
    let store = state.orchestrator.neo4j();
    store.update_sharing_consent(note.id, &consent).await?;
    let says = json!({"sharing_consent": consent});
    let (id, project) = (
        note.id.to_string(),
        note.project_id.map(|id| id.to_string()),
    );
    let bus = &state.event_bus;
    bus.emit_updated(EntityType::Note, &id, says, project);
    Ok(())
}

// ============================================================================
// What would leave
// ============================================================================

/// All of them, unless a part is asked for.
#[derive(Deserialize)]
struct Part {
    limit: Option<usize>,
    offset: Option<usize>,
}

impl Part {
    fn of<T>(&self, all: impl IntoIterator<Item = T>) -> impl Iterator<Item = T> {
        let from = all.into_iter().skip(self.offset.unwrap_or(0));
        from.take(self.limit.unwrap_or(usize::MAX))
    }
}

/// Every note of a project, the newest first.
async fn notes_of(store: &dyn GraphStore, project: Uuid) -> Result<Vec<Note>> {
    let every = NoteFilters {
        limit: Some(i64::MAX),
        ..Default::default()
    };
    let (notes, _) = store.list_notes(Some(project), None, &every).await?;
    Ok(notes)
}

/// Its first line, without the marks of a title, and 120 bytes at most.
fn title(content: &str) -> String {
    let line = content.lines().next().unwrap_or("");
    let line = line.trim_start_matches('#').trim();
    match line.len() > 120 {
        true => format!("{}…", &line[..floor_char_boundary(line, 120)]),
        false => line.to_string(),
    }
}

/// What the policy says of each note, and why when it keeps it.
async fn preview(
    State(state): Server,
    Path(slug): Path<String>,
    Query(part): Query<Part>,
) -> Answer<Vec<Value>> {
    let store = state.orchestrator.neo4j();
    let (project, policy) = allowing(store, &slug).await?;
    let notes = notes_of(store, project.id).await?;
    let (_, decided) = run_consent_gate(&notes, &policy);
    let told = part.of(decided).map(|(note, decision)| {
        let (decision, reason) = match decision {
            ConsentDecision::Allow => ("allow", None),
            ConsentDecision::Deny(why) => ("deny", Some(why)),
            ConsentDecision::PendingReview => ("review", None),
        };
        json!({
            "note_id": note.id,
            "note_type": note.note_type,
            "content_preview": title(&note.content),
            "consent": note.sharing_consent,
            "shareability_score": compute_shareability_score(note),
            "decision": decision,
            "reason": reason,
        })
    });
    Ok(Json(told.collect()))
}

/// Those that are worth it and that nobody spoke about, the best first. One that is out of date, or of a type that never
/// leaves, is not proposed.
async fn suggest(
    State(state): Server,
    Path(slug): Path<String>,
    Query(part): Query<Part>,
) -> Answer<Vec<Value>> {
    let store = state.orchestrator.neo4j();
    let (project, policy) = allowing(store, &slug).await?;
    let least = policy.min_shareability_score;
    let never = |note: &Note| {
        let rule = policy.type_overrides.get(&note.note_type.to_string());
        rule == Some(&SharingAction::Never)
    };
    let notes = notes_of(store, project.id).await?;
    let open = notes.iter().filter(|note| {
        note.sharing_consent == SharingConsent::NotSet
            && note.status == NoteStatus::Active
            && !never(note)
    });
    let scored = open.map(|note| (compute_shareability_score(note), note));
    let mut worth: Vec<_> = scored.filter(|(score, _)| *score >= least).collect();
    worth.sort_by(|a, b| b.0.total_cmp(&a.0));
    let told = part.of(worth).map(|(score, note)| {
        json!({
            "note_id": note.id,
            "note_type": note.note_type,
            "content_preview": title(&note.content),
            "shareability_score": score,
            "reason": format!("Score {score:.2} >= threshold {least:.2}, consent not yet set"),
        })
    });
    Ok(Json(told.collect()))
}

/// How many notes would leave, how many wait for somebody, and what keeps the others: made when it is asked for.
async fn report(State(state): Server, Path(slug): Path<String>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let (project, policy) = allowing(store, &slug).await?;
    let notes = notes_of(store, project.id).await?;
    let (counted, _) = run_consent_gate(&notes, &policy);
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    for denied in &counted.denied_reasons {
        let reason = json!(denied.reason);
        *why.entry(reason.as_str().unwrap_or_default().into())
            .or_default() += 1;
    }
    let why: Vec<Value> = why
        .iter()
        .map(|(reason, count)| json!({"reason": reason, "count": count}))
        .collect();
    let stats = json!({
        "consent_allowed": counted.consent_allowed,
        "consent_denied": counted.consent_denied,
        "consent_pending": counted.consent_pending,
        "denied_reasons": why,
    });
    Ok(Json(json!({"stats": stats, "generated_at": Utc::now()})))
}

// ============================================================================
// What was taken back
// ============================================================================

#[derive(Deserialize)]
struct Taken {
    note_id: Option<Uuid>,
    content_hash: Option<String>,
    reason: Option<String>,
}

/// A signature that nobody made would be worth nothing: without an identity, there is none.
fn signed(
    identity: Option<&InstanceIdentity>,
    content: &str,
    reason: Option<String>,
) -> Result<SignedTombstone> {
    let nobody = "tombstone signing requires an instance identity (none configured)";
    let identity = identity.ok_or_else(|| AppError::NotImplemented(nobody.into()))?;
    Ok(sign_tombstone(identity, content.into(), Utc::now(), reason))
}

/// It stays from now on, and a signed tombstone says so to who has it.
async fn retract(
    State(state): Server,
    Path(slug): Path<String>,
    Json(taken): Json<Taken>,
) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &slug).await?;
    let bad = |why: String| Err(AppError::BadRequest(why));
    let note = match taken.note_id {
        Some(id) => Some(note(store, id).await?),
        None => None,
    };
    if let Some(note) = &note {
        if note.project_id != Some(project.id) {
            return bad(format!("note {} is not of the project {slug}", note.id));
        }
    }
    let content = match (taken.content_hash, &note) {
        (Some(content), _) => content,
        (None, Some(note)) => format!("note:{}", note.id),
        (None, None) => return bad("Either note_id or content_hash must be provided".into()),
    };
    said("content_hash", &content)?;
    let tombstone = signed(state.identity.as_deref(), &content, taken.reason)?;

    // It stops leaving before anything is said: what fails next can be asked again.
    if let Some(note) = &note {
        agree(&state, note, SharingConsent::ExplicitDeny).await?;
    }
    store.persist_tombstone(&tombstone).await?;
    let event = SharingEvent {
        id: Uuid::new_v4().to_string(),
        project_id: Some(project.id),
        content_hash: content.clone(),
        artifact_type: "note".into(),
        action: RETRACTED.into(),
        source_did: tombstone.issuer_did,
        target_did: "broadcast".into(),
        timestamp: tombstone.issued_at,
        consent: SharingConsent::ExplicitDeny,
        privacy_mode: PrivacyMode::Standard,
        reason: tombstone.reason,
    };
    store.create_sharing_event(&event).await?;
    Ok(Json(json!({
        "retracted": true,
        "content_hash": content,
        "tombstone_persisted": true,
        "event_recorded": true,
    })))
}

/// Those of what this project took back, and whether each signature holds.
async fn tombstones(
    State(state): Server,
    Path(slug): Path<String>,
) -> Answer<Vec<AnnotatedTombstone>> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &slug).await?;
    let told = store.list_sharing_events(project.id, i64::MAX, 0).await?;
    let taken = told.into_iter().filter(|event| event.action == RETRACTED);
    let taken: HashSet<String> = taken.map(|event| event.content_hash).collect();
    let every = store.list_tombstones().await?.into_iter();
    let its = every.filter(|tombstone| taken.contains(&tombstone.content_hash));
    Ok(Json(its.map(annotate_tombstone).collect()))
}

#[derive(Deserialize)]
struct Told {
    /// 50 when it is not said, 200 at most.
    limit: Option<u32>,
    offset: Option<u32>,
}

/// The last first, with those written before a project was told of them.
async fn history(
    State(state): Server,
    Path(slug): Path<String>,
    Query(page): Query<Told>,
) -> Answer<Vec<SharingEvent>> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &slug).await?;
    let limit = page.limit.unwrap_or(50).min(200);
    let told = store.list_sharing_events(project.id, limit.into(), page.offset.unwrap_or(0).into());
    Ok(Json(told.await?))
}

#[cfg(test)]
mod tests {
    use super::{signed, title, AppError};

    #[test]
    fn a_server_without_an_identity_signs_nothing() {
        let refused = signed(None, "beef", None);
        assert!(matches!(refused, Err(AppError::NotImplemented(_))));
    }

    #[test]
    fn a_title_is_cut_between_two_characters() {
        let line = format!("a{}", "é".repeat(80));
        assert_eq!(title(&line), format!("a{}…", "é".repeat(59)));
        assert_eq!(title("## Sub Title\nand more"), "Sub Title");
        assert_eq!(title("  \n  "), "");
    }
}
