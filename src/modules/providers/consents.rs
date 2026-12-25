//! What may be sent where: a project consents to an instance before its content goes there, and the chats outside of any
//! project have consents of their own (B3), which no project inherits.
//!
//! One that is given for all those chats is given by the account that decides for everybody.

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{graph, keep, stored};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::chat::provider::settings::{
    consent_view, project_scope, ConsentRecord, ConsentView, CONSENT_PREFIX, NO_PROJECT_SCOPE,
};
use crate::chat::provider::store;
use crate::modules::code::{Answer, Server};
use crate::modules::projects::project;
use crate::modules::who::{who_decides_for_all, who_sets};
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Allowed {
    /// The instance, when the path does not say it.
    provider_id: Option<String>,
    /// Where it was when the person was asked: it still has to be there.
    origin: String,
}

impl Allowed {
    fn instance(&self) -> Result<&str> {
        let why = || AppError::BadRequest("provider_id is required".to_string());
        self.provider_id.as_deref().ok_or_else(why)
    }
}

/// Those of a project, or those of the chats outside of any, and whether each still holds.
async fn all(state: &OrchestratorState, project: Option<&str>) -> Answer<Vec<ConsentView>> {
    let graph = graph(state);
    let instances = store::instances(graph.as_ref()).await?;
    let given = store::consents_for(graph.as_ref(), project).await?;
    let view = |consent: &ConsentRecord| {
        let mut now = instances.iter();
        consent_view(consent, now.find(|it| it.id == consent.provider_id))
    };
    Ok(Json(given.iter().map(view).collect()))
}

/// Where it goes and with what are those that the person saw (A28): if either changes, the consent holds no more.
async fn give(
    state: &OrchestratorState,
    claims: &Claims,
    scope: &str,
    id: &str,
    origin: &str,
) -> Answer<ConsentView> {
    if id == CLAUDE_CODE {
        let why = "claude-code is always allowed: it needs no consent";
        return Err(AppError::BadRequest(why.to_string()));
    }
    let graph = graph(state);
    let it = stored(graph.as_ref(), id).await?;
    if it.origin != origin {
        let why = "origin_mismatch: the instance no longer points at the origin you were shown";
        return Err(AppError::Conflict(why.to_string()));
    }
    let consent = ConsentRecord {
        provider_id: id.to_string(),
        origin: it.origin.clone(),
        consented_by: claims.email.clone(),
        consented_at: Utc::now().to_rfc3339(),
        credential_ref: Some(it.credential_ref.clone()),
        host_key_fingerprint: it.host_key_fingerprint(),
    };
    let key = format!("{CONSENT_PREFIX}{id}");
    keep(graph.as_ref(), scope, &key, &consent).await?;
    Ok(Json(consent_view(&consent, Some(&it))))
}

async fn take_back(state: &OrchestratorState, scope: &str, id: &str) -> Result<StatusCode> {
    let key = format!("{CONSENT_PREFIX}{id}");
    match graph(state).delete_llm_setting(scope, &key).await? {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(AppError::NotFound("no consent to revoke".to_string())),
    }
}

/// A person changes what a project consents to, and the project is one: a consent that is given to a name would be that
/// of the next project that takes it.
async fn of_theirs(state: &OrchestratorState, claims: &Claims, slug: &str) -> Result<String> {
    who_sets(state, claims)?;
    project(state.orchestrator.neo4j(), slug).await?;
    Ok(project_scope(slug))
}

pub(super) async fn of_a_project(
    State(state): Server,
    Path(slug): Path<String>,
) -> Answer<Vec<ConsentView>> {
    all(&state, Some(&slug)).await
}

pub(super) async fn allow(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Json(said): Json<Allowed>,
) -> Answer<ConsentView> {
    let scope = of_theirs(&state, &claims, &slug).await?;
    give(&state, &claims, &scope, said.instance()?, &said.origin).await
}

pub(super) async fn allow_one(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path((slug, id)): Path<(String, String)>,
    Json(said): Json<Allowed>,
) -> Answer<ConsentView> {
    let scope = of_theirs(&state, &claims, &slug).await?;
    give(&state, &claims, &scope, &id, &said.origin).await
}

pub(super) async fn revoke(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path((slug, id)): Path<(String, String)>,
) -> Result<StatusCode> {
    who_sets(&state, &claims)?;
    take_back(&state, &project_scope(&slug), &id).await
}

pub(super) async fn outside_projects(State(state): Server) -> Answer<Vec<ConsentView>> {
    all(&state, None).await
}

pub(super) async fn allow_outside_projects(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(said): Json<Allowed>,
) -> Answer<ConsentView> {
    who_decides_for_all(&state, &claims)?;
    let id = said.instance()?;
    give(&state, &claims, NO_PROJECT_SCOPE, id, &said.origin).await
}

pub(super) async fn allow_one_outside_projects(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
    Json(said): Json<Allowed>,
) -> Answer<ConsentView> {
    who_decides_for_all(&state, &claims)?;
    give(&state, &claims, NO_PROJECT_SCOPE, &id, &said.origin).await
}

pub(super) async fn revoke_outside_projects(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    who_decides_for_all(&state, &claims)?;
    take_back(&state, NO_PROJECT_SCOPE, &id).await
}

#[derive(Deserialize)]
pub(super) struct Sent {
    /// What this project sent.
    project_slug: Option<String>,
    /// 100 when it is not said, 500 at most.
    limit: Option<usize>,
}

/// Who sent the content of which project to which origin (A37), the last first. It never holds what was sent, and an
/// agent has no business reading it: it is the trail that a person follows.
pub(super) async fn journal(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Query(asked): Query<Sent>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    // Under `send:<epoch ms>:<session>`: the last ones last.
    let all = graph(&state).list_llm_settings("journal", "send:").await?;
    let read = |(_, says): &(String, String)| serde_json::from_str::<Value>(says).ok();
    let theirs = |sent: &Value| match &asked.project_slug {
        Some(slug) => sent["project"] == slug.as_str(),
        None => true,
    };
    let entries: Vec<Value> = all
        .iter()
        .rev()
        .filter_map(read)
        .filter(theirs)
        .take(asked.limit.unwrap_or(100).clamp(1, 500))
        .collect();
    Ok(Json(json!({ "entries": entries })))
}
