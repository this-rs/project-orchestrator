//! What may be sent where: a project consents to an instance before its content goes there, and the chats outside of any
//! project have consents of their own (B3), which no project inherits.
//!
//! One that is given for all those chats is given by the account that decides for everybody.

use std::collections::{BTreeMap, BTreeSet};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{graph, keep, stored};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::chat::provider::settings::{
    consent_view, project_scope, ConsentRecord, ConsentView, InstanceRecord, CONSENT_PREFIX,
    NO_PROJECT_SCOPE,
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

fn still_there(it: &InstanceRecord, origin: &str) -> Result<()> {
    if it.origin == origin {
        return Ok(());
    }
    let why = "origin_mismatch: the instance no longer points at the origin you were shown";
    Err(AppError::Conflict(why.to_string()))
}

fn agreed(it: &InstanceRecord, claims: &Claims) -> ConsentRecord {
    ConsentRecord {
        provider_id: it.id.clone(),
        origin: it.origin.clone(),
        consented_by: claims.email.clone(),
        consented_at: Utc::now().to_rfc3339(),
        credential_ref: Some(it.credential_ref.clone()),
        host_key_fingerprint: it.host_key_fingerprint(),
    }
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
    still_there(&it, origin)?;
    let consent = agreed(&it, claims);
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

/// Who lets their content go to one instance, all at once: the same consents, from where one sets it up.
#[derive(Serialize)]
pub(super) struct Given {
    provider_id: String,
    /// Where it goes.
    origin: String,
    /// Nobody is asked: every project, and what is outside of any, may use it (B30).
    asks_nobody: bool,
    /// What the chats outside of any project gave.
    outside: Option<ConsentView>,
    /// Every project, whether it gave one or not.
    projects: Vec<OfAProject>,
}

#[derive(Serialize)]
struct OfAProject {
    slug: String,
    /// None: the project is gone, and what it gave is still kept.
    name: Option<String>,
    consent: Option<ConsentView>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Changed {
    /// Where it was when the person was asked: it still has to be there.
    origin: String,
    #[serde(default)]
    allow: BTreeSet<String>,
    #[serde(default)]
    withdraw: BTreeSet<String>,
    /// For the chats outside of any project. Not said: it stays as it is.
    outside: Option<bool>,
}

async fn given(state: &OrchestratorState, it: &InstanceRecord) -> Answer<Given> {
    let graph = graph(state);
    let key = format!("{CONSENT_PREFIX}{}", it.id);
    let read = |(scope, says): (String, String)| {
        let consent = serde_json::from_str::<ConsentRecord>(&says).ok()?;
        Some((scope, consent_view(&consent, Some(it))))
    };
    let kept = graph.llm_settings_by_key(&key).await?;
    let mut kept: BTreeMap<String, ConsentView> = kept.into_iter().filter_map(read).collect();
    let outside = kept.remove(NO_PROJECT_SCOPE);
    let all = graph.list_projects().await?.into_iter();
    let mut projects: Vec<_> = all
        .map(|project| OfAProject {
            consent: kept.remove(&project_scope(&project.slug)),
            slug: project.slug,
            name: Some(project.name),
        })
        .collect();
    let prefix = project_scope("");
    projects.extend(kept.into_iter().filter_map(|(scope, consent)| {
        let slug = scope.strip_prefix(&prefix)?.to_string();
        let consent = Some(consent);
        Some(OfAProject {
            slug,
            name: None,
            consent,
        })
    }));
    projects.sort_by_cached_key(|it| {
        let name = it.name.as_ref().map(|name| name.to_lowercase());
        (name.is_none(), name, it.slug.clone())
    });
    Ok(Json(Given {
        provider_id: it.id.clone(),
        origin: it.origin.clone(),
        asks_nobody: it.auto_consent,
        outside,
        projects,
    }))
}

pub(super) async fn to_one(State(state): Server, Path(id): Path<String>) -> Answer<Given> {
    given(&state, &stored(graph(&state).as_ref(), &id).await?).await
}

/// Several at once. What is not named stays as it is, and nothing is written when one of them cannot be: a project that
/// does not exist, or an instance that went elsewhere.
pub(super) async fn change_to_one(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(id): Path<String>,
    Json(said): Json<Changed>,
) -> Answer<Given> {
    who_sets(&state, &claims)?;
    if said.outside.is_some() {
        who_decides_for_all(&state, &claims)?;
    }
    let both = said.allow.intersection(&said.withdraw).next();
    if let Some(slug) = both {
        let why = format!("project '{slug}' is both allowed and withdrawn");
        return Err(AppError::BadRequest(why));
    }
    let store = graph(&state);
    let it = stored(store.as_ref(), &id).await?;
    still_there(&it, &said.origin)?;
    for slug in &said.allow {
        project(store.as_ref(), slug).await?;
    }
    let outside = said.outside.map(|yes| (NO_PROJECT_SCOPE.to_string(), yes));
    let scopes = |all: &BTreeSet<String>, yes: bool| -> Vec<_> {
        all.iter().map(|slug| (project_scope(slug), yes)).collect()
    };
    let changes = scopes(&said.withdraw, false).into_iter();
    let changes = changes.chain(scopes(&said.allow, true)).chain(outside);
    let key = format!("{CONSENT_PREFIX}{id}");
    for (scope, yes) in changes {
        match yes {
            true => keep(store.as_ref(), &scope, &key, &agreed(&it, &claims)).await?,
            // It was taken back already: that is what is asked.
            false => drop(store.delete_llm_setting(&scope, &key).await?),
        }
    }
    given(&state, &it).await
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
