//! Who is asked first: the pilot (what a person opens) and the executors (what is delegated), for the whole server and
//! for each project; the short names of the models; and the policy that picks one by what there is to do.

use axum::extract::{Path, State};
use axum::{Extension, Json};

use super::{graph, keep, known};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::provider::settings::{
    project_scope, validate_aliases, validate_policy, validate_roles, ModelAlias, ModelPolicy,
    RoleAssignments, ALIASES_KEY, GLOBAL, POLICY_KEY, ROLES_KEY,
};
use crate::chat::provider::store;
use crate::modules::code::{Answer, Server};
use crate::modules::projects::project;
use crate::modules::who::{who_decides_for_all, who_sets};
#[allow(unused_imports)]
use crate::neo4j::traits::*;

async fn set(
    state: &OrchestratorState,
    scope: &str,
    roles: RoleAssignments,
) -> Answer<RoleAssignments> {
    let graph = graph(state);
    validate_roles(&roles, &known(graph.as_ref()).await?)?;
    let aliases = store::aliases(graph.as_ref()).await?;
    // One that names nothing would be passed over without a word.
    for name in [&roles.pilot, &roles.executor].into_iter().flatten() {
        let name = name.alias.as_ref();
        if let Some(name) = name.filter(|name| !aliases.iter().any(|it| it.alias == **name)) {
            let why = format!("a role goes through an alias that does not exist: '{name}'");
            return Err(AppError::BadRequest(why));
        }
    }
    keep(graph.as_ref(), scope, ROLES_KEY, &roles).await?;
    Ok(Json(roles))
}

pub(super) async fn of_all(State(state): Server) -> Answer<RoleAssignments> {
    Ok(Json(store::roles(graph(&state).as_ref(), GLOBAL).await?))
}

/// The pilot of the server opens the chats of everybody that name nobody.
pub(super) async fn set_for_all(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(roles): Json<RoleAssignments>,
) -> Answer<RoleAssignments> {
    who_decides_for_all(&state, &claims)?;
    set(&state, GLOBAL, roles).await
}

/// A role that it does not say is that of the server.
pub(super) async fn of_a_project(
    State(state): Server,
    Path(slug): Path<String>,
) -> Answer<RoleAssignments> {
    let scope = project_scope(&slug);
    Ok(Json(store::roles(graph(&state).as_ref(), &scope).await?))
}

pub(super) async fn set_for_a_project(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Json(roles): Json<RoleAssignments>,
) -> Answer<RoleAssignments> {
    who_sets(&state, &claims)?;
    project(state.orchestrator.neo4j(), &slug).await?;
    set(&state, &project_scope(&slug), roles).await
}

pub(super) async fn aliases(State(state): Server) -> Answer<Vec<ModelAlias>> {
    Ok(Json(store::aliases(graph(&state).as_ref()).await?))
}

pub(super) async fn set_aliases(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(aliases): Json<Vec<ModelAlias>>,
) -> Answer<Vec<ModelAlias>> {
    who_sets(&state, &claims)?;
    let graph = graph(&state);
    validate_aliases(&aliases, &known(graph.as_ref()).await?)?;
    keep(graph.as_ref(), GLOBAL, ALIASES_KEY, &aliases).await?;
    Ok(Json(aliases))
}

/// `off` until a person sets one.
pub(super) async fn policy(State(state): Server) -> Answer<ModelPolicy> {
    Ok(Json(store::policy(graph(&state).as_ref()).await?))
}

pub(super) async fn set_policy(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(policy): Json<ModelPolicy>,
) -> Answer<ModelPolicy> {
    who_sets(&state, &claims)?;
    let graph = graph(&state);
    let aliases = store::aliases(graph.as_ref()).await?;
    validate_policy(&policy, &|name| aliases.iter().any(|it| it.alias == name))?;
    keep(graph.as_ref(), GLOBAL, POLICY_KEY, &policy).await?;
    Ok(Json(policy))
}
