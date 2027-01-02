//! The engines that a person plugs in beside Claude Code: where each is, what each may be sent, and who chooses it.
//!
//! - instances (`instances`): `/api/chat/providers`, and what each says of itself (`status`, `models`, `limits`)
//! - the same for an agent: `/api/agent/providers`, what the MCP tool `provider` calls
//! - the quota of an account (`quotas`): `/api/chat/providers/{id}/quota`, `/api/chat/provider-quotas`
//! - what may be sent where (`consents`): `/api/projects/{slug}/llm-consents`, `/api/chat/llm-consents`, all that one
//!   instance may be sent (`/api/chat/providers/{id}/consents`), the journal of what was sent
//! - who is asked first (`roles`): the pilot and the executors, the names of the models, their policy
//!
//! All are documents of the settings (`chat::provider::settings`, `chat::provider::store`), and none holds a secret: an
//! instance names the credential that the vault or the environment of the server has. A project consents to an instance
//! before its content goes there, and the consent is bound to the origin and to the credential that were shown (A28).

use std::sync::Arc;

use axum::routing::{get, post, put};
use axum::Router;
use serde::Serialize;

use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::chat::provider::settings::{InstanceRecord, SettingsError};
use crate::chat::provider::store;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;

mod consents;
mod instances;
mod quotas;
mod roles;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "providers",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    use consents as c;
    use instances as i;
    let of_a_person = Router::new()
        .route("/api/chat/providers", get(i::listing).post(i::create))
        .route("/api/chat/providers/test", post(i::test))
        .route("/api/chat/providers/ssh-host-key", post(i::scan_host_key))
        .route(
            "/api/chat/providers/{id}",
            get(i::one)
                .put(i::change)
                .patch(i::change)
                .delete(i::delete),
        )
        .route("/api/chat/providers/{id}/status", get(i::status))
        .route("/api/chat/providers/{id}/limits", get(i::limits))
        .route("/api/chat/providers/{id}/models", get(i::models))
        .with_state(state.clone());
    let of_an_agent = Router::new()
        .route(
            "/api/agent/providers",
            get(i::agent::all).post(i::agent::create),
        )
        .route("/api/agent/providers/test", post(i::agent::test))
        .route(
            "/api/agent/providers/ssh-host-key",
            post(i::agent::scan_host_key),
        )
        .route(
            "/api/agent/providers/{id}",
            get(i::agent::one)
                .patch(i::agent::change)
                .delete(i::agent::delete),
        )
        .route("/api/agent/providers/{id}/status", get(i::agent::status))
        .route("/api/agent/providers/{id}/models", get(i::agent::models))
        .with_state(state.clone());
    let quotas = Router::new()
        .route("/api/chat/provider-quotas", get(quotas::all))
        .route(
            "/api/chat/providers/{id}/quota",
            get(quotas::one).put(quotas::said).delete(quotas::forget),
        )
        .with_state(state.clone());
    let consents = Router::new()
        .route(
            "/api/chat/llm-consents",
            get(c::outside_projects).put(c::allow_outside_projects),
        )
        .route(
            "/api/chat/llm-consents/{provider_id}",
            put(c::allow_one_outside_projects).delete(c::revoke_outside_projects),
        )
        .route(
            "/api/chat/providers/{id}/consents",
            get(c::to_one).put(c::change_to_one),
        )
        .route(
            "/api/projects/{slug}/llm-consent",
            get(c::of_a_project).put(c::allow),
        )
        .route(
            "/api/projects/{slug}/llm-consents",
            get(c::of_a_project).put(c::allow),
        )
        .route(
            "/api/projects/{slug}/llm-consent/{provider_id}",
            put(c::allow_one).delete(c::revoke),
        )
        .route(
            "/api/projects/{slug}/llm-consents/{provider_id}",
            put(c::allow_one).delete(c::revoke),
        )
        .route("/api/chat/send-journal", get(c::journal))
        .with_state(state.clone());
    let roles = Router::new()
        .route(
            "/api/chat/roles",
            get(roles::of_all).put(roles::set_for_all),
        )
        .route(
            "/api/projects/{slug}/llm-roles",
            get(roles::of_a_project).put(roles::set_for_a_project),
        )
        .route(
            "/api/chat/model-aliases",
            get(roles::aliases).put(roles::set_aliases),
        )
        .route(
            "/api/chat/model-policy",
            get(roles::policy).put(roles::set_policy),
        )
        .with_state(state.clone());
    vec![
        Entity::new("provider", "providers", of_a_person),
        Entity::new(
            "provider_for_an_agent",
            "providers_for_an_agent",
            of_an_agent,
        ),
        Entity::new("provider_quota", "provider_quotas", quotas),
        Entity::new("provider_consent", "provider_consents", consents),
        Entity::new("provider_role", "provider_roles", roles),
    ]
}

fn graph(state: &OrchestratorState) -> Arc<dyn GraphStore> {
    state.orchestrator.neo4j_arc()
}

/// Keeps a document of the settings.
async fn keep(
    graph: &dyn GraphStore,
    scope: &str,
    key: &str,
    document: &impl Serialize,
) -> Result<()> {
    let says = serde_json::to_string(document).map_err(anyhow::Error::from)?;
    Ok(graph.put_llm_setting(scope, key, &says).await?)
}

/// The instance that a path names, but Claude Code, which is not one of those that are kept.
async fn stored(graph: &dyn GraphStore, id: &str) -> Result<InstanceRecord> {
    let found = store::instance(graph, id).await?;
    found.ok_or_else(|| SettingsError::UnknownInstance(id.to_string()).into())
}

/// Whether something can be sent to `id`: Claude Code, or one of those that are kept.
async fn known(graph: &dyn GraphStore) -> Result<impl Fn(&str) -> bool> {
    let instances = store::instances(graph).await?;
    Ok(move |id: &str| id == CLAUDE_CODE || instances.iter().any(|it| it.id == id))
}

impl From<SettingsError> for AppError {
    fn from(why: SettingsError) -> Self {
        let says = why.to_string();
        match why {
            SettingsError::Builtin => Self::Forbidden(says),
            SettingsError::UnknownInstance(_) => Self::NotFound(says),
            SettingsError::Invalid(_) | SettingsError::Endpoint(_) => Self::BadRequest(says),
        }
    }
}

#[cfg(test)]
mod tests;
