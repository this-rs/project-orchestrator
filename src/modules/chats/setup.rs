//! How the chat is set: the mode in which a conversation starts, the tools that it may call, the Claude Code CLI that runs
//! it, the models that are shown, and what each person allowed for good.
//!
//! What is written here applies to what is opened from then on, and is kept in `config.yaml`. A person writes it: an agent
//! that could would open its next session in trust.

use std::path::Path as Directory;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::Signed;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::chat::cli_auth::{check_cli_auth_status, CliAuthStatus};
use crate::chat::cli_version::{
    check_cli_status, install_or_upgrade_cli, CliInstallResult, CliVersionStatus,
};
use crate::chat::effort::StallReport;
use crate::chat::lasting_rules::LastingRule;
use crate::chat::model_catalog::ModelDefinition;
use crate::chat::path_detect::detect_user_path;
use crate::chat::provider::resolver::CLAUDE_CODE;
use crate::chat::session_grants::declarations_for_project;
use crate::chat::{ChatConfig, ChatManager, PermissionConfig};
use crate::modules::code::{Answer, Server};
use crate::modules::Result;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::setup_claude::{setup_claude_code, SetupConfig};
use crate::update::service::apply_auto_update;

// ============================================================================
// How a conversation starts
// ============================================================================

/// With the model that a new conversation has, for the interface to choose it.
pub(super) async fn permissions(State(state): Server) -> Answer<Value> {
    let manager = state.chat()?;
    let may = manager.get_permission_config().await;
    Ok(Json(json!({
        "mode": may.mode, "allowed_tools": may.allowed_tools,
        "disallowed_tools": may.disallowed_tools, "default_model": manager.config.default_model,
    })))
}

pub(super) async fn set_permissions(
    State(state): Server,
    Json(says): Json<PermissionConfig>,
) -> Answer<PermissionConfig> {
    let set = state.chat()?.update_permission_config(says).await;
    let set = set.map_err(|why| AppError::BadRequest(why.to_string()))?;
    Ok(Json(set))
}

async fn all_of_it(manager: &ChatManager) -> Json<Value> {
    let may = manager.get_permission_config().await;
    let program = manager.get_env_config().await;
    Json(json!({
        "mode": may.mode, "allowed_tools": may.allowed_tools,
        "disallowed_tools": may.disallowed_tools, "default_model": manager.config.default_model,
        "process_path": program.process_path, "claude_cli_path": program.claude_cli_path,
        "auto_update_cli": program.auto_update_cli, "auto_update_app": program.auto_update_app,
    }))
}

pub(super) async fn config(State(state): Server) -> Answer<Value> {
    Ok(all_of_it(state.chat()?).await)
}

/// What is not said does not change; an empty path is none.
#[derive(Deserialize)]
pub(super) struct Said {
    mode: Option<String>,
    allowed_tools: Option<Vec<String>>,
    disallowed_tools: Option<Vec<String>>,
    process_path: Option<String>,
    claude_cli_path: Option<String>,
    auto_update_cli: Option<bool>,
    auto_update_app: Option<bool>,
}

pub(super) async fn set_config(State(state): Server, Json(says): Json<Said>) -> Answer<Value> {
    let manager = state.chat()?;
    let named = [&says.allowed_tools, &says.disallowed_tools];
    if says.mode.is_some() || named.iter().any(|tools| tools.is_some()) {
        let now = manager.get_permission_config().await;
        let set = manager.update_permission_config(PermissionConfig {
            mode: says.mode.unwrap_or(now.mode),
            allowed_tools: says.allowed_tools.unwrap_or(now.allowed_tools),
            disallowed_tools: says.disallowed_tools.unwrap_or(now.disallowed_tools),
        });
        // A mode that there is not: nothing else of what was asked is done.
        let set = set.await;
        set.map_err(|why| AppError::BadRequest(why.to_string()))?;
    }
    let path = |says: String| Some(says).filter(|says| !says.is_empty());
    if let Some(says) = says.process_path {
        manager.update_process_path(path(says)).await;
    }
    if let Some(says) = says.claude_cli_path {
        manager.update_claude_cli_path(path(says)).await;
    }
    if let Some(yes) = says.auto_update_cli {
        manager.update_auto_update_cli(yes).await;
    }
    if let Some(yes) = says.auto_update_app {
        manager.update_auto_update_app(yes).await;
        // Who looks for the next version of the server has a flag of its own, and would have learned it at the next
        // start only.
        apply_auto_update(yes);
    }
    manager.persist_chat_config_to_yaml().await?;
    Ok(all_of_it(manager).await)
}

// ============================================================================
// The models, and the program that runs them
// ============================================================================

/// The Claude models that the selector shows: those that were read last, and a few that are known when none was. It is
/// asked before one signs in, and never fails (`chat::model_catalog`).
pub(super) async fn models(State(state): Server) -> Json<Vec<ModelDefinition>> {
    let mut models = state.model_catalog.get_models().await;
    if let Some(manager) = &state.chat_manager {
        for model in &mut models {
            if let Some(efforts) = manager.model_efforts(CLAUDE_CODE, &model.id) {
                model.supported_efforts = Some(efforts.supported);
                model.default_effort = efforts.default;
            }
        }
    }
    Json(models)
}

/// The `PATH` that the shell of the server gives, for `process_path`.
pub(super) async fn shell_path() -> Json<Value> {
    match detect_user_path().await {
        Some(path) => Json(json!({ "path": path })),
        None => {
            let why = "Could not detect PATH from login shell";
            Json(json!({"path": null, "error": why}))
        }
    }
}

/// The version of the CLI, and whether there is another. `latest_version` is `null` when the registry does not answer.
pub(super) async fn cli() -> Json<CliVersionStatus> {
    Json(check_cli_status().await)
}

/// Whether somebody is signed in to it, and how.
pub(super) async fn cli_account() -> Json<CliAuthStatus> {
    Json(check_cli_auth_status().await)
}

#[derive(Deserialize)]
pub(super) struct Version {
    /// The last one when it is not said.
    version: Option<String>,
}

/// Installs it, or brings it up to date. That it could not be done is said in the answer (`success`): it is no failure of
/// this server.
pub(super) async fn install_cli(
    State(state): Server,
    Json(asked): Json<Version>,
) -> Json<CliInstallResult> {
    let done = install_or_upgrade_cli(asked.version.as_deref()).await;
    // It is the engine of who names none again (B2), from the next conversation on.
    if let Some(manager) = &state.chat_manager {
        manager.forget_claude_cli_detection();
    }
    if done.success {
        plug_in(&state).await;
    }
    Json(done)
}

/// Gives it the tools of PO, which the start of the server had left out for want of it (review of #722).
async fn plug_in(state: &OrchestratorState) {
    let auth = state.auth_config.as_ref();
    let setup = SetupConfig {
        mcp_server_path: ChatConfig::detect_mcp_server_path_public(),
        server_port: state.server_port,
        jwt_secret: auth.map(|auth| auth.jwt_secret.clone()),
    };
    let done = tokio::task::spawn_blocking(move || setup_claude_code(&setup)).await;
    let done = done.map_err(anyhow::Error::from);
    match done.and_then(|done| done) {
        Ok(outcome) => tracing::info!(?outcome, "Claude Code MCP configured after install"),
        Err(error) => tracing::warn!(%error, "Claude Code MCP setup after install failed"),
    }
}

/// How the turns ended by how hard their model was told to think: how many called no tool, and how many stopped short.
pub(super) async fn stalls(State(state): Server) -> Answer<StallReport> {
    let turns = state.orchestrator.neo4j().turn_effort_stalls().await?;
    Ok(Json(StallReport::new(turns)))
}

// ============================================================================
// What a person allowed for good
// ============================================================================

/// Whose rules these are: a person who signed in with their own session, and never an agent, an MCP token, the account
/// of the server or nobody (P11b). A rule comes from the answer of that person to a request of their own conversation.
pub(super) fn whose(claims: &Signed) -> Result<String> {
    match claims {
        Some(claims) if claims.may_keep_lasting_approvals() => Ok(claims.sub.clone()),
        Some(_) => {
            let why = "lasting permission rules are managed by their person only, signed in";
            Err(AppError::Forbidden(why.to_string()))
        }
        None => {
            let why = "sign in to manage your lasting permission rules";
            Err(AppError::Unauthorized(why.to_string()))
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Of {
    /// Those of this project.
    project: Option<String>,
}

/// The last first. `enabled` is false on a server that keeps none. One that `holds` no more is shown, and allows nothing:
/// it was changed by hand, or what it calls does not only read any more.
pub(super) async fn lasting_rules(
    State(state): Server,
    claims: Signed,
    Query(asked): Query<Of>,
) -> Answer<Value> {
    let person = whose(&claims)?;
    let manager = state.chat()?;
    let Some(kept) = manager.lasting_rule_store() else {
        return Ok(Json(json!({"enabled": false, "rules": []})));
    };
    let declared = manager.config.read_only_mcp_tools.clone();
    let of_project = move |project: &str| asked.project.as_ref().is_none_or(|it| it == project);
    // They are files, and so is what a project says of its tools (`.mcp.json`).
    let read = tokio::task::spawn_blocking(move || {
        let mut rules = kept.rules(&person);
        rules.retain(|rule| of_project(&rule.project));
        rules.sort_by_key(|rule| std::cmp::Reverse(rule.created_at));
        let view = |rule: &LastingRule| {
            // As a session of its project decides it: by the tools that are said to only read, but those that the project
            // says again. One without a directory (an older form) holds nothing.
            let root = Directory::new(&rule.root);
            let holds = !rule.root.is_empty()
                && rule
                    .grant(&declarations_for_project(&declared, Some(root)))
                    .is_some();
            let outside = rule.input.get("dangerouslyDisableSandbox");
            let outside = outside.is_some_and(|it| !it.is_null() && *it != Value::Bool(false));
            json!({
                "id": rule.id, "project": rule.project, "root": rule.root,
                "sandbox_disabled": outside, "engine": rule.asker, "tool": rule.tool,
                "rule": rule.rule, "created_at": rule.created_at, "session_id": rule.session_id,
                "holds": holds,
            })
        };
        rules.iter().map(view).collect::<Vec<_>>()
    });
    let rules = read.await.map_err(anyhow::Error::from)?;
    Ok(Json(json!({"enabled": true, "rules": rules})))
}

/// What it covered is asked again from the next request on, in every conversation.
pub(super) async fn revoke_rule(
    State(state): Server,
    claims: Signed,
    Path(id): Path<Uuid>,
) -> Result<StatusCode> {
    let person = whose(&claims)?;
    let none = || AppError::NotFound(format!("no lasting permission rule {id}"));
    let kept = state.chat()?.lasting_rule_store().ok_or_else(none)?;
    let revoked = tokio::task::spawn_blocking(move || kept.revoke(&person, id)).await;
    match revoked
        .map_err(anyhow::Error::from)?
        .map_err(anyhow::Error::from)?
    {
        true => Ok(StatusCode::NO_CONTENT),
        false => Err(none()),
    }
}
