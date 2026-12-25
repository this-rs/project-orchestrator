//! How a conversation gets its engine and its model when nobody names them: how much of the choice is left to PO, among
//! which models, what was decided, and what was learned from it.
//!
//! - `GET/PUT /api/chat/routing`, `GET/PUT/DELETE /api/projects/{slug}/routing`: how much is left to PO (`primary |
//!   executors_only | full`) and how far what it learned is trusted (`shadow | advisory | auto`)
//! - `GET /api/chat/routing/decisions`, `/api/chat/routing/report`: what it decided, and what came of it
//! - `POST /api/chat/effective-capabilities/preview`: what a draft may rely on for its images
//! - `GET/PUT /api/chat/auto-models`: among which models the Auto of a person chooses
//! - `GET/PUT/DELETE /api/chat/delegation-limits`, `/api/chat/deferred-tools`: how many agents one may have at work, and
//!   the tools that a session looks for before it has them
//!
//! A person sets them, never an agent, which could otherwise choose the engine that it runs on; and an agent does not
//! read how it is routed, nor could it tune itself against the report. A body that is refused is told why by a `code`,
//! and what it said is not repeated.

use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{json, Value};

use super::code::{Answer, Server};
use super::projects::project;
use super::who::{a_person, who_decides_for_all, who_sets};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::provider::cognitive::candidates::ModelFacts;
use crate::chat::provider::cognitive::decision::Pick;
use crate::chat::provider::cognitive::report::{
    build_report_with, PickPrice, PriceLookup, RoutingDecisionView, RoutingReport,
};
use crate::chat::provider::cognitive::store::{DecisionFilter, RoutingArmStore};
use crate::chat::provider::cognitive::{
    self, auto_models, parse_routing_settings, ConversationRoutingMode, EffectiveRouting,
    RoutingScope, ROUTING_KEY,
};
use crate::chat::provider::settings::{project_scope, GLOBAL};
use crate::chat::types::{
    settle_routing_pool, EffectiveCapabilities, EffectiveCapability, EffectiveCause,
    RoutingPoolEntry,
};
use crate::chat::{deferred_tools, delegation_limits, envelope, ChatManager};
use crate::neo4j::routing::Neo4jRoutingStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "routing",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let settings = Router::new()
        .route("/api/chat/routing", get(of_all).put(set_for_all))
        .route(
            "/api/projects/{slug}/routing",
            get(of_a_project).put(set_for_a_project).delete(as_for_all),
        )
        .with_state(state.clone());
    let decisions = Router::new()
        .route("/api/chat/routing/decisions", get(decisions))
        .route("/api/chat/routing/report", get(report))
        .route("/api/chat/effective-capabilities/preview", post(preview))
        .with_state(state.clone());
    let models = Router::new()
        .route("/api/chat/auto-models", get(my_models).put(set_my_models))
        .with_state(state.clone());
    let limits = Router::new()
        .route(
            "/api/chat/delegation-limits",
            get(most_agents)
                .put(set_most_agents)
                .delete(reset_most_agents),
        )
        .route(
            "/api/chat/deferred-tools",
            get(deferred).put(set_deferred).delete(reset_deferred),
        )
        .with_state(state.clone());
    vec![
        Entity::new("routing", "routings", settings),
        Entity::new("routing_decision", "routing_decisions", decisions),
        Entity::new("auto_model", "auto_models", models),
        Entity::new("session_limit", "session_limits", limits),
    ]
}

fn refused(code: &'static str, why: impl Into<String>) -> AppError {
    AppError::refused(StatusCode::BAD_REQUEST, code, why)
}

fn chats(state: &OrchestratorState) -> Result<&Arc<ChatManager>> {
    let why = || AppError::NotImplemented("the chat is not enabled on this server".to_string());
    state.chat_manager.as_ref().ok_or_else(why)
}

// ============================================================================
// How much is left to PO
// ============================================================================

/// What applies, and where it comes from: this project, the server, or nobody (`primary`, and nothing that was learned is
/// applied).
async fn applies(state: &OrchestratorState, slug: Option<&str>) -> Answer<EffectiveRouting> {
    let routing = cognitive::load_routing(state.orchestrator.neo4j(), slug).await?;
    Ok(Json(routing.into()))
}

async fn set(
    state: &OrchestratorState,
    scope: &str,
    from: RoutingScope,
    said: &Value,
) -> Answer<EffectiveRouting> {
    let settings =
        parse_routing_settings(said).map_err(|why| refused(why.code(), why.to_string()))?;
    let document = serde_json::to_string(&settings).map_err(anyhow::Error::from)?;
    let store = state.orchestrator.neo4j();
    store.put_llm_setting(scope, ROUTING_KEY, &document).await?;
    Ok(Json(EffectiveRouting::new(settings, from)))
}

async fn of_all(State(state): Server) -> Answer<EffectiveRouting> {
    applies(&state, None).await
}

async fn set_for_all(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(said): Json<Value>,
) -> Answer<EffectiveRouting> {
    who_sets(&state, &claims)?;
    set(&state, GLOBAL, RoutingScope::Global, &said).await
}

async fn of_a_project(State(state): Server, Path(slug): Path<String>) -> Answer<EffectiveRouting> {
    applies(&state, Some(&slug)).await
}

async fn set_for_a_project(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
    Json(said): Json<Value>,
) -> Answer<EffectiveRouting> {
    who_sets(&state, &claims)?;
    project(state.orchestrator.neo4j(), &slug).await?;
    set(&state, &project_scope(&slug), RoutingScope::Project, &said).await
}

/// What it said of its own goes: it is routed as the others again.
async fn as_for_all(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Path(slug): Path<String>,
) -> Result<StatusCode> {
    who_sets(&state, &claims)?;
    let store = state.orchestrator.neo4j();
    let scope = project_scope(&slug);
    if store.delete_llm_setting(&scope, ROUTING_KEY).await? {
        return Ok(StatusCode::NO_CONTENT);
    }
    let why = format!("project '{slug}' has no routing override");
    Err(AppError::NotFound(why))
}

// ============================================================================
// What was decided
// ============================================================================

fn who_reads(state: &OrchestratorState, claims: &Claims) -> Result<()> {
    let why = "the routing log can only be read by a signed-in user";
    a_person(state, claims, why)
}

fn decided(state: &OrchestratorState) -> Neo4jRoutingStore {
    Neo4jRoutingStore::new(state.orchestrator.neo4j_arc())
}

#[derive(Deserialize)]
struct Asked {
    /// The decisions of this project.
    project_slug: Option<String>,
    /// 50 when it is not said, 200 at most.
    limit: Option<usize>,
    offset: Option<usize>,
    /// Those that were taken from then on (RFC 3339).
    since: Option<DateTime<Utc>>,
}

/// The last first. How many there are in all is not counted: `has_more` says that others follow.
async fn page(store: &dyn RoutingArmStore, asked: Asked) -> anyhow::Result<Value> {
    let limit = asked.limit.unwrap_or(50).clamp(1, 200);
    let offset = asked.offset.unwrap_or(0);
    let filter = DecisionFilter {
        project_slug: asked.project_slug,
        since: asked.since,
        session_id: None,
        limit: Some(limit + 1),
        offset,
    };
    let found = store.decisions(&filter).await?;
    let has_more = found.len() > limit;
    let items = found.iter().take(limit).map(RoutingDecisionView::from);
    let items: Vec<_> = items.collect();
    Ok(json!({"items": items, "limit": limit, "offset": offset, "has_more": has_more}))
}

async fn decisions(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Query(asked): Query<Asked>,
) -> Answer<Value> {
    who_reads(&state, &claims)?;
    Ok(Json(page(&decided(&state), asked).await?))
}

#[derive(Deserialize)]
struct Between {
    project_slug: Option<String>,
    from: Option<DateTime<Utc>>,
    to: Option<DateTime<Utc>>,
}

async fn report(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Query(asked): Query<Between>,
) -> Answer<RoutingReport> {
    who_reads(&state, &claims)?;
    let manager = state.chat_manager.as_deref();
    Ok(Json(sum_up(&decided(&state), manager, asked).await?))
}

async fn sum_up(
    store: &dyn RoutingArmStore,
    manager: Option<&ChatManager>,
    asked: Between,
) -> anyhow::Result<RoutingReport> {
    let slug = asked.project_slug.as_deref();
    let models = match manager {
        Some(manager) => manager.routing_pool_known(slug).await,
        None => Vec::new(),
    };
    build_report_with(store, &Prices(models), slug, asked.from, asked.to).await
}

/// What the models that the router sees now cost: today, and not when a decision was taken. The report says so of what it
/// estimates from it.
struct Prices(Vec<ModelFacts>);

impl PriceLookup for Prices {
    fn price(&self, pick: &Pick) -> Option<PickPrice> {
        let mut models = self.0.iter();
        let model =
            models.find(|it| it.provider_id == pick.provider_id && it.model == pick.model)?;
        let price = model.price?;
        Some(PickPrice {
            input_per_mtok: price.input_per_mtok,
            output_per_mtok: price.output_per_mtok,
            basis: model.cost_basis,
        })
    }
}

/// What a draft chose for its engine. Who it is of and how it asks are those of the token, and the facts are what the
/// server knows: nothing here is taken from the mode.
#[derive(Deserialize)]
struct Draft {
    project_slug: Option<String>,
    provider_id: String,
    model: String,
    #[serde(default)]
    explicit_model: bool,
    #[serde(default)]
    provider_imposed: bool,
    routing_mode: Option<ConversationRoutingMode>,
    routing_pool: Option<Vec<RoutingPoolEntry>>,
}

/// What a draft, which has no session yet, may rely on for its images. No provider is started and nothing is kept: the
/// turn that is sent checks everything again. Without a router, it says so rather than « without images ». Never
/// anonymous: the consents are those of the person.
async fn preview(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(draft): Json<Draft>,
) -> Answer<EffectiveCapabilities> {
    who_reads(&state, &claims)?;
    if state.auth_config.is_none() {
        let why = "the capability preview requires a signed-in user";
        return Err(AppError::Forbidden(why.to_string()));
    }
    let can = chats(&state)?.preview_effective_capabilities(
        draft.project_slug,
        draft.provider_id,
        draft.model,
        draft.explicit_model,
        draft.provider_imposed,
        draft.routing_mode,
        draft.routing_pool,
        Some(claims.sub.clone()),
        None,
    );
    let nobody = || EffectiveCapabilities {
        images: EffectiveCapability::snapshot(false, EffectiveCause::NoRouter),
    };
    Ok(Json(can.await.unwrap_or_else(nobody)))
}

// ============================================================================
// Among which models
// ============================================================================

/// The most models that a person can name.
const MOST_MODELS: usize = 500;

/// Whose list it is: that of who signed in, as for the approvals that last. One that everybody shares would let a person
/// steer the Auto of the others (review of #722).
fn person(claims: &Claims) -> Result<&str> {
    let why = "the models Auto may use are set by their person only, signed in";
    let refused = || AppError::Forbidden(why.to_string());
    let theirs = claims.may_keep_lasting_approvals();
    theirs.then_some(claims.sub.as_str()).ok_or_else(refused)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Models {
    /// None: all those that can be used.
    #[serde(default)]
    models: Vec<RoutingPoolEntry>,
}

fn models(models: Vec<RoutingPoolEntry>) -> Json<Value> {
    Json(json!({"all_available": models.is_empty(), "models": models}))
}

async fn my_models(State(state): Server, Extension(claims): Extension<Claims>) -> Answer<Value> {
    let mine = auto_models::load(state.orchestrator.neo4j(), person(&claims)?).await?;
    Ok(models(mine.unwrap_or_default()))
}

/// One that is not available now is no candidate, and can be named.
async fn set_my_models(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(said): Json<Models>,
) -> Answer<Value> {
    who_sets(&state, &claims)?;
    let person = person(&claims)?;
    let wrong = |why: String| refused("invalid_auto_models", why);
    if said.models.len() > MOST_MODELS {
        return Err(wrong(format!("at most {MOST_MODELS} models")));
    }
    let nameless = |rank| wrong(format!("models[{rank}] needs a provider and a model"));
    let mine = settle_routing_pool(&said.models).map_err(nameless)?;
    auto_models::store(state.orchestrator.neo4j(), person, &mine).await?;
    Ok(models(mine))
}

// ============================================================================
// What a session has
// ============================================================================
//
// Both apply at once, to what is opened from then on, and are kept for the next start. The account that decides for
// everybody sets them; who is signed in reads them, and an agent is told the same when it is refused.

fn agents(most: usize) -> Json<Value> {
    Json(json!({
        "max_live_children": most,
        "default_max_live_children": envelope::MAX_LIVE_CHILDREN,
        "min_live_children": delegation_limits::MIN_LIVE_CHILDREN,
        "max_live_children_ceiling": delegation_limits::MAX_LIVE_CHILDREN_CEILING,
    }))
}

/// How many agents of one session can be at work at once (PLAFOND-RT).
async fn most_agents(State(state): Server) -> Answer<Value> {
    Ok(agents(chats(&state)?.max_live_children()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MostAgents {
    max_live_children: usize,
}

/// Those that are at work beyond it go on.
async fn set_most_agents(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(said): Json<MostAgents>,
) -> Answer<Value> {
    who_decides_for_all(&state, &claims)?;
    let set = chats(&state)?.set_max_live_children(said.max_live_children);
    let wrong = |said| {
        let least = delegation_limits::MIN_LIVE_CHILDREN;
        let most = delegation_limits::MAX_LIVE_CHILDREN_CEILING;
        let why = format!("max_live_children must be between {least} and {most}, got {said}");
        refused("invalid_delegation_limits", why)
    };
    Ok(agents(set.await.map_err(wrong)??))
}

async fn reset_most_agents(
    State(state): Server,
    Extension(claims): Extension<Claims>,
) -> Answer<Value> {
    who_decides_for_all(&state, &claims)?;
    Ok(agents(chats(&state)?.reset_max_live_children().await?))
}

fn tools(tools: &[String]) -> Json<Value> {
    let default = deferred_tools::default_deferred_tools();
    Json(json!({
        "tools": tools, "is_default": *tools == *default, "default_tools": default,
        "max_patterns": deferred_tools::MAX_PATTERNS,
    }))
}

/// The tools that a native session is not shown, and finds with `ToolSearch` (CTX2).
async fn deferred(State(state): Server) -> Answer<Value> {
    Ok(tools(&chats(&state)?.deferred_tools()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tools {
    /// Names, or their beginning and `*`. None: a session is shown all of them.
    tools: Vec<String>,
}

/// A session that runs keeps those that it has.
async fn set_deferred(
    State(state): Server,
    Extension(claims): Extension<Claims>,
    Json(said): Json<Tools>,
) -> Answer<Value> {
    who_decides_for_all(&state, &claims)?;
    let set = chats(&state)?.set_deferred_tools(&said.tools);
    let wrong =
        |why: deferred_tools::InvalidPattern| refused("invalid_deferred_tools", why.to_string());
    Ok(tools(&set.await.map_err(wrong)??))
}

async fn reset_deferred(
    State(state): Server,
    Extension(claims): Extension<Claims>,
) -> Answer<Value> {
    who_decides_for_all(&state, &claims)?;
    Ok(tools(&chats(&state)?.reset_deferred_tools().await?))
}

#[cfg(test)]
mod tests;
