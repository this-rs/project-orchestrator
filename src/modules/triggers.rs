//! What starts the run of a plan: a schedule, an event, or someone who calls.
//!
//! - `GET/POST  /api/plans/{plan_id}/triggers`
//! - `DELETE    /api/triggers/{trigger_id}`
//! - `POST      /api/triggers/{trigger_id}/enable`
//! - `POST      /api/triggers/{trigger_id}/disable`
//! - `GET       /api/triggers/{trigger_id}/firings`
//! - `POST      /api/webhooks/{trigger_id}`
//!
//! The runs of a trigger act for whoever made it, or enabled it last (`runner::TriggerAuthor`): nobody else is behind a
//! schedule. Those that start a protocol are `event_triggers`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::plan_runs::{factory, plan};
use super::{act, list, serve, sign};
use super::{Act, Caller, Domain, Entity, List, NoFilter, Resource, Result, Served, Sign, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::GraphStore;
use crate::runner::providers::{schedule, webhook};
use crate::runner::{
    DispatchOutcome, FireRequest, NoPlanRunner, PlanRunStarter, Trigger, TriggerAuthor,
    TriggerDispatcher, TriggerEngine, TriggerFiring, TriggerType,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "triggers",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let of_plan = Router::new()
        .route(
            "/api/plans/{plan_id}/triggers",
            get(list::<OfPlan>).post(sign::<OfPlan>),
        )
        .with_state(serve(state, OfPlan(store())));
    let triggers = Router::new()
        .route("/api/triggers/{trigger_id}", delete(act::<Triggers>))
        .route("/api/triggers/{trigger_id}/disable", post(disable))
        .route("/api/triggers/{trigger_id}/enable", post(enable))
        .route("/api/triggers/{trigger_id}/firings", get(list::<Triggers>))
        .with_state(serve(state, Triggers(store())));
    let calls = Router::new()
        .route("/api/webhooks/{trigger_id}", post(called))
        .with_state(serve(state, Calls(state.clone())));
    let routes = of_plan.merge(triggers).merge(calls);
    vec![Entity::new("trigger", "triggers", routes)]
}

/// The trigger that a path names.
async fn named(store: &dyn GraphStore, id: Uuid) -> Result<Trigger> {
    store.get_trigger(id).await?.ok_or_else(|| lost(id))
}

fn lost(id: Uuid) -> AppError {
    AppError::NotFound(format!("Trigger {id} not found"))
}

/// Told to those who follow the project of its plan.
async fn event(store: &dyn GraphStore, trigger: &Trigger, action: CrudAction) -> CrudEvent {
    let plan = store.get_plan(trigger.plan_id).await.unwrap_or_else(|error| {
        tracing::warn!(trigger = %trigger.id, %error, "the plan of a trigger could not be read");
        None
    });
    let told = CrudEvent::new(EntityType::Trigger, action, trigger.id.to_string());
    told.in_project(plan.and_then(|plan| plan.project_id))
}

// ============================================================================
// Those of a plan
// ============================================================================

struct OfPlan(Arc<dyn GraphStore>);

impl Resource for OfPlan {
    /// A plan.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for OfPlan {
    type Filter = NoFilter;
    type Answer = Vec<Trigger>;

    async fn list(&self, plan: Uuid, _: NoFilter) -> Result<Vec<Trigger>> {
        let triggers = self.0.list_triggers(plan).await?;
        Ok(triggers.iter().map(Trigger::redacted).collect())
    }
}

/// Request to create a trigger
#[derive(Deserialize)]
struct CreateTriggerRequest {
    /// `schedule` when it does not say, `webhook`, `event` or `chat`
    trigger_type: Option<String>,
    /// `cron` for a schedule; `secret`, `event_filter` and `branch_pattern`, or `source` and `secret_ref`, for a
    /// webhook; `event_type` and `entity_id` for an event
    #[serde(default = "nothing")]
    config: Value,
    #[serde(default)]
    cooldown_secs: u64,
}

fn nothing() -> Value {
    json!({})
}

/// Its settings are read when it is made: what could not be read later would never fire, or always would.
fn checked(kind: &TriggerType, config: &Value) -> std::result::Result<(), String> {
    match kind {
        TriggerType::Schedule => {
            let cron = config.get("cron").and_then(Value::as_str);
            let cron = cron.ok_or("A schedule trigger needs config.cron (5 fields, UTC)")?;
            schedule::validate_cron(cron)?;
        }
        TriggerType::Webhook => {
            OnlyFor::read(config)?;
        }
        TriggerType::Event | TriggerType::Chat => {}
    }
    crate::ingress::rule::validate_trigger_config(kind, config)
}

impl Sign for OfPlan {
    type Request = CreateTriggerRequest;
    type Answer = Trigger;

    async fn sign(
        &self,
        plan_id: Uuid,
        req: CreateTriggerRequest,
        by: Caller,
    ) -> Result<Written<Trigger>> {
        let kind = req.trigger_type.unwrap_or_else(|| "schedule".into());
        let trigger_type = match kind.as_str() {
            "schedule" => TriggerType::Schedule,
            "webhook" => TriggerType::Webhook,
            "event" => TriggerType::Event,
            "chat" => TriggerType::Chat,
            other => {
                return Err(AppError::BadRequest(format!(
                    "Invalid trigger_type: {other}. Must be schedule, webhook, event, or chat."
                )))
            }
        };
        checked(&trigger_type, &req.config).map_err(AppError::BadRequest)?;
        plan(&*self.0, plan_id).await?;
        let trigger = Trigger {
            id: Uuid::new_v4(),
            plan_id,
            trigger_type,
            config: req.config,
            enabled: true,
            cooldown_secs: req.cooldown_secs,
            last_fired: None,
            fire_count: 0,
            created_at: Utc::now(),
            author: Some(TriggerAuthor::from_claims(&by.identity()?)),
            disabled_reason: None,
            approved_mark: None,
        };
        let made = self.0.create_trigger(&trigger).await?;
        let told = event(&*self.0, &made, CrudAction::Created).await;
        let says = json!({"plan_id": plan_id, "trigger_type": kind});
        Ok(Written {
            events: vec![told.with_payload(says)],
            answer: made.redacted(),
        })
    }
}

// ============================================================================
// One
// ============================================================================

struct Triggers(Arc<dyn GraphStore>);

impl Resource for Triggers {
    /// A trigger.
    type Parent = Uuid;
    type Id = Uuid;
}

/// `DELETE`, which answers that it did.
impl Act for Triggers {
    type Answer = Json<Value>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<Value>>> {
        let trigger = named(&*self.0, id).await?;
        self.0.delete_trigger(id).await?;
        Ok(Written {
            events: vec![event(&*self.0, &trigger, CrudAction::Deleted).await],
            answer: Json(json!({"deleted": true, "trigger_id": id})),
        })
    }
}

/// Whoever enables a trigger is its author from then on: they start its runs as themselves, and a session of a third
/// party does not make someone else's trigger run without its own limits.
async fn enable(
    State(served): State<Served<Triggers>>,
    Path(id): Path<Uuid>,
    by: Caller,
) -> Result<Json<Trigger>> {
    let author = TriggerAuthor::from_claims(&by.identity()?);
    let store = &served.resource.0;
    let now = store.enable_trigger_as(id, &author).await?;
    switched(&served, id, now).await
}

async fn disable(
    State(served): State<Served<Triggers>>,
    Path(id): Path<Uuid>,
) -> Result<Json<Trigger>> {
    let now = served.resource.0.disable_trigger(id, None).await?;
    switched(&served, id, now).await
}

async fn switched(
    served: &Served<Triggers>,
    id: Uuid,
    now: Option<Trigger>,
) -> Result<Json<Trigger>> {
    let now = now.ok_or_else(|| lost(id))?;
    let told = event(&*served.resource.0, &now, CrudAction::Updated).await;
    served.tell([told.with_payload(json!({"enabled": now.enabled}))]);
    Ok(Json(now.redacted()))
}

/// Query parameters for the firings of a trigger
#[derive(Deserialize)]
struct Latest {
    limit: Option<usize>,
}

/// `GET /firings`: each time that it fired, with the run that it started or why it started none, the latest first.
impl List for Triggers {
    type Filter = Latest;
    type Answer = Vec<TriggerFiring>;

    async fn list(&self, id: Uuid, asked: Latest) -> Result<Vec<TriggerFiring>> {
        named(&*self.0, id).await?;
        let limit = asked.limit.unwrap_or(20).min(200);
        Ok(self.0.list_trigger_firings(id, limit as i64).await?)
    }
}

// ============================================================================
// A call
// ============================================================================

struct Calls(OrchestratorState);

/// Which calls a webhook is for: all of them when it does not say.
struct OnlyFor {
    /// What the caller says that happened (`X-GitHub-Event`).
    events: Vec<String>,
    /// The branch that it happened to.
    branch: Option<Regex>,
}

impl OnlyFor {
    fn read(config: &Value) -> std::result::Result<Self, String> {
        let said = |key: &str| config.get(key).filter(|value| !value.is_null());
        let events = match said("event_filter") {
            None => Vec::new(),
            Some(events) => Vec::<String>::deserialize(events)
                .map_err(|_| "config.event_filter must be a list of event names")?,
        };
        let branch = match said("branch_pattern") {
            None => None,
            Some(pattern) => {
                let pattern = pattern.as_str();
                let pattern = pattern.ok_or("config.branch_pattern must be a text")?;
                let read = Regex::new(pattern);
                Some(read.map_err(|error| format!("invalid config.branch_pattern: {error}"))?)
            }
        };
        Ok(Self { events, branch })
    }

    /// Why a call is left out.
    fn leaves_out(&self, event: &str, payload: &Value) -> Option<String> {
        let wanted = self.events.is_empty() || self.events.iter().any(|wanted| wanted == event);
        if !wanted {
            return Some(format!("Event '{event}' not in filter {:?}", self.events));
        }
        let pattern = self.branch.as_ref()?;
        let to = payload.get("ref").and_then(Value::as_str).unwrap_or("");
        let branch = to.strip_prefix("refs/heads/").unwrap_or(to);
        let why = || format!("Branch '{branch}' does not match pattern '{pattern}'");
        (!pattern.is_match(branch)).then(why)
    }
}

/// `POST` of a call: when it is for this trigger, and signed if there is a secret, the plan runs, for whoever calls.
async fn called(
    State(served): State<Served<Calls>>,
    Path(id): Path<Uuid>,
    by: Caller,
    body: Bytes,
) -> Result<Json<Value>> {
    let state = &served.resource.0;
    let store = state.orchestrator.neo4j_arc();
    let trigger = named(&*store, id).await?;
    if trigger.trigger_type != TriggerType::Webhook {
        return Err(AppError::BadRequest(format!(
            "Trigger {id} is not a webhook trigger (type: {:?})",
            trigger.trigger_type
        )));
    }
    let config = &trigger.config;
    // One that names a source is called by the public route, which checks who signs: its secret is in the vault, and
    // here any token would do.
    if config.get("source").is_some_and(|source| !source.is_null()) {
        return Err(AppError::BadRequest(format!(
            "Trigger {id} declares a `source`: it is received only by \
             POST /hooks/events/{{source}}/{id} (signed), not by /api/webhooks"
        )));
    }
    let header = |name: &str| {
        let value = by.headers.get(name);
        value.and_then(|value| value.to_str().ok()).unwrap_or("")
    };
    if let Some(secret) = config.get("secret").and_then(Value::as_str) {
        if !webhook::validate_github_signature(secret, &body, header("x-hub-signature-256")) {
            return Err(AppError::Unauthorized("Invalid webhook signature".into()));
        }
    }
    let payload: Value = serde_json::from_slice(&body)
        .map_err(|error| AppError::BadRequest(format!("Invalid JSON payload: {error}")))?;
    // One made before its settings were checked can hold some that cannot be read: it is not for every call.
    let only_for = OnlyFor::read(config).map_err(AppError::BadRequest)?;
    if let Some(why) = only_for.leaves_out(header("x-github-event"), &payload) {
        return Ok(Json(json!({"status": "filtered", "reason": why})));
    }

    let starter: Arc<dyn PlanRunStarter> = match factory(state) {
        Ok(factory) => Arc::new(factory),
        Err(_) => Arc::new(NoPlanRunner),
    };
    let engine = Arc::new(TriggerEngine::new(store.clone()));
    let dispatcher = TriggerDispatcher::new(store, engine, starter);
    let dispatcher = dispatcher.with_access_policy(state.auth_config.clone());
    let request = FireRequest {
        dedupe_key: call_key(&by.headers, &body),
        payload: Some(payload),
        claims: Some(by.identity()?),
        chain_depth: None,
    };
    let outcome = dispatcher.dispatch(&trigger, request).await?;
    Ok(Json(what_came_of(id, outcome)))
}

/// What a call is known by: the same one seen twice starts one run.
fn call_key(headers: &HeaderMap, body: &[u8]) -> String {
    let delivery = headers.get("x-github-delivery");
    let delivery = delivery.and_then(|delivery| delivery.to_str().ok());
    match delivery.filter(|delivery| !delivery.is_empty()) {
        Some(delivery) => format!("webhook:delivery:{delivery}"),
        None => format!("webhook:body:{}", hex::encode(Sha256::digest(body))),
    }
}

/// Why a run did not start can name paths and other runs: it is in the firing, for those who may read it, not in the
/// answer to the caller.
fn what_came_of(trigger: Uuid, outcome: DispatchOutcome) -> Value {
    match outcome {
        DispatchOutcome::Started { firing, start } => json!({
            "status": "fired", "trigger_id": trigger, "firing_id": firing.map(|firing| firing.id),
            "plan_run_id": start.run_id,
        }),
        DispatchOutcome::StartFailed { firing, .. } => json!({
            "status": "start_failed", "trigger_id": trigger, "firing_id": firing.id,
            "error": "the plan run could not start; the reason is recorded in the trigger's firing",
        }),
        DispatchOutcome::Duplicate => json!({
            "status": "duplicate", "reason": "This delivery was already handled",
        }),
        DispatchOutcome::Skipped => json!({
            "status": "skipped", "reason": "Trigger guards not met (disabled, cooldown, or active run)",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_webhook_is_for_the_events_and_the_branches_that_it_says() {
        let all = OnlyFor::read(&json!({})).unwrap();
        assert_eq!(all.leaves_out("push", &json!({})), None);
        let some =
            json!({"event_filter": ["push", "release"], "branch_pattern": "^(main|rel/.*)$"});
        let some = OnlyFor::read(&some).unwrap();
        let of = |branch: &str| json!({"ref": branch});
        for (event, branch, left_out) in [
            ("push", "refs/heads/main", false),
            ("release", "refs/heads/rel/2", false),
            ("push", "main", false),
            ("push", "refs/heads/dev", true),
            ("issues", "refs/heads/main", true),
            ("", "refs/heads/main", true),
        ] {
            let why = some.leaves_out(event, &of(branch));
            assert_eq!(why.is_some(), left_out, "{event} {branch}: {why:?}");
        }
        for unread in [
            json!({"event_filter": "push"}),
            json!({"branch_pattern": "("}),
            json!({"branch_pattern": ["main"]}),
        ] {
            assert!(OnlyFor::read(&unread).is_err(), "{unread}");
        }
    }

    #[test]
    fn a_call_is_known_by_its_delivery_or_by_what_it_says() {
        let mut headers = HeaderMap::new();
        let said = |headers: &HeaderMap, body: &[u8]| call_key(headers, body);
        assert_eq!(said(&headers, b"a"), said(&headers, b"a"));
        assert_ne!(said(&headers, b"a"), said(&headers, b"b"));
        headers.insert("x-github-delivery", "d-1".parse().unwrap());
        assert_eq!(said(&headers, b"a"), "webhook:delivery:d-1");
        assert_eq!(said(&headers, b"b"), "webhook:delivery:d-1");
    }
}
