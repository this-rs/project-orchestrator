//! The triggers that start a protocol when an event happens.
//!
//! - `GET/POST        /api/event-triggers`
//! - `GET             /api/event-triggers/stats`
//! - `GET/PUT/DELETE  /api/event-triggers/{id}`
//! - `POST            /api/event-triggers/{id}/enable`
//! - `POST            /api/event-triggers/{id}/disable`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{act, create, list, read, serve, update, workspace};
use super::{Act, Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Update, Written};
use crate::api::double_option;
use crate::api::handlers::{normalize_slug, AppError, OrchestratorState};
use crate::events::trigger::EventTrigger;
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "event-triggers",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let triggers = Router::new()
        .route(
            "/api/event-triggers",
            get(list::<Triggers>).post(create::<Triggers>),
        )
        .route(
            "/api/event-triggers/{id}",
            get(read::<Triggers>)
                .put(update::<Triggers>)
                .delete(act::<Triggers>),
        )
        .with_state(serve(state, Triggers(store())));
    let stats = Router::new()
        .route("/api/event-triggers/stats", get(read::<Stats>))
        .with_state(serve(state, Stats(store())));
    let switch = |on: bool| serve(state, Switch { store: store(), on });
    let enable = Router::new()
        .route("/api/event-triggers/{id}/enable", post(act::<Switch>))
        .with_state(switch(true));
    let disable = Router::new()
        .route("/api/event-triggers/{id}/disable", post(act::<Switch>))
        .with_state(switch(false));
    let routes = triggers.merge(stats).merge(enable).merge(disable);
    vec![Entity::new("event-trigger", "event-triggers", routes)]
}

fn event(id: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Trigger, action, id.to_string())
}

fn none(id: Uuid) -> AppError {
    AppError::NotFound(format!("Trigger {id} not found"))
}

// ============================================================================
// Triggers
// ============================================================================

struct Triggers(Arc<dyn GraphStore>);

impl Resource for Triggers {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing triggers
#[derive(Deserialize)]
struct TriggersOf {
    /// Those of a project, with those of every project.
    project_id: Option<Uuid>,
    /// The slug of a workspace: those of its projects, with those of every project.
    workspace_slug: Option<String>,
}

/// A trigger, and what the protocol that it starts is called: nothing when that protocol is gone.
#[derive(Serialize)]
struct Named {
    #[serde(flatten)]
    trigger: EventTrigger,
    #[serde(skip_serializing_if = "Option::is_none")]
    protocol_name: Option<String>,
}

impl List for Triggers {
    type Filter = TriggersOf;
    type Answer = Vec<Named>;

    async fn list(&self, _: (), of: TriggersOf) -> Result<Vec<Named>> {
        let mut all = self.0.list_event_triggers(of.project_id, false).await?;
        let slug = normalize_slug(of.workspace_slug.as_deref());
        if let Some(slug) = slug.filter(|_| of.project_id.is_none()) {
            let workspace = workspace(&*self.0, slug).await?;
            let projects = self.0.list_workspace_projects(workspace.id).await?;
            let projects: HashSet<Uuid> = projects.into_iter().map(|it| it.id).collect();
            all.retain(|it| it.project_scope.is_none_or(|it| projects.contains(&it)));
        }
        let mut names = HashMap::new();
        for trigger in &all {
            if let Entry::Vacant(untold) = names.entry(trigger.protocol_id) {
                let protocol = self.0.get_protocol(trigger.protocol_id).await?;
                untold.insert(protocol.map(|protocol| protocol.name));
            }
        }
        let named = all.into_iter().map(|trigger| Named {
            protocol_name: names.get(&trigger.protocol_id).cloned().flatten(),
            trigger,
        });
        Ok(named.collect())
    }
}

/// Request to create a trigger
#[derive(Deserialize)]
struct CreateTriggerRequest {
    name: String,
    protocol_id: Uuid,
    entity_type_pattern: Option<String>,
    action_pattern: Option<String>,
    payload_conditions: Option<Value>,
    #[serde(default)]
    cooldown_secs: u32,
    #[serde(default = "on")]
    enabled: bool,
    project_scope: Option<Uuid>,
}

fn on() -> bool {
    true
}

impl Create for Triggers {
    type Request = CreateTriggerRequest;
    type Answer = EventTrigger;

    async fn create(&self, _: (), req: CreateTriggerRequest) -> Result<Written<EventTrigger>> {
        let now = Utc::now();
        let trigger = EventTrigger {
            id: Uuid::new_v4(),
            name: req.name,
            protocol_id: req.protocol_id,
            entity_type_pattern: req.entity_type_pattern,
            action_pattern: req.action_pattern,
            payload_conditions: req.payload_conditions,
            cooldown_secs: req.cooldown_secs,
            enabled: req.enabled,
            project_scope: req.project_scope,
            created_at: now,
            updated_at: now,
        };
        self.0.create_event_trigger(&trigger).await?;
        let payload = json!({"name": trigger.name, "protocol_id": trigger.protocol_id});
        Ok(Written {
            events: vec![event(trigger.id, CrudAction::Created).with_payload(payload)],
            answer: trigger,
        })
    }
}

impl Read for Triggers {
    type Filter = NoFilter;
    type Answer = EventTrigger;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<EventTrigger> {
        let found = self.0.get_event_trigger(id).await?;
        found.ok_or_else(|| none(id))
    }
}

/// Request to update a trigger: what is not told stays, and `null` takes a pattern, the conditions or the scope away.
#[derive(Deserialize)]
struct UpdateTriggerRequest {
    name: Option<String>,
    enabled: Option<bool>,
    #[serde(default, deserialize_with = "double_option")]
    entity_type_pattern: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    action_pattern: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    payload_conditions: Option<Option<Value>>,
    cooldown_secs: Option<u32>,
    #[serde(default, deserialize_with = "double_option")]
    project_scope: Option<Option<Uuid>>,
}

impl Update for Triggers {
    type Request = UpdateTriggerRequest;
    type Answer = Value;

    async fn update(&self, id: Uuid, req: UpdateTriggerRequest) -> Result<Written<Value>> {
        let updated = self.0.update_event_trigger(
            id,
            req.enabled,
            req.name,
            req.entity_type_pattern,
            req.action_pattern,
            req.payload_conditions,
            req.cooldown_secs,
            req.project_scope,
        );
        if !updated.await? {
            return Err(none(id));
        }
        Ok(Written {
            answer: json!({ "ok": true }),
            events: vec![event(id, CrudAction::Updated)],
        })
    }
}

/// `DELETE` of one: here, it has an answer.
impl Act for Triggers {
    type Answer = Json<Value>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<Value>>> {
        if !self.0.delete_event_trigger(id).await? {
            return Err(none(id));
        }
        Ok(Written {
            answer: Json(json!({ "ok": true })),
            events: vec![event(id, CrudAction::Deleted)],
        })
    }
}

/// Turns a trigger on, or off.
struct Switch {
    store: Arc<dyn GraphStore>,
    on: bool,
}

impl Resource for Switch {
    type Parent = ();
    type Id = Uuid;
}

impl Act for Switch {
    type Answer = Json<Value>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<Value>>> {
        let on = Some(self.on);
        let turned = self
            .store
            .update_event_trigger(id, on, None, None, None, None, None, None);
        if !turned.await? {
            return Err(none(id));
        }
        Ok(Written {
            answer: Json(json!({"ok": true, "enabled": on})),
            events: vec![event(id, CrudAction::Updated).with_payload(json!({ "enabled": on }))],
        })
    }
}

// ============================================================================
// What they are, in numbers
// ============================================================================

struct Stats(Arc<dyn GraphStore>);

impl Resource for Stats {
    type Parent = ();
    type Id = ();
}

#[derive(Serialize)]
struct TriggerStats {
    total: usize,
    enabled: usize,
    disabled: usize,
    by_entity_type: Vec<OfType>,
}

#[derive(Serialize)]
struct OfType {
    /// `*` for those that take any.
    entity_type: String,
    count: usize,
}

impl Read for Stats {
    type Filter = NoFilter;
    type Answer = TriggerStats;

    async fn read(&self, _: (), _: NoFilter) -> Result<TriggerStats> {
        let triggers = self.0.list_event_triggers(None, false).await?;
        let (total, enabled) = (
            triggers.len(),
            triggers.iter().filter(|t| t.enabled).count(),
        );
        let mut counts = BTreeMap::new();
        for trigger in triggers {
            let of = trigger.entity_type_pattern.unwrap_or_else(|| "*".into());
            *counts.entry(of).or_insert(0) += 1;
        }
        let of_type = |(entity_type, count)| OfType { entity_type, count };
        Ok(TriggerStats {
            total,
            enabled,
            disabled: total - enabled,
            by_entity_type: counts.into_iter().map(of_type).collect(),
        })
    }
}
