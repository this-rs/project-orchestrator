//! What PO does when a task, a step, a plan… changes status.
//!
//! - `GET/POST          /api/lifecycle-hooks`
//! - `GET/PATCH/DELETE  /api/lifecycle-hooks/{hook_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use serde_json::json;
use uuid::Uuid;

use super::{change, create, delete, list, read, serve};
use super::{
    Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::lifecycle::{CreateLifecycleHookRequest, LifecycleHook, UpdateLifecycleHookRequest};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "lifecycle_hooks",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route(
            "/api/lifecycle-hooks",
            get(list::<Hooks>).post(create::<Hooks>),
        )
        .route(
            "/api/lifecycle-hooks/{hook_id}",
            get(read::<Hooks>)
                .patch(change::<Hooks>)
                .delete(delete::<Hooks>),
        )
        .with_state(serve(state, Hooks(state.orchestrator.neo4j_arc())));
    vec![Entity::new("lifecycle_hook", "lifecycle_hooks", routes)]
}

struct Hooks(Arc<dyn GraphStore>);

impl Hooks {
    fn event(id: Uuid, action: CrudAction) -> CrudEvent {
        CrudEvent::new(EntityType::LifecycleHook, action, id.to_string())
    }
}

impl Resource for Hooks {
    type Parent = ();
    type Id = Uuid;
}

impl List for Hooks {
    /// `project_id`, ignored when it is no identifier.
    type Filter = HashMap<String, String>;
    type Answer = Vec<LifecycleHook>;

    async fn list(&self, (): (), asked: HashMap<String, String>) -> Result<Self::Answer> {
        let project = asked.get("project_id").and_then(|id| id.parse().ok());
        Ok(self.0.list_lifecycle_hooks(project).await?)
    }
}

impl Read for Hooks {
    type Filter = NoFilter;
    type Answer = LifecycleHook;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<LifecycleHook> {
        let found = self.0.get_lifecycle_hook(id).await?;
        found.ok_or_else(not_found)
    }
}

fn not_found() -> AppError {
    AppError::NotFound("Lifecycle hook not found".into())
}

impl Create for Hooks {
    type Request = CreateLifecycleHookRequest;
    type Answer = LifecycleHook;

    async fn create(
        &self,
        (): (),
        req: CreateLifecycleHookRequest,
    ) -> Result<Written<LifecycleHook>> {
        let config = req.action_config.unwrap_or_else(|| json!({}));
        let mut hook =
            LifecycleHook::new(req.name, req.scope, req.on_status, req.action_type, config);
        hook.description = req.description;
        hook.priority = req.priority.unwrap_or(hook.priority);
        hook.project_id = req.project_id.and_then(|id| id.parse().ok());

        self.0.create_lifecycle_hook(&hook).await?;
        let mut event = Self::event(hook.id, CrudAction::Created)
            .with_payload(json!({"name": hook.name, "scope": format!("{:?}", hook.scope)}));
        if let Some(project) = hook.project_id {
            event = event.with_project_id(project.to_string());
        }
        Ok(Written {
            answer: hook,
            events: vec![event],
        })
    }
}

impl Change for Hooks {
    type Request = UpdateLifecycleHookRequest;
    const CHANGED: StatusCode = StatusCode::OK;

    async fn change(&self, id: Uuid, req: UpdateLifecycleHookRequest) -> Result<Vec<CrudEvent>> {
        self.0.get_lifecycle_hook(id).await?.ok_or_else(not_found)?;
        self.0.update_lifecycle_hook(id, &req).await?;
        Ok(vec![
            Self::event(id, CrudAction::Updated).with_payload(json!({"hook_id": id}))
        ])
    }
}

impl Delete for Hooks {
    /// One that PO comes with is refused.
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        let deleted = self.0.delete_lifecycle_hook(id).await;
        deleted.map_err(|e| {
            if e.to_string().contains("builtin") {
                AppError::Conflict(e.to_string())
            } else {
                AppError::Internal(e)
            }
        })?;
        Ok(Self::event(id, CrudAction::Deleted))
    }
}
