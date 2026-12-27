//! The components of a workspace (services, databases, front ends…): what each depends on, and the project that holds
//! its code. Together, they are its topology.
//!
//! - `GET/POST          /api/workspaces/{slug}/components`
//! - `GET/PATCH/DELETE  /api/components/{id}`
//! - `POST              /api/components/{id}/dependencies`
//! - `DELETE            /api/components/{id}/dependencies/{dep_id}`
//! - `PUT/DELETE        /api/components/{id}/project`
//! - `GET               /api/workspaces/{slug}/topology`
//! - `POST              /api/workspaces/{slug}/topology/derive`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::{get, post, put};
use axum::Router;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{
    add, change, create, delete, list, read, read_id, run, serve, there, untie, workspace, Thing,
};
use super::{
    Add, Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Run,
    Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::architecture::sync::{derive_and_store_workspace, DerivationOutcome};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::links::HandLink;
use crate::neo4j::models::{ComponentDependency, ComponentNode, ComponentType, ComponentUpdate};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "components",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let components = Router::new()
        .route(
            "/api/workspaces/{slug}/components",
            get(list::<Components>).post(create::<Components>),
        )
        .route(
            "/api/components/{id}",
            get(read::<Components>)
                .patch(change::<Components>)
                .delete(delete::<Components>),
        )
        .with_state(serve(state, Components(store())));
    let dependencies = Router::new()
        .route(
            "/api/components/{id}/dependencies",
            post(add::<Dependencies>),
        )
        .route(
            "/api/components/{id}/dependencies/{dep_id}",
            axum::routing::delete(delete::<Dependencies>),
        )
        .with_state(serve(state, Dependencies(store())));
    let project = Router::new()
        .route(
            "/api/components/{id}/project",
            put(add::<Project>).delete(delete::<Project>),
        )
        .with_state(serve(state, Project(store())));
    let topology = Router::new()
        .route("/api/workspaces/{slug}/topology", get(list::<Topology>))
        .route(
            "/api/workspaces/{slug}/topology/derive",
            post(run::<Topology>),
        )
        .with_state(serve(state, Topology(store())));
    let routes = components.merge(dependencies).merge(project);
    vec![
        Entity::new("component", "components", routes),
        Entity::new("topology", "topologies", topology),
    ]
}

fn event(component: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Component, action, component.to_string())
}

/// An unknown type is refused: stored as `other`, a mistyped one would go unseen.
fn read_type(text: &str) -> Result<ComponentType> {
    let unknown = |_| {
        AppError::BadRequest(format!(
            "Unknown component_type '{text}'. Expected one of: service, frontend, worker, database, \
             message_queue, cache, gateway, external, library, cli, other"
        ))
    };
    text.parse().map_err(unknown)
}

// ============================================================================
// Components
// ============================================================================

struct Components(Arc<dyn GraphStore>);

impl Resource for Components {
    /// The slug of a workspace.
    type Parent = String;
    type Id = String;
}

#[derive(Serialize)]
pub struct ComponentResponse {
    pub id: Uuid,
    pub workspace_id: Uuid,
    pub name: String,
    pub component_type: String,
    pub description: Option<String>,
    pub runtime: Option<String>,
    pub config: serde_json::Value,
    pub created_at: String,
    pub tags: Vec<String>,
}

impl From<ComponentNode> for ComponentResponse {
    fn from(c: ComponentNode) -> Self {
        Self {
            id: c.id,
            workspace_id: c.workspace_id,
            name: c.name,
            component_type: format!("{:?}", c.component_type),
            description: c.description,
            runtime: c.runtime,
            config: c.config,
            created_at: c.created_at.to_rfc3339(),
            tags: c.tags,
        }
    }
}

impl List for Components {
    type Filter = NoFilter;
    type Answer = Vec<ComponentResponse>;

    async fn list(&self, slug: String, _: NoFilter) -> Result<Vec<ComponentResponse>> {
        let workspace = workspace(&*self.0, &slug).await?;
        let found = self.0.list_components(workspace.id).await?;
        Ok(found.into_iter().map(Into::into).collect())
    }
}

impl Read for Components {
    type Filter = NoFilter;
    type Answer = ComponentResponse;

    async fn read(&self, id: String, _: NoFilter) -> Result<ComponentResponse> {
        let found = self.0.get_component(read_id(&id, "component")?).await?;
        let none = || AppError::NotFound("Component not found".into());
        Ok(found.ok_or_else(none)?.into())
    }
}

/// Request to create a component
#[derive(Deserialize)]
pub struct CreateComponentRequest {
    pub name: String,
    pub component_type: String,
    pub description: Option<String>,
    pub runtime: Option<String>,
    #[serde(default)]
    pub config: serde_json::Value,
    #[serde(default)]
    pub tags: Vec<String>,
}

impl Create for Components {
    type Request = CreateComponentRequest;
    type Answer = ComponentResponse;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(
        &self,
        slug: String,
        req: CreateComponentRequest,
    ) -> Result<Written<ComponentResponse>> {
        let component = ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: workspace(&*self.0, &slug).await?.id,
            name: req.name,
            component_type: read_type(&req.component_type)?,
            description: req.description,
            runtime: req.runtime,
            config: req.config,
            created_at: Utc::now(),
            tags: req.tags,
        };
        self.0.create_component(&component).await?;
        Ok(Written {
            events: vec![event(component.id, CrudAction::Created)
                .with_payload(json!({ "name": component.name }))],
            answer: component.into(),
        })
    }
}

/// Request to update a component: what is left out stays
#[derive(Deserialize)]
pub struct UpdateComponentRequest {
    pub name: Option<String>,
    pub component_type: Option<String>,
    pub description: Option<String>,
    pub runtime: Option<String>,
    pub config: Option<serde_json::Value>,
    pub tags: Option<Vec<String>>,
}

impl Change for Components {
    type Request = UpdateComponentRequest;

    async fn change(&self, id: String, req: UpdateComponentRequest) -> Result<Vec<CrudEvent>> {
        let id = read_id(&id, "component")?;
        let asked = ComponentUpdate {
            name: req.name,
            component_type: req.component_type.as_deref().map(read_type).transpose()?,
            description: req.description,
            runtime: req.runtime,
            config: req.config,
            tags: req.tags,
        };
        match self.0.update_component(id, asked).await? {
            true => Ok(vec![event(id, CrudAction::Updated)]),
            false => Err(AppError::NotFound(format!("Component {id} not found"))),
        }
    }
}

impl Delete for Components {
    async fn delete(&self, id: String) -> Result<CrudEvent> {
        let id = read_id(&id, "component")?;
        self.0.delete_component(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

// ============================================================================
// What a component is tied to
// ============================================================================

struct Dependencies(Arc<dyn GraphStore>);

impl Resource for Dependencies {
    /// A component.
    type Parent = String;
    /// A component, and one that it depends on.
    type Id = (String, String);
}

/// Request to say that a component depends on another
#[derive(Deserialize)]
pub struct AddDependencyRequest {
    pub depends_on_id: String,
    pub protocol: Option<String>,
    #[serde(default = "yes")]
    pub required: bool,
}

fn yes() -> bool {
    true
}

impl Add for Dependencies {
    type Request = AddDependencyRequest;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, component: String, req: AddDependencyRequest) -> Result<Vec<CrudEvent>> {
        let component = read_id(&component, "component")?;
        let unread = |_| AppError::BadRequest("Invalid depends_on_id".into());
        let on: Uuid = req.depends_on_id.parse().map_err(unread)?;
        let named = [component, on].map(|id| (Thing::Component, id));
        there(&*self.0, &named).await?;
        self.0
            .add_component_dependency(component, on, req.protocol, req.required)
            .await?;
        Ok(vec![
            event(component, CrudAction::Linked).with_payload(json!({ "depends_on": on }))
        ])
    }
}

impl Delete for Dependencies {
    async fn delete(&self, (component, on): (String, String)) -> Result<CrudEvent> {
        let component = read_id(&component, "component")?;
        let on = read_id(&on, "dependency")?;
        self.0.remove_component_dependency(component, on).await?;
        Ok(event(component, CrudAction::Unlinked).with_payload(json!({ "depends_on": on })))
    }
}

/// The project that holds the code of a component.
struct Project(Arc<dyn GraphStore>);

impl Resource for Project {
    /// A component.
    type Parent = String;
    type Id = String;
}

/// Request to say which project holds the code of a component
#[derive(Deserialize)]
pub struct MapToProjectRequest {
    pub project_id: String,
}

impl Add for Project {
    type Request = MapToProjectRequest;
    const ADDED: StatusCode = StatusCode::OK;

    async fn add(&self, component: String, req: MapToProjectRequest) -> Result<Vec<CrudEvent>> {
        let component = read_id(&component, "component")?;
        let project = read_id(&req.project_id, "project")?;
        let named = [(Thing::Component, component), (Thing::Project, project)];
        there(&*self.0, &named).await?;
        self.0.map_component_to_project(component, project).await?;
        Ok(vec![
            event(component, CrudAction::Linked).with_payload(json!({ "project_id": project }))
        ])
    }
}

impl Delete for Project {
    async fn delete(&self, component: String) -> Result<CrudEvent> {
        let component = read_id(&component, "component")?;
        untie(&*self.0, HandLink::ComponentProject { component }).await?;
        Ok(event(component, CrudAction::Unlinked))
    }
}

// ============================================================================
// Topology
// ============================================================================

struct Topology(Arc<dyn GraphStore>);

impl Resource for Topology {
    /// The slug of a workspace.
    type Parent = String;
    type Id = String;
}

#[derive(Serialize)]
pub struct TopologyResponse {
    pub components: Vec<TopologyComponent>,
}

#[derive(Serialize)]
pub struct TopologyComponent {
    pub component: ComponentResponse,
    pub project_name: Option<String>,
    pub dependencies: Vec<TopologyDependency>,
}

#[derive(Serialize)]
pub struct TopologyDependency {
    pub to_id: Uuid,
    pub protocol: Option<String>,
    pub required: bool,
}

impl From<ComponentDependency> for TopologyDependency {
    fn from(d: ComponentDependency) -> Self {
        Self {
            to_id: d.to_id,
            protocol: d.protocol,
            required: d.required,
        }
    }
}

impl List for Topology {
    type Filter = NoFilter;
    type Answer = TopologyResponse;

    async fn list(&self, slug: String, _: NoFilter) -> Result<TopologyResponse> {
        let workspace = workspace(&*self.0, &slug).await?;
        let found = self.0.get_workspace_topology(workspace.id).await?;
        let drawn = |(component, project_name, on): (ComponentNode, _, Vec<_>)| TopologyComponent {
            component: component.into(),
            project_name,
            dependencies: on.into_iter().map(Into::into).collect(),
        };
        let components = found.into_iter().map(drawn).collect();
        Ok(TopologyResponse { components })
    }
}

/// From the source trees of its projects, as after each sync: this is for who will not wait for the next one.
/// Nothing changes when there is nothing new.
impl Run for Topology {
    type Filter = NoFilter;
    type Answer = DerivationOutcome;

    async fn run(&self, slug: String, _: NoFilter) -> Result<DerivationOutcome> {
        let workspace = workspace(&*self.0, &slug).await?;
        Ok(derive_and_store_workspace(self.0.clone(), workspace.id).await?)
    }
}
