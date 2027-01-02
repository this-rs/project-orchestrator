//! What the projects of a workspace share: the contract of an API, a schema, a configuration, a document.
//!
//! - `GET/POST          /api/workspaces/{slug}/resources`
//! - `GET/PATCH/DELETE  /api/resources/{id}`
//! - `GET/POST          /api/resources/{id}/projects`
//! - `DELETE            /api/resources/{id}/projects/{relation}/{project_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{
    add, change, create, delete, list, read, read_id, serve, there, untie, workspace, Thing,
};
use super::{
    Add, Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::links::{HandLink, ResourceRelation};
use crate::neo4j::models::{ResourceNode, ResourceType};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "resources",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let resources = Router::new()
        .route(
            "/api/workspaces/{slug}/resources",
            get(list::<Resources>).post(create::<Resources>),
        )
        .route(
            "/api/resources/{id}",
            get(read::<Resources>)
                .patch(change::<Resources>)
                .delete(delete::<Resources>),
        )
        .with_state(serve(state, Resources(store())));
    let projects = Router::new()
        .route(
            "/api/resources/{id}/projects",
            get(list::<Projects>).post(add::<Projects>),
        )
        .route(
            "/api/resources/{id}/projects/{relation}/{project_id}",
            axum::routing::delete(delete::<Projects>),
        )
        .with_state(serve(state, Projects(store())));
    let routes = resources.merge(projects);
    vec![Entity::new("resource", "resources", routes)]
}

fn event(resource: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Resource, action, resource.to_string())
}

// ============================================================================
// Resources
// ============================================================================

struct Resources(Arc<dyn GraphStore>);

impl Resource for Resources {
    /// The slug of a workspace.
    type Parent = String;
    type Id = String;
}

#[derive(Serialize)]
pub struct ResourceResponse {
    pub id: Uuid,
    pub workspace_id: Option<Uuid>,
    pub project_id: Option<Uuid>,
    pub name: String,
    pub resource_type: String,
    pub file_path: String,
    pub url: Option<String>,
    pub format: Option<String>,
    pub version: Option<String>,
    pub description: Option<String>,
    pub created_at: String,
    pub metadata: serde_json::Value,
}

impl From<ResourceNode> for ResourceResponse {
    fn from(r: ResourceNode) -> Self {
        Self {
            id: r.id,
            workspace_id: r.workspace_id,
            project_id: r.project_id,
            name: r.name,
            resource_type: format!("{:?}", r.resource_type),
            file_path: r.file_path,
            url: r.url,
            format: r.format,
            version: r.version,
            description: r.description,
            created_at: r.created_at.to_rfc3339(),
            metadata: r.metadata,
        }
    }
}

impl List for Resources {
    type Filter = NoFilter;
    type Answer = Vec<ResourceResponse>;

    async fn list(&self, slug: String, _: NoFilter) -> Result<Vec<ResourceResponse>> {
        let workspace = workspace(&*self.0, &slug).await?;
        let found = self.0.list_workspace_resources(workspace.id).await?;
        Ok(found.into_iter().map(Into::into).collect())
    }
}

impl Read for Resources {
    type Filter = NoFilter;
    type Answer = ResourceResponse;

    async fn read(&self, id: String, _: NoFilter) -> Result<ResourceResponse> {
        let found = self.0.get_resource(read_id(&id, "resource")?).await?;
        let none = || AppError::NotFound("Resource not found".into());
        Ok(found.ok_or_else(none)?.into())
    }
}

/// Request to create a resource
#[derive(Deserialize)]
pub struct CreateResourceRequest {
    pub name: String,
    /// One that is not known is stored as `other`.
    pub resource_type: String,
    pub file_path: String,
    pub url: Option<String>,
    pub format: Option<String>,
    pub version: Option<String>,
    pub description: Option<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl Create for Resources {
    type Request = CreateResourceRequest;
    type Answer = ResourceResponse;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(
        &self,
        slug: String,
        req: CreateResourceRequest,
    ) -> Result<Written<ResourceResponse>> {
        let resource = ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(workspace(&*self.0, &slug).await?.id),
            project_id: None,
            name: req.name,
            resource_type: req.resource_type.parse().unwrap_or(ResourceType::Other),
            file_path: req.file_path,
            url: req.url,
            format: req.format,
            version: req.version,
            description: req.description,
            created_at: Utc::now(),
            updated_at: None,
            metadata: req.metadata,
        };
        self.0.create_resource(&resource).await?;
        Ok(Written {
            events: vec![event(resource.id, CrudAction::Created)
                .with_payload(json!({ "name": resource.name }))],
            answer: resource.into(),
        })
    }
}

/// Request to update a resource
#[derive(Deserialize)]
pub struct UpdateResourceRequest {
    pub name: Option<String>,
    pub file_path: Option<String>,
    pub url: Option<String>,
    pub version: Option<String>,
    pub description: Option<String>,
}

impl Change for Resources {
    type Request = UpdateResourceRequest;

    async fn change(&self, id: String, req: UpdateResourceRequest) -> Result<Vec<CrudEvent>> {
        let id = read_id(&id, "resource")?;
        let found = self
            .0
            .update_resource(
                id,
                req.name,
                req.file_path,
                req.url,
                req.version,
                req.description,
            )
            .await?;
        match found {
            true => Ok(vec![event(id, CrudAction::Updated)]),
            false => Err(AppError::NotFound(format!("Resource {id} not found"))),
        }
    }
}

impl Delete for Resources {
    async fn delete(&self, id: String) -> Result<CrudEvent> {
        let id = read_id(&id, "resource")?;
        self.0.delete_resource(id).await?;
        Ok(event(id, CrudAction::Deleted))
    }
}

// ============================================================================
// The projects that provide one, or use it
// ============================================================================

struct Projects(Arc<dyn GraphStore>);

impl Resource for Projects {
    /// A resource.
    type Parent = String;
    /// A resource, `implements` or `uses`, and a project: one may do both.
    type Id = (String, String, String);
}

fn read_relation(text: &str) -> Result<ResourceRelation> {
    let why = "Invalid relation type. Use 'implements' or 'uses'";
    ResourceRelation::read(text).ok_or_else(|| AppError::BadRequest(why.into()))
}

/// A project that provides a resource, or uses it.
#[derive(Serialize)]
struct LinkedProject {
    id: Uuid,
    name: String,
    slug: String,
    /// `implements` or `uses`
    relation: &'static str,
}

impl List for Projects {
    type Filter = NoFilter;
    type Answer = Vec<LinkedProject>;

    /// Those that provide it, then those that use it, by name.
    async fn list(&self, resource: String, _: NoFilter) -> Result<Vec<LinkedProject>> {
        let resource = read_id(&resource, "resource")?;
        there(&*self.0, &[(Thing::Resource, resource)]).await?;
        let mut linked = Vec::new();
        for relation in ResourceRelation::ALL {
            let mut projects = match relation {
                ResourceRelation::Implements => self.0.get_resource_implementers(resource).await?,
                ResourceRelation::Uses => self.0.get_resource_consumers(resource).await?,
            };
            projects.sort_by(|a, b| (&a.name, a.id).cmp(&(&b.name, b.id)));
            linked.extend(projects.into_iter().map(|project| LinkedProject {
                id: project.id,
                name: project.name,
                slug: project.slug,
                relation: relation.name(),
            }));
        }
        Ok(linked)
    }
}

impl Delete for Projects {
    async fn delete(
        &self,
        (resource, relation, project): (String, String, String),
    ) -> Result<CrudEvent> {
        let resource = read_id(&resource, "resource")?;
        let project = read_id(&project, "project")?;
        let relation = read_relation(&relation)?;
        let link = HandLink::ProjectResource {
            project,
            resource,
            relation,
        };
        untie(&*self.0, link).await?;
        let of = json!({ "project_id": project, "link_type": relation.name() });
        Ok(event(resource, CrudAction::Unlinked).with_payload(of))
    }
}

/// Request to link a resource to a project
#[derive(Deserialize)]
pub struct LinkResourceRequest {
    pub project_id: String,
    /// `implements` or `uses`
    pub relation: String,
}

impl Add for Projects {
    type Request = LinkResourceRequest;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, resource: String, req: LinkResourceRequest) -> Result<Vec<CrudEvent>> {
        let resource = read_id(&resource, "resource")?;
        let project = read_id(&req.project_id, "project")?;
        let relation = read_relation(&req.relation);
        let store = &self.0;
        let named = [(Thing::Resource, resource), (Thing::Project, project)];
        there(&**store, &named).await?;
        let relation = relation?;
        match relation {
            ResourceRelation::Implements => {
                store
                    .link_project_implements_resource(project, resource)
                    .await?
            }
            ResourceRelation::Uses => store.link_project_uses_resource(project, resource).await?,
        }
        Ok(vec![event(resource, CrudAction::Linked).with_payload(
            json!({ "project_id": project, "link_type": relation.name() }),
        )])
    }
}
