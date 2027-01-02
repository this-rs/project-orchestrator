//! The features of a project: for each, the part of its code that makes it, chosen by hand or found around a function.
//!
//! - `GET/POST    /api/feature-graphs`
//! - `POST        /api/feature-graphs/auto-build`
//! - `GET         /api/feature-graphs/compare`
//! - `GET/DELETE  /api/feature-graphs/{id}`
//! - `POST        /api/feature-graphs/{id}/entities`
//! - `DELETE      /api/feature-graphs/{id}/entities/{entity_type}/{entity_id}`
//! - `GET         /api/feature-graphs/{id}/statistics`
//! - `GET         /api/feature-graphs/{id}/overlapping`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::{act, create, delete, in_a_project, list, read, said, serve, workspace};
use super::{Act, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent};
use crate::neo4j::models::{
    FeatureGraphComparison, FeatureGraphDetail, FeatureGraphNode, FeatureGraphStatistics,
    FeatureGraphsWanted,
};
use crate::neo4j::GraphStore;
use crate::orchestrator::features::event;
use crate::orchestrator::Orchestrator;
use crate::skills::project_resolver::graph_file_path;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "feature_graphs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let features = Router::new()
        .route(
            "/api/feature-graphs",
            get(list::<Features>).post(create::<Features>),
        )
        .route(
            "/api/feature-graphs/{id}",
            get(read::<Features>).delete(act::<Features>),
        )
        .with_state(serve(state, Features(store())));
    let built = Router::new()
        .route("/api/feature-graphs/auto-build", post(create::<Built>))
        .with_state(serve(state, Built(store())));
    let included = Router::new()
        .route(
            "/api/feature-graphs/{id}/entities",
            post(create::<Included>),
        )
        .route(
            "/api/feature-graphs/{id}/entities/{entity_type}/{entity_id}",
            axum::routing::delete(delete::<Included>),
        )
        .with_state(serve(state, Included(state.orchestrator.clone())));
    let measured = Router::new()
        .route("/api/feature-graphs/{id}/statistics", get(read::<Measured>))
        .with_state(serve(state, Measured(store())));
    let compared = Router::new()
        .route("/api/feature-graphs/compare", get(list::<Compared>))
        .with_state(serve(state, Compared(store())));
    let near = Router::new()
        .route("/api/feature-graphs/{id}/overlapping", get(list::<Near>))
        .with_state(serve(state, Near(store())));
    let routes = features
        .merge(built)
        .merge(included)
        .merge(measured)
        .merge(compared)
        .merge(near);
    vec![Entity::new("feature_graph", "feature_graphs", routes)]
}

fn missing(id: Uuid) -> AppError {
    AppError::NotFound(format!("Feature graph {id} not found"))
}

/// A feature with all that it includes, and what the code says of each.
fn told(mut feature: FeatureGraphDetail) -> Result<Value> {
    feature.graph.entity_count = Some(feature.entities.len() as i64);
    let relations = json!(feature.relations);
    let mut says = serde_json::to_value(feature).map_err(anyhow::Error::from)?;
    // Always there, even when there is none.
    says["relations"] = relations;
    Ok(says)
}

// ============================================================================
// Features
// ============================================================================

struct Features(Arc<dyn GraphStore>);

impl Resource for Features {
    type Parent = ();
    type Id = Uuid;
}

#[derive(Deserialize)]
struct Which {
    /// Those of a project. It goes before the workspace. All the projects, when neither is said.
    project_id: Option<Uuid>,
    /// Those of all the projects of a workspace.
    workspace_slug: Option<String>,
    /// In the name, in the description or in the entry function.
    search: Option<String>,
    /// `updated_at` when it is not said, `name` or `entities`.
    sort_by: Option<String>,
    /// All of them, when it is not said.
    limit: Option<usize>,
    #[serde(default)]
    offset: usize,
}

impl List for Features {
    type Filter = Which;
    type Answer = Value;

    /// `count`: how many are answered; `total`: how many there are.
    async fn list(&self, (): (), asked: Which) -> Result<Value> {
        let sort = asked.sort_by.as_deref().map(str::parse).transpose();
        let sort = sort.map_err(AppError::BadRequest)?.unwrap_or_default();
        let projects = match (asked.project_id, &asked.workspace_slug) {
            (Some(project), _) => Some(vec![project]),
            (None, Some(slug)) => {
                let workspace = workspace(&*self.0, slug).await?;
                let projects = self.0.list_workspace_projects(workspace.id).await?;
                Some(projects.into_iter().map(|project| project.id).collect())
            }
            (None, None) => None,
        };
        let wanted = FeatureGraphsWanted {
            projects: projects.as_deref(),
            words: asked.search.as_deref().unwrap_or_default().trim(),
            sort,
        };
        let limit = asked.limit.map_or(usize::MAX, |limit| limit.clamp(1, 100));
        let listed = self
            .0
            .list_feature_graphs_among(&wanted, limit, asked.offset);
        let (features, total) = listed.await?;
        Ok(json!({"feature_graphs": features, "count": features.len(), "total": total}))
    }
}

#[derive(Deserialize)]
struct NewFeature {
    name: String,
    description: Option<String>,
    project_id: Uuid,
}

impl Create for Features {
    type Request = NewFeature;
    type Answer = FeatureGraphNode;

    async fn create(&self, (): (), asked: NewFeature) -> Result<Written<FeatureGraphNode>> {
        said("the name of a feature", &asked.name)?;
        in_a_project(&*self.0, Some(asked.project_id)).await?;
        let now = chrono::Utc::now();
        let feature = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: asked.name,
            description: asked.description,
            project_id: asked.project_id,
            created_at: now,
            updated_at: now,
            entity_count: Some(0),
            entry_function: None,
            build_depth: None,
            include_relations: None,
            filter_community: None,
        };
        self.0.create_feature_graph(&feature).await?;
        Ok(Written {
            events: vec![event(&feature, CrudAction::Created)],
            answer: feature,
        })
    }
}

impl Read for Features {
    type Filter = NoFilter;
    type Answer = Value;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Value> {
        let feature = self.0.get_feature_graph_detail(id).await?;
        told(feature.ok_or_else(|| missing(id))?)
    }
}

/// Its deletion, which says whether there was one.
impl Act for Features {
    type Answer = Json<Value>;

    async fn act(&self, id: Uuid) -> Result<Written<Self::Answer>> {
        let feature = self.0.get_feature_graph(id).await?;
        let deleted = self.0.delete_feature_graph(id).await?;
        let feature = feature.filter(|_| deleted);
        Ok(Written {
            answer: Json(json!({ "deleted": deleted })),
            events: feature
                .iter()
                .map(|f| event(f, CrudAction::Deleted))
                .collect(),
        })
    }
}

/// One that is found around a function: what it calls, what calls it, their files, their types, what these import.
struct Built(Arc<dyn GraphStore>);

impl Resource for Built {
    type Parent = ();
    type Id = ();
}

#[derive(Deserialize)]
struct Around {
    name: String,
    description: Option<String>,
    project_id: Uuid,
    entry_function: String,
    /// How many calls away: 2 when it is not said, 5 at most.
    depth: Option<u32>,
    /// Besides the calls: `imports`, `implements_trait`, `implements_for`. All of them when it is not said.
    include_relations: Option<Vec<String>>,
    /// To stay in the community of the function, as it does when it is not said.
    filter_community: Option<bool>,
}

impl Create for Built {
    type Request = Around;
    type Answer = Value;

    async fn create(&self, (): (), asked: Around) -> Result<Written<Value>> {
        said("the name of a feature", &asked.name)?;
        in_a_project(&*self.0, Some(asked.project_id)).await?;
        let (project, function) = (asked.project_id, &asked.entry_function);
        let built = self.0.auto_build_feature_graph(
            &asked.name,
            asked.description.as_deref(),
            project,
            function,
            asked.depth.unwrap_or(2),
            asked.include_relations.as_deref(),
            asked.filter_community,
        );
        let feature = built.await?.ok_or_else(|| {
            let why = format!("No function '{function}' in the code of project {project}");
            AppError::NotFound(why)
        })?;
        Ok(Written {
            events: vec![event(&feature.graph, CrudAction::Created)],
            answer: told(feature)?,
        })
    }
}

// ============================================================================
// What a feature includes
// ============================================================================

struct Included(Arc<Orchestrator>);

impl Resource for Included {
    type Parent = Uuid;
    /// A feature, what is included of the code, and its name.
    type Id = (Uuid, String, String);
}

impl Included {
    /// The feature, what is asked in lower case, and how the graph names it.
    async fn read(
        &self,
        id: Uuid,
        kind: &str,
        entity: &str,
    ) -> Result<(FeatureGraphNode, String, String)> {
        let store = self.0.neo4j();
        let feature = store.get_feature_graph(id).await?;
        let feature = feature.ok_or_else(|| missing(id))?;
        let (said, kind, project) = (kind, kind.to_lowercase(), feature.project_id);
        const KINDS: [&str; 5] = ["file", "function", "struct", "trait", "enum"];
        if !KINDS.contains(&kind.as_str()) {
            let kinds = KINDS.join(", ");
            let why = format!("A feature includes no '{said}': it is one of {kinds}");
            return Err(AppError::BadRequest(why));
        }
        let entity = match kind.as_str() {
            "file" => {
                let of = store.get_project(project).await?;
                let root = of.and_then(|project| project.expanded_root_path());
                let policy = self.0.path_policy(project).await?;
                graph_file_path(entity, root.as_deref(), &policy)
            }
            _ => entity.to_string(),
        };
        Ok((feature, kind, entity))
    }
}

#[derive(Deserialize)]
struct NewEntity {
    /// `file`, `function`, `struct`, `trait` or `enum`.
    entity_type: String,
    /// The path of a file, which may be said from the directory of the project; the name of the rest.
    entity_id: String,
    /// Left as it is when it is not said.
    role: Option<String>,
}

impl Create for Included {
    type Request = NewEntity;
    type Answer = Value;

    async fn create(&self, id: Uuid, asked: NewEntity) -> Result<Written<Value>> {
        let store = self.0.neo4j();
        let asked_for = (&asked.entity_type, &asked.entity_id);
        let (feature, kind, entity) = self.read(id, asked_for.0, asked_for.1).await?;
        let project = feature.project_id;
        let role = asked.role.as_deref();
        let added = store.add_entity_to_feature_graph(id, &kind, &entity, role, Some(project));
        if !added.await? {
            let why = format!("No {kind} '{entity}' in the code of project {project}");
            return Err(AppError::NotFound(why));
        }
        Ok(Written {
            events: vec![event(&feature, CrudAction::Updated)],
            answer: json!({
                "added": true,
                "feature_graph_id": id,
                "entity_type": asked.entity_type,
                "entity_id": entity,
                "role": asked.role,
            }),
        })
    }
}

impl Delete for Included {
    async fn delete(&self, (id, kind, entity): (Uuid, String, String)) -> Result<CrudEvent> {
        let (feature, kind, entity) = self.read(id, &kind, &entity).await?;
        let store = self.0.neo4j();
        let removed = store.remove_entity_from_feature_graph(id, &kind, &entity);
        match removed.await? {
            true => Ok(event(&feature, CrudAction::Updated)),
            false => {
                let why = format!("Feature graph {id} does not include the {kind} '{entity}'");
                Err(AppError::NotFound(why))
            }
        }
    }
}

// ============================================================================
// What is measured of them
// ============================================================================

struct Measured(Arc<dyn GraphStore>);

impl Resource for Measured {
    type Parent = ();
    type Id = Uuid;
}

impl Read for Measured {
    type Filter = NoFilter;
    type Answer = FeatureGraphStatistics;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<FeatureGraphStatistics> {
        let measured = self.0.get_feature_graph_statistics(id).await?;
        measured.ok_or_else(|| missing(id))
    }
}

struct Compared(Arc<dyn GraphStore>);

impl Resource for Compared {
    type Parent = ();
    type Id = ();
}

#[derive(Deserialize)]
struct Two {
    id_a: Uuid,
    id_b: Uuid,
}

impl List for Compared {
    type Filter = Two;
    type Answer = FeatureGraphComparison;

    async fn list(&self, (): (), two: Two) -> Result<FeatureGraphComparison> {
        let compared = self.0.compare_feature_graphs(two.id_a, two.id_b).await?;
        let missing = || AppError::NotFound("One or both feature graphs not found".to_string());
        compared.ok_or_else(missing)
    }
}

/// Those of the same project that share something with one.
struct Near(Arc<dyn GraphStore>);

impl Resource for Near {
    type Parent = Uuid;
    type Id = ();
}

#[derive(Deserialize)]
struct AtLeast {
    /// The part of the smaller of the two that they share.
    min_overlap: Option<f64>,
}

impl List for Near {
    type Filter = AtLeast;
    type Answer = Value;

    async fn list(&self, id: Uuid, asked: AtLeast) -> Result<Value> {
        let feature = self.0.get_feature_graph(id).await?;
        feature.ok_or_else(|| missing(id))?;
        let at_least = asked.min_overlap.unwrap_or(0.1);
        let near = self.0.find_overlapping_feature_graphs(id, at_least).await?;
        Ok(json!({"overlapping": near, "count": near.len()}))
    }
}
