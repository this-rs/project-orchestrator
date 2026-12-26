//! The graphs: of a project, of a workspace, around anything, and what the base itself is made of.
//!
//! - `GET  /api/projects/{slug}/graph`
//! - `GET  /api/workspaces/{slug}/graph`
//! - `GET  /api/graph/{neighborhood,path,schema,transverse}`
//!
//! How a graph is drawn is in `graph/drawing.rs`, and what changed of it in `graph/delta.rs`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::HeaderName;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use futures::{stream, StreamExt, TryStreamExt};
use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use super::projects::project;
use super::{read, serve};
use super::{Domain, Entity, NoFilter, Read, Resource, Result, Served};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::delta::{told, Answered, Changes, Since};
use crate::graph::drawing::{self, Asked, Community, Edge, Graph, Layer};
use crate::graph::neighborhood::{
    self, entity_kind, layer_counts, select_neighborhood, NeighborhoodParams, NeighborhoodResponse,
    ENTITY_KINDS,
};
use crate::graph::schema::{SchemaCatalog, TypedPath, CAUSAL_ANCHORS};
use crate::graph::transverse::{self, TransverseGraph};
use crate::neo4j::GraphStore;

/// The projects of a workspace that are drawn at once: each asks the store for many things.
const AT_ONCE: usize = 3;
/// The cursor of an answer, whatever was asked: its body only has it for who asks for the changes.
const CURSOR: HeaderName = HeaderName::from_static("x-graph-synced-at");

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "graphs",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let drawings = Drawings {
        state: state.clone(),
        answered: Answered::default(),
    };
    let drawn = Router::new()
        .route("/api/projects/{slug}/graph", get(of_a_project))
        .route("/api/workspaces/{slug}/graph", get(of_a_workspace))
        .with_state(serve(state, drawings));
    let around = Router::new()
        .route("/api/graph/neighborhood", get(read::<Around>))
        .with_state(serve(state, Around(store())));
    let way = Router::new()
        .route("/api/graph/path", get(read::<Way>))
        .with_state(serve(state, Way(store())));
    let schema = Router::new()
        .route("/api/graph/schema", get(read::<Schema>))
        .with_state(serve(state, Schema(store())));
    let transverse = Router::new()
        .route("/api/graph/transverse", get(read::<Transverse>))
        .with_state(serve(state, Transverse(store())));
    let routes = drawn
        .merge(around)
        .merge(way)
        .merge(schema)
        .merge(transverse);
    vec![Entity::new("graph", "graphs", routes)]
}

// ============================================================================
// Of a project, of a workspace
// ============================================================================

struct Drawings {
    state: OrchestratorState,
    /// What was answered of each, for who asks what changed since.
    answered: Answered,
}

#[derive(Deserialize)]
struct GraphQuery {
    /// Separated by commas; the code when nothing is said.
    layers: Option<String>,
    community: Option<i64>,
    /// The nodes of a layer, at most.
    limit: Option<usize>,
    /// The cursor of an answer, or a date: what changed since.
    since: Option<String>,
    /// The same.
    updated_after: Option<String>,
    /// What is gone since, as well.
    #[serde(default, deserialize_with = "a_flag")]
    include_deleted: bool,
}

fn a_flag<'de, D: Deserializer<'de>>(said: D) -> std::result::Result<bool, D::Error> {
    let said = Option::<String>::deserialize(said)?.unwrap_or_default();
    match said.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "off" => Ok(false),
        other => Err(serde::de::Error::custom(format!(
            "invalid boolean '{other}' (use true/false or 1/0)"
        ))),
    }
}

impl GraphQuery {
    fn layers(&self) -> Result<Vec<Layer>> {
        let said = self.layers.as_deref().unwrap_or_default().split(',');
        let said = said.map(|name| name.trim().to_lowercase());
        let named = |name: String| {
            let layer = Layer::ALL.into_iter().find(|layer| layer.name() == name);
            layer.ok_or_else(|| {
                let all = Layer::ALL.map(Layer::name).join(", ");
                AppError::BadRequest(format!("Unknown layer '{name}'. Valid layers: {all}"))
            })
        };
        let layers = said.filter(|name| !name.is_empty()).map(named);
        let layers = layers.collect::<Result<Vec<_>>>()?;
        Ok(match layers.is_empty() {
            true => vec![Layer::Code],
            false => layers,
        })
    }

    fn since(&self) -> Result<Since> {
        let since = a_date("since", self.since.as_deref())?;
        let same = a_date("updated_after", self.updated_after.as_deref())?;
        if since.is_some() && same.is_some() && since != same {
            return Err(AppError::BadRequest(
                "`since` and `updated_after` are aliases but carry different values".to_string(),
            ));
        }
        Ok(Since {
            cursor: since.or(same),
            deleted: self.include_deleted,
        })
    }
}

fn a_date(name: &str, said: Option<&str>) -> Result<Option<DateTime<Utc>>> {
    let Some(said) = said.map(str::trim).filter(|said| !said.is_empty()) else {
        return Ok(None);
    };
    // The `+` of an offset that was not encoded reaches us as a space.
    let read = DateTime::parse_from_rfc3339(said)
        .or_else(|_| DateTime::parse_from_rfc3339(&said.replace(' ', "+")));
    let read = read.map_err(|_| {
        AppError::BadRequest(format!(
            "Invalid `{name}`: '{said}' is not an ISO 8601 / RFC 3339 date-time \
             (expected e.g. 2026-11-02T10:00:00Z)"
        ))
    });
    Ok(Some(read?.with_timezone(&Utc)))
}

impl Drawings {
    fn store(&self) -> &dyn GraphStore {
        self.state.orchestrator.neo4j()
    }

    /// What is asked, with `most` nodes for a layer.
    async fn asked(&self, query: &GraphQuery, most: usize) -> Result<Asked> {
        let layers = query.layers()?.into_iter().collect();
        let live = match &self.state.chat_manager {
            Some(chat) => chat
                .live_session_snapshot()
                .await
                .live
                .into_iter()
                .collect(),
            None => Vec::new(),
        };
        Ok(Asked {
            layers,
            limit: query.limit.unwrap_or(drawing::NODES).min(most),
            community: query.community,
            live,
        })
    }

    /// Leaves in a graph what changed since the cursor that is asked, when there is one.
    fn since(
        &self,
        of: Uuid,
        asked: &Asked,
        since: Since,
        begun: DateTime<Utc>,
        graph: &mut Graph,
    ) -> (DateTime<Utc>, Option<Changes>) {
        let layers: Vec<_> = asked.layers.iter().map(|layer| layer.name()).collect();
        let shape = (of, layers, asked.community, asked.limit);
        let (nodes, edges) = (&mut graph.nodes, &mut graph.edges);
        let answered = &self.answered;
        let (cursor, changes) = answered.since(&format!("{shape:?}"), since, begun, nodes, edges);
        let told = since.cursor.is_some() || since.deleted;
        (cursor, told.then_some(changes))
    }
}

#[derive(Serialize)]
struct Drawn {
    #[serde(flatten)]
    graph: Graph,
    #[serde(flatten)]
    changes: Option<Changes>,
}

async fn of_a_project(
    State(served): State<Served<Drawings>>,
    Path(slug): Path<String>,
    Query(query): Query<GraphQuery>,
) -> Result<impl IntoResponse> {
    let (drawings, begun) = (&served.resource, Utc::now());
    let since = query.since()?;
    let asked = drawings.asked(&query, drawing::MOST_NODES).await?;
    let project = project(drawings.store(), &slug).await?;
    let mut graph = drawing::draw(drawings.store(), &project, &asked).await?;
    let (cursor, changes) = drawings.since(project.id, &asked, since, begun, &mut graph);
    Ok(([(CURSOR, told(cursor))], Json(Drawn { graph, changes })))
}

#[derive(Serialize)]
struct DrawnTogether {
    projects: Vec<DrawnProject>,
    #[serde(flatten)]
    graph: Graph,
    /// What links two projects: nothing says it yet.
    cross_project_edges: [Edge; 0],
    #[serde(flatten)]
    changes: Option<Changes>,
}

#[derive(Serialize)]
struct DrawnProject {
    id: Uuid,
    name: String,
    slug: String,
    node_count: usize,
    edge_count: usize,
}

async fn of_a_workspace(
    State(served): State<Served<Drawings>>,
    Path(slug): Path<String>,
    Query(query): Query<GraphQuery>,
) -> Result<impl IntoResponse> {
    let (drawings, begun) = (&served.resource, Utc::now());
    let since = query.since()?;
    // For each project: what is asked is as many times that.
    let asked = &drawings.asked(&query, drawing::NODES).await?;
    let store = drawings.store();
    let workspace = super::workspace(store, &slug).await?;
    let projects = store.list_workspace_projects(workspace.id).await?;
    let drawn = stream::iter(projects)
        .map(|project| async move {
            let graph = drawing::draw(store, &project, asked).await?;
            anyhow::Ok((project, graph))
        })
        .buffered(AT_ONCE);
    let drawn: Vec<_> = drawn.try_collect().await?;

    let mut projects = Vec::with_capacity(drawn.len());
    let mut together = Graph::default();
    for (project, graph) in drawn {
        projects.push(DrawnProject {
            id: project.id,
            node_count: graph.nodes.len(),
            edge_count: graph.edges.len(),
            name: project.name.clone(),
            slug: project.slug.clone(),
        });
        // Two projects can hold the same file.
        let of_it = |id: &str| format!("{}::{id}", project.slug);
        together
            .nodes
            .extend(graph.nodes.into_iter().map(|mut node| {
                node.id = of_it(&node.id);
                node.attributes["project_slug"] = project.slug.as_str().into();
                node.attributes["project_name"] = project.name.as_str().into();
                node
            }));
        together
            .edges
            .extend(graph.edges.into_iter().map(|edge| Edge {
                source: of_it(&edge.source),
                target: of_it(&edge.target),
                ..edge
            }));
        let communities = graph.communities.into_iter().map(|community| Community {
            key_files: community.key_files.iter().map(|f| of_it(f)).collect(),
            ..community
        });
        together.communities.extend(communities);
        for (layer, counts) in graph.stats {
            let all = together.stats.entry(layer).or_default();
            all.nodes += counts.nodes;
            all.edges += counts.edges;
        }
    }
    let (cursor, changes) = drawings.since(workspace.id, asked, since, begun, &mut together);
    let answer = DrawnTogether {
        projects,
        graph: together,
        cross_project_edges: [],
        changes,
    };
    Ok(([(CURSOR, told(cursor))], Json(answer)))
}

// ============================================================================
// Around something, and from one thing to another
// ============================================================================

struct Around(Arc<dyn GraphStore>);

impl Resource for Around {
    type Parent = ();
    type Id = ();
}

#[derive(Deserialize)]
struct Centre {
    entity_type: String,
    entity_id: String,
    depth: Option<u32>,
    min_weight: Option<f64>,
    limit: Option<usize>,
    layers: Option<String>,
}

impl Read for Around {
    type Filter = Centre;
    type Answer = NeighborhoodResponse;

    async fn read(&self, _: (), centre: Centre) -> Result<NeighborhoodResponse> {
        // The answer names it as it was asked: nothing of the identifier is cut.
        let (kind, id) = (centre.entity_type.trim().to_lowercase(), &centre.entity_id);
        if entity_kind(&kind).is_none() {
            let all: Vec<_> = ENTITY_KINDS.iter().map(|kind| kind.api).collect();
            return Err(AppError::BadRequest(format!(
                "Unsupported entity_type '{}'. Supported: {}",
                centre.entity_type,
                all.join(", ")
            )));
        }
        if id.trim().is_empty() {
            return Err(AppError::BadRequest("entity_id is required".to_string()));
        }
        let layers = neighborhood::Layer::parse_csv(centre.layers.as_deref());
        let layers = layers.map_err(AppError::BadRequest)?;
        let (depth, limit) = (centre.depth, centre.limit);
        let asked = NeighborhoodParams::clamped(depth, centre.min_weight, limit, layers);
        let all = neighborhood::Layer::ALL.to_vec();
        let whole = asked.layers.len() == all.len();
        let everywhere = NeighborhoodParams {
            layers: all,
            ..asked.clone()
        };
        let walk = |asked| self.0.get_entity_neighborhood(&kind, id, asked);
        // The depth is over the layers that are asked for. What each layer holds around is told of them all.
        let (found, around) = match whole {
            true => (walk(&asked).await?, None),
            false => tokio::try_join!(walk(&asked), walk(&everywhere))?,
        };
        let shown = found.and_then(|found| select_neighborhood(&found, &asked));
        let lost = || AppError::NotFound(format!("{kind} '{id}' not found"));
        let mut shown = shown.ok_or_else(lost)?;
        if let Some(around) = around {
            shown.stats.by_layer = layer_counts(&around, asked.depth, asked.min_weight);
        }
        shown.center.id = id.clone();
        Ok(shown)
    }
}

struct Way(Arc<dyn GraphStore>);

impl Resource for Way {
    type Parent = ();
    type Id = ();
}

#[derive(Deserialize)]
struct Ends {
    from_label: String,
    from_id: String,
    to_label: String,
    to_id: String,
    max_depth: Option<u32>,
}

/// The shortest chain of causes from one thing to another.
impl Read for Way {
    type Filter = Ends;
    type Answer = TypedPath;

    async fn read(&self, _: (), ends: Ends) -> Result<TypedPath> {
        for label in [&ends.from_label, &ends.to_label] {
            if !CAUSAL_ANCHORS.contains(&label.as_str()) {
                return Err(AppError::BadRequest(format!(
                    "'{label}' is not a causal anchor. Supported: {}",
                    CAUSAL_ANCHORS.join(", ")
                )));
            }
        }
        let (from, to) = (
            (ends.from_label.as_str(), ends.from_id.as_str()),
            (ends.to_label.as_str(), ends.to_id.as_str()),
        );
        if from == to {
            return Err(AppError::BadRequest(
                "from and to must be two distinct nodes".to_string(),
            ));
        }
        let far = ends.max_depth.unwrap_or(4);
        Ok(self.0.typed_path(from.0, from.1, to.0, to.1, far).await?)
    }
}

// ============================================================================
// What the base is made of, and what belongs to no project
// ============================================================================

/// The labels, the relationships, what each links, and how many there are.
struct Schema(Arc<dyn GraphStore>);

impl Resource for Schema {
    type Parent = ();
    type Id = ();
}

impl Read for Schema {
    type Filter = NoFilter;
    type Answer = SchemaCatalog;

    async fn read(&self, _: (), _: NoFilter) -> Result<SchemaCatalog> {
        Ok(self.0.schema_catalog().await?)
    }
}

struct Transverse(Arc<dyn GraphStore>);

impl Resource for Transverse {
    type Parent = ();
    type Id = ();
}

impl Read for Transverse {
    type Filter = NoFilter;
    type Answer = TransverseGraph;

    async fn read(&self, _: (), _: NoFilter) -> Result<TransverseGraph> {
        Ok(transverse::read(&*self.0).await?)
    }
}
