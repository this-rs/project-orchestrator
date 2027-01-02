//! The domains of PO that this-rs serves.
//!
//! A domain is a this-rs [`Module`]: it declares its entities and the routes of each, and the registry
//! of the framework puts them together ([`routes`]). It implements the operations that it has
//! ([`List`], [`Read`], [`Create`], [`Sign`], [`Add`], [`Update`], [`Change`], [`Amend`], [`Delete`],
//! [`Remove`], [`Draw`], [`Erase`], [`Run`], [`Act`]), and the handlers below, the same for every domain, turn them
//! into the API of PO.
//!
//! # The API of PO does not move
//!
//! Same paths, same statuses, same bodies, same events: the tests of a domain pass unchanged when it
//! comes here. The routes that this-rs generates from a descriptor answer otherwise (201 to a creation,
//! lists in `{data, pagination}`), so a domain brings its own, as the framework plans for a project
//! that already has an API.
//!
//! Every route of PO is here: `api::routes` only puts the domains together, and `cargo xtask parity` reads them in the files
//! of this directory.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

mod accounts;
mod analyses;
mod analysis_profiles;
mod backfills;
mod briefs;
mod chats;
mod cockpit;
mod code;
mod commits;
pub mod components;
mod constraints;
mod day_plan;
pub(crate) mod decisions;
pub(crate) mod delegations;
mod documents;
mod environments;
mod episodes;
mod epistemic;
mod event_triggers;
mod feature_graphs;
mod federation;
mod figures;
mod foundation;
mod graphs;
mod hooks;
mod impact;
mod indexing;
mod ingress;
mod lifecycle_hooks;
pub mod live;
pub mod milestones;
mod network_tools;
mod neural_routing;
pub(crate) mod neurons;
mod notes;
mod objectives;
mod overviews;
mod personas;
pub(crate) mod plan_runs;
pub(crate) mod plans;
mod projects;
mod protocol_runs;
mod protocols;
mod providers;
mod reasoning;
mod refs;
mod registry;
mod releases;
pub(crate) mod remote_tools;
mod reports;
pub mod resources;
mod rfcs;
mod roadmap;
mod routing;
mod runner_feedback;
mod scenes;
mod server;
mod sharing;
mod sign_in;
mod skills;
mod structure;
mod tasks;
mod team;
mod topology;
mod trajectories;
mod triggers;
mod upkeep;
pub(crate) mod vault;
pub(crate) mod who;
pub mod workspace_milestones;
mod workspaces;

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;

use axum::extract::{FromRequestParts, Path, Query, State};
use axum::http::request::Parts;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use this::prelude::{
    EntityDescriptor, EntityRegistry, InMemoryLinkService, LinksConfig, Module, ServerBuilder,
};
use uuid::Uuid;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::envelope::{identify_caller, session_header, SpawnCaller, THROUGH_TOOLS_HEADER};
use crate::events::{CrudEvent, EventEmitter, GraphEvent, HybridEmitter};
use crate::graph::links::HandLink;
use crate::neo4j::models::WorkspaceNode;
use crate::neo4j::GraphStore;

/// The routes of every domain that asks who calls, for `api::routes` to put under its layers: authentication, deadline,
/// read-only guard, trace.
///
/// # Panics
///
/// When two domains declare the same entity. The framework would keep the last one, and the routes of
/// the first would be gone without a word. Nothing here depends on the configuration: a test is enough
/// to know that the server starts.
pub fn routes(state: &OrchestratorState) -> Router<OrchestratorState> {
    let domains = vec![
        environments::domain(state),
        constraints::domain(state),
        lifecycle_hooks::domain(state),
        analysis_profiles::domain(state),
        releases::domain(state),
        milestones::domain(state),
        workspace_milestones::domain(state),
        objectives::domain(state),
        resources::domain(state),
        components::domain(state),
        workspaces::domain(state),
        commits::domain(state),
        event_triggers::domain(state),
        decisions::domain(state),
        tasks::domain(state),
        plans::domain(state),
        day_plan::domain(state),
        personas::domain(state),
        notes::domain(state),
        foundation::domain(state),
        neurons::domain(state),
        backfills::domain(state),
        runner_feedback::domain(state),
        skills::domain(state),
        registry::domain(state),
        protocols::domain(state),
        protocol_runs::domain(state),
        rfcs::domain(state),
        plan_runs::domain(state),
        triggers::domain(state),
        projects::domain(state),
        indexing::domain(state),
        roadmap::domain(state),
        graphs::domain(state),
        feature_graphs::domain(state),
        overviews::domain(state),
        upkeep::domain(state),
        code::domain(state),
        impact::domain(state),
        analyses::domain(state),
        topology::domain(state),
        structure::domain(state),
        briefs::domain(state),
        cockpit::domain(state),
        reports::domain(state),
        epistemic::domain(state),
        episodes::domain(state),
        reasoning::domain(state),
        trajectories::domain(state),
        neural_routing::domain(state),
        sharing::domain(state),
        documents::domain(state),
        figures::domain(state),
        scenes::domain(state),
        refs::domain(state),
        hooks::domain(state),
        delegations::domain(state),
        server::domain(state),
        federation::domain(state),
        network_tools::domain(state),
        vault::domain(state),
        providers::domain(state),
        routing::domain(state),
        team::domain(state),
        chats::domain(state),
        accounts::domain(state),
        remote_tools::domain(state),
    ];
    mounted(domains)
}

/// Those that ask for nobody: what has to be known before one signs in. They come under no authentication, nor under any
/// deadline but their own, and say nothing of what this server keeps.
pub fn public_routes(state: &OrchestratorState) -> Router<OrchestratorState> {
    mounted(vec![
        server::public_domain(state),
        chats::open_domain(state),
    ])
}

/// Those that ask for nobody either, and wait for the base or for another server: `api::routes` gives them a deadline.
pub fn bounded_public_routes(state: &OrchestratorState) -> Router<OrchestratorState> {
    mounted(vec![
        sign_in::open_domain(state),
        remote_tools::open_domain(state),
        ingress::open_domain(state),
    ])
}

/// The sockets, which look after themselves: a deadline would end them in the middle of what they say.
pub fn websocket_routes(state: &OrchestratorState) -> Router<OrchestratorState> {
    mounted(vec![live::open_domain(state)])
}

fn mounted(domains: Vec<Domain>) -> Router<OrchestratorState> {
    build(domains)
        .expect("the domains of PO register with this-rs")
        .with_state(())
}

fn build(domains: Vec<Domain>) -> anyhow::Result<Router> {
    let declared: usize = domains.iter().map(|d| d.entities.len()).sum();
    // No link of this-rs is served here: the in-memory service is what its builder asks for.
    let mut server = ServerBuilder::new().with_link_service(InMemoryLinkService::new());
    for domain in domains {
        server = server.register_module(domain)?;
    }
    let host = Arc::new(server.build_host()?);
    let mut kept = host.entity_registry.entity_types();
    kept.sort_unstable();
    anyhow::ensure!(
        kept.len() == declared,
        "{declared} entities declared, and {} kept: {}",
        kept.len(),
        kept.join(", ")
    );
    Ok(host.entity_registry.build_routes_with(host.clone()))
}

// ============================================================================
// What this-rs registers
// ============================================================================

struct Domain {
    name: &'static str,
    entities: Vec<Entity>,
}

#[derive(Clone)]
struct Entity {
    name: &'static str,
    plural: &'static str,
    routes: Router,
}

impl Entity {
    fn new(name: &'static str, plural: &'static str, routes: Router) -> Self {
        Self {
            name,
            plural,
            routes,
        }
    }
}

impl EntityDescriptor for Entity {
    fn entity_type(&self) -> &str {
        self.name
    }

    fn plural(&self) -> &str {
        self.plural
    }

    fn build_routes(&self) -> Router {
        self.routes.clone()
    }
}

impl Module for Domain {
    fn name(&self) -> &str {
        self.name
    }

    fn entity_types(&self) -> Vec<&str> {
        self.entities.iter().map(|e| e.name).collect()
    }

    fn links_config(&self) -> anyhow::Result<LinksConfig> {
        Ok(LinksConfig {
            entities: Vec::new(),
            links: Vec::new(),
            validation_rules: None,
            events: None,
            sinks: None,
            auth: None,
        })
    }

    fn register_entities(&self, registry: &mut EntityRegistry) {
        for entity in &self.entities {
            registry.register(Box::new(entity.clone()));
        }
    }
}

// ============================================================================
// What a domain implements
// ============================================================================

/// An operation of a domain: its error is the one that the API answers.
type Result<T> = std::result::Result<T, AppError>;

/// What a write did: the answer of the API, and the events that its clients receive, one most often. They come
/// together, so that a write cannot forget them.
struct Written<T> {
    answer: T,
    events: Vec<CrudEvent>,
}

impl<T> Written<T> {
    /// There is nothing to hear of, or it was told already.
    fn quietly(answer: T) -> Self {
        Self {
            answer,
            events: Vec::new(),
        }
    }
}

/// How a resource is named in the path of its routes.
trait Resource: Send + Sync + 'static {
    /// What its list is of, and what a new one goes under: `()` when that is nothing.
    type Parent: DeserializeOwned + Send;
    type Id: DeserializeOwned + Send;
}

/// `GET` of what a parent has.
trait List: Resource {
    /// The query string.
    type Filter: DeserializeOwned + Send;
    type Answer: Serialize;

    fn list(
        &self,
        parent: Self::Parent,
        filter: Self::Filter,
    ) -> impl Future<Output = Result<Self::Answer>> + Send;
}

/// `GET` of one.
trait Read: Resource {
    /// The query string.
    type Filter: DeserializeOwned + Send;
    type Answer: Serialize;

    fn read(
        &self,
        id: Self::Id,
        filter: Self::Filter,
    ) -> impl Future<Output = Result<Self::Answer>> + Send;
}

/// `POST` under a parent.
trait Create: Resource {
    type Request: DeserializeOwned + Send;
    type Answer: Serialize;
    /// The status of a creation: most of the API of PO says 200.
    const CREATED: StatusCode = StatusCode::OK;

    fn create(
        &self,
        parent: Self::Parent,
        request: Self::Request,
    ) -> impl Future<Output = Result<Written<Self::Answer>>> + Send;
}

/// [`Create`], when what it writes says who asked for it.
trait Sign: Resource {
    type Request: DeserializeOwned + Send;
    type Answer: Serialize;
    const SIGNED: StatusCode = StatusCode::OK;

    fn sign(
        &self,
        parent: Self::Parent,
        request: Self::Request,
        by: Caller,
    ) -> impl Future<Output = Result<Written<Self::Answer>>> + Send;
}

/// Who asks: a person, a script, or the agent of a conversation.
pub struct Caller {
    claims: Option<Claims>,
    headers: HeaderMap,
}

impl Caller {
    /// Who signs a write: the agent of the calling conversation when there is one (`crate::notes::provenance`),
    /// `otherwise` for a person, a script, or a caller that cannot be placed. Never refuses the write.
    pub(crate) async fn author(&self, state: &OrchestratorState, otherwise: &str) -> String {
        let session = match self.identified(state) {
            Some(SpawnCaller::Agent { session_id, .. }) => Some(session_id),
            _ => None,
        };
        let store = state.orchestrator.neo4j();
        crate::notes::provenance::author_of(store, session.as_deref(), otherwise).await
    }

    /// The conversation whose agent asks, as its token says.
    fn agent_of(&self, state: &OrchestratorState) -> Option<Uuid> {
        match self.identified(state)? {
            SpawnCaller::Agent { session_id, .. } => session_id.parse().ok(),
            SpawnCaller::Human => None,
        }
    }

    /// Whether a person asks. One who cannot be placed is none: their word is not a person's. Nor is a model that has
    /// the token of someone.
    fn is_a_person(&self, state: &OrchestratorState) -> bool {
        !self.through_the_tools() && matches!(self.identified(state), Some(SpawnCaller::Human))
    }

    fn identified(&self, state: &OrchestratorState) -> Option<SpawnCaller> {
        let (claims, session) = (self.claims.as_ref(), session_header(&self.headers));
        identify_caller(claims, session, state.auth_config.is_some()).ok()
    }

    /// Whom the agents that work for them act as.
    fn identity(&self) -> Result<Claims> {
        let nobody = || AppError::Unauthorized("who asks is not known".into());
        self.claims.clone().ok_or_else(nobody)
    }

    /// Whether an agent asks: its token says so, or the conversation that it asks for, or the tools that it goes
    /// through.
    fn is_an_agent(&self) -> bool {
        let of_an_agent = |claims: &Claims| claims.is_agent_session() || claims.is_mcp_token();
        self.claims.as_ref().is_some_and(of_an_agent)
            || self.conversation().is_some()
            || self.through_the_tools()
    }

    fn through_the_tools(&self) -> bool {
        self.headers.contains_key(THROUGH_TOOLS_HEADER)
    }

    /// The conversation that asks: the MCP server names it, nobody else does.
    fn conversation(&self) -> Option<&str> {
        self.headers.get("x-session-id")?.to_str().ok()
    }
}

impl<S: Sync> FromRequestParts<S> for Caller {
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> std::result::Result<Self, Infallible> {
        Ok(Self {
            claims: parts.extensions.get().cloned(),
            headers: parts.headers.clone(),
        })
    }
}

/// `POST` under a parent, which answers that it is done, and nothing of it: a link, most often.
trait Add: Resource {
    type Request: DeserializeOwned + Send;
    const ADDED: StatusCode = StatusCode::NO_CONTENT;

    fn add(
        &self,
        parent: Self::Parent,
        request: Self::Request,
    ) -> impl Future<Output = Result<Vec<CrudEvent>>> + Send;
}

/// `PATCH` of one, which answers it as it is now.
trait Update: Resource {
    type Request: DeserializeOwned + Send;
    type Answer: Serialize;

    fn update(
        &self,
        id: Self::Id,
        request: Self::Request,
    ) -> impl Future<Output = Result<Written<Self::Answer>>> + Send;
}

/// `PATCH` of one, which answers that it is done, and nothing of it.
trait Change: Resource {
    type Request: DeserializeOwned + Send;
    const CHANGED: StatusCode = StatusCode::NO_CONTENT;

    fn change(
        &self,
        id: Self::Id,
        request: Self::Request,
    ) -> impl Future<Output = Result<Vec<CrudEvent>>> + Send;
}

/// [`Change`], when it matters who asks for it.
trait Amend: Resource {
    type Request: DeserializeOwned + Send;

    fn amend(
        &self,
        id: Self::Id,
        request: Self::Request,
        by: Caller,
    ) -> impl Future<Output = Result<Vec<CrudEvent>>> + Send;
}

/// `DELETE` of one.
trait Delete: Resource {
    fn delete(&self, id: Self::Id) -> impl Future<Output = Result<CrudEvent>> + Send;
}

/// `DELETE` under a parent, of what the request says: a name that does not fit in a path.
trait Remove: Resource {
    type Request: DeserializeOwned + Send;

    fn remove(
        &self,
        parent: Self::Parent,
        request: Self::Request,
    ) -> impl Future<Output = Result<CrudEvent>> + Send;
}

/// `POST` that asks for nothing more than what its path and its query say: a computation, which answers what it did.
trait Run: Resource {
    /// The query string.
    type Filter: DeserializeOwned + Send;
    type Answer: Serialize;

    fn run(
        &self,
        on: Self::Parent,
        filter: Self::Filter,
    ) -> impl Future<Output = Result<Self::Answer>> + Send;
}

/// `POST` of an edge of the graph, from what the path names to what the request does. Those who look at the graph are
/// told of it; nobody is when it goes with no project.
trait Draw: Resource {
    type Edge: DeserializeOwned + Send;

    fn draw(
        &self,
        from: Self::Parent,
        to: Self::Edge,
    ) -> impl Future<Output = Result<Option<GraphEvent>>> + Send;
}

/// `DELETE` of an edge of the graph, to what the query string names.
trait Erase: Resource {
    type Edge: DeserializeOwned + Send;

    fn erase(
        &self,
        from: Self::Parent,
        to: Self::Edge,
    ) -> impl Future<Output = Result<Option<GraphEvent>>> + Send;
}

/// A write on one that asks for nothing more than what its path says, and has its own answer: turning it on, say.
trait Act: Resource {
    type Answer: IntoResponse;

    fn act(&self, id: Self::Id) -> impl Future<Output = Result<Written<Self::Answer>>> + Send;
}

/// A read without a filter: what the query string holds is ignored.
#[derive(Deserialize)]
struct NoFilter {}

/// An identifier that a domain takes as a text, to say itself what it cannot read; `of` names what it is of.
fn read_id(text: &str, of: &str) -> Result<Uuid> {
    let unread = |_| AppError::BadRequest(format!("Invalid {of} ID"));
    text.parse().map_err(unread)
}

/// Takes away a link that was set by hand. One that is not there is said, whichever of its ends is missing: whoever
/// asked had something else in mind.
async fn untie(store: &dyn GraphStore, link: HandLink) -> Result<()> {
    match store.unlink(&link).await? {
        true => Ok(()),
        false => Err(AppError::NotFound(link.absent())),
    }
}

/// Refuses what would go to a project that is not there: it would be found in none, nor among what every project has.
async fn in_a_project(store: &dyn GraphStore, project: Option<Uuid>) -> Result<()> {
    match project {
        Some(id) => there(store, &[(Thing::Project, id)]).await,
        None => Ok(()),
    }
}

/// Refuses a text of a request that says nothing.
fn said(what: &str, text: &str) -> Result<()> {
    match text.trim().is_empty() {
        true => Err(AppError::BadRequest(format!("{what} cannot be empty"))),
        false => Ok(()),
    }
}

/// Refuses a text of a request that is longer than it can be.
fn within(what: &str, text: &str, most: usize) -> Result<()> {
    let length = text.len();
    match length > most {
        true => Err(AppError::BadRequest(format!(
            "{what} too long ({length} > {most} chars)"
        ))),
        false => Ok(()),
    }
}

/// The workspace that a path names.
async fn workspace(store: &dyn GraphStore, slug: &str) -> Result<WorkspaceNode> {
    let found = store.get_workspace_by_slug(slug).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Workspace '{slug}' not found")))
}

/// What a request names by its id.
#[derive(Clone, Copy)]
enum Thing {
    Component,
    Decision,
    FeatureGraph,
    Milestone,
    Note,
    Persona,
    Plan,
    Project,
    Protocol,
    Release,
    Resource,
    Skill,
    Task,
    WorkspaceMilestone,
}

/// All that a request names has to be there: a store that is asked to link something else does nothing, and does not say so.
async fn there(store: &dyn GraphStore, named: &[(Thing, Uuid)]) -> Result<()> {
    for &(thing, id) in named {
        let (called, found) = match thing {
            Thing::Component => ("Component", store.get_component(id).await?.is_some()),
            Thing::Decision => ("Decision", store.get_decision(id).await?.is_some()),
            Thing::FeatureGraph => (
                "Feature graph",
                store.get_feature_graph(id).await?.is_some(),
            ),
            Thing::Milestone => ("Milestone", store.get_milestone(id).await?.is_some()),
            Thing::Note => ("Note", store.get_note(id).await?.is_some()),
            Thing::Persona => ("Persona", store.get_persona(id).await?.is_some()),
            Thing::Plan => ("Plan", store.get_plan(id).await?.is_some()),
            Thing::Project => ("Project", store.get_project(id).await?.is_some()),
            Thing::Protocol => ("Protocol", store.get_protocol(id).await?.is_some()),
            Thing::Release => ("Release", store.get_release(id).await?.is_some()),
            Thing::Resource => ("Resource", store.get_resource(id).await?.is_some()),
            Thing::Skill => ("Skill", store.get_skill(id).await?.is_some()),
            Thing::Task => ("Task", store.get_task(id).await?.is_some()),
            Thing::WorkspaceMilestone => {
                let found = store.get_workspace_milestone(id).await?;
                ("Workspace milestone", found.is_some())
            }
        };
        if !found {
            return Err(AppError::NotFound(Missing::new(called, id).to_string()));
        }
    }
    Ok(())
}

// ============================================================================
// The API of PO over them
// ============================================================================

/// A resource, and the bus that its events go to.
struct Served<R> {
    resource: Arc<R>,
    events: Arc<HybridEmitter>,
}

impl<R> Clone for Served<R> {
    fn clone(&self) -> Self {
        Self {
            resource: self.resource.clone(),
            events: self.events.clone(),
        }
    }
}

impl<R> Served<R> {
    fn tell(&self, events: impl IntoIterator<Item = CrudEvent>) {
        for event in events {
            self.events.emit(event);
        }
    }
}

fn serve<R>(state: &OrchestratorState, resource: R) -> Served<R> {
    Served {
        resource: Arc::new(resource),
        events: state.event_bus.clone(),
    }
}

async fn list<R: List>(
    State(served): State<Served<R>>,
    Path(parent): Path<R::Parent>,
    Query(filter): Query<R::Filter>,
) -> Result<Json<R::Answer>> {
    Ok(Json(served.resource.list(parent, filter).await?))
}

async fn read<R: Read>(
    State(served): State<Served<R>>,
    Path(id): Path<R::Id>,
    Query(filter): Query<R::Filter>,
) -> Result<Json<R::Answer>> {
    Ok(Json(served.resource.read(id, filter).await?))
}

async fn create<R: Create>(
    State(served): State<Served<R>>,
    Path(parent): Path<R::Parent>,
    Json(request): Json<R::Request>,
) -> Result<(StatusCode, Json<R::Answer>)> {
    let written = served.resource.create(parent, request).await?;
    served.tell(written.events);
    Ok((R::CREATED, Json(written.answer)))
}

async fn add<R: Add>(
    State(served): State<Served<R>>,
    Path(parent): Path<R::Parent>,
    Json(request): Json<R::Request>,
) -> Result<StatusCode> {
    served.tell(served.resource.add(parent, request).await?);
    Ok(R::ADDED)
}

async fn update<R: Update>(
    State(served): State<Served<R>>,
    Path(id): Path<R::Id>,
    Json(request): Json<R::Request>,
) -> Result<Json<R::Answer>> {
    let written = served.resource.update(id, request).await?;
    served.tell(written.events);
    Ok(Json(written.answer))
}

async fn change<R: Change>(
    State(served): State<Served<R>>,
    Path(id): Path<R::Id>,
    Json(request): Json<R::Request>,
) -> Result<StatusCode> {
    served.tell(served.resource.change(id, request).await?);
    Ok(R::CHANGED)
}

async fn amend<R: Amend>(
    State(served): State<Served<R>>,
    Path(id): Path<R::Id>,
    by: Caller,
    Json(request): Json<R::Request>,
) -> Result<StatusCode> {
    served.tell(served.resource.amend(id, request, by).await?);
    Ok(StatusCode::NO_CONTENT)
}

async fn delete<R: Delete>(
    State(served): State<Served<R>>,
    Path(id): Path<R::Id>,
) -> Result<StatusCode> {
    served.tell([served.resource.delete(id).await?]);
    Ok(StatusCode::NO_CONTENT)
}

async fn remove<R: Remove>(
    State(served): State<Served<R>>,
    Path(parent): Path<R::Parent>,
    Json(request): Json<R::Request>,
) -> Result<StatusCode> {
    served.tell([served.resource.remove(parent, request).await?]);
    Ok(StatusCode::NO_CONTENT)
}

async fn run<R: Run>(
    State(served): State<Served<R>>,
    Path(on): Path<R::Parent>,
    Query(filter): Query<R::Filter>,
) -> Result<Json<R::Answer>> {
    Ok(Json(served.resource.run(on, filter).await?))
}

async fn act<R: Act>(State(served): State<Served<R>>, Path(id): Path<R::Id>) -> Result<Response> {
    let written = served.resource.act(id).await?;
    served.tell(written.events);
    Ok(written.answer.into_response())
}

async fn sign<R: Sign>(
    State(served): State<Served<R>>,
    Path(parent): Path<R::Parent>,
    by: Caller,
    Json(request): Json<R::Request>,
) -> Result<(StatusCode, Json<R::Answer>)> {
    let written = served.resource.sign(parent, request, by).await?;
    served.tell(written.events);
    Ok((R::SIGNED, Json(written.answer)))
}

async fn draw<R: Draw>(
    State(served): State<Served<R>>,
    Path(from): Path<R::Parent>,
    Json(to): Json<R::Edge>,
) -> Result<StatusCode> {
    if let Some(edge) = served.resource.draw(from, to).await? {
        served.events.emit_graph(edge);
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn erase<R: Erase>(
    State(served): State<Served<R>>,
    Path(from): Path<R::Parent>,
    Query(to): Query<R::Edge>,
) -> Result<StatusCode> {
    if let Some(edge) = served.resource.erase(from, to).await? {
        served.events.emit_graph(edge);
    }
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    fn domain(name: &'static str, entity: &'static str, path: &str) -> Domain {
        let routes = Router::new().route(path, axum::routing::get(|| async { "here" }));
        Domain {
            name,
            entities: vec![Entity::new(entity, "things", routes)],
        }
    }

    #[test]
    fn an_entity_that_two_domains_declare_is_refused_by_name() {
        assert!(build(vec![domain("a", "thing", "/a"), domain("b", "other", "/b")]).is_ok());

        let refused = build(vec![domain("a", "thing", "/a"), domain("b", "thing", "/b")]);
        let why = refused.expect_err("the first domain would lose its routes");
        assert_eq!(why.to_string(), "2 entities declared, and 1 kept: thing");
    }
}
