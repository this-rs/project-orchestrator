//! The protocols: the states that a work goes through, how it goes from one to the next, and which of them a moment
//! asks for. Their runs are in `protocol_runs.rs`.
//!
//! - `GET/POST        /api/protocols`
//! - `POST            /api/protocols/{compose,simulate}`
//! - `GET             /api/protocols/{route,validate}`
//! - `GET/PUT/DELETE  /api/protocols/{protocol_id}`
//! - `GET/POST        /api/protocols/{protocol_id}/{states,transitions}`
//! - `DELETE          /api/protocols/{protocol_id}/states/{state_id}`
//! - `DELETE          /api/protocols/{protocol_id}/transitions/{transition_id}`
//! - `POST/DELETE     /api/protocols/{protocol_id}/link-skill`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::skills::{can_be_met, forget};
use super::{
    create, delete, in_a_project, list, read, said, serve, skills, update, within, workspace,
};
use super::{
    Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Served, Update, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::TaskStatus;
use crate::neo4j::GraphStore;
use crate::protocol::guard::parse_guard;
use crate::protocol::routing::{
    compute_affinity, phase_of, rank_protocols, ContextVector, DimensionScore, DimensionWeights,
    RelevanceVector, RouteResponse,
};
use crate::protocol::{
    validate_protocol_structure, Holds, Protocol, ProtocolState, ProtocolTransition,
    ProtocolViolation, ProtocolsWanted, StateType, TriggerConfig, ValidatableState,
    ValidatableTransition,
};
use crate::skills::{SkillNode, SkillStatus, SkillTrigger};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "protocols",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let protocols = Router::new()
        .route(
            "/api/protocols",
            get(list::<Protocols>).post(create::<Protocols>),
        )
        .route(
            "/api/protocols/{protocol_id}",
            get(read::<Protocols>)
                .put(update::<Protocols>)
                .delete(delete::<Protocols>),
        )
        .with_state(serve(state, Protocols(store())));
    let composed = Router::new()
        .route("/api/protocols/compose", post(create::<Composed>))
        .with_state(serve(state, Composed(store())));
    let states = Router::new()
        .route(
            "/api/protocols/{protocol_id}/states",
            get(list::<States>).post(create::<States>),
        )
        .route(
            "/api/protocols/{protocol_id}/states/{state_id}",
            axum::routing::delete(take_state),
        )
        .with_state(serve(state, States(store())));
    let transitions = Router::new()
        .route(
            "/api/protocols/{protocol_id}/transitions",
            get(list::<Transitions>).post(create::<Transitions>),
        )
        .route(
            "/api/protocols/{protocol_id}/transitions/{transition_id}",
            axum::routing::delete(delete::<Transitions>),
        )
        .with_state(serve(state, Transitions(store())));
    let skill = Router::new()
        .route(
            "/api/protocols/{protocol_id}/link-skill",
            post(create::<ItsSkill>).delete(delete::<ItsSkill>),
        )
        .with_state(serve(state, ItsSkill(store())));
    let ranked = Router::new()
        .route("/api/protocols/route", get(list::<Ranked>))
        .route("/api/protocols/simulate", post(create::<Ranked>))
        .with_state(serve(state, Ranked(store())));
    let sound = Router::new()
        .route("/api/protocols/validate", get(list::<Sound>))
        .with_state(serve(state, Sound(store())));
    let routes = protocols
        .merge(composed)
        .merge(states)
        .merge(transitions)
        .merge(skill)
        .merge(ranked)
        .merge(sound);
    vec![Entity::new("protocol", "protocols", routes)]
}

/// The protocol that a request names.
pub(super) async fn named(store: &dyn GraphStore, id: Uuid) -> Result<Protocol> {
    let found = store.get_protocol(id).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Protocol {id} not found")))
}

/// What is told of one, to those who follow its project; to everyone when it has none.
fn event(protocol: &Protocol, action: CrudAction) -> CrudEvent {
    let id = protocol.id.to_string();
    CrudEvent::new(EntityType::Protocol, action, id).in_project(protocol.project_id)
}

/// A state, or a way from one to another, that a protocol gets or loses.
fn part(protocol: &Protocol, action: CrudAction, id: Uuid) -> CrudEvent {
    event(protocol, action).with_related(EntityType::Protocol, id.to_string())
}

/// All those that a project has, and those that every project has; only these when none is told.
async fn every(store: &dyn GraphStore, project: Option<Uuid>) -> Result<Vec<Protocol>> {
    const PAGE: usize = 500;
    let mut protocols = Vec::new();
    loop {
        let page = store.list_protocols(project, None, PAGE, protocols.len());
        let (page, total) = page.await?;
        let last = page.is_empty();
        protocols.extend(page);
        if last || protocols.len() >= total {
            return Ok(protocols);
        }
    }
}

// ============================================================================
// What they are
// ============================================================================

const MAX_NAME_LEN: usize = 200;
const MAX_DESCRIPTION_LEN: usize = 5000;
const MAX_TRIGGER_LEN: usize = 500;

/// What a request says of a protocol: each part when it is told.
fn check(
    name: Option<&str>,
    description: Option<&str>,
    trigger: Option<&TriggerConfig>,
) -> Result<()> {
    if let Some(name) = name {
        said("name", name)?;
        within("name", name, MAX_NAME_LEN)?;
    }
    if let Some(description) = description {
        within("description", description, MAX_DESCRIPTION_LEN)?;
    }
    match trigger {
        Some(trigger) => trigger.validate().map_err(AppError::BadRequest),
        None => Ok(()),
    }
}

/// What a request says by its name: one that is not known is refused.
fn known<T: std::str::FromStr>(told: Option<&str>) -> Result<Option<T>>
where
    T::Err: std::fmt::Display,
{
    let known = told.map(str::parse).transpose();
    known.map_err(|unknown: T::Err| AppError::BadRequest(unknown.to_string()))
}

/// A protocol goes by its name in its project: another cannot take it.
async fn free(store: &dyn GraphStore, name: &str, project: Uuid) -> Result<()> {
    match store
        .get_protocol_by_name_and_project(name, project)
        .await?
    {
        None => Ok(()),
        Some(id) => Err(AppError::Conflict(format!(
            "Protocol '{name}' already exists in this project (id: {id})"
        ))),
    }
}

/// A state, as a request says it
#[derive(Deserialize)]
struct StateBody {
    name: String,
    description: Option<String>,
    /// `start`, `intermediate` when nothing is told, `terminal` or `generator`
    state_type: Option<String>,
    action: Option<String>,
    /// The protocol that runs while this state lasts
    sub_protocol_id: Option<Uuid>,
    /// What an agent is given to read there
    prompt_fragment: Option<String>,
    /// The MCP tools that it has there: all of them when nothing is told
    available_tools: Option<Vec<String>>,
    /// What it must not do there
    forbidden_actions: Option<Vec<String>>,
}

impl StateBody {
    async fn read(self, store: &dyn GraphStore, protocol: Uuid) -> Result<ProtocolState> {
        said("state name", &self.name)?;
        let state_type = known(self.state_type.as_deref())?.unwrap_or_default();
        if let Some(inner) = self.sub_protocol_id {
            named(store, inner).await?;
        }
        Ok(ProtocolState {
            description: self.description.unwrap_or_default(),
            action: self.action,
            state_type,
            sub_protocol_id: self.sub_protocol_id,
            prompt_fragment: self.prompt_fragment,
            available_tools: self.available_tools,
            forbidden_actions: self.forbidden_actions,
            ..ProtocolState::new(protocol, self.name)
        })
    }
}

/// How a protocol goes from a state to another, as a request says it when it makes both: by their names
#[derive(Deserialize)]
struct TransitionBody {
    from_state: String,
    to_state: String,
    #[serde(flatten)]
    when: When,
}

/// What makes it go
#[derive(Deserialize)]
struct When {
    trigger: String,
    /// What it is for, in words
    guard: Option<String>,
    /// What has to hold (`protocol::guard::Guard`)
    #[serde(default)]
    guard_expr: Option<Value>,
}

impl When {
    fn goes(self, from: &ProtocolState, to: &ProtocolState) -> Result<ProtocolTransition> {
        said("trigger", &self.trigger)?;
        within("trigger", &self.trigger, MAX_TRIGGER_LEN)?;
        let refused = |why: String| Err(AppError::BadRequest(why));
        if from.state_type == StateType::Terminal {
            let name = &from.name;
            return refused(format!(
                "Cannot add transition from terminal state '{name}'"
            ));
        }
        if to.state_type == StateType::Start {
            let name = &to.name;
            return refused(format!("Cannot add transition to start state '{name}'"));
        }
        let guard = self.guard_expr.filter(|guard| !guard.is_null());
        let guard = guard.as_ref().map(parse_guard).transpose();
        Ok(ProtocolTransition {
            guard: self.guard,
            guard_expr: guard.map_err(AppError::BadRequest)?,
            ..ProtocolTransition::new(from.protocol_id, from.id, to.id, self.trigger)
        })
    }
}

/// A protocol, its states, and how it goes from one to the next.
#[derive(Serialize)]
struct Whole {
    #[serde(flatten)]
    protocol: Protocol,
    states: Vec<ProtocolState>,
    transitions: Vec<ProtocolTransition>,
}

impl Whole {
    /// All of it is read before any of it is written: what is refused leaves nothing behind.
    async fn read(
        store: &dyn GraphStore,
        mut protocol: Protocol,
        states: Vec<StateBody>,
        transitions: Vec<TransitionBody>,
    ) -> Result<Self> {
        let refused = |why: String| Err(AppError::BadRequest(why));
        let mut read: Vec<ProtocolState> = Vec::with_capacity(states.len());
        for state in states {
            if read.iter().any(|s| s.name == state.name) {
                return refused("duplicate state names found".into());
            }
            read.push(state.read(store, protocol.id).await?);
        }
        let mut ways = Vec::with_capacity(transitions.len());
        for transition in transitions {
            let named = |name: &str| read.iter().find(|state| state.name == name);
            let (from, to) = (&transition.from_state, &transition.to_state);
            let Some(from) = named(from) else {
                return refused(format!(
                    "transition from_state '{from}' not found in states"
                ));
            };
            let Some(to) = named(to) else {
                return refused(format!("transition to_state '{to}' not found in states"));
            };
            ways.push(transition.when.goes(from, to)?);
        }
        let of_type = |kind: StateType| read.iter().filter(move |s| s.state_type == kind);
        if let Some(entry) = of_type(StateType::Start).next().or(read.first()) {
            protocol.entry_state = entry.id;
        }
        protocol.terminal_states = of_type(StateType::Terminal).map(|s| s.id).collect();
        Ok(Self {
            protocol,
            states: read,
            transitions: ways,
        })
    }

    /// Itself first: what it is made of is drawn from it.
    async fn write(&self, store: &dyn GraphStore) -> Result<()> {
        store.upsert_protocol(&self.protocol).await?;
        for state in &self.states {
            store.upsert_protocol_state(state).await?;
        }
        for transition in &self.transitions {
            store.upsert_protocol_transition(transition).await?;
        }
        Ok(())
    }
}

struct Protocols(Arc<dyn GraphStore>);

impl Resource for Protocols {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing the protocols of a project, or of all the projects of a workspace: those that are of none
/// come with them
#[derive(Deserialize)]
struct ProtocolsListQuery {
    #[serde(flatten)]
    page: PaginationParams,
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    /// `system` or `business`
    category: Option<String>,
    /// `itself`: only those that start without being asked to
    starts: Option<String>,
    /// In the name or in the description
    search: Option<String>,
    /// `holds`: with what each is made of, and how it went last
    with: Option<String>,
}

/// A protocol in a list.
#[derive(Serialize)]
struct Listed {
    #[serde(flatten)]
    protocol: Protocol,
    #[serde(skip_serializing_if = "Option::is_none")]
    holds: Option<Holds>,
}

impl List for Protocols {
    type Filter = ProtocolsListQuery;
    type Answer = PaginatedResponse<Listed>;

    async fn list(&self, _: (), asked: ProtocolsListQuery) -> Result<PaginatedResponse<Listed>> {
        let page = &asked.page;
        page.validate().map_err(AppError::BadRequest)?;
        let category = known(asked.category.as_deref())?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let store = &*self.0;
        let projects = match (asked.project_id, &asked.workspace_slug) {
            (Some(project), _) => vec![project],
            (None, Some(slug)) => {
                let workspace = workspace(store, slug).await?;
                let projects = store.list_workspace_projects(workspace.id).await?;
                projects.into_iter().map(|project| project.id).collect()
            }
            (None, None) => {
                let why = "project_id or workspace_slug is required";
                return Err(AppError::BadRequest(why.into()));
            }
        };
        let wanted = ProtocolsWanted {
            projects: &projects,
            category,
            by_itself: asked.starts.as_deref() == Some("itself"),
            words: asked.search.as_deref().unwrap_or_default().trim(),
        };
        let (protocols, total) = store.list_protocols_among(&wanted, limit, offset).await?;
        let mut held = match asked.with.as_deref() {
            Some("holds") => {
                let ids: Vec<Uuid> = protocols.iter().map(|protocol| protocol.id).collect();
                store.what_protocols_hold(&ids).await?
            }
            _ => HashMap::new(),
        };
        let listed = protocols.into_iter().map(|protocol| Listed {
            holds: held.remove(&protocol.id),
            protocol,
        });
        let listed = listed.collect();
        Ok(PaginatedResponse::new(listed, total, limit, offset))
    }
}

/// Request to create a protocol
#[derive(Deserialize)]
struct CreateProtocolBody {
    project_id: Uuid,
    name: String,
    description: Option<String>,
    skill_id: Option<Uuid>,
    protocol_category: Option<String>,
    /// `manual` when nothing is told, `event`, `scheduled` or `auto`
    trigger_mode: Option<String>,
    trigger_config: Option<TriggerConfig>,
    /// The moments that it is for
    relevance_vector: Option<RelevanceVector>,
    #[serde(default)]
    states: Option<Vec<StateBody>>,
    #[serde(default)]
    transitions: Option<Vec<TransitionBody>>,
}

impl Create for Protocols {
    type Request = CreateProtocolBody;
    type Answer = Whole;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: CreateProtocolBody) -> Result<Written<Whole>> {
        let store = &*self.0;
        let project = req.project_id;
        let trigger = req.trigger_config.as_ref();
        check(Some(&req.name), req.description.as_deref(), trigger)?;
        let category = known(req.protocol_category.as_deref())?.unwrap_or_default();
        let mode = known(req.trigger_mode.as_deref())?.unwrap_or_default();
        in_a_project(store, Some(project)).await?;
        free(store, &req.name, project).await?;
        if let Some(skill) = req.skill_id {
            skills::named(store, skill).await?;
        }
        // It has no entry until it has a state: nothing goes by this one.
        let nowhere = Uuid::new_v4();
        let protocol = Protocol {
            description: req.description.unwrap_or_default(),
            skill_id: req.skill_id,
            protocol_category: category,
            trigger_mode: mode,
            trigger_config: req.trigger_config,
            relevance_vector: req.relevance_vector,
            ..Protocol::new(Some(project), req.name, nowhere)
        };
        let (states, ways) = (req.states, req.transitions);
        let (states, ways) = (states.unwrap_or_default(), ways.unwrap_or_default());
        let whole = Whole::read(store, protocol, states, ways).await?;
        whole.write(store).await?;

        let protocol = &whole.protocol;
        let created = event(protocol, CrudAction::Created).with_payload(json!({
            "name": protocol.name,
            "project_id": project,
            "category": protocol.protocol_category.to_string(),
            "states_count": whole.states.len(),
            "transitions_count": whole.transitions.len(),
        }));
        Ok(Written {
            events: vec![created],
            answer: whole,
        })
    }
}

impl Read for Protocols {
    type Filter = NoFilter;
    type Answer = Whole;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<Whole> {
        Ok(Whole {
            protocol: named(&*self.0, id).await?,
            states: self.0.get_protocol_states(id).await?,
            transitions: self.0.get_protocol_transitions(id).await?,
        })
    }
}

/// Request to change a protocol: what is told changes, the rest stays
#[derive(Deserialize)]
struct UpdateProtocolBody {
    name: Option<String>,
    description: Option<String>,
    protocol_category: Option<String>,
    trigger_mode: Option<String>,
    trigger_config: Option<TriggerConfig>,
    relevance_vector: Option<RelevanceVector>,
    /// Absent: it stays where it is. `null`: it is of every project. Otherwise, the one that it goes to.
    #[serde(default, deserialize_with = "crate::api::double_option")]
    project_id: Option<Option<Uuid>>,
}

impl Update for Protocols {
    type Request = UpdateProtocolBody;
    type Answer = Protocol;

    async fn update(&self, id: Uuid, req: UpdateProtocolBody) -> Result<Written<Protocol>> {
        let store = &*self.0;
        let before = named(store, id).await?;
        let (name, trigger) = (req.name.as_deref(), req.trigger_config.as_ref());
        check(name, req.description.as_deref(), trigger)?;
        let category = known(req.protocol_category.as_deref())?;
        let mode = known(req.trigger_mode.as_deref())?;
        let project = req.project_id.unwrap_or(before.project_id);
        let moved = project != before.project_id;
        if moved {
            in_a_project(store, project).await?;
        }
        let renamed = name.is_some_and(|name| name != before.name);
        if let Some(project) = project.filter(|_| moved || renamed) {
            free(store, name.unwrap_or(&before.name), project).await?;
        }
        let now = Protocol {
            name: req.name.unwrap_or(before.name),
            description: req.description.unwrap_or(before.description),
            protocol_category: category.unwrap_or(before.protocol_category),
            trigger_mode: mode.unwrap_or(before.trigger_mode),
            trigger_config: req.trigger_config.or(before.trigger_config),
            relevance_vector: req.relevance_vector.or(before.relevance_vector),
            updated_at: chrono::Utc::now(),
            ..before
        };
        store.upsert_protocol(&now).await?;
        if moved {
            store.rescope_protocol(id, project).await?;
        }
        let now = Protocol {
            project_id: project,
            ..now
        };

        let says = json!({"name": now.name, "project_id": project});
        let mut event = event(&now, CrudAction::Updated).with_payload(says);
        if moved {
            // To everyone: those who follow the project that it leaves have to hear of it as well.
            event = event.in_project(None);
        }
        Ok(Written {
            events: vec![event],
            answer: now,
        })
    }
}

impl Delete for Protocols {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        let protocol = named(&*self.0, id).await?;
        self.0.delete_protocol(id).await?;
        Ok(event(&protocol, CrudAction::Deleted))
    }
}

// ============================================================================
// What each is made of
// ============================================================================

struct States(Arc<dyn GraphStore>);

impl Resource for States {
    /// A protocol.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for States {
    type Filter = NoFilter;
    type Answer = Vec<ProtocolState>;

    async fn list(&self, protocol: Uuid, _: NoFilter) -> Result<Vec<ProtocolState>> {
        named(&*self.0, protocol).await?;
        Ok(self.0.get_protocol_states(protocol).await?)
    }
}

impl Create for States {
    type Request = StateBody;
    type Answer = ProtocolState;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, protocol: Uuid, req: StateBody) -> Result<Written<ProtocolState>> {
        let store = &*self.0;
        let mut protocol = named(store, protocol).await?;
        let state = req.read(store, protocol.id).await?;
        store.upsert_protocol_state(&state).await?;
        let of_it = match state.state_type {
            StateType::Start => {
                protocol.entry_state = state.id;
                true
            }
            StateType::Terminal => {
                protocol.terminal_states.push(state.id);
                true
            }
            _ => false,
        };
        if of_it {
            store.upsert_protocol(&protocol).await?;
        }
        Ok(Written {
            events: vec![part(&protocol, CrudAction::Linked, state.id)],
            answer: state,
        })
    }
}

/// `DELETE` of a state, with the ways that came to it and went from it: a run could not take them. A protocol that began
/// or ended there does so elsewhere, when it has another state for that.
async fn take_state(
    State(served): State<Served<States>>,
    Path((protocol, id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode> {
    let store = &*served.resource.0;
    let lost = || AppError::NotFound(format!("ProtocolState {id} not found"));
    let mut protocol = named(store, protocol).await?;
    let mut states = store.get_protocol_states(protocol.id).await?;
    if !states.iter().any(|state| state.id == id) || !store.delete_protocol_state(id).await? {
        return Err(lost());
    }
    states.retain(|state| state.id != id);
    let mut events = vec![part(&protocol, CrudAction::Unlinked, id)];
    for way in store.get_protocol_transitions(protocol.id).await? {
        if [way.from_state, way.to_state].contains(&id) {
            store.delete_protocol_transition(way.id).await?;
            events.push(part(&protocol, CrudAction::Unlinked, way.id));
        }
    }
    let start = states.iter().find(|s| s.state_type == StateType::Start);
    let begins_here = protocol.entry_state == id;
    let ends_here = protocol.terminal_states.contains(&id);
    if let (true, Some(start)) = (begins_here, start) {
        protocol.entry_state = start.id;
    }
    protocol.terminal_states.retain(|end| *end != id);
    if begins_here || ends_here {
        store.upsert_protocol(&protocol).await?;
    }
    served.tell(events);
    Ok(StatusCode::NO_CONTENT)
}

struct Transitions(Arc<dyn GraphStore>);

impl Resource for Transitions {
    /// A protocol.
    type Parent = Uuid;
    /// A protocol, and a transition.
    type Id = (Uuid, Uuid);
}

impl List for Transitions {
    type Filter = NoFilter;
    type Answer = Vec<ProtocolTransition>;

    async fn list(&self, protocol: Uuid, _: NoFilter) -> Result<Vec<ProtocolTransition>> {
        named(&*self.0, protocol).await?;
        Ok(self.0.get_protocol_transitions(protocol).await?)
    }
}

/// Request to say how a protocol goes from a state to another
#[derive(Deserialize)]
struct AddTransitionBody {
    from_state: Uuid,
    to_state: Uuid,
    #[serde(flatten)]
    when: When,
}

impl Create for Transitions {
    type Request = AddTransitionBody;
    type Answer = ProtocolTransition;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(
        &self,
        protocol: Uuid,
        req: AddTransitionBody,
    ) -> Result<Written<ProtocolTransition>> {
        let protocol = named(&*self.0, protocol).await?;
        let states = self.0.get_protocol_states(protocol.id).await?;
        let its = |what: &str, id: Uuid| {
            let why = || AppError::BadRequest(format!("{what} {id} not found in protocol"));
            states.iter().find(|state| state.id == id).ok_or_else(why)
        };
        let (from, to) = (
            its("from_state", req.from_state)?,
            its("to_state", req.to_state)?,
        );
        let way = req.when.goes(from, to)?;
        self.0.upsert_protocol_transition(&way).await?;
        Ok(Written {
            events: vec![part(&protocol, CrudAction::Linked, way.id)],
            answer: way,
        })
    }
}

impl Delete for Transitions {
    async fn delete(&self, (protocol, id): (Uuid, Uuid)) -> Result<CrudEvent> {
        let protocol = named(&*self.0, protocol).await?;
        let its = self.0.get_protocol_transitions(protocol.id).await?;
        let is_there = its.iter().any(|way| way.id == id);
        if !is_there || !self.0.delete_protocol_transition(id).await? {
            let lost = format!("ProtocolTransition {id} not found");
            return Err(AppError::NotFound(lost));
        }
        Ok(part(&protocol, CrudAction::Unlinked, id))
    }
}

/// The skill whose protocol it is.
struct ItsSkill(Arc<dyn GraphStore>);

impl Resource for ItsSkill {
    /// A protocol.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to give a protocol to a skill
#[derive(Deserialize)]
struct LinkToSkillBody {
    skill_id: Uuid,
}

impl Create for ItsSkill {
    type Request = LinkToSkillBody;
    type Answer = Protocol;

    async fn create(&self, protocol: Uuid, req: LinkToSkillBody) -> Result<Written<Protocol>> {
        let skill = req.skill_id;
        let before = named(&*self.0, protocol).await?;
        skills::named(&*self.0, skill).await?;
        let now = Protocol {
            skill_id: Some(skill),
            updated_at: chrono::Utc::now(),
            ..before
        };
        self.0.upsert_protocol(&now).await?;
        let linked = event(&now, CrudAction::Linked);
        Ok(Written {
            events: vec![linked.with_related(EntityType::Skill, skill.to_string())],
            answer: now,
        })
    }
}

impl Delete for ItsSkill {
    async fn delete(&self, protocol: Uuid) -> Result<CrudEvent> {
        let before = named(&*self.0, protocol).await?;
        let Some(skill) = before.skill_id else {
            let why = format!("Protocol {protocol} is not linked to any Skill");
            return Err(AppError::NotFound(why));
        };
        let now = Protocol {
            skill_id: None,
            updated_at: chrono::Utc::now(),
            ..before
        };
        self.0.upsert_protocol(&now).await?;
        let unlinked = event(&now, CrudAction::Unlinked);
        Ok(unlinked.with_related(EntityType::Skill, skill.to_string()))
    }
}

// ============================================================================
// Made at once, with a skill of its own
// ============================================================================

struct Composed(Arc<dyn GraphStore>);

impl Resource for Composed {
    type Parent = ();
    type Id = Uuid;
}

/// Request to make a protocol with all that it is made of, and the skill that knows the notes it needs
#[derive(Deserialize)]
struct ComposeProtocolBody {
    project_id: Uuid,
    name: String,
    description: Option<String>,
    category: Option<String>,
    #[serde(default)]
    notes: Vec<NoteStateBinding>,
    states: Vec<StateBody>,
    transitions: Vec<TransitionBody>,
    relevance_vector: Option<RelevanceVector>,
    /// What makes the skill come up
    triggers: Option<Vec<SkillTrigger>>,
}

/// A note, and the state that it is for
#[derive(Deserialize)]
struct NoteStateBinding {
    note_id: Uuid,
    state_name: String,
}

#[derive(Serialize)]
struct ComposedProtocol {
    protocol_id: Uuid,
    skill_id: Uuid,
    states_created: usize,
    transitions_created: usize,
    notes_linked: usize,
}

impl Create for Composed {
    type Request = ComposeProtocolBody;
    type Answer = ComposedProtocol;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: ComposeProtocolBody) -> Result<Written<ComposedProtocol>> {
        let refused = |why: String| Err(AppError::BadRequest(why));
        let store = &*self.0;
        let project = req.project_id;
        check(Some(&req.name), req.description.as_deref(), None)?;
        if req.states.is_empty() {
            return refused("at least one state is required".into());
        }
        let category = known(req.category.as_deref())?.unwrap_or_default();
        let triggers = req.triggers.unwrap_or_default();
        for (i, trigger) in triggers.iter().enumerate() {
            can_be_met(trigger)
                .map_err(|why| AppError::BadRequest(format!("triggers[{i}]: {why}")))?;
        }
        let skill = SkillNode {
            description: match &req.description {
                Some(description) => description.clone(),
                None => format!("Auto-generated skill for protocol '{}'", req.name),
            },
            status: SkillStatus::Active,
            trigger_patterns: triggers,
            energy: 0.8,
            cohesion: 0.7,
            ..SkillNode::new(Some(project), format!("Skill: {}", req.name))
        };
        let protocol = Protocol {
            description: req.description.unwrap_or_default(),
            skill_id: Some(skill.id),
            protocol_category: category,
            relevance_vector: req.relevance_vector,
            ..Protocol::new(Some(project), req.name, Uuid::new_v4())
        };
        let whole = Whole::read(store, protocol, req.states, req.transitions).await?;
        if let Some(fault) = faults(&whole.states, &whole.transitions).first() {
            return refused(fault.to_string());
        }
        for bound in &req.notes {
            let name = &bound.state_name;
            if !whole.states.iter().any(|state| state.name == *name) {
                return refused(format!(
                    "note binding state_name '{name}' not found in states"
                ));
            }
            let id = bound.note_id;
            if store.get_note(id).await?.is_none() {
                return Err(AppError::NotFound(format!("Note {id} not found")));
            }
        }
        in_a_project(store, Some(project)).await?;
        free(store, &whole.protocol.name, project).await?;

        store.create_skill(&skill).await?;
        whole.write(store).await?;
        for bound in &req.notes {
            let member = store.add_skill_member(skill.id, "note", bound.note_id);
            member.await?;
        }
        forget(Some(project)).await;

        let made = ComposedProtocol {
            protocol_id: whole.protocol.id,
            skill_id: skill.id,
            states_created: whole.states.len(),
            transitions_created: whole.transitions.len(),
            notes_linked: req.notes.len(),
        };
        let created = event(&whole.protocol, CrudAction::Created).with_payload(json!({
            "name": whole.protocol.name,
            "project_id": project,
            "skill_id": skill.id,
            "states_created": made.states_created,
            "transitions_created": made.transitions_created,
            "notes_linked": made.notes_linked,
            "composed": true,
        }));
        Ok(Written {
            events: vec![skills::told(&skill, CrudAction::Created), created],
            answer: made,
        })
    }
}

/// What a run would stumble on: two ways for one trigger, no end, a state that nothing leads to.
fn faults(states: &[ProtocolState], transitions: &[ProtocolTransition]) -> Vec<ProtocolViolation> {
    let called = |id: Uuid| {
        let state = states.iter().find(|state| state.id == id);
        state.map_or("?", |state| state.name.as_str())
    };
    let seen: Vec<ValidatableState> = states
        .iter()
        .map(|state| ValidatableState {
            name: &state.name,
            state_type: state.state_type,
        })
        .collect();
    let ways: Vec<ValidatableTransition> = transitions
        .iter()
        .map(|way| ValidatableTransition {
            from_state: called(way.from_state),
            to_state: called(way.to_state),
            trigger: &way.trigger,
        })
        .collect();
    validate_protocol_structure(&seen, &ways)
}

/// Whether those that are there can be run to their end.
struct Sound(Arc<dyn GraphStore>);

impl Resource for Sound {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for checking the protocols
#[derive(Deserialize)]
struct ValidateProtocolsQuery {
    /// None: those of all the projects
    project_id: Option<Uuid>,
}

#[derive(Serialize)]
struct ProtocolFaults {
    protocol_id: Uuid,
    protocol_name: String,
    project_id: Option<Uuid>,
    violations: Vec<ProtocolViolation>,
}

#[derive(Serialize)]
struct Soundness {
    total_validated: usize,
    invalid_count: usize,
    valid_count: usize,
    invalid_protocols: Vec<ProtocolFaults>,
}

impl List for Sound {
    type Filter = ValidateProtocolsQuery;
    type Answer = Soundness;

    async fn list(&self, _: (), of: ValidateProtocolsQuery) -> Result<Soundness> {
        let store = &*self.0;
        let mut protocols = every(store, of.project_id).await?;
        if of.project_id.is_none() {
            for project in store.list_projects().await? {
                protocols.extend(every(store, Some(project.id)).await?);
            }
        }
        // One of every project comes with those of each.
        let mut seen = HashSet::new();
        protocols.retain(|protocol| seen.insert(protocol.id));

        let mut invalid_protocols = Vec::new();
        for protocol in &protocols {
            let states = store.get_protocol_states(protocol.id).await?;
            let transitions = store.get_protocol_transitions(protocol.id).await?;
            let violations = faults(&states, &transitions);
            if !violations.is_empty() {
                invalid_protocols.push(ProtocolFaults {
                    protocol_id: protocol.id,
                    protocol_name: protocol.name.clone(),
                    project_id: protocol.project_id,
                    violations,
                });
            }
        }
        let (total_validated, invalid_count) = (protocols.len(), invalid_protocols.len());
        Ok(Soundness {
            total_validated,
            invalid_count,
            valid_count: total_validated - invalid_count,
            invalid_protocols,
        })
    }
}

// ============================================================================
// Which of them a moment asks for
// ============================================================================

struct Ranked(Arc<dyn GraphStore>);

impl Resource for Ranked {
    type Parent = ();
    type Id = Uuid;
}

/// The moment that a plan is at.
async fn in_plan(store: &dyn GraphStore, id: Uuid) -> Result<ContextVector> {
    let plan = store.get_plan(id).await?;
    let plan = plan.ok_or_else(|| AppError::NotFound(format!("Plan {id} not found")))?;
    let (tasks, waits) = store.get_plan_dependency_graph(id).await?;
    let files: HashSet<&String> = tasks.iter().flat_map(|t| &t.affected_files).collect();
    let done = tasks.iter().filter(|t| t.status == TaskStatus::Completed);
    let done = match tasks.len() {
        0 => 0.0,
        count => done.count() as f64 / count as f64,
    };
    let status = json!(plan.status);
    Ok(ContextVector::from_plan_context(
        status.as_str().unwrap_or_default(),
        tasks.len(),
        waits.len(),
        files.len(),
        done,
    ))
}

/// Query parameters for ranking the protocols of a project. What is told goes before what is read in the plan.
#[derive(Deserialize)]
struct RouteProtocolsQuery {
    project_id: Uuid,
    plan_id: Option<Uuid>,
    /// `warmup`, `planning`, `execution`, `review` or `closure`
    phase: Option<String>,
    /// From 0 to 1, as those that follow
    domain: Option<f64>,
    resource: Option<f64>,
    structure: Option<f64>,
    lifecycle: Option<f64>,
}

impl List for Ranked {
    type Filter = RouteProtocolsQuery;
    type Answer = RouteResponse;

    async fn list(&self, _: (), asked: RouteProtocolsQuery) -> Result<RouteResponse> {
        let protocols = every(&*self.0, Some(asked.project_id)).await?;
        let mut moment = match asked.plan_id {
            Some(plan) => in_plan(&*self.0, plan).await?,
            None => ContextVector::default(),
        };
        if let Some(phase) = asked.phase.as_deref().and_then(phase_of) {
            moment.phase = phase;
        }
        for (told, read) in [
            (asked.domain, &mut moment.domain),
            (asked.resource, &mut moment.resource),
            (asked.structure, &mut moment.structure),
            (asked.lifecycle, &mut moment.lifecycle),
        ] {
            if let Some(told) = told {
                *read = told.clamp(0.0, 1.0);
            }
        }
        let weights = DimensionWeights::default();
        Ok(rank_protocols(&moment, &protocols, &weights))
    }
}

/// Request to know how much a moment asks for a protocol
#[derive(Deserialize)]
struct SimulateActivationBody {
    protocol_id: Uuid,
    /// What is told goes before what is read in the plan.
    context: Option<ContextVector>,
    plan_id: Option<Uuid>,
}

#[derive(Serialize)]
struct Simulated {
    score: f64,
    dimensions: Vec<DimensionScore>,
    would_activate: bool,
    explanation: String,
    context_used: ContextVector,
}

impl Create for Ranked {
    type Request = SimulateActivationBody;
    type Answer = Simulated;

    async fn create(&self, _: (), asked: SimulateActivationBody) -> Result<Written<Simulated>> {
        /// From this score on, a protocol is for the moment.
        const ACTIVATES: f64 = 0.6;
        let protocol = named(&*self.0, asked.protocol_id).await?;
        let context_used = match (asked.context, asked.plan_id) {
            (Some(told), _) => told,
            (None, Some(plan)) => in_plan(&*self.0, plan).await?,
            (None, None) => ContextVector::default(),
        };
        let relevance = protocol.relevance_vector.unwrap_or_default();
        let weights = DimensionWeights::default();
        let affinity = compute_affinity(&context_used, &relevance, &weights);
        Ok(Written::quietly(Simulated {
            score: affinity.score,
            dimensions: affinity.dimensions,
            would_activate: affinity.score >= ACTIVATES,
            explanation: affinity.explanation,
            context_used,
        }))
    }
}
