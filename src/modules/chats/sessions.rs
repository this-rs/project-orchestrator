//! The conversations that there are: their list, one of them and those that it opened, what they cost, and what each is
//! about.

use std::collections::{HashMap, HashSet};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::Json;
use chrono::{DateTime, Utc};
use po_contract::conversations::{PlanWorked, TaskWorked, WorkSeen};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::told;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::chat::cost::{self, CostReport, SessionUsage};
use crate::chat::envelope::MAX_LIVE_CHILDREN;
use crate::chat::manager::{named_person, SessionNotActive};
use crate::chat::subagents::session_costs;
use crate::chat::tree::{annotate, NodeInfo};
use crate::chat::types::{
    ChatLinkedPlan, ChatLinkedRfc, ChatLinkedTask, ChatSession, MessageSearchResult,
    SessionActivity,
};
use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
use crate::graph::links::HandLink;
use crate::modules::code::{Answer, Server};
use crate::modules::{said, untie, Result};
use crate::neo4j::models::{
    ChatSessionNode, DiscussedEntity, LinkedSessionInfo, PlanStatus, SessionInfo, SessionTreeNode,
    SessionWithLinks, StepNode, StepStatus, TaskStatus,
};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;

/// The conversation that a path names.
pub(in crate::modules) async fn session(
    store: &dyn GraphStore,
    id: Uuid,
) -> Result<ChatSessionNode> {
    let found = store.get_chat_session(id).await?;
    found.ok_or_else(|| unknown(id))
}

pub(super) fn unknown(id: Uuid) -> AppError {
    AppError::NotFound(format!("Session {id} not found"))
}

pub(super) fn tell(state: &OrchestratorState, action: CrudAction, id: Uuid, says: Option<Value>) {
    let event = CrudEvent::new(EntityType::ChatSession, action, id.to_string());
    state.event_bus.emit(match says {
        Some(says) => event.with_payload(says),
        None => event,
    });
}

/// A conversation as it is shown, without what it is linked to nor what it does now.
pub(super) fn view(it: ChatSessionNode) -> ChatSession {
    let read = |json: Option<String>| json.and_then(|json| serde_json::from_str(&json).ok());
    ChatSession {
        id: it.id.to_string(),
        cli_session_id: it.cli_session_id,
        project_slug: it.project_slug,
        workspace_slug: it.workspace_slug,
        cwd: it.cwd,
        title: it.title,
        model: it.model,
        created_at: it.created_at.to_rfc3339(),
        updated_at: it.updated_at.to_rfc3339(),
        message_count: it.message_count,
        total_cost_usd: it.total_cost_usd,
        children_cost_usd: None,
        aggregated_cost_usd: None,
        conversation_id: it.conversation_id,
        preview: it.preview,
        permission_mode: it.permission_mode,
        add_dirs: it.add_dirs,
        spawned_by: read(it.spawned_by),
        children: 0,
        linked_plans: Vec::new(),
        linked_tasks: Vec::new(),
        linked_rfcs: Vec::new(),
        activity: None,
        provider_id: it.provider_id,
        routing_mode: it.routing_mode,
        routing_pool: it
            .routing_pool
            .and_then(|pool| serde_json::from_str(&pool).ok()),
        effort: it.effort,
        effort_applied: it.effort_applied,
        capabilities: None,
        effective_capabilities: None,
        routed_by: it.routed_by,
        execution_place: it.execution_place,
        access: it.access,
        mirror_of: it.mirror_of,
        // As when it is opened: a blank owner, and the anonymous user of a server without authentication, are nobody.
        has_owner: named_person(it.owner).is_some(),
    }
}

fn linked(mut it: ChatSession, to: &LinkedSessionInfo) -> ChatSession {
    let plans = to.linked_plans.iter().map(|plan| ChatLinkedPlan {
        id: plan.id.to_string(),
        title: plan.title.clone(),
        source: plan.source.clone(),
    });
    let tasks = to.linked_tasks.iter().map(|task| ChatLinkedTask {
        id: task.id.to_string(),
        title: task.title.clone(),
        source: task.source.clone(),
    });
    let rfcs = to.linked_rfcs.iter().map(|rfc| ChatLinkedRfc {
        id: rfc.id.to_string(),
        title: rfc.title.clone(),
    });
    it.linked_plans = plans.collect();
    it.linked_tasks = tasks.collect();
    it.linked_rfcs = rfcs.collect();
    it
}

/// Says of each what it does now, in one look at the memory of the chat: the base does not know it, and a list that is
/// read from it alone showed every conversation as idle after a reload. One that does nothing says nothing.
pub(super) async fn at_work_now(state: &OrchestratorState, all: &mut [ChatSession]) {
    let Some(manager) = &state.chat_manager else {
        return;
    };
    let now = manager.live_session_snapshot().await;
    if now.live.is_empty() {
        return;
    }
    for it in all {
        let activity = it.id.parse().map(|id: Uuid| now.activity_for(id));
        it.activity = activity.ok().filter(|activity| !activity.is_quiet());
    }
}

/// [`view`], with what it does now.
pub(super) async fn shown(state: &OrchestratorState, it: ChatSessionNode) -> Json<ChatSession> {
    let mut it = [view(it)];
    at_work_now(state, &mut it).await;
    let [it] = it;
    Json(it)
}

// ============================================================================
// Those that there are
// ============================================================================

#[derive(Deserialize)]
pub(super) struct Asked {
    project_slug: Option<String>,
    workspace_slug: Option<String>,
    /// Those that a plan, or a task, is linked to, whoever opened them.
    plan_id: Option<Uuid>,
    task_id: Option<Uuid>,
    /// With those that a run or another conversation opened.
    #[serde(default)]
    include_detached: bool,
    #[serde(flatten)]
    pagination: PaginationParams,
}

pub(super) async fn list(
    State(state): Server,
    Query(asked): Query<Asked>,
) -> Answer<PaginatedResponse<ChatSession>> {
    asked.pagination.validate().map_err(AppError::BadRequest)?;
    let store = state.orchestrator.neo4j();
    let (limit, offset) = (asked.pagination.validated_limit(), asked.pagination.offset);
    let of_one = match (asked.plan_id, asked.task_id) {
        (Some(plan), _) => Some(store.get_sessions_for_plan(plan).await?),
        (None, Some(task)) => Some(store.get_sessions_for_task(task).await?),
        (None, None) => None,
    };
    let (page, total): (Vec<_>, _) = match of_one {
        Some(all) => {
            // One that the runner opened for a task, and that somebody linked too, is said once for each.
            let mut seen = HashSet::new();
            let all = all.into_iter().map(|it| it.session);
            let all: Vec<_> = all.filter(|it| seen.insert(it.id)).collect();
            let total = all.len();
            (all.into_iter().skip(offset).take(limit).collect(), total)
        }
        None => {
            let (project, workspace) = (&asked.project_slug, &asked.workspace_slug);
            let page = store.list_chat_sessions(
                project.as_deref(),
                workspace.as_deref(),
                limit,
                offset,
                asked.include_detached,
            );
            page.await?
        }
    };
    let ids: Vec<Uuid> = page.iter().map(|it| it.id).collect();
    let links = store.get_session_links_batch(&ids).await?;
    let children = store.count_session_children(&ids).await?;
    let nothing = LinkedSessionInfo::default();
    let page = page.into_iter().map(|it| {
        let id = it.id;
        let mut it = linked(view(it), links.get(&id).unwrap_or(&nothing));
        it.children = children.get(&id).copied().unwrap_or_default();
        it
    });
    let mut page: Vec<_> = page.collect();
    at_work_now(&state, &mut page).await;
    Ok(Json(PaginatedResponse::new(page, total, limit, offset)))
}

/// With what it costs, those that it opened included, and what its next turn can carry.
pub(super) async fn one(State(state): Server, Path(id): Path<Uuid>) -> Answer<ChatSession> {
    let store = state.orchestrator.neo4j();
    let node = session(store, id).await?;
    let (capabilities, images) = told(node.capabilities.as_deref());
    let costs = session_costs(store, &node).await;
    let links = store.get_session_links(id).await?;
    let mut it = linked(view(node), &links);
    it.capabilities = capabilities;
    it.children_cost_usd = Some(costs.children_usd);
    it.aggregated_cost_usd = Some(costs.aggregated_usd);
    if let Some(manager) = &state.chat_manager {
        it.effective_capabilities = manager.effective_capabilities(&it.id, images).await;
    }
    let mut it = [it];
    at_work_now(&state, &mut it).await;
    let [it] = it;
    Ok(Json(it))
}

#[derive(Deserialize)]
pub(super) struct Named {
    title: Option<String>,
}

pub(super) async fn rename(
    State(state): Server,
    Path(id): Path<Uuid>,
    Json(says): Json<Named>,
) -> Answer<ChatSession> {
    let store = state.orchestrator.neo4j();
    let renamed = store.update_chat_session(id, None, says.title, None, None, None, None);
    let it = renamed.await?.ok_or_else(|| unknown(id))?;
    let title = json!({"title": it.title});
    tell(&state, CrudAction::Updated, id, Some(title));
    Ok(shown(&state, it).await)
}

/// If it runs, it ends first, and what it keeps on the disk goes with it.
pub(super) async fn delete(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let deleted = match &state.chat_manager {
        Some(manager) => manager.delete_session(id).await?,
        None => state.orchestrator.neo4j().delete_chat_session(id).await?,
    };
    if !deleted {
        return Err(unknown(id));
    }
    tell(&state, CrudAction::Deleted, id, None);
    Ok(Json(json!({"deleted": true})))
}

/// It ends, and can be taken up again by a message: its turn is interrupted and its program stopped, and all that was
/// said stays. That is what one needs whose program died and that no turn will end (ZOMBIE-CLI).
pub(super) async fn close(State(state): Server, Path(id): Path<Uuid>) -> Answer<Value> {
    let Some(manager) = &state.chat_manager else {
        let nothing = json!({"closed": false, "reason": "no live chat manager"});
        return Ok(Json(nothing));
    };
    let named = id.to_string();
    match manager.close_session(&named).await {
        Ok(()) => tell(&state, CrudAction::Updated, id, None),
        // It is closed already, unless another server has it.
        Err(why) if why.is::<SessionNotActive>() => {
            session(state.orchestrator.neo4j(), id).await?;
            if manager.live_on_another_instance(&named).await {
                let why = format!("Session {id} is active on another instance");
                return Err(AppError::Conflict(why));
            }
        }
        Err(why) => return Err(why.into()),
    }
    Ok(Json(json!({"closed": true})))
}

/// Those that it opened.
pub(super) async fn children(
    State(state): Server,
    Path(id): Path<Uuid>,
) -> Answer<Vec<ChatSession>> {
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let children = store.get_session_children(id).await?;
    let mut children: Vec<_> = children.into_iter().map(view).collect();
    at_work_now(&state, &mut children).await;
    Ok(Json(children))
}

/// One of the tree: where it is, what runs it and what it cost, then what a list says of it.
#[derive(Serialize)]
pub(super) struct Branch {
    #[serde(flatten)]
    node: SessionTreeNode,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message_count: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    updated_at: Option<DateTime<Utc>>,
    /// What it does now. None: nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    activity: Option<SessionActivity>,
}

/// Those that it opened, those that they opened, and so on, each with the engine that runs it and what it cost.
pub(super) async fn tree(State(state): Server, Path(id): Path<Uuid>) -> Answer<Vec<Branch>> {
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let mut tree = store.get_session_tree(&id.to_string()).await?;
    let manager = state.chat_manager.as_ref();
    let now = match manager {
        Some(manager) => Some(manager.live_session_snapshot().await),
        None => None,
    };
    let (mut known, mut said) = (HashMap::new(), HashMap::new());
    for node in &tree {
        let Ok(id) = node.session_id.parse() else {
            continue;
        };
        let Some(it) = store.get_chat_session(id).await? else {
            continue;
        };
        let active = match manager {
            Some(manager) => manager.is_session_active(&node.session_id).await,
            None => false,
        };
        let activity = now.as_ref().map(|now| now.activity_for(id));
        let activity = activity.filter(|activity| !activity.is_quiet());
        said.insert(
            node.session_id.clone(),
            (it.title, it.message_count, it.updated_at, activity),
        );
        let info = NodeInfo {
            provider_id: it.provider_id,
            model: Some(it.model),
            cost_usd: it.total_cost_usd,
            status: active.then(|| "active".to_string()),
            routed_by: it.routed_by,
        };
        known.insert(node.session_id.clone(), info);
    }
    let most = manager.map_or(MAX_LIVE_CHILDREN, |manager| manager.max_live_children());
    annotate(&mut tree, &known, most);
    let branch = |node: SessionTreeNode| {
        let its = said.remove(&node.session_id);
        let (title, many, last, activity) = match its {
            Some((title, many, last, activity)) => (title, Some(many), Some(last), activity),
            None => (None, None, None, None),
        };
        Branch {
            node,
            title,
            message_count: many,
            updated_at: last,
            activity,
        }
    };
    Ok(Json(tree.into_iter().map(branch).collect()))
}

// ============================================================================
// What they cost
// ============================================================================

/// The tokens of a conversation, turn by turn: what it read, wrote and thought, what came from the cache, and how much
/// of it did. Each turn says so when it ends, whatever engine ran it.
pub(super) async fn usage(State(state): Server, Path(id): Path<Uuid>) -> Answer<SessionUsage> {
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let ends = store.get_turn_results(id).await?;
    let read = ends.iter().filter_map(|end| {
        let says: Value = serde_json::from_str(&end.data).ok()?;
        Some((end.seq, says))
    });
    let ends: Vec<_> = read.collect();
    let ends = ends.iter().map(|(rank, says)| (*rank, says));
    Ok(Json(cost::session_usage(ends)))
}

/// The two counters of a run (what was paid; what a subscription or a free engine would have cost), and how they split by
/// model, by provider and by kind of task (A21). A cost that is not known is counted apart, never as nothing.
pub(super) async fn cost_of_a_run(
    State(state): Server,
    Path(run): Path<Uuid>,
) -> Answer<CostReport> {
    let store = state.orchestrator.neo4j();
    let executions = store.get_agent_executions_for_run(run).await?;
    Ok(Json(cost::report(&executions)))
}

// ============================================================================
// What they are about
// ============================================================================

pub(super) async fn of_a_run(
    State(state): Server,
    Path(run): Path<Uuid>,
) -> Answer<Vec<SessionInfo>> {
    let store = state.orchestrator.neo4j();
    Ok(Json(store.get_run_sessions(run).await?))
}

pub(super) async fn of_a_plan(
    State(state): Server,
    Path(plan): Path<Uuid>,
) -> Answer<Vec<SessionWithLinks>> {
    let store = state.orchestrator.neo4j();
    Ok(Json(store.get_sessions_for_plan(plan).await?))
}

pub(super) async fn of_a_task(
    State(state): Server,
    Path(task): Path<Uuid>,
) -> Answer<Vec<SessionWithLinks>> {
    let store = state.orchestrator.neo4j();
    Ok(Json(store.get_sessions_for_task(task).await?))
}

#[derive(Deserialize)]
pub(super) struct Linked {
    /// `Plan` or `Task`.
    entity_type: String,
    entity_id: Uuid,
    #[serde(default = "by_hand")]
    source: String,
}

fn by_hand() -> String {
    "manual".to_string()
}

pub(super) async fn associate(
    State(state): Server,
    Path(id): Path<Uuid>,
    Json(to): Json<Linked>,
) -> Answer<Value> {
    associable(&to.entity_type, id, to.entity_id)?;
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let (kind, of) = (&to.entity_type, to.entity_id);
    if !store
        .create_associated_with(id, kind, of, &to.source)
        .await?
    {
        return Err(AppError::NotFound(format!("{kind} {of} not found")));
    }
    Ok(Json(json!({
        "created": true, "session_id": id, "entity_type": kind, "entity_id": of, "source": to.source,
    })))
}

/// The link between a conversation and a plan or a task.
fn associable(kind: &str, session: Uuid, of: Uuid) -> Result<HandLink> {
    match kind {
        "Plan" => Ok(HandLink::SessionPlan { session, plan: of }),
        "Task" => Ok(HandLink::SessionTask { session, task: of }),
        _ => {
            let why = format!("Invalid entity_type '{kind}', must be 'Plan' or 'Task'");
            Err(AppError::BadRequest(why))
        }
    }
}

/// Says that it is not about a plan or a task any more.
pub(super) async fn dissociate(
    State(state): Server,
    Path((id, kind, of)): Path<(Uuid, String, Uuid)>,
) -> Result<StatusCode> {
    let link = associable(&kind, id, of)?;
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    untie(store, link).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
pub(super) struct Discussed {
    entities: Vec<Entity>,
}

#[derive(Deserialize)]
struct Entity {
    /// `File`, `Function`, `Struct`, `Trait` or `Enum`.
    entity_type: String,
    /// The path of a file, the name of the others.
    entity_id: String,
}

/// Says which parts of the code it talks about.
pub(super) async fn discuss(
    State(state): Server,
    Path(id): Path<Uuid>,
    Json(says): Json<Discussed>,
) -> Answer<Value> {
    let named = |it: Entity| (it.entity_type, it.entity_id);
    let entities: Vec<_> = says.entities.into_iter().map(named).collect();
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let created = match entities.is_empty() {
        true => 0,
        false => store.add_discussed(id, &entities).await?,
    };
    Ok(Json(json!({ "created": created })))
}

#[derive(Deserialize)]
pub(super) struct InAProject {
    /// What is of this project only: a conversation may have named the code of another.
    project_id: Option<Uuid>,
}

pub(super) async fn discussed(
    State(state): Server,
    Path(id): Path<Uuid>,
    Query(asked): Query<InAProject>,
) -> Answer<Vec<DiscussedEntity>> {
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let entities = store.get_session_entities(id, asked.project_id).await?;
    Ok(Json(entities))
}

/// What it works on: the plans and the tasks that it is about and that are not over, the last ones that it was linked to.
pub(super) async fn work(State(state): Server, Path(id): Path<Uuid>) -> Answer<WorkSeen> {
    /// One that was linked to more than that is not read whole each time that somebody looks at it.
    const MOST: usize = 50;
    let store = state.orchestrator.neo4j();
    session(store, id).await?;
    let to = store.get_session_links(id).await?;
    // The same one is there once for each way that it is linked.
    let (mut seen, mut tasks) = (HashSet::new(), Vec::new());
    let last = to.linked_tasks.iter().rev().filter(|it| seen.insert(it.id));
    for linked in last.take(MOST) {
        let Some(task) = store.get_task(linked.id).await? else {
            continue;
        };
        if !matches!(task.status, TaskStatus::InProgress | TaskStatus::Blocked) {
            continue;
        }
        let mut steps = store.get_task_steps(task.id).await?;
        steps.sort_by_key(|step| step.order);
        let is_over =
            |it: &StepNode| matches!(it.status, StepStatus::Completed | StepStatus::Skipped);
        let now = steps.iter().find(|it| it.status == StepStatus::InProgress);
        let now = now.or_else(|| steps.iter().find(|it| !is_over(it)));
        tasks.push(TaskWorked {
            id: task.id,
            title: task.title.unwrap_or_else(|| linked.title.clone()),
            status: task.status,
            plan_id: store.get_plan_id_for_task(task.id).await?,
            done: steps.iter().filter(|it| is_over(it)).count(),
            steps: steps.len(),
            step: now.map(|it| it.description.clone()),
        });
    }
    // The plan of a task that is under way is said even when nobody linked it.
    let known: HashSet<Uuid> = tasks.iter().filter_map(|it| it.plan_id).collect();
    let linked = to.linked_plans.iter().rev().take(MOST).map(|it| it.id);
    let (mut seen, mut plans) = (HashSet::new(), Vec::new());
    for id in linked
        .chain(known.iter().copied())
        .filter(|it| seen.insert(*it))
    {
        let Some(plan) = store.get_plan(id).await? else {
            continue;
        };
        if plan.status == PlanStatus::InProgress || known.contains(&id) {
            plans.push(PlanWorked {
                id,
                title: plan.title,
                status: plan.status,
            });
        }
    }
    // As they were made.
    tasks.reverse();
    plans.reverse();
    Ok(Json(WorkSeen { plans, tasks }))
}

#[derive(Deserialize)]
pub(super) struct Searched {
    q: String,
    project_slug: Option<String>,
    /// Of conversations, 10 when it is not said.
    limit: Option<usize>,
}

/// What was said that looks like `q`, by conversation.
pub(super) async fn search(
    State(state): Server,
    Query(asked): Query<Searched>,
) -> Answer<Vec<MessageSearchResult>> {
    said("Search query 'q'", &asked.q)?;
    let project = asked.project_slug.as_deref();
    let found = state
        .chat()?
        .search_messages(&asked.q, asked.limit.unwrap_or(10), project);
    Ok(Json(found.await?))
}

/// What each conversation does now, by its id: one that is not there does nothing. A list reads it to be right again,
/// whatever events it missed: one that opened after a turn began, or that lost the word of its end, said wrong for ever.
/// A server without a chat has none, and says so the same way.
pub(super) async fn at_work(State(state): Server) -> Answer<Value> {
    let mut sessions = HashMap::new();
    if let Some(manager) = &state.chat_manager {
        sessions = manager.session_activity_map().await;
    }
    let now = json!({"generated_at": Utc::now().to_rfc3339(), "sessions": sessions});
    Ok(Json(now))
}

/// Gives the old conversations what the new ones have: a title and a preview, from their events or else from the search;
/// the record of those that the agent engine served before it kept one; and a node to the agents that wrote.
pub(super) async fn backfill(State(state): Server) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let from_events = store.backfill_chat_session_previews().await?;
    let (mut from_search, mut records) = (0, 0);
    if let Some(manager) = &state.chat_manager {
        match manager.backfill_previews_from_meilisearch().await {
            Ok(found) => from_search = found,
            Err(error) => tracing::warn!(%error, "previews are not read from the search"),
        }
        records = manager.backfill_agent_session_records().await?;
    }
    let agents = store.backfill_agents().await?;
    let updated = from_events + from_search;
    Ok(Json(json!({
        "updated": updated, "from_neo4j": from_events, "from_meilisearch": from_search,
        "agent_records": records, "agents": agents,
        "message": format!("Backfilled title/preview for {updated} sessions"),
    })))
}
