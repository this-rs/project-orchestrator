//! A task given to an agent: a session of its own, opened with what the task needs, followed until it ends, and closed
//! whatever way it does.
//!
//! - here: what may be delegated, to whom, and on which engine; the session that opens ([`launch_delegation`]);
//! - [`listen`]: its events, until it has nothing left to do, or past its delay or its budget;
//! - [`end`]: how it ended, what it cost and to which run, and the session that delegated, which is woken;
//! - [`place`]: a worktree of its own, once a person said yes to it.
//!
//! The routes are in `modules::delegations`.

mod end;
mod listen;
pub(crate) mod place;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;
use crate::chat::{envelope, ChatManager};
use crate::events::EventEmitter;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::neo4j::GraphStore;
use end::{delegation_wake, run_of_session, DelegationExecution, DelegationOwner};
use listen::{conclude_delegation, HaltSession};

/// What a delegation asks for.
///
/// ## Delegation workflow
///
/// The conversational agent orchestrates sub-agents via this endpoint:
///
/// 1. `skill(activate)` — activate relevant skills for the task's domain
/// 2. `note(get_propagated)` — retrieve propagated knowledge notes
/// 3. `code(analyze_impact)` — analyze affected files for context
/// 4. Compose a custom prompt with `custom_sections`
/// 5. `plan(delegate_task)` — spawn a sub-agent with the enriched prompt
///
/// The sub-agent runs asynchronously. Track progress via `chat(get_session_tree)`.
/// Results (tools_used, files_modified, commits) are available on the AgentExecution
/// node once the agent completes.
#[derive(Debug, Deserialize)]
pub struct DelegateTaskRequest {
    /// Working directory for the spawned agent
    pub cwd: String,
    /// Optional project slug (scopes MCP operations)
    #[serde(default)]
    pub project_slug: Option<String>,
    /// Optional custom prompt sections to append
    #[serde(default)]
    pub custom_sections: Vec<String>,
    /// Parent session ID — if set, creates a SPAWNED_BY relation in Neo4j
    /// so the delegation is visible in the session tree.
    #[serde(default)]
    pub parent_session_id: Option<String>,
    /// Provider instance that should run the sub-agent (an explicit choice, decision
    /// A16 level "request"). Absent = the server resolves it (task alias, persona,
    /// project rule, default...). Subject to the project's consent like any other.
    #[serde(default)]
    pub provider: Option<String>,
    /// Model (or alias) for the sub-agent. Absent = the instance's own default.
    #[serde(default)]
    pub model: Option<String>,
    /// Class of the task (`simple`, `complex`, `creative`...), recorded and fed to the
    /// model policy (A19) so a rule can still pick the model when none is named.
    #[serde(default)]
    pub task_class: Option<String>,
    /// Where the task writes (T5). Absent or `"project"`: in `cwd`, as always.
    /// `"ephemeral_worktree"`: in a NEW git worktree of the repository of `cwd`, that PO makes
    /// from a known base once a PERSON confirmed « exécute dans X » (X resolved by PO, never
    /// read from this request), and removes when the task is over unless that could lose work.
    #[serde(default)]
    pub execution_place: Option<String>,
}

/// Without the conversations of the server, there is nobody to give a task to.
fn conversations(state: &OrchestratorState) -> Result<&Arc<ChatManager>, AppError> {
    let chat = state.chat_manager.as_ref();
    chat.ok_or_else(|| AppError::Internal(anyhow::anyhow!("Chat manager not initialized")))
}

/// The model-related part of a delegation, as a person or an agent wrote it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct DelegationTarget {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub task_class: Option<String>,
}

impl DelegationTarget {
    /// An empty or blank string names nothing: `""` from a form is the same as absent.
    pub(crate) fn new(
        provider: Option<String>,
        model: Option<String>,
        task_class: Option<String>,
    ) -> Self {
        let clean = |v: Option<String>| v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        Self {
            provider: clean(provider),
            model: clean(model),
            task_class: clean(task_class),
        }
    }

    /// Puts the explicit choice on the session request. A model alone keeps the
    /// provider the resolver finds; a provider alone keeps that instance's default.
    pub(crate) fn apply(self, request: &mut crate::chat::types::ChatRequest) {
        if self.provider.is_some() {
            request.provider = self.provider;
        }
        if self.model.is_some() {
            request.model = self.model;
        }
        if self.task_class.is_some() {
            request.task_class = self.task_class;
        }
    }
}

/// Response for a successfully delegated task.
#[derive(Debug, Serialize)]
pub struct DelegateTaskResponse {
    /// Session ID of the spawned sub-agent
    pub session_id: String,
    /// Task ID that was delegated
    pub task_id: Uuid,
    /// Plan ID the task belongs to
    pub plan_id: Uuid,
    /// First 200 characters of the prompt (for preview/debugging)
    pub prompt_preview: String,
    /// The ephemeral worktree the task runs in (T5), when it was asked for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_place: Option<place::ExecutionPlaceView>,
}

/// What a delegation request gave: a session opened, or a place a person must confirm first.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum DelegateTaskOutcome {
    Launched(DelegateTaskResponse),
    ConfirmationRequired(place::ConfirmationRequired),
}

/// Whether a parent session named in a REQUEST BODY may be attached to a delegation.
///
/// The child session inherits the owner of the session it names as its parent
/// (`ChatManager::owner_for_opening`), so a body field would otherwise let any signed-in caller
/// record their own prompt as a session belonging to SOMEBODY ELSE — whose permission answers
/// (`ChatSessionNode::answerable_by`), lasting rules, Auto list and worktree confirmations would
/// then apply to it (review of #1406, finding 1). Accepted: a parent that names nobody, or that
/// names the caller's own person. An unknown parent has no owner to inherit.
///
/// An agent's parent never goes through here: it comes from its signed token.
pub(crate) fn a_body_named_parent_is_acceptable(
    caller_sub: Option<&str>,
    parent: Option<&crate::neo4j::models::ChatSessionNode>,
) -> bool {
    parent.is_none_or(|node| {
        node.named_owner()
            .is_none_or(|owner| caller_sub == Some(owner))
    })
}

/// The refusal of a delegation attached to another person's conversation.
///
/// A stable code, a reason, and the way out — in one place, so the wire contract can be read
/// without a running server (the handler's own arm is one call to this).
pub(crate) fn delegation_parent_not_yours() -> AppError {
    AppError::Forbidden(
        "delegation_parent_not_yours: the parent session this request names in its body belongs to \
         another person, and a delegation inherits the owner of the session it is attached to. \
         Name a conversation of your own, or none."
            .to_string(),
    )
}

/// Opens a session on a task of a plan, or asks a person where it may write. The prompt is the one of the task, enriched
/// ([`crate::orchestrator::context::ContextBuilder::build_enriched_context`]); the session works behind the answer, and
/// shows under its parent (`chat(get_session_tree)`). What it did is on the task's `AgentExecution` once it is over.
pub(crate) async fn delegate(
    state: &OrchestratorState,
    claims: Option<&Claims>,
    headers: &HeaderMap,
    plan_id: Uuid,
    task_id: Uuid,
    req: DelegateTaskRequest,
) -> Result<DelegateTaskOutcome, AppError> {
    let chat_manager = conversations(state)?;

    // Validate that the task exists
    let graph = state.orchestrator.neo4j_arc();
    let task_node = graph
        .get_task(task_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Task {} not found", task_id)))?;

    let task_title = task_node
        .title
        .clone()
        .unwrap_or_else(|| "Untitled task".to_string());

    // Step 0: the spawn envelope (decision A17). When the caller is a chat
    // session, the parent is read from its signed token and the child stays
    // inside it: same project, a directory the parent can see, a permission
    // mode no wider than the parent's, no grandchild, at most 4 live children.
    // Resolved BEFORE the prompt is built so a refused delegation costs nothing
    // and the prompt is built for the parent's project.
    let caller = envelope::identify_caller(
        claims,
        envelope::session_header(headers),
        state.auth_config.is_some(),
    )?;
    // Held until the delegation's session is open (`launch_delegation` below): the envelope
    // counts it for the parent's next openings (P18-suite, point 6).
    let opening = caller.reserve_opening(&chat_manager.child_openings);
    let parent_envelope = envelope::envelope_for_caller(
        graph.as_ref(),
        chat_manager.as_ref(),
        &caller,
        chat_manager.max_live_children(),
        opening.as_ref(),
    )
    .await?;
    // #1188 §1b: refused after authentication and the envelope (a caller refused with 401/403 is
    // never told about another session), and before anything is built or opened. The `opening`
    // ticket is released when this returns.
    let taken = take_the_task(graph.as_ref(), chat_manager, task_id).await?;
    let default_mode = chat_manager.default_permission_mode().await;
    let mut chat_request = delegation_chat_request(
        req.cwd,
        req.project_slug,
        task_id,
        &task_title,
        parent_envelope.as_ref(),
        &default_mode,
    )?;
    // The model the delegating agent (or person) chose for THIS task, if any. It goes
    // through the same resolution as every session: consent, health and the
    // project's rules still apply, and a refusal costs nothing.
    let target = DelegationTarget::new(req.provider, req.model, req.task_class);
    let stated_class = target.task_class.clone();
    target.apply(&mut chat_request);
    // A person may name the parent in the body; an agent's parent is its token's.
    //
    // A BODY FIELD IS NOT TRUSTED WITH A SESSION'S OWNERSHIP (review of #1406, finding 1): the
    // delegation's child session inherits the owner of the session it names as its parent
    // (`ChatManager::owner_for_opening`), so a body-named parent would let any signed-in caller
    // record their own prompt as a session belonging to SOMEBODY ELSE — whose permission answers
    // (`answerable_by`), lasting rules, Auto list and worktree confirmations would then apply to
    // it. A parent is accepted only when it names nobody, or names the caller's own person; an
    // agent's parent comes from its signed token and needs no check.
    let parent_session_id = match &parent_envelope {
        Some(env) => Some(env.parent_session_id),
        None => match req.parent_session_id.as_deref().map(str::trim) {
            None | Some("") => None,
            Some(named) => {
                let unread = |_| {
                    let why = format!("parent_session_id is not the id of a session: {named:?}");
                    AppError::BadRequest(why)
                };
                let named = Uuid::parse_str(named).map_err(unread)?;
                let named_node = graph.get_chat_session(named).await?;
                let caller_sub = claims.map(|c| c.sub.as_str());
                if !a_body_named_parent_is_acceptable(caller_sub, named_node.as_ref()) {
                    return Err(delegation_parent_not_yours());
                }
                Some(named)
            }
        },
    };
    let prepared = PreparedDelegation {
        plan_id,
        task_id,
        task_node,
        task_title,
        chat_request,
        stated_class,
        parent_session_id,
        custom_sections: req.custom_sections,
    };
    // T5: a task asked to run in an ephemeral worktree opens nothing now. PO resolves the place
    // X itself and keeps it pending until a PERSON confirms « exécute dans X »; a caller nobody
    // is in front of is refused here, without a question.
    match place::DelegationPlace::parse(req.execution_place.as_deref())? {
        place::DelegationPlace::AsGiven => {}
        place::DelegationPlace::EphemeralWorktree => {
            // Nothing opens now: the task is taken again when its place is confirmed.
            drop(taken);
            let by = parent_envelope.as_ref();
            return place::request_placement(state, claims, by, prepared).await;
        }
    }
    let launched = launch_delegation(state, chat_manager, prepared, None, taken).await;
    drop(opening);
    Ok(DelegateTaskOutcome::Launched(launched?))
}

/// A delegation checked against its envelope and ready to open: what [`launch_delegation`] opens,
/// at once or after a person confirmed its place (T5).
#[derive(Debug, Clone)]
pub(crate) struct PreparedDelegation {
    pub plan_id: Uuid,
    pub task_id: Uuid,
    pub task_node: crate::neo4j::models::TaskNode,
    pub task_title: String,
    pub chat_request: crate::chat::types::ChatRequest,
    pub stated_class: Option<String>,
    pub parent_session_id: Option<Uuid>,
    pub custom_sections: Vec<String>,
}

/// The tasks whose delegation is being opened. From the moment a delegation is asked for until its child has its prompt
/// and its execution is written, nothing that can be read says that the task is taken: two calls at once would put two
/// agents on it.
static OPENING: LazyLock<Mutex<HashSet<Uuid>>> = LazyLock::new(Mutex::default);

fn in_opening() -> MutexGuard<'static, HashSet<Uuid>> {
    OPENING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A task that nobody else can delegate, for as long as this is held.
#[derive(Debug)]
pub(crate) struct Taken(Uuid);

impl Drop for Taken {
    fn drop(&mut self) {
        in_opening().remove(&self.0);
    }
}

/// #1188 §1b: a task already being delegated is not delegated again. A delegation is
/// « in flight » while it opens ([`Taken`]), then while its `AgentExecution` is `running` AND
/// its child session still works ([`ChatManager::is_session_working`]): a delegation closed
/// (completed, failed, timeout, interrupted) never blocks a retry, and an execution left
/// `running` by a dead process (its session is gone) does not block it forever. Delegations of
/// OTHER tasks are not looked at. Two agents on one task shared one worktree and overwrote
/// each other.
///
/// Known limit (P1): a child that is alive but silent (a stream or background task that never
/// ends) keeps the task blocked until the listener's delay (`DelegationLimits`, 3 h) closes the
/// delegation. The 409 says how to lift the block sooner.
pub(crate) async fn take_the_task(
    graph: &dyn GraphStore,
    chat_manager: &ChatManager,
    task_id: Uuid,
) -> Result<Taken, AppError> {
    if !in_opening().insert(task_id) {
        return Err(AppError::Conflict(format!(
            "Task {task_id} is already being delegated: another call is opening its session."
        )));
    }
    let taken = Taken(task_id);
    let running = graph.list_running_agent_executions().await?;
    for execution in running.iter().filter(|e| e.task_id == task_id) {
        let Some(session) = execution.session_id else {
            continue;
        };
        let session = session.to_string();
        if chat_manager.is_session_working(&session).await {
            return Err(AppError::Conflict(format!(
                "Task {task_id} is already being delegated: child session {session} has not \
                 finished. To lift the block, interrupt it (POST /api/chat/sessions/{session}/interrupt) \
                 or close it (DELETE /api/chat/sessions/{session}); the delegation then ends and the \
                 task can be delegated again."
            )));
        }
    }
    Ok(taken)
}

/// Open the session of a prepared delegation and send it its prompt. `place`: the ephemeral
/// worktree it runs in (its `cwd` is already X), released when the task is over or when the
/// session cannot open.
pub(crate) async fn launch_delegation(
    state: &OrchestratorState,
    chat_manager: &Arc<ChatManager>,
    prepared: PreparedDelegation,
    place: Option<place::LaunchedPlace>,
    taken: Taken,
) -> Result<DelegateTaskResponse, AppError> {
    let PreparedDelegation {
        plan_id,
        task_id,
        task_node,
        task_title,
        mut chat_request,
        stated_class,
        parent_session_id,
        custom_sections,
    } = prepared;
    // The delegation's OWN delay and budget (PYSR-3), from the PlanRunner's constants: the engine
    // enforces the spend and token caps (`BudgetExceeded`), the listener the delay (`Interrupted`).
    let limits = crate::runner::DelegationLimits::default();
    put_delegation_caps(&mut chat_request, &limits);
    let graph = state.orchestrator.neo4j_arc();
    // The model alias set on THIS task (A16 level "task"): a delegation used to
    // leave it out, so the alias never applied to a delegated task.
    apply_task_alias(graph.as_ref(), &mut chat_request, task_id).await;
    // Cognitive routing (B-R7): decide before the session opens.
    let routing = crate::runner::routing::installed();
    let steps_count = graph
        .get_task_steps(task_id)
        .await
        .map(|s| s.len())
        .unwrap_or(0);
    let routed = route_delegation(
        routing.as_deref(),
        graph.as_ref(),
        &mut chat_request,
        &task_node,
        steps_count,
        stated_class.as_deref(),
    )
    .await;
    let routing_decision_id = routed.as_ref().map(|d| d.id);
    // Nothing named and nothing routed: the child runs on its parent's engine (B18).
    inherit_parent_engine(
        graph.as_ref(),
        &mut chat_request,
        parent_session_id,
        routed.as_ref().is_some_and(|d| d.applied),
    )
    .await;
    let project_slug = chat_request.project_slug.clone();

    // Step 1: Build enriched prompt via ContextBuilder + EnrichmentPipeline
    let pipeline = chat_manager.enrichment_pipeline.clone();
    let structured = state
        .orchestrator
        .context_builder()
        .build_enriched_context(
            task_id,
            plan_id,
            Some(&pipeline),
            project_slug.as_deref(),
            None, // project_id resolved from slug if needed
            custom_sections,
        )
        .await;
    let structured = match structured {
        Ok(s) => s,
        Err(e) => {
            let error = AppError::Internal(e);
            if let Some(place) = place {
                place.launch_failed(graph.as_ref(), &error).await;
            }
            return Err(error);
        }
    };

    let prompt = structured.rendered.clone();
    let prompt_preview = {
        let end = prompt
            .char_indices()
            .nth(200)
            .map(|(i, _)| i)
            .unwrap_or(prompt.len());
        prompt[..end].to_string()
    };

    // Step 2: Resolve scaffolding level from project for inheritance
    let scaffolding_override = if let Some(ref slug) = project_slug {
        match graph.get_project_by_slug(slug).await {
            Ok(Some(project)) => {
                match graph
                    .compute_scaffolding_level(project.id, project.scaffolding_override)
                    .await
                {
                    Ok(level) => Some(level.level),
                    Err(_) => None,
                }
            }
            _ => None,
        }
    } else {
        None
    };

    // Step 3: Spawn sub-agent via ChatManager
    chat_request.spawned_by = Some(
        crate::chat::types::SpawnedBy::Delegation {
            plan_id,
            task_id,
            parent_session_id,
            scaffolding_level: scaffolding_override,
        }
        .to_json_string(),
    );
    chat_request.scaffolding_override = scaffolding_override;
    let chat_request_cwd = chat_request.cwd.clone();
    let in_place = place.is_some();

    // A session that cannot open says why, as the chat route does (status + code): an engine
    // nobody registered, a project that did not consent, a Claude Code that is not installed.
    // Flattened into `Internal`, all of them read as the same bare 500 (DELEG-500).
    let session = match chat_manager.create_session(&chat_request).await {
        Ok(session) => session,
        Err(e) => {
            let error = AppError::from_open_error(e, chat_request.provider.as_deref());
            if let Some(place) = place {
                place.launch_failed(graph.as_ref(), &error).await;
            }
            return Err(error);
        }
    };
    let session_id = session.session_id.clone();
    let place_view = match &place {
        Some(place) => Some(place.launched(graph.as_ref(), &session_id).await),
        None => None,
    };

    // The run whose executor delegated, read now: its cost is that run's only
    // (a manual delegation has none; a later run is another run).
    let owner = DelegationOwner {
        run_id: run_of_session(parent_session_id).await,
        parent_session_id,
    };
    // DELEG-WAKE: the session that delegated is told when the delegation ends, so it
    // can go on by itself instead of waiting for a human message.
    let wake = delegation_wake(&owner, chat_manager, task_id, &task_title);

    // The task stays taken until its child has its prompt and its execution is written:
    // [`take_the_task`] reads both from then on.
    let taken = Arc::new(taken);

    // Step 3: Create AgentExecution node for tracking (fire-and-forget)
    let session_uuid = session_id.parse::<Uuid>().ok();
    let execution = {
        use crate::neo4j::agent_execution::{AgentExecutionNode, AgentExecutionStatus};
        let ae = AgentExecutionNode {
            id: Uuid::new_v4(),
            run_id: Uuid::nil(), // no PlanRun — this is a direct delegation
            task_id,
            session_id: session_uuid,
            started_at: chrono::Utc::now(),
            completed_at: None,
            cost_usd: 0.0,
            duration_secs: 0.0,
            status: AgentExecutionStatus::Running,
            tools_used: "{}".to_string(),
            files_modified: vec![],
            commits: vec![],
            persona_profile: "delegation".to_string(),
            vector_json: None,
            report_json: None,
            execution_type: Default::default(),
            routing_decision_id,
            ..Default::default()
        };
        let graph_clone = graph.clone();
        let ae_for_create = ae.clone();
        let until_written = taken.clone();
        let created = tokio::spawn(async move {
            if let Err(e) = graph_clone.create_agent_execution(&ae_for_create).await {
                tracing::warn!("Failed to create AgentExecution for delegation: {}", e);
            }
            drop(until_written);
        });
        // From here the execution is closed exactly once, whatever path the
        // delegation ends on, and never before it is written (B36). Its close is also
        // what wakes the session that delegated (`DelegationWake`).
        DelegationExecution::new(ae, graph.clone(), Some(created), wake)
    };

    // Step 4: Send the enriched prompt to the agent (async — don't block)
    let cm = chat_manager.clone();
    let graph_for_close = graph.clone();
    let sid = session_id.clone();
    let task_title_clone = task_title.clone();

    // A delegation is a pair: `delegation_started` here, and
    // `delegation_completed` / `delegation_failed` from
    // `conclude_delegation` (every end goes through it). Without the first one a client only learns
    // about a sub-agent once it has already answered — the parent→child link
    // could never be animated. `provider` and `model` are deliberately absent:
    // the router's pick is not resolved yet at this point, and guessing them
    // would be worse than omitting them.
    let event_bus = state.event_bus.clone();
    let ev_task_id = task_id;
    let ev_plan_id = plan_id;
    let ev_session_id = session_id.clone();
    event_bus.emit_updated(
        crate::events::EntityType::Task,
        &task_id.to_string(),
        serde_json::json!({
            "event": "delegation_started",
            "child_session_id": session_id,
            "parent_session_id": parent_session_id.map(|p| p.to_string()),
            "plan_id": plan_id.to_string(),
        }),
        Some(plan_id.to_string()),
    );

    let graph_for_place = graph.clone();
    tokio::spawn(async move {
        let run = async {
            // Send the prompt, then subscribe to the child's events. `None` when either fails:
            // the delegation then ends before anybody could listen to it, and is closed as
            // such below. It used to `return` here, which left the execution to its drop —
            // closed `failed` with the session that delegated never told (#1272).
            // Task text is not a composed message: no block may ride on it.
            let rx = match cm
                .send_message(&sid, &crate::refs::compose::inert(&prompt))
                .await
            {
                Err(e) => {
                    tracing::error!(
                        session_id = %sid,
                        task_id = %ev_task_id,
                        "Failed to send delegation prompt: {}", e
                    );
                    None
                }
                Ok(_) => {
                    drop(taken);
                    tracing::info!(
                        session_id = %ev_session_id,
                        task_id = %ev_task_id,
                        plan_id = %ev_plan_id,
                        task_title = %task_title_clone,
                        "Delegation started: sub-agent spawned with enriched prompt"
                    );
                    match cm.subscribe(&sid).await {
                        Ok(rx) => Some(rx),
                        Err(e) => {
                            tracing::warn!(
                                "Failed to subscribe to delegated session {}: {}",
                                sid,
                                e
                            );
                            None
                        }
                    }
                }
            };

            // In an ephemeral worktree the child works in X itself: no sibling agent worktree of
            // the repository is cherry-picked into X's branch (PO's cleanup would then keep X for
            // commits the task never made).
            let delegation_cwd = (!in_place).then(|| chat_request_cwd.clone());
            let close = routing
                .zip(routing_decision_id)
                .map(|(handle, id)| DelegationClose {
                    routing: handle,
                    graph: graph_for_close,
                    decision_id: id,
                });
            conclude_delegation(
                rx,
                ev_task_id,
                &task_title_clone,
                event_bus,
                delegation_cwd,
                close,
                execution,
                owner,
                limits,
                Some(Arc::new(HaltSession {
                    manager: cm.clone(),
                    session_id: sid.clone(),
                })),
            )
            .await;
        };
        run.await;
        // T5: the task is over (a result, a failure, the 1h safety net): its session is closed
        // and its worktree released — removed, or kept when that could lose work.
        if let Some(place) = place {
            if let Err(e) = cm.close_session(&sid).await {
                tracing::debug!(session_id = %sid, "closing the delegated session: {e}");
            }
            place.finish(graph_for_place.as_ref(), &sid).await;
        }
    });

    Ok(DelegateTaskResponse {
        session_id,
        task_id,
        plan_id,
        prompt_preview,
        execution_place: place_view,
    })
}

/// Puts a delegation's spend and token caps on its session request (→ `SessionLimits`): the
/// spend cap is the delegation's, a token cap the request already names is kept.
fn put_delegation_caps(
    request: &mut crate::chat::types::ChatRequest,
    limits: &crate::runner::DelegationLimits,
) {
    let (tokens, usd) = limits.request_caps();
    request.max_cost_usd = usd;
    request.max_tokens = request.max_tokens.or(tokens);
}

/// Puts the model alias set on the task (A16 level "task") on the request. A
/// read that fails is "no alias", never a stop.
async fn apply_task_alias(
    graph: &dyn GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    task_id: Uuid,
) {
    request.task_alias = graph
        .get_llm_setting(&format!("task:{task_id}"), "model_alias")
        .await
        .ok()
        .flatten()
        .filter(|a| !a.is_empty());
}

/// The cognitive decision taken for a delegation: its id, and whether the router's
/// choice applies to the session (it then stands above the parent's engine, B18).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DelegationDecision {
    id: Uuid,
    applied: bool,
}

/// The engine of the session that delegates, for a child that names nothing (B18).
///
/// Fed at the `run` level of the resolution (A16): below an explicit choice (the
/// request's provider, the task's alias, a persona naming a model) and above the
/// project's rules — so the child of a session on DeepSeek runs on DeepSeek, not on a
/// default its parent never chose, and a parent instance that cannot open now is skipped
/// with the reason recorded (an executor level), never "no candidate". A decision the
/// cognitive router APPLIED to this delegation stands above it: that is the project's own
/// routing (B-R7), not a default. A model named alone keeps the parent's provider with
/// that model. A parent that cannot be read, or that predates the harness (no provider
/// written), is Claude Code, as the manager reads it.
async fn inherit_parent_engine(
    graph: &dyn GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    parent_session_id: Option<Uuid>,
    routing_applied: bool,
) {
    use crate::chat::provider::resolver::CLAUDE_CODE;
    let Some(parent_id) = parent_session_id else {
        return;
    };
    let named = request.provider.is_some()
        || request.task_alias.is_some()
        || request.persona_alias.is_some()
        || request.run_provider.is_some();
    if named || routing_applied {
        return;
    }
    let Some(parent) = graph.get_chat_session(parent_id).await.ok().flatten() else {
        return;
    };
    let provider = parent
        .provider_id
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| CLAUDE_CODE.to_string());
    let model = (request.model.is_none() && !parent.model.is_empty()).then_some(parent.model);
    tracing::debug!(
        parent = %parent_id,
        provider,
        model = model.as_deref().unwrap_or("-"),
        "delegation names no engine: the child inherits its parent's"
    );
    request.run_provider = Some(provider);
    request.run_model = model;
}

/// What closes the routing decision of a delegation when its session ends.
struct DelegationClose {
    routing: Arc<crate::runner::routing::RoutingHandle>,
    graph: Arc<dyn GraphStore>,
    decision_id: Uuid,
}

/// Decides the model of a delegated task before its session opens and puts the
/// decision id on the request (nothing else on it changes). The task's own
/// alias is part of the signature's slot: an alias, a provider or a model named
/// by the delegating agent, or a task persona that names a model, makes the slot explicit.
/// `None` without a routing handle, or when the decider fails.
async fn route_delegation(
    routing: Option<&crate::runner::routing::RoutingHandle>,
    graph: &dyn GraphStore,
    request: &mut crate::chat::types::ChatRequest,
    task: &crate::neo4j::models::TaskNode,
    steps_count: usize,
    stated_class: Option<&str>,
) -> Option<DelegationDecision> {
    use crate::chat::provider::cognitive::signature::{ContextHints, TaskSignature};
    // The persona level (A16): the preference of the persona the task names.
    // Fed whether or not a router is wired; a persona that names no model
    // leaves the slot automatic.
    if let Some(persona) = task.persona.as_deref() {
        let project_id = match request.project_slug.as_deref() {
            Some(slug) => graph
                .get_project_by_slug(slug)
                .await
                .ok()
                .flatten()
                .map(|p| p.id),
            None => None,
        };
        request.persona_alias =
            crate::runner::routing::persona_preference(graph, project_id, persona).await;
    }
    let routing = routing?;
    let signature = TaskSignature::from_delegation(
        stated_class,
        Some((task, steps_count)),
        1,
        request.project_slug.as_deref(),
        ContextHints::default(),
    );
    let explicit = request.provider.is_some()
        || request.model.is_some()
        || request.task_alias.is_some()
        || request.persona_alias.is_some();
    let decision = routing
        .decide(
            graph,
            signature,
            crate::runner::routing::slot_for(explicit),
            Some(task.id),
            None,
        )
        .await?;
    request.routing_decision_id = Some(decision.id);
    Some(DelegationDecision {
        id: decision.id,
        applied: decision.applied,
    })
}

/// The session request of a delegated task.
///
/// A delegation asks for `bypassPermissions` (nobody watches a sub-agent's
/// prompts). When a chat session delegates, `envelope` clamps that to the
/// session's own mode and refuses a directory or project outside it — a
/// session in Ask mode gets a child in Ask mode, not a full-shell one.
fn delegation_chat_request(
    cwd: String,
    project_slug: Option<String>,
    task_id: Uuid,
    task_title: &str,
    envelope: Option<&crate::chat::envelope::ParentEnvelope>,
    default_mode: &str,
) -> Result<crate::chat::types::ChatRequest, crate::chat::envelope::EnvelopeError> {
    let mut request = crate::chat::types::ChatRequest {
        effort: None,
        file_scope_lifted: false,
        access: None,
        routing_pool: None,
        routing_mode: None,
        attachments: Vec::new(),
        refs: Vec::new(),
        message: String::new(), // prompt sent via send_message
        session_id: None,
        cwd,
        project_slug,
        model: None,
        provider: None,
        task_alias: None,
        persona_alias: None,
        run_provider: None,
        run_model: None,
        max_tokens: None,
        max_cost_usd: None,
        task_class: None,
        permission_mode: Some("bypassPermissions".to_string()),
        add_dirs: None,
        workspace_slug: None,
        user_claims: Some(crate::auth::jwt::Claims::service_account(&format!(
            "delegate-agent:{}",
            task_id
        ))),
        spawned_by: None,
        task_context: Some(task_title.to_string()),
        subagent_type: None,
        route_auto: false,
        scaffolding_override: None,
        runner_context: None, // TODO: populate for delegate_task
        routing_decision_id: None,
        denied_tools: vec![],
    };
    if let Some(env) = envelope {
        env.apply(&mut request, default_mode)?;
    }
    Ok(request)
}
