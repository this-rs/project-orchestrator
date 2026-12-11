Warning: truncated output (original token count: 82172)
Total output lines: 8176

//! Chat API handlers — session management (streaming via WebSocket)
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::query::{PaginatedResponse, PaginationParams};
use crate::chat::types::{
    ChatLinkedPlan, ChatLinkedRfc, ChatLinkedTask, ChatRequest, ChatSession, CreateSessionResponse,
    MessageSearchResult, SessionActivity,
};
use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};

#[allow(unused_imports)]
use axum::{
    Json,
    extract::{Path, Query, State},
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

// ============================================================================
// Create session + send first message
// ============================================================================

/// POST /api/chat/sessions — Create a new chat session and send the first
/// message, OR resume an existing session when `session_id` is provided.
///
/// The resume path mirrors the WS handler's 3-branch routing:
/// 1. session active locally → `send_message`
/// 2. session owned by another instance → `try_remote_send` (NATS RPC)
/// 3. no instance owns it → `resume_session` (respawns the CLI)
///
/// This is the path used by REST/MCP callers (`chat` tool, `send_message`
/// action) which previously could only START conversations: `ChatRequest`
/// documented `session_id` as "Session ID to resume" but `create_session`
/// ignored it and always generated a fresh UUID.
/// Whether this new-session request lifts the session's file scope (decision fce98b8a): a
/// PERSON ([`crate::auth::jwt::Claims::may_lift_file_scope`]: not an agent session, not a
/// long-lived MCP token, not the server's account, not the anonymous user) opens a NEW session
/// and names trust (`trust` or `bypassPermissions`) explicitly. A resume, a mode left to the
/// default and every agent caller do not.
pub(crate) fn person_lifts_file_scope(
    caller: &crate::chat::envelope::SpawnCaller,
    request: &crate::chat::types::ChatRequest,
) -> bool {
    use crate::chat::envelope::{SpawnCaller, TRUST_RANK, mode_rank};
    matches!(caller, SpawnCaller::Human)
        && request.session_id.is_none()
        && request
            .user_claims
            .as_ref()
            .is_some_and(|claims| claims.may_lift_file_scope())
        && request
            .permission_mode
            .as_deref()
            .is_some_and(|mode| mode_rank(mode) >= TRUST_RANK)
}

pub async fn create_session(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    headers: axum::http::HeaderMap,
    Json(mut request): Json<ChatRequest>,
) -> Result<Json<CreateSessionResponse>, AppError> {
    use crate::chat::envelope;

    // Who is asking? A chat session calling through its MCP server is held to
    // its spawn envelope (decision A17); a person is not.
    let caller = envelope::identify_caller(
        claims.as_ref().map(|c| &c.0),
        envelope::session_header(&headers),
        state.auth_config.is_some(),
    )?;

    // Inject authenticated user claims into the request so ChatManager
    // can generate a session token for the MCP subprocess.
    if let Some(axum::Extension(c)) = claims {
        request.user_claims = Some(c);
    }
    // A person opening a session in trust lifts its file scope (decision fce98b8a). Never
    // from the body (`serde(skip)`), never for an agent, an MCP token or the server's account.
    request.file_scope_lifted = person_lifts_file_scope(&caller, &request);

    let chat_manager = state
        .chat_manager
        .as_ref()
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("Chat manager not initialized")))?;

    // The opening of an agent's child, held until `create_session` below has returned (the
    // child is then live): the envelope counts it for the parent's next openings (P18-suite,
    // point 6 — an `Agent` call of the same parent in flight could otherwise pass the cap).
    let opening = request
        .session_id
        .is_none()
        .then(|| caller.reserve_opening(&chat_manager.child_openings))
        .flatten();
    if let envelope::SpawnCaller::Agent { session_id, .. } = &caller {
        let graph = state.orchestrator.neo4j_arc();
        match request.session_id.as_deref() {
            // Sending to an existing session: only one this session spawned.
            Some(target) => envelope::ensure_child_of(graph.as_ref(), session_id, target).await?,
            // Opening a session: inside the caller's envelope, parent recorded
            // from the token.
            None => {
                let env = envelope::envelope_for_caller(
                    graph.as_ref(),
                    chat_manager.as_ref(),
                    &caller,
                    chat_manager.max_live_children(),
                    opening.as_ref(),
                )
                .await?
                .expect("an agent caller always has an envelope");
                let default_mode = chat_manager.default_permission_mode().await;
                env.apply(&mut request, &default_mode)?;
                request.spawned_by = Some(envelope::conversation_spawned_by(env.parent_session_id));
            }
        }
    }

    // Fold the references and the attached documents into the message once,
    // before either path: both persist and broadcast `request.message`, so the
    // chips survive replay. Also makes inert any block typed into the text.
    request.message = crate::refs::compose::compose_user_message(
        &state.orchestrator.neo4j_arc(),
        &request.message,
        &request.refs,
        &request.attachments,
        chat_manager.refs_v1_enabled(),
    )
    .await?;
    request.attachments.clear();
    request.refs.clear();

    // ── Resume path ────────────────────────────────────────────────────────
    if let Some(sid) = request.session_id.clone() {
        Uuid::parse_str(&sid)
            .map_err(|_| AppError::BadRequest("Invalid session_id UUID".to_string()))?;
        // A read-only mirror of a Claude Code sub-agent takes no message (P18c): 409
        // `mirror_read_only`, before anything is sent, proxied or resumed.
        chat_manager
            .refuse_if_mirror(&sid)
            .await
            .map_err(|e| AppError::from_open_error(e, None))?;

        chat_manager
            .check_provider_binding(&sid, request.provider.as_deref())
            .await
            .map_err(|e| AppError::from_open_error(e, request.provider.as_deref()))?;

        // Read before the liveness check and the NATS RPC (up to its timeout): a resume
        // that completes meanwhile then receives this message instead of being resumed
        // over (follow-up of the review of #696).
        let from = chat_manager.resume_point(&sid).await;
        if chat_manager.is_session_active(&sid).await {
            // 1. Session is local — send directly into the running CLI
            chat_manager
                .send_message(&sid, &request.message)
                .await
                .map_err(AppError::Internal)?;
        } else if chat_manager
            .try_remote_send(&sid, &request.message, "user_message", None)
            .await
            .unwrap_or(false)
        {
            // 2. Message proxied to the owning instance via NATS RPC
        } else {
            // 3. No instance owns the session — resume locally (spawns CLI).
            //    Surfaces a 404 when the session doesn't exist in Neo4j.
            chat_manager
                .resume_session_from(&sid, &request.message, request.user_claims.as_ref(), from)
                .await
                .map_err(|e| {
                    let typed =
                        crate::chat::provider::errors::classify_open_error(&e, None).is_some();
                    if !typed && e.to_string().contains("not found") {
                        AppError::NotFound(format!("Session {} not found", sid))
                    } else {
                        AppError::from_open_error(e, request.provider.as_deref())
                    }
                })?;
        }

        // Same side-effects as the WS path: entity extraction + live refresh
        super::ws_chat_handler::spawn_entity_extraction(&state, &sid, &request.message);
        state.event_bus.emit(
            CrudEvent::new(EntityType::ChatSession, CrudAction::Updated, &sid).with_payload(
                serde_json::json!({
                    "project_slug": request.project_slug,
                    "resumed": true,
                }),
            ),
        );

        // A resume never changes the session's access or place: say what is stored
        // (a client that resumes must learn that the session is read-only without a
        // second call). An unreadable record answers the defaults, as before.
        let (execution_place, access) =
            stored_place_and_access(state.orchestrator.neo4j(), &sid).await;
        return Ok(Json(CreateSessionResponse {
            session_id: sid.clone(),
            stream_url: format!("/ws/chat/{}", sid),
            execution_place,
            access,
            notices: Vec::new(),
        }));
    }

    // ── Create path (no session_id) ────────────────────────────────────────
    // An AGENT caller (a chat session calling through its MCP server) gets the id at once
    // and the opening goes on in the background (issue #1056). Why not for a person: their
    // client shows the refusal inline (`no_cwd`, a provider that refuses, the session limit)
    // and needs the place and the access in the same answer. An agent has no such screen and
    // can be told later, in its own conversation; what it cannot afford is a call that never
    // returns — measured at 107 s before the session was even persisted, against a 120 s
    // client budget, with the parent left `streaming` for half an hour.
    if let envelope::SpawnCaller::Agent {
        session_id: caller_session,
        ..
    } = &caller
    {
        let response =
            chat_manager.create_session_detached(request, Some(caller_session.clone()), opening);
        // No entity extraction here, unlike the synchronous path below: it writes DISCUSSED
        // relations FROM the session, and a refused opening now leaves no session to hang
        // them on.
        return Ok(Json(response));
    }

    let response = chat_manager
        .create_session(&request)
        .await
        .map_err(|e| AppError::from_open_error(e, request.provider.as_deref()))?;

    // T4.3: Extract code entities from the first message and create DISCUSSED relations (non-blocking)
    super::ws_chat_handler::spawn_entity_extraction(&state, &response.session_id, &request.message);

    // The session lists learn it from the `created` event `ChatManager` emits itself for
    // every session it opens (with `spawned_by`): emitting one here sent it twice.
    Ok(Json(response))
}

// ============================================================================
// Message history
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct MessagesQuery {
    #[serde(default = "default_messages_limit")]
    pub limit: usize,
    #[serde(default)]
    pub offset: usize,
}

fn default_messages_limit() -> usize {
    50
}

/// GET /api/chat/sessions/{id}/messages — Get message history
///
/// Returns persisted chat events as `messages`. Each event includes its full
/// payload (type, content, tool info, etc.) plus injected `seq` and `created_at`
/// metadata (`created_at`: seconds since the epoch, milliseconds as the fraction).
/// The frontend reconstructs the ChatMessage UI model from these events.
pub async fn list_messages(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<MessagesQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let chat_manager = state
        .chat_manager
        .as_ref()
        .ok_or_else(|| AppError::Internal(anyhow::anyhow!("Chat manager not initialized")))?;

    let loaded = chat_manager
        .get_session_messages(
            &session_id.to_string(),
            Some(query.limit),
            Some(query.offset),
        )
        .await
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("not found") || msg.contains("no conversation_id") {
                AppError::NotFound(msg)
            } else {
                AppError::Internal(e)
            }
        })?;

    // Events are sorted by seq ASC from Neo4j. Each event's `data` field is
    // the JSON-serialized ChatEvent (includes type tag, tool_use, tool_result, etc.)
    let messages: Vec<serde_json::Value> = loaded
        .events
        .iter()
        .map(|e| {
            // Parse the data field back to a JSON object to return structured events
            let mut obj = serde_json::from_str::<serde_json::Value>(&e.data)
                .unwrap_or_else(|_| serde_json::json!({ "type": e.event_type, "raw": e.data }));
            // Inject metadata + ensure "type" tag is always present
            // (legacy user_message events were stored as {"content":"..."} without a type tag)
            if let Some(map) = obj.as_object_mut() {
                map.entry("type".to_string())
                    .or_insert_with(|| serde_json::json!(e.event_type));
                // Only inject the Neo4j UUID as "id" if the event doesn't already have one.
                // tool_use and tool_result events carry a Claude tool_call_id in their "id" field
                // which must be preserved for proper tool_use ↔ tool_result matching.
                map.entry("id".to_string())
                    .or_insert_with(|| serde_json::json!(e.id.to_string()));
                map.insert("seq".to_string(), serde_json::json!(e.seq));
                map.insert(
                    "created_at".to_string(),
                    serde_json::json!(crate::chat::event_stream::wire_seconds(e.created_at)),
                );
            }
            obj
        })
        .collect();

    Ok(Json(serde_json::json!({
        "messages": messages,
        "total_count": loaded.total_count,
        "has_more": loaded.has_more,
        "offset": loaded.offset,
        "limit": loaded.limit,
    })))
}

// ============================================================================
// Session CRUD
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct SessionsListQuery {
    #[serde(default)]
    pub project_slug: Option<String>,
    #[serde(default)]
    pub workspace_slug: Option<String>,
    /// Filter by plan ID — returns sessions linked to this plan (both runner + manual).
    #[serde(default)]
    pub plan_id: Option<Uuid>,
    /// Filter by task ID — returns sessions linked to this task.
    #[serde(default)]
    pub task_id: Option<Uuid>,
    /// Include detached sessions (spawned by runner/sub-agent). Defaults to false.
    #[serde(default)]
    pub include_detached: bool,
    #[serde(flatten)]
    pub pagination: PaginationParams,
}

/// Where and with what access a stored session runs, for the answer of a resume.
/// A record that cannot be read answers the defaults (project, normal).
async fn stored_place_and_access(
    graph: &dyn crate::neo4j::traits::GraphStore,
    session_id: &str,
) -> (
    crate::neo4j::models::ExecutionPlace,
    crate::chat::provider::policy::SessionAccess,
) {
    let Ok(id) = Uuid::parse_str(session_id) else {
        return Default::default();
    };
    match graph.get_chat_session(id).await {
        Ok(Some(s)) => (s.execution_place, s.access),
        _ => Default::default(),
    }
}

/// What a stored capabilities snapshot says of `images`; `None` when there is no snapshot
/// or it does not say.
fn snapshot_images(capabilities: Option<&serde_json::Value>) -> Option<bool> {
    capabilities?.get("images")?.as_bool()
}

/// Convert a ChatSessionNode to a ChatSession API response (without links).
fn session_node_to_response(s: crate::neo4j::models::ChatSessionNode) -> ChatSession {
    ChatSession {
        id: s.id.to_string(),
        cli_session_id: s.cli_session_id,
        project_slug: s.project_slug,
        workspace_slug: s.workspace_slug,
        cwd: s.cwd,
        title: s.title,
        model: s.model,
        created_at: s.created_at.to_rfc3339(),
        updated_at: s.updated_at.to_rfc3339(),
        message_count: s.message_count,
        total_cost_usd: s.total_cost_usd,
        children_cost_usd: None,
        aggregated_cost_usd: None,
        conversation_id: s.conversation_id,
        preview: s.preview,
        permission_mode: s.permission_mode,
        add_dirs: s.add_dirs,
        spawned_by: s.spawned_by.and_then(|sb| serde_json::from_str(&sb).ok()),
        linked_plans: Vec::new(),
        linked_tasks: Vec::new(),
        linked_rfcs: Vec::new(),
        activity: None,
        provider_id: s.provider_id,
        routing_mode: s.routing_mode,
        routing_pool: s
            .routing_pool
            .as_deref()
            .and_then(|json| serde_json::from_str(json).ok()),
        capabilities: None,
        effective_capabilities: None,
        routed_by: s.routed_by,
        execution_place: s.execution_place,
        access: s.access,
        mirror_of: s.mirror_of,
        // The same predicate the open and the worktree placement use: a blank owner, and the
        // anonymous user of a server without authentication, are nobody.
        has_owner: crate::chat::manager::named_person(s.owner).is_some(),
    }
}

/// Stamp every session in `items` with its live activity, read in ONE pass
/// over the chat manager's in-memory map.
///
/// Why this exists: `is_streaming` is an `AtomicBool` inside `ActiveSession`
/// and nothing writes it to Neo4j, so a listing built from the graph alone
/// cannot say which conversation is working. Clients used to learn it only
/// from `chat_session` CRUD events that happened to arrive while their list
/// was mounted — meaning a reload showed every running conversation as idle.
///
/// Quiet sessions keep `activity: None` so a page of cold sessions is
/// exactly as small on the wire as it was before this field existed.
async fn stamp_activity(state: &OrchestratorState, items: &mut [ChatSession]) {
    let Some(cm) = state.chat_manager.as_ref() else {
        return;
    };
    let snap = cm.live_session_snapshot().await;
    if snap.live.is_empty() {
        return;
    }
    for item in items.iter_mut() {
        if let Ok(id) = item.id.parse::<Uuid>() {
            let activity = snap.activity_for(id);
            if !activity.is_quiet() {
                item.activity = Some(activity);
            }
        }
    }
}

/// Enrich a ChatSession with linked plans/tasks/RFCs from a LinkedSessionInfo.
fn enrich_session_with_links(
    session: &mut ChatSession,
    links: &crate::neo4j::models::LinkedSessionInfo,
) {
    session.linked_plans = links
        .linked_plans
        .iter()
        .map(|p| ChatLinkedPlan {
            id: p.id.to_string(),
            title: p.title.clone(),
            source: p.source.clone(),
        })
        .collect();
    session.linked_tasks = links
        .linked_tasks
        .iter()
        .map(|t| ChatLinkedTask {
            id: t.id.to_string(),
            title: t.title.clone(),
            source: t.source.clone(),
        })
        .collect();
    session.linked_rfcs = links
        .linked_rfcs
        .iter()
        .map(|r| ChatLinkedRfc {
            id: r.id.to_string(),
            title: r.title.clone(),
        })
        .collect();
}

/// GET /api/chat/sessions — List chat sessions
///
/// Supports filtering by `plan_id` or `task_id` (returns linked sessions via dual-path query).
/// When neither is provided, falls back to the standard project_slug/workspace_slug filter.
pub async fn list_sessions(
    State(state): State<OrchestratorState>,
    Query(query): Query<SessionsListQuery>,
) -> Result<Json<PaginatedResponse<ChatSession>>, AppError> {
    query.pagination.validate().map_err(AppError::BadRequest)?;

    let neo4j = state.orchestrator.neo4j();

    // If plan_id or task_id is provided, use the specialized query
    if let Some(plan_id) = query.plan_id {
        let sessions_with_links = neo4j
            .get_sessions_for_plan(plan_id)
            .await
            .map_err(AppError::Internal)?;

        let total = sessions_with_links.len();
        let mut items: Vec<ChatSession> = sessions_with_links
            .into_iter()
            .skip(query.pagination.offset)
            .take(query.pagination.validated_limit())
            .map(|sw| {
                let mut session = session_node_to_response(sw.session);
                enrich_session_with_links(&mut session, &sw.links);
                session
            })
            .collect();
        stamp_activity(&state, &mut items).await;

        return Ok(Json(PaginatedResponse::new(
            items,
            total,
            query.pagination.validated_limit(),
            query.pagination.offset,
        )));
    }

    if let Some(task_id) = query.task_id {
        let sessions_with_links = neo4j
            .get_sessions_for_task(task_id)
            .await
            .map_err(AppError::Internal)?;

        let total = sessions_with_links.len();
        let mut items: Vec<ChatSession> = sessions_with_links
            .into_iter()
            .skip(query.pagination.offset)
            .take(query.pagination.validated_limit())
            .map(|sw| {
                let mut session = session_node_to_response(sw.session);
                enrich_session_with_links(&mut session, &sw.links);
                session
            })
            .collect();
        stamp_activity(&state, &mut items).await;

        return Ok(Json(PaginatedResponse::new(
            items,
            total,
            query.pagination.validated_limit(),
            query.pagination.offset,
        )));
    }

    // Standard list with optional project_slug/workspace_slug filter
    let (sessions, total) = neo4j
        .list_chat_sessions(
            query.project_slug.as_deref(),
            query.workspace_slug.as_deref(),
            query.pagination.validated_limit(),
            query.pagination.offset,
            query.include_detached,
        )
        .await
        .map_err(AppError::Internal)?;

    // Batch-enrich with links
    let session_ids: Vec<Uuid> = sessions.iter().map(|s| s.id).collect();
    let links_map = neo4j
        .get_session_links_batch(&session_ids)
        .await
        .unwrap_or_default();

    let mut items: Vec<ChatSession> = sessions
        .into_iter()
        .map(|s| {
            let sid = s.id;
            let mut session = session_node_to_response(s);
            if let Some(links) = links_map.get(&sid) {
                enrich_session_with_links(&mut session, links);
            }
            session
        })
        .collect();
    stamp_activity(&state, &mut items).await;

    Ok(Json(PaginatedResponse::new(
        items,
        total,
        query.pagination.validated_limit(),
        query.pagination.offset,
    )))
}

/// GET /api/chat/sessions/{id} — Get session details (enriched with linked plans/tasks/RFCs)
pub async fn get_session(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<ChatSession>, AppError> {
    let neo4j = state.orchestrator.neo4j();

    let node = neo4j
        .get_chat_session(session_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Session {} not found", session_id)))?;

    // The frozen capability snapshot rides on the single-session read only.
    let capabilities = node
        .capabilities
        .as_deref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok());
    let snapshot_images = snapshot_images(capabilities.as_ref());
    // PYSR-3b: what its sub-agents spent, and the two together (`total_cost_usd` stays its own).
    let costs = crate::chat::subagents::session_costs(neo4j, &node).await;
    let mut session = session_node_to_response(node);
    session.capabilities = capabilities;
    session.children_cost_usd = Some(costs.children_usd);
    session.aggregated_cost_usd = Some(costs.aggregated_usd);
    // F-R4: what the next turn can really carry, given the routing candidates.
    if let Some(chat_manager) = state.chat_manager.as_ref() {
        session.effective_capabilities = chat_manager
            .effective_capabilities(&session_id.to_string(), snapshot_images)
            .await;
    }

    // Enrich with linked entities (best-effort — don't fail if enrichment fails)
    if let Ok(links) = neo4j.get_session_links(session_id).await {
        enrich_session_with_links(&mut session, &links);
    }

    stamp_activity(&state, std::slice::from_mut(&mut session)).await;

    Ok(Json(session))
}

/// GET /api/chat/sessions/{id}/children — Get child sessions spawned by this session
pub async fn get_session_children(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<Vec<ChatSession>>, AppError> {
    let children = state
        .orchestrator
        .neo4j()
        .get_session_children(session_id)
        .await
        .map_err(AppError::Internal)?;

    let mut items: Vec<ChatSession> = children.into_iter().map(session_node_to_response).collect();
    stamp_activity(&state, &mut items).await;

    Ok(Json(items))
}

/// GET /api/chat/sessions/{id}/tree — Get the full session tree rooted at this session
pub async fn get_session_tree(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<Vec<crate::neo4j::models::SessionTreeNode>>, AppError> {
    let mut tree = state
        .orchestrator
        .neo4j()
        .get_session_tree(&session_id.to_string())
        .await
        .map_err(AppError::Internal)?;
    // Which provider and model ran each node and what it cost, read from the
    // sessions themselves; a session that cannot be read stays unannotated.
    let chat_manager = state.chat_manager.as_ref();
    let mut info = std::collections::HashMap::new();
    for node in &tree {
        if let Ok(id) = node.session_id.parse::<Uuid>() {
            if let Ok(Some(s)) = state.orchestrator.neo4j().get_chat_session(id).await {
                let status = match chat_manager {
                    Some(cm) if cm.is_session_active(&node.session_id).await => {
                        Some("active".to_string())
                    }
                    _ => None,
                };
                info.insert(
                    node.session_id.clone(),
                    crate::chat::tree::NodeInfo {
                        provider_id: s.provider_id,
                        model: Some(s.model),
                        cost_usd: s.total_cost_usd,
                        status,
                        routed_by: s.routed_by,
                    },
                );
            }
        }
    }
    let cap = state
        .chat_manager
        .as_ref()
        .map_or(crate::chat::envelope::MAX_LIVE_CHILDREN, |manager| {
            manager.max_live_children()
        });
    crate::chat::tree::annotate(&mut tree, &info, cap);
    Ok(Json(tree))
}

/// GET /api/chat/runs/{run_id}/costs — the run's two counters (marginal: real
/// spend; notional: subscription / free) and the split by model, provider and
/// task class (A21). An unknown cost is counted apart, never as zero.
pub async fn get_run_costs(
    State(state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<crate::chat::cost::CostReport>, AppError> {
    let executions = state
        .orchestrator
        .neo4j()
        .get_agent_executions_for_run(run_id)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(crate::chat::cost::report(&executions)))
}

/// GET /api/chat/sessions/{id}/usage — the token usage of a conversation, turn by turn:
/// input (not cached), output, cache reads and writes, reasoning, and the cache-hit ratio.
/// Read from the `result` events stored with the turns (every engine, every provider).
pub async fn get_session_usage(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<crate::chat::cost::SessionUsage>, AppError> {
    let neo4j = state.orchestrator.neo4j();
    neo4j
        .get_chat_session(session_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Session {} not found", session_id)))?;
    const PAGE: i64 = 1000;
    let mut results = Vec::new();
    let mut after = -1;
    loop {
        let page = neo4j
            .get_chat_events(session_id, after, PAGE)
            .await
            .map_err(AppError::Internal)?;
        let Some(last) = page.last().map(|e| e.seq) else {
            break;
        };
        results.extend(
            page.iter()
                .filter(|e| e.event_type == "result")
                .filter_map(|e| {
                    Some((
                        e.seq,
                        serde_json::from_str::<serde_json::Value>(&e.data).ok()?,
                    ))
                }),
        );
        if (page.len() as i64) < PAGE || last <= after {
            break;
        }
        after = last;
    }
    Ok(Json(crate::chat::cost::session_usage(
        results.iter().map(|(seq, data)| (*seq, data)),
    )))
}

/// GET /api/chat/runs/{run_id}/sessions — Get all sessions for a PlanRun
pub async fn get_run_sessions(
    State(state): State<OrchestratorState>,
    Path(run_id): Path<Uuid>,
) -> Result<Json<Vec<crate::neo4j::models::SessionInfo>>, AppError> {
    let sessions = state
        .orchestrator
        .neo4j()
        .get_run_sessions(run_id)
        .await
        .map_err(AppError::Internal)?;
    Ok(Json(sessions))
}

/// DELETE /api/chat/sessions/{id} — Delete a session
pub async fn delete_session(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    // The chat manager closes the session if it runs and removes what it keeps on
    // disk (a native session's transcript) before the node.
    let deleted = match &state.chat_manager {
        Some(chat_manager) => chat_manager.delete_session(session_id).await,
        None => {
            state
                .orchestrator
                .neo4j()
                .delete_chat_session(session_id)
                .await
        }
    }
    .map_err(AppError::Internal)?;

    if deleted {
        // Emit CRUD event for live refresh
        state.event_bus.emit(CrudEvent::new(
            EntityType::ChatSession,
            CrudAction::Deleted,
            session_id.to_string(),
        ));

        Ok(Json(serde_json::json!({ "deleted": true })))
    } else {
        Err(AppError::NotFound(format!(
            "Session {} not found",
            session_id
        )))
    }
}

/// POST /api/chat/sessions/{id}/close — Close a live session WITHOUT deleting it.
///
/// Interrupts the running turn, disconnects the CLI and removes the session from
/// the live map (freeing its envelope slot), but keeps the node and its
/// transcript: a later message resumes it. Distinct from DELETE, which removes
/// the node. This is the explicit closure a delegated session needs when its
/// provider process died and no turn is left to end it (ZOMBIE-CLI).
pub async fn close_session(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let Some(chat_manager) = state.chat_manager.as_ref() else {
        // Without a live manager nothing is running; there is nothing to close.
        return Ok(Json(serde_json::json!({
            "closed": false,
            "reason": "no live chat manager",
        })));
    };
    let session_id_str = session_id.to_string();
    match chat_manager.close_session(&session_id_str).await {
        Ok(()) => {
            // The node survives but its live state changed: tell the UI to refresh.
            state.event_bus.emit(CrudEvent::new(
                EntityType::ChatSession,
                CrudAction::Updated,
                session_id.to_string(),
            ));
        }
        Err(error) if error.is::<crate::chat::manager::SessionNotActive>() => {
            if state
                .orchestrator
                .neo4j_arc()
                .get_chat_session(session_id)
                .await
                .map_err(AppError::Internal)?
                .is_none()
            {
                return Err(AppError::NotFound(format!(
                    "Session {session_id} not found"
                )));
            }
            if chat_manager.live_on_another_instance(&session_id_str).await {
                return Err(AppError::Conflict(format!(
                    "Session {session_id} is active on another instance"
                )));
            }
        }
        Err(error) => return Err(AppError::Internal(error)),
    };
    Ok(Json(serde_json::json!({ "closed": true })))
}

// ============================================================================
// Cancel running tools (T3 of plan 28e9afe3)
// ============================================================================

/// POST /api/chat/sessions/{id}/cancel-tools — Kill the currently-running
/// tool subprocess(es) of a session WITHOUT ending the LLM turn.
///
/// Sends `SIGINT` to every descendant of the CLI process. The running
/// shell child (find, npm install, …) exits with code 130, BashTool
/// returns a normal `tool_result` with `isError: true`, and the agent's
/// turn continues — it can decide to call another tool, abandon, retry…
///
/// Distinct from the existing interrupt mechanism, which ends the turn
/// (sets `interrupt_flag` + sends the SDK control_request `interrupt`
/// that triggers `QueryEngine.abortController.abort()` in the CLI).
/// See decision `d2bf0e7b` of plan 28e9afe3 for the empirical analysis
/// behind this distinction.
///
/// ## Response codes
///
/// **200** with `CancelToolsResult { cli_pid, killed_pids, capped }` when the
/// instance holding the session acted (here or over NATS). The frontend distinguishes:
/// - `capped: false, !killed_pids.is_empty()` → tool(s) cancelled OK
/// - `capped: false, killed_pids.is_empty()` → no tool was running
///   (agent thinking, between turns) — silently no-op
/// - `capped: true` → rate cap hit (10/60s/session), display a
///   "slow down" toast and disable the button briefly
///
/// Otherwise a typed body `{error, code, retryable}` (`cancel_error`): 422
/// `unsupported` (the provider cannot: Claude Code over SSH), 409
/// `owner_unreachable` (no instance holds the session live — with or without
/// NATS), 504 `owner_timeout` (`retryable: false` here: a late cancel may have
/// happened, a retry would stop tools started since), 410 `session_gone`
/// (retryable: the session moved), 502 `owner_protocol` / `owner_failed` /
/// `relay_failed`.
///
/// **404** — `chat_manager` not configured (server not started with
/// chat support).
///
/// (Rationale for 200-not-429 on cap: matches existing PO patterns
/// like `cancel_run` which returns 200 with structured body. Avoids
/// adding an `AppError::TooManyRequests` variant just for one
/// endpoint.)
///
/// ## Cross-instance routing
///
/// If the session lives on another instance, the request goes over NATS
/// (`events.chat.{id}.cancel_tools`, request/reply, `chat::cancel_relay`) and
/// the answer is the owner's: what it stopped (its `cli_pid`, `killed_pids`),
/// or its typed refusal / the typed reason there is none (above).
pub async fn cancel_tools(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;

    let result = chat_manager
        .cancel_running_tools(&session_id.to_string())
        .await
        // A provider that cannot stop tools (Claude Code over SSH: no `tool_cancel`)
        // is a typed refusal (422 `unsupported`), never a 500 nor a success; so is
        // a session another instance holds and does not answer for (`cancel_error`).
        .map_err(cancel_error)?;

    Ok(Json(serde_json::to_value(&result).unwrap_or_default()))
}

// ============================================================================
// Interrupt (REST fallback for the WebSocket `interrupt` frame)
// ============================================================================

/// Body of `POST /api/chat/sessions/{id}/interrupt`. Entirely optional —
/// an absent body, or `{}`, means "stop everything".
#[derive(Debug, Deserialize, Default)]
pub struct InterruptRequest {
    /// `"turn_and_tools"` (default) ends the turn and SIGINTs every
    /// descendant of the CLI. `"turn"` ends the turn only, leaving
    /// background subprocesses (`Bash`/`Monitor`) alive.
    #[serde(default)]
    pub scope: Option<String>,
    /// Also stop every descendant session (delegations). The answer then
    /// carries `cascade: { stopped, total }`.
    #[serde(default)]
    pub cascade: Option<bool>,
}

/// POST /api/chat/sessions/{id}/interrupt — End the current turn of a
/// session.
///
/// ## Why this exists
///
/// Interrupting used to be reachable **only** through the WebSocket frame
/// `{"type":"interrupt"}` (`ws_chat_handler.rs`). That made Stop depend on
/// a healthy socket, which is exactly the condition that fails: when the
/// chat WS drops on a route change, `ChatWebSocket.send()` returns `false`,
/// the frontend dropped the return value, and the interrupt vanished with
/// no error anywhere. Meanwhile the frontend had *already* been calling
/// this very path (`chatApi.interruptSession`) for detached runs and child
/// sessions — into a 404, swallowed by four empty `catch` blocks.
///
/// So this endpoint is both the missing route those callers expected and
/// the transport-independent fallback the composer's Stop button needs.
///
/// ## Response
///
/// Always **200** with an `InterruptOutcome`. Read `delivered`:
/// - `true` — a live local turn was interrupted.
/// - `false` with `routed: "nats"` — not local; published for whichever
///   instance owns the session.
/// - `false` with `routed: "none"` — nothing was stopped anywhere. The UI
///   should clear its "Stopping…" state rather than spin forever.
///
/// **400** — unknown `scope`. **404** — `chat_manager` not configured.
pub async fn interrupt_session(
    State(state): State<OrchestratorState>,
    Path(session_id): Path<Uuid>,
    body: Option<Json<InterruptRequest>>,
) -> Result<Json<serde_json::Value>, AppError> {
    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;

    let (scope, cascade) = match body {
        Some(Json(b)) => (
            b.scope.unwrap_or_else(|| "turn_and_tools".to_string()),
            b.cascade.unwrap_or(false),
        ),
        None => ("turn_and_tools".to_string(), false),
    };

    let kill_tools = match scope.as_str() {
        "turn_and_tools" => true,
        "turn" => false,
        other => {
            return Err(AppError::BadRequest(format!(
                "unknown interrupt scope '{other}' (expected 'turn' or 'turn_and_tools')"
            )));
        }
    };

    // Descendants first (leaves before parents), so a parent never gets the
    // time to start a new child while its subtree is being stopped.
    let cascade_report = if cascade {
        let mut descendants = Vec::new();
        let mut frontier = vec![session_id];
        let mut seen = std::collections::HashSet::from([session_id]);
        while let Some(parent) = frontier.pop() {
            let children = state
                .orchestrator
                .neo4j()
                .get_session_children(parent)
                .await
                .map_err(AppError::Internal)?;
            for child in children {
                if seen.insert(child.id) {
                    descendants.push(child.id);
                    frontier.push(child.id);
                }
            }
        }
        let total = descendants.len();
        let mut stopped = 0usize;
        for id in descendants.into_iter().rev() {
            let sid = id.to_string();
            if chat_manager.is_session_active(&sid).await
                && chat_manager
                    .interrupt_scoped(&sid, kill_tools)
                    .await
                    .is_ok()
            {
                stopped += 1;
            }
        }
        Some(serde_json::json!({ "stopped": stopped, "total": total }))
    } else {
        None
    };

    let outcome = chat_manager
        .interrupt_scoped(&session_id.to_string(), kill_tools)
        .await
        .map_err(AppError::Internal)?;

    let mut body = serde_json::to_value(&outcome).unwrap_or_default();
    if let (Some(report), Some(obj)) = (cascade_report, body.as_object_mut()) {
        obj.insert("cascade".to_string(), report);
    }
    Ok(Json(body))
}

// ============================================================================
// Sub-agent of the caller (AUTO-SUB: the substitute of a Claude Code parent's `Task`)
// ============================================================================

/// Body of `POST /api/chat/subagents`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSubagentBody {
    /// The task, in full: the sub-agent's first message (it sees nothing else).
    pub prompt: String,
    /// A short description (3-5 words).
    #[serde(default)]
    pub description: Option<String>,
    /// The kind of agent asked for (`.claude/agents`, the registry): passed through.
    #[serde(default)]
    pub subagent_type: Option<String>,
    /// The caller's OWN session, when it says it: any other id is refused. The parent is
    /// never read from the body — it is the session the caller's token is bound to.
    #[serde(default)]
    pub session_id: Option<String>,
}

/// The parent of a `run_subagent` call: the caller's own session, never another. A person
/// (no session behind the call) has no sub-agent to run, and a session that names another
/// one is refused.
fn subagent_parent(
    caller: &crate::chat::envelope::SpawnCaller,
    named: Option<&str>,
) -> Result<String, AppError> {
    use crate::chat::envelope::SpawnCaller;
    let SpawnCaller::Agent { session_id, .. } = caller else {
        return Err(AppError::Forbidden(
            "run_subagent is a chat session's sub-agent tool: only a session's own MCP server \
             may call it"
                .into(),
        ));
    };
    match named.map(str::trim).filter(|s| !s.is_empty()) {
        Some(named) if named != session_id => Err(AppError::Forbidden(format!(
            "a session runs its own sub-agents only: this call comes from session {session_id}, \
             not {named}"
        ))),
        _ => Ok(session_id.clone()),
    }
}

/// POST /api/chat/subagents — Launch a sub-agent of the CALLER's session, in the background,
/// routed by the conversation's Auto routing like a native parent's `Agent` call
/// ([`crate::chat::subagent_takeover`]). Answers as soon as the child is live:
/// `{child_session_id, provider, model, tool_use_id, status: "launched"}`. The child's report
/// reaches the parent later as a `<task-notification>`.
///
/// **403** — a person (no session token), or a session naming another session.
/// **400** — empty prompt. **409** — the sub-agent could not start (envelope, cap of live
/// children, no candidate…), with the reason.
pub async fn run_subagent(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<RunSubagentBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::chat::envelope;
    let caller = envelope::identify_caller(
        claims.as_ref().map(|c| &c.0),
        envelope::session_header(&headers),
        state.auth_config.is_some(),
    )?;
    let parent = subagent_parent(&caller, body.session_id.as_deref())?;
    // Keep the permission ceiling signed when this MCP token was issued. The live
    // parent's mode may have been raised since then; that cannot raise this token.
    let token_ceiling = match &caller {
        envelope::SpawnCaller::Agent { token_ceiling, .. } => token_ceiling.as_deref(),
        envelope::SpawnCaller::Human => None, // subagent_parent already refuses this.
    };
    if body.prompt.trim().is_empty() {
        return Err(AppError::BadRequest(
            "prompt is required: everything the sub-agent needs".into(),
        ));
    }
    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;
    // A REST call has no tool_use_id of the model's: one is minted, and lands in the child's
    // `spawned_by.tool_use_id` and in the `<task-notification>` that reports it.
    let mut request = nexus_claude::agent::SubagentRequest::new(
        format!("po_sub_{}", Uuid::new_v4().simple()),
        body.prompt,
    );
    request.description = body.description.filter(|d| !d.trim().is_empty());
    request.subagent_type = body.subagent_type.filter(|t| !t.trim().is_empty());
    let launched = std::sync::Arc::clone(chat_manager)
        .launch_subagent(&parent, claims.map(|c| c.0), &request, token_ceiling)
        .await
        .map_err(AppError::Conflict)?;
    Ok(Json(serde_json::json!({
        "child_session_id": launched.child_session_id,
        "provider": launched.provider,
        "model": launched.model,
        "tool_use_id": launched.tool_use_id,
        "status": "launched",
        "report": "arrives later in this conversation as a <task-notification> message",
    })))
}

// ============================================================================
// Action routes: answer a permission, send a message (REST twins of the WS frames)
// ============================================================================

/// Body of `POST /api/chat/sessions/{id}/permissions/{request_id}`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionAnswerRequest {
    pub allow: bool,
    /// How long an approval lasts: `once` (absent), `session`, `always`.
    #[serde(default)]
    pub scope: crate::chat::types::PermissionAnswerScope,
}

/// Body of `POST /api/chat/sessions/{id}/messages`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendMessageRequest {
    pub content: String,
    /// Ids of documents already uploaded through `POST /api/documents`.
    #[serde(default)]
    pub attachments: Vec<Uuid>,
    /// References the message points at (`{kind, id}` objects). Checked and
    /// folded into the message by `refs::compose`; ignored when `refs_v1` is off.
    #[serde(default)]
    pub refs: Vec<serde_json::Value>,
}

/// The person a lasting-rule route serves: a signed-in PERSON with their own session
/// token (P11b, "human routes only"). An agent session's token, an MCP token, the
/// server's account and the anonymous user are refused: an agent never lists nor
/// revokes the approvals of its person (it cannot add any either: a lasting rule only
/// comes from that person answering a permission request of their own session).
fn lasting_rules_person(
    claims: &Option<axum::Extension<crate::auth::jwt::Claims>>,
) -> Result<String, AppError> {
    match claims {
        Some(axum::Extension(c)) if c.may_keep_lasting_approvals() => Ok(c.sub.clone()),
        Some(_) => Err(AppError::Forbidden(
            "lasting permission rules are managed by their person only, signed in".to_string(),
        )),
        None => Err(AppError::Unauthorized(
            "sign in to manage your lasting permission rules".to_string(),
        )),
    }
}

/// Query of `GET /api/chat/permission-rules`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionRulesQuery {
    /// Only the rules of this project (slug).
    #[serde(default)]
    pub project: Option<String>,
}

/// One lasting rule as `GET /api/chat/permission-rules` lists it.
#[derive(Debug, Serialize)]
pub struct PermissionRuleView {
    pub id: Uuid,
    pub project: String,
    /// The project's root directory (canonical) it is bound to: it only covers a call of a
    /// session running in that very directory.
    pub root: String,
    /// The call asked to run outside the sandbox. Never kept by this server (refused for
    /// good), shown should a rule file say so.
    pub sandbox_disabled: bool,
    /// The engine it holds on: `claude_code` (the Claude Code CLI) or `native`.
    pub engine: String,
    pub tool: String,
    /// What it covers, as the decisions say it (`Bash: cat (arguments variables)`).
    pub rule: String,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub session_id: Option<String>,
    /// Whether the backend's comparator still grants it, decided as a session of its project
    /// would (a rule edited by hand, one whose read-only declaration was withdrawn or is
    /// redefined by the project's `.mcp.json` is listed but holds nothing). It still needs
    /// a session running in its root to apply.
    pub holds: bool,
}

/// GET /api/chat/permission-rules[?project=<slug>]
///
/// The caller's lasting approvals (`always`, P11b), newest first. Human route only
/// (a person signed in with their own session token).
///
/// - **200** `{ "enabled": bool, "rules": [PermissionRuleView] }` — `enabled: false` when
///   this server keeps no lasting approval (`always` is then never offered).
/// - **401** — not signed in. **403** — an agent's, an MCP or the server's token.
pub async fn list_permission_rules(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    Query(query): Query<PermissionRulesQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let person = lasting_rules_person(&claims)?;
    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;
    let Some(store) = chat_manager.lasting_rule_store() else {
        return Ok(Json(serde_json::json!({ "enabled": false, "rules": [] })));
    };
    let declared = chat_manager.config.read_only_mcp_tools.clone();
    let mut rules: Vec<PermissionRuleView> =
        tokio::task::spawn_blocking(move || store.rules(&person))
            .await
            .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?
            .into_iter()
            .filter(|r| query.project.as_ref().is_none_or(|p| *p == r.project))
            .map(|r| PermissionRuleView {
                // Decided as a session of that project would decide it: the declared
                // read-only MCP tools its `.mcp.json` does not redefine (review of #714,
                // N2); a rule with no root (older format) holds nothing.
                holds: !r.root.is_empty()
                    && r.grant(&crate::chat::session_grants::declarations_for_project(
                        &declared,
                        Some(std::path::Path::new(&r.root)),
                    ))
                    .is_some(),
                sandbox_disabled: r
                    .input
                    .get("dangerouslyDisableSandbox")
                    .is_some_and(|v| !v.is_null() && *v != serde_json::Value::Bool(false)),
                id: r.id,
                project: r.project,
                root: r.root,
                engine: r.asker,
                tool: r.tool,
                rule: r.rule,
                created_at: r.created_at,
                session_id: r.session_id,
            })
            .collect();
    rules.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(Json(serde_json::json!({ "enabled": true, "rules": rules })))
}

/// DELETE /api/chat/permission-rules/{id}
///
/// Revokes one of the caller's lasting approvals: from the next request on, the call it
/// covered is asked again, in every session (the rules are read at each request).
///
/// - **204** — revoked. **404** — no such rule of the caller (or none kept here).
/// - **401** / **403** — as for the list.
pub async fn revoke_permission_rule(
    State(state): State<OrchestratorState>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    Path(id): Path<Uuid>,
) -> Result<axum::http::StatusCode, AppError> {
    let person = lasting_rules_person(&claims)?;
    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;
    let store = chat_manager
        .lasting_rule_store()
        .ok_or_else(|| AppError::NotFound(format!("no lasting permission rule {id}")))?;
    let revoked = tokio::task::spawn_blocking(move || store.revoke(&person, id))
        .await
        .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?
        .map_err(|e| AppError::Internal(anyhow::anyhow!(e)))?;
    if revoked {
        Ok(axum::http::StatusCode::NO_CONTENT)
    } else {
        Err(AppError::NotFound(format!(
            "no lasting permission rule {id}"
        )))
    }
}

const PERMISSION_GONE_REASON: &str = "le CLI qui demandait s'est arrêté ; continue par un message \
     (POST .../messages)";

/// POST /api/chat/sessions/{id}/permissions/{request_id} `{ "allow": bool, "scope"?: "once" | "session" | "always" }`
///
/// REST twin of the WS `permission_response` frame: both go through
/// `ChatManager::route_permission_response`, so there is one routing.
///
/// - **200** `{ "routed": "local" | "remote" }` — delivered to the CLI.
/// - **400** `permission_scope_unsupported` — the session does not offer that scope
///   (`capabilities.permission_scopes`); nothing was answered, the request still waits.
/// - **403** — the session belongs to another person (`ChatSessionNode::owner`).
/// - **404** — unknown session, or no such permission request on it.
/// - **409** — the request was already decided (double click, two tabs).
/// - **410** — the CLI that asked is gone; the answer is REFUSED, never
///   silently dropped. Continue with `POST .../messages`.
pub async fn respond_permission(
    State(state): State<OrchestratorState>,
    Path((session_id, request_id)): Path<(Uuid, String)>,
    claims: Option<axum::Extension<crate::auth::jwt::Claims>>,
    Json(body): Json<PermissionAnswerRequest>,
) -> Result<Json<serde_json::Value>, AppError> {
    use crate::chat::attention::{PermissionStatus, permission_status};
    use crate::chat::manager::PermissionDeliveryError;

    let chat_manager = state.chat_manager.as_ref().ok_or_else(|| {
        AppError::NotFound("chat_manager not configured on this server".to_string())
    })?;
    if request_id.trim().is_empty() {
        return Err(AppError::BadRequest("request_id must not be empty".into()));
    }
    let neo4j = state.orchestrator.neo4j();
    let session = neo4j
        .get_chat_session(session_id)
        .await
        .map_err(AppError::Internal)?
        .ok_or_else(|| AppError::NotFound(format!("Session {} not found", session_id)))?;
    // A read-only mirror of a Claude Code sub-agent (P18c) is answered in its parent.
    if session.mirror_of.is_some() {
        return Err(AppError::Provider(Box::new(
            crate::chat::mirror::MirrorReadOnly::failure(),
        )));
    }
    // Only the person the session belongs to answers it (review #679 finding 6): another
    // signed-in user could otherwise approve, or grant for the session, a call in someone
    // else's conversation. A caller without claims (authentication off) is nobody: a
    // session that has an owner is refused, as on the WebSocket (which carries the
    // anonymous user then); a session without one is answered as before.
    let caller = claims
        .as_ref()
        .map_or("", |axum::Extension(c)| c.sub.as_str());
    if !session.answerable_by(caller) {
        return Err(AppError::Forbidden(
            "only the person this conversation belongs to can answer its permission requests"
                .to_string(),
        ));
    }
    // A lasting approval only from the person, signed in with their own session token (review
    // of #714, S1): an MCP token or the server's account answers once or for the session.
    if body.allow
        && body.scope == crate::chat::types::PermissionAnswerScope::Always
        && !claims
            .as_ref()
            .is_some_and(|axum::Extension(c)| c.may_keep_lasting_approvals())
    {
        return Err(AppError::Forbidden(
            "only the person, signed in with their own session, can allow a call for good"
                .to_string(),
        ));
    }

    let status = |events: Vec<crate::neo4j::models::ChatEventRecord>| {
        permission_status(&events, &request_id)
    };
    let stored = || async {
        neo4j
            .get_attention_events(&[session_id])
            .await
            .map(status)
            .map_err(AppError::Internal)
    };
    let already = || {
        AppError::Conflict(format!(
            "permission request {request_id} was already decided"
        ))
    };

    // A decision already stored wins over everything: a second click on a
    // session that has since died is still "already decided", not "gone".
    if stored().await? == PermissionStatus::Decided {
        return Err(already());
    }

    match chat_manager
        .route_permission_response(
            &session_id.to_string(),
            &request_id,
            body.allow,
            body.scope,
            true,
        )
        .await
    {
        Ok(route) => Ok(Json(serde_json::json!({ "routed": route }))),
        Err(PermissionDeliveryError::SessionDead(_)) => {
            Err(AppError::Gone(PERMISSION_GONE_REASON.to_string()))
        }
        Err(PermissionDeliveryError::NotPending) => {
            // Alive CLI, request not waiting: decided a moment ago (race with
            // the persisted decision) or never asked.
            match stored().await? {
                PermissionStatus::Unknown => Err(AppError::NotFound(format!(
                    "no permission request {request_id} on session {session_id}"
                ))),
                _ => Err(already()),
            }
        }
        Err(PermissionDeliveryError::ScopeUnsupported(scope)) => {
            Err(AppError::BadRequest(format!(
                "{}: this session cannot keep a permission for the scope '{}'",
                crate::chat::manager::PERMISSION_SCOPE_UNSUPPORTED_RPC,
                scope.as_str()
            )))
        }
        Err(PermissionDeliveryError::Failed(e)) => Err(AppError::Internal(e)),
    }
}

/// POST /api/chat/sessions/{id}/messages `{ "content": "…" }`
///
/// REST twin of the WS `user_message` frame, same routing
/// (`ChatManager::route_user_message`): local CLI → owning instance →
/// `resume_session`. A message to a dead session therefore respawns the CLI
/// and KEEPS the session's identity and links. This is also THE way to ans…52172 tokens truncated…sion: &str) -> SpawnCaller {
        SpawnCaller::Agent {
            session_id: session.into(),
            token_ceiling: None,
        }
    }

    #[test]
    fn a_person_has_no_sub_agent_to_run() {
        let err = subagent_parent(&SpawnCaller::Human, None).unwrap_err();
        assert!(matches!(err, AppError::Forbidden(_)), "{err:?}");
        // Naming a session does not make a person one.
        let err = subagent_parent(&SpawnCaller::Human, Some(OWN)).unwrap_err();
        assert!(matches!(err, AppError::Forbidden(_)), "{err:?}");
    }

    #[test]
    fn a_session_runs_its_own_sub_agents_only() {
        assert_eq!(subagent_parent(&agent(OWN), None).unwrap(), OWN);
        assert_eq!(subagent_parent(&agent(OWN), Some(OWN)).unwrap(), OWN);
        assert_eq!(subagent_parent(&agent(OWN), Some("  ")).unwrap(), OWN);
        let err = subagent_parent(&agent(OWN), Some(FOREIGN)).unwrap_err();
        assert!(
            matches!(&err, AppError::Forbidden(why) if why.contains(FOREIGN)),
            "{err:?}"
        );
    }
}

#[cfg(test)]
mod switch_provider_tests {
    use super::*;
    use crate::chat::types::SwitchProviderError;
    #[test]
    fn an_unknown_session_is_a_404_that_names_it() {
        let err = switch_error(anyhow::Error::new(SwitchProviderError::NotFound), "abc");
        assert!(
            matches!(&err, AppError::NotFound(m) if m.contains("abc")),
            "{err:?}"
        );
    }

    #[test]
    fn an_invalid_session_id_is_a_400_with_its_reason() {
        let refusal = SwitchProviderError::InvalidSession;
        let text = refusal.to_string();
        let err = switch_error(anyhow::Error::new(refusal), "abc");
        assert!(
            matches!(&err, AppError::BadRequest(m) if *m == text),
            "{err:?}"
        );
    }

    /// The body of a coded refusal, as the client reads it.
    fn coded(refusal: SwitchProviderError) -> serde_json::Value {
        match switch_error(anyhow::Error::new(refusal), "abc") {
            AppError::Provider(failure) => {
                assert_eq!(failure.status, 400);
                failure.to_json()
            }
            other => panic!("a typed refusal is expected: {other:?}"),
        }
    }

    #[test]
    fn an_empty_message_is_a_400_coded_empty_message_with_its_wording_kept() {
        let body = coded(SwitchProviderError::EmptyMessage);
        assert_eq!(body["code"], "empty_message");
        assert_eq!(
            body["error"],
            "a message is needed to continue the conversation on the new provider"
        );
        assert_eq!(body["retryable"], false);
    }

    #[test]
    fn the_same_provider_is_a_400_coded_same_provider_with_its_wording_kept() {
        let body = coded(SwitchProviderError::SameProvider("local".into()));
        assert_eq!(body["code"], "same_provider");
        assert_eq!(
            body["error"],
            "the session is already on 'local': change its model instead"
        );
        assert_eq!(body["provider_id"], "local");
        assert_eq!(body["retryable"], false);
    }

    #[test]
    fn a_failure_of_opening_the_new_session_keeps_its_typed_status() {
        let open_failure = || {
            anyhow::Error::new(nexus_claude::agent::ProviderError::invalid(
                "no default model",
            ))
        };
        let kept = AppError::from_open_error(open_failure(), None);
        let told = switch_error(open_failure(), "abc");
        assert_eq!(
            format!("{told:?}"),
            format!("{kept:?}"),
            "an open failure must reach the client exactly as create_session tells it"
        );
        // And it is not one of the switch's own answers.
        assert!(!matches!(&told, AppError::NotFound(_)), "{told:?}");
    }
}

/// The HTTP answer of a cancel (`cancel-tools`, `cancel-task`) that did not
/// happen: the provider's refusal (`unsupported` 422, …, `chat::provider::errors`)
/// or why the instance holding the session gave no answer
/// (`chat::cancel_relay::CancelRelayError`: `owner_unreachable` 409,
/// `owner_timeout` 504, `session_gone` 410, `owner_protocol` / `owner_failed` 502).
/// Anything else is a 500.
pub(crate) fn cancel_error(error: anyhow::Error) -> AppError {
    use crate::chat::cancel_relay::CancelRelayError;
    if let Some(relay) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<CancelRelayError>())
    {
        let failure = relay.failure();
        tracing::warn!(code = failure.code, error = %error, "cancel: no answer from the instance holding the session");
        return AppError::Provider(Box::new(failure));
    }
    match crate::chat::provider::errors::classify_open_error(&error, None) {
        Some(failure) => {
            tracing::warn!(code = failure.code, error = %error, "cancel refused by the provider");
            AppError::Provider(Box::new(failure))
        }
        None => AppError::Internal(error),
    }
}

#[cfg(test)]
mod file_scope_lift_tests {
    use super::person_lifts_file_scope;
    use crate::auth::jwt::{Claims, TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
    use crate::chat::envelope::SpawnCaller;
    use crate::chat::types::ChatRequest;
    fn person() -> Claims {
        Claims {
            sub: uuid::Uuid::new_v4().to_string(),
            email: "me@example.com".into(),
            ..Claims::anonymous()
        }
    }

    fn opening(claims: Option<Claims>, mode: Option<&str>) -> ChatRequest {
        ChatRequest {
            user_claims: claims,
            permission_mode: mode.map(str::to_owned),
            ..Default::default()
        }
    }

    /// Decision fce98b8a: only a person opening a NEW session with trust named explicitly lifts
    /// its file scope. A long-lived MCP token (classified as a person by `identify_caller`), an
    /// agent session, the server's account, the anonymous user, an agent caller, a resume and a
    /// mode left to the default never do.
    #[test]
    fn only_a_person_opening_a_session_in_trust_lifts_its_file_scope() {
        let human = SpawnCaller::Human;
        for mode in ["trust", "bypassPermissions"] {
            assert!(
                person_lifts_file_scope(&human, &opening(Some(person()), Some(mode))),
                "{mode}"
            );
        }
        for mode in [
            None,
            Some("default"),
            Some("acceptEdits"),
            Some("auto"),
            Some("plan"),
        ] {
            assert!(
                !person_lifts_file_scope(&human, &opening(Some(person()), mode)),
                "{mode:?}"
            );
        }
        let mcp = Claims {
            token_type: Some(TOKEN_TYPE_MCP.into()),
            ..person()
        };
        let agent = Claims {
            token_type: Some(TOKEN_TYPE_AGENT_SESSION.into()),
            ..person()
        };
        for (who, claims) in [
            ("mcp token", Some(mcp)),
            ("agent session", Some(agent)),
            (
                "service account",
                Some(Claims::service_account("runner-agent:x")),
            ),
            ("anonymous", Some(Claims::anonymous())),
            ("no claims", None),
        ] {
            assert!(
                !person_lifts_file_scope(&human, &opening(claims, Some("trust"))),
                "{who}"
            );
        }
        let caller = SpawnCaller::Agent {
            session_id: uuid::Uuid::new_v4().to_string(),
            token_ceiling: None,
        };
        assert!(!person_lifts_file_scope(
            &caller,
            &opening(Some(person()), Some("trust"))
        ));
        let resume = ChatRequest {
            session_id: Some(uuid::Uuid::new_v4().to_string()),
            ..opening(Some(person()), Some("trust"))
        };
        assert!(!person_lifts_file_scope(&human, &resume));
    }

    /// The request body cannot set the flag: it is not deserialised.
    #[test]
    fn the_request_body_cannot_lift_the_file_scope() {
        let request: ChatRequest = serde_json::from_value(serde_json::json!({
            "message": "go",
            "cwd": "/tmp",
            "permission_mode": "trust",
            "file_scope_lifted": true,
        }))
        .unwrap();
        assert!(!request.file_scope_lifted);
    }
}

// ============================================================================
// Context anchors of a conversation (T4 of plan 09c88ffe)
// ============================================================================

/// The anchors API of a conversation (T4 of plan 09c88ffe): list, add, change
/// the role of and remove the context anchors of a chat session, and the
/// reverse read — the conversations anchored on an entity — paginated.
///
/// Rules this layer adds to those of [`crate::chat::anchor`]:
///
/// - **Who placed the anchor comes from the authenticated principal, never from
///   the body.** A person's own session token places as `user`; an agent
///   session's token, an MCP token, a vault token, the server's account and the
///   anonymous user place as `agent` ([`anchor_principal`]). The body has no
///   `by` / `placed_by` / `inferred` / `confidence` field: such keys are
///   ignored. That matters because only a `user` anchor on a project or a
///   workspace opens that project to the conversation (decision 75e160f4).
/// - **Idempotent add.** The same target twice is one anchor: the second call
///   answers `200` with the existing anchor and writes nothing (no journal entry,
///   no version bump, no event).
/// - **Optimistic concurrency on the whole set.** Every answer carries the
///   version of the anchor set in `ETag` (`"<n>"`); a mutation sent with
///   `If-Match: "<n>"` is refused with `409` and the current set when the set has
///   changed since. The check and the write are one transaction in the store.
/// - **Live updates.** Every committed change emits a CRUD event
///   (`chat_session` / `updated`, payload `anchors`) on `/ws/events`; the channel
///   is the shared CRUD stream, no entity id in any channel name.
/// - An agent session's token writes only on its own session or a session it
///   spawned (the `require_auth` middleware, rule 4d).
pub mod anchors {
    use super::{session_node_to_response, stamp_activity};
    use crate::api::handlers::{AppError, OrchestratorState};
    use crate::auth::jwt::Claims;
    use crate::chat::anchor::{
        Anchor, AnchorActor, AnchorError, AnchorOp, AnchorRole, AnchorSet, AnchorSetChange,
        AnchorState, AnchorTargetType, NewAnchor, validate_target_id,
    };
    use crate::chat::types::ChatSession;
    use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
    use axum::Json;
    use axum::extract::{Path, Query, State};
    use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
    use axum::response::{IntoResponse, Response};
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeSet;
    use uuid::Uuid;

    /// Largest page of the reverse read.
    pub const MAX_PAGE: usize = 100;
    /// Page of the reverse read when the caller names none.
    pub const DEFAULT_PAGE: usize = 20;

    /// Who is placing or changing an anchor, as recorded on it.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct AnchorPrincipal {
        pub by: AnchorActor,
        /// Free-form identity journaled with the change (never a secret).
        pub actor: String,
    }

    /// The actor of an anchor change, derived from the authenticated principal
    /// ONLY. `user` for a person signed in with their own session token (with
    /// authentication off: any caller that does not present itself as a chat
    /// session through `X-Session-Id`, as [`crate::chat::envelope::identify_caller`]
    /// does); `agent` for everything else.
    pub fn anchor_principal(
        claims: Option<&Claims>,
        session_header: Option<&str>,
        auth_enabled: bool,
    ) -> AnchorPrincipal {
        let agent = |actor: String| AnchorPrincipal {
            by: AnchorActor::Agent,
            actor,
        };
        if let Some(c) = claims.filter(|c| c.is_agent_session()) {
            let sid = crate::auth::jwt::agent_session_binding(c)
                .map(|b| b.session_id)
                .unwrap_or_default();
            return agent(format!("agent_session:{sid}"));
        }
        if !auth_enabled {
            if let Some(sid) = session_header.map(str::trim).filter(|s| !s.is_empty()) {
                return agent(format!("agent_session:{sid}"));
            }
            return AnchorPrincipal {
                by: AnchorActor::User,
                actor: format!("user:{}", claims.map(|c| c.sub.as_str()).unwrap_or("local")),
            };
        }
        match claims {
            Some(c) if c.may_keep_lasting_approvals() => AnchorPrincipal {
                by: AnchorActor::User,
                actor: format!("user:{}", c.sub),
            },
            Some(c) if c.is_mcp_token() => agent(format!("mcp_token:{}", c.sub)),
            Some(c) => agent(format!("token:{}", c.sub)),
            None => agent("unauthenticated".to_string()),
        }
    }

    fn principal_of(
        state: &OrchestratorState,
        claims: &Option<axum::Extension<Claims>>,
        headers: &HeaderMap,
    ) -> AnchorPrincipal {
        anchor_principal(
            claims.as_ref().map(|c| &c.0),
            crate::chat::envelope::session_header(headers),
            state.auth_config.is_some(),
        )
    }

    // ============================================================================
    // Wire types
    // ============================================================================

    /// The anchors of a session and the version of the set (also in `ETag`).
    #[derive(Debug, Serialize)]
    pub struct AnchorSetResponse {
        pub session_id: Uuid,
        pub version: u64,
        pub anchors: Vec<Anchor>,
    }

    /// Result of a mutation.
    #[derive(Debug, Serialize)]
    pub struct AnchorChangeResponse {
        /// The anchor after the change (the removed one for a removal).
        pub anchor: Anchor,
        /// The anchor did not exist before (add only).
        pub created: bool,
        /// Something was written (false: idempotent no-op).
        pub changed: bool,
        /// The version of the set after the change.
        pub version: u64,
    }

    /// `POST /api/chat/sessions/{id}/anchors`. Who places the anchor is NOT a field:
    /// it comes from the token.
    #[derive(Debug, Deserialize)]
    pub struct AddAnchorBody {
        pub target_type: String,
        pub target_id: String,
        /// Default: `["mention"]`.
        #[serde(default)]
        pub roles: Vec<String>,
        #[serde(default)]
        pub snapshot_name: Option<String>,
        #[serde(default)]
        pub snapshot_path: Option<String>,
        #[serde(default)]
        pub snapshot_type: Option<String>,
        #[serde(default)]
        pub rev: Option<String>,
    }

    /// `PATCH /api/chat/sessions/{id}/anchors/{anchor_id}`.
    #[derive(Debug, Deserialize)]
    pub struct UpdateAnchorBody {
        /// `promote` (give the role) or `demote` (take it away).
        pub action: String,
        pub role: String,
        /// Version of the anchor the caller read; default: the current one.
        #[serde(default)]
        pub version: Option<u64>,
    }

    /// Query of `DELETE /api/chat/sessions/{id}/anchors/{anchor_id}`.
    #[derive(Debug, Default, Deserialize)]
    pub struct RemoveAnchorQuery {
        #[serde(default)]
        pub version: Option<u64>,
    }

    /// Query of `GET /api/chat/anchored-sessions`.
    #[derive(Debug, Deserialize)]
    pub struct AnchoredSessionsQuery {
        pub target_type: String,
        pub target_id: String,
        /// Only the anchors in this state (`live`, `moved`, ...). Default: all.
        #[serde(default)]
        pub state: Option<String>,
        /// Page size, 1..=100 (default 20).
        #[serde(default)]
        pub limit: Option<usize>,
        /// `next_cursor` of the previous page.
        #[serde(default)]
        pub cursor: Option<String>,
    }

    /// One conversation anchored on the entity, with its anchor.
    #[derive(Debug, Serialize)]
    pub struct AnchoredSession {
        pub session: ChatSession,
        pub anchor: Anchor,
    }

    /// A page of the reverse read.
    #[derive(Debug, Serialize)]
    pub struct AnchoredSessionsPage {
        pub items: Vec<AnchoredSession>,
        /// Pass back as `cursor`; absent on the last page.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub next_cursor: Option<String>,
    }

    // ============================================================================
    // Helpers
    // ============================================================================

    fn etag(version: u64) -> HeaderValue {
        HeaderValue::from_str(&format!("\"{version}\"")).expect("a number is a valid header value")
    }

    /// `If-Match`: `"<n>"`, `W/"<n>"` or `<n>`; `*` (or absent) = no check.
    pub fn parse_if_match(headers: &HeaderMap) -> Result<Option<u64>, AppError> {
        let Some(raw) = headers.get(header::IF_MATCH) else {
            return Ok(None);
        };
        let raw = raw
            .to_str()
            .map_err(|_| AppError::BadRequest("If-Match: not a valid header value".into()))?
            .trim();
        if raw == "*" {
            return Ok(None);
        }
        let bare = raw.strip_prefix("W/").unwrap_or(raw).trim_matches('"');
        bare.parse::<u64>().map(Some).map_err(|_| {
            AppError::BadRequest(format!(
                "If-Match: expected the ETag of the anchor set (\"<n>\"), got {raw}"
            ))
        })
    }

    fn parse_target_type(raw: &str) -> Result<AnchorTargetType, AppError> {
        AnchorTargetType::parse(raw).ok_or_else(|| {
            let known: Vec<&str> = AnchorTargetType::ALL.iter().map(|t| t.as_str()).collect();
            AppError::BadRequest(format!(
                "unknown target_type `{raw}` (expected one of {})",
                known.join(", ")
            ))
        })
    }

    fn parse_role(raw: &str) -> Result<AnchorRole, AppError> {
        AnchorRole::parse(raw).ok_or_else(|| {
            AppError::BadRequest(format!(
                "unknown role `{raw}` (expected focus, mention or origin)"
            ))
        })
    }

    fn json_with_etag(status: StatusCode, version: u64, body: impl Serialize) -> Response {
        let mut resp = (status, Json(body)).into_response();
        resp.headers_mut().insert(header::ETAG, etag(version));
        resp
    }

    async fn load_set(state: &OrchestratorState, session_id: Uuid) -> Result<AnchorSet, AppError> {
        state
            .orchestrator
            .neo4j()
            .get_anchor_set(session_id)
            .await
            .map_err(AppError::Internal)?
            .ok_or_else(|| AppError::NotFound(format!("Session {session_id} not found")))
    }

    /// The answer to a refused operation. A conflict (`409`) carries the current
    /// set and its `ETag`, so the client can rebase without a second read.
    async fn refusal(state: &OrchestratorState, session_id: Uuid, err: anyhow::Error) -> Response {
        let Some(e) = err.downcast_ref::<AnchorError>() else {
            return AppError::Internal(err).into_response();
        };
        let status = match e {
            AnchorError::InvalidTargetId { .. }
            | AnchorError::EmptyRoles
            | AnchorError::InvalidConfidence
            | AnchorError::FieldTooLong { .. }
            | AnchorError::LastRole => StatusCode::BAD_REQUEST,
            AnchorError::OriginImmutable
            | AnchorError::AgentCannotFocus
            | AnchorError::AgentRoleForbidden(_) => StatusCode::FORBIDDEN,
            AnchorError::NotFound(_) | AnchorError::SessionNotFound(_) => StatusCode::NOT_FOUND,
            AnchorError::FocusCapReached { .. }
            | AnchorError::SessionCapReached { .. }
            | AnchorError::OriginAlreadyExists
            | AnchorError::AlreadyAnchored { .. }
            | AnchorError::VersionConflict { .. }
            | AnchorError::SetVersionConflict { .. } => StatusCode::CONFLICT,
        };
        let mut body = serde_json::json!({ "error": e.to_string(), "code": e.code() });
        if let AnchorError::AlreadyAnchored { anchor_id } = e {
            body["anchor_id"] = serde_json::json!(anchor_id);
        }
        if status != StatusCode::CONFLICT {
            return (status, Json(body)).into_response();
        }
        match load_set(state, session_id).await {
            Ok(set) => {
                body["current"] =
                    serde_json::json!({ "version": set.version, "anchors": set.anchors });
                json_with_etag(status, set.version, body)
            }
            Err(_) => (status, Json(body)).into_response(),
        }
    }

    /// The CRUD event of a committed change, on the shared `/ws/events` stream.
    fn emit_change(state: &OrchestratorState, session_id: Uuid, applied: &AnchorSetChange) {
        let Some(ev) = &applied.change.event else {
            return;
        };
        let a = &applied.change.anchor;
        state.event_bus.emit(
            CrudEvent::new(
                EntityType::ChatSession,
                CrudAction::Updated,
                session_id.to_string(),
            )
            .with_payload(serde_json::json!({
                "anchors": {
                    "change": ev.kind.as_str(),
                    "anchor_id": a.id,
                    "target_type": a.target_type,
                    "target_id": a.target_id,
                    "roles": a.roles,
                    "state": a.state,
                    "by": ev.by,
                    "version": applied.version,
                }
            })),
        );
    }

    async fn apply(
        state: &OrchestratorState,
        session_id: Uuid,
        op: AnchorOp,
        if_match: Option<u64>,
    ) -> Result<AnchorSetChange, Response> {
        match state
            .orchestrator
            .neo4j()
            .apply_anchor_op_if(session_id, op, if_match)
            .await
        {
            Ok(applied) => {
                emit_change(state, session_id, &applied);
                Ok(applied)
            }
            Err(e) => Err(refusal(state, session_id, e).await),
        }
    }

    fn change_response(status: StatusCode, applied: AnchorSetChange) -> Response {
        let version = applied.version;
        json_with_etag(
            status,
            version,
            AnchorChangeResponse {
                changed: applied.change.event.is_some(),
                created: applied.change.created,
                anchor: applied.change.anchor,
                version,
            },
        )
    }

    /// The current version of `anchor_id` in `set` (the caller's, when given).
    fn anchor_version(
        set: &AnchorSet,
        anchor_id: Uuid,
        given: Option<u64>,
    ) -> Result<u64, AppError> {
        if let Some(v) = given {
            return Ok(v);
        }
        set.anchors
            .iter()
            .find(|a| a.id == anchor_id)
            .map(|a| a.version)
            .ok_or_else(|| {
                AppError::NotFound(format!("Anchor {anchor_id} not found in this session"))
            })
    }

    // ============================================================================
    // Handlers
    // ============================================================================

    /// GET /api/chat/sessions/{id}/anchors — the anchors and the version of the set.
    pub async fn list_anchors(
        State(state): State<OrchestratorState>,
        Path(session_id): Path<Uuid>,
    ) -> Result<Response, AppError> {
        let set = load_set(&state, session_id).await?;
        Ok(json_with_etag(
            StatusCode::OK,
            set.version,
            AnchorSetResponse {
                session_id,
                version: set.version,
                anchors: set.anchors,
            },
        ))
    }

    /// POST /api/chat/sessions/{id}/anchors — anchor the session on an entity.
    /// `201` when created, `200` when the same target already held those roles.
    pub async fn add_anchor(
        State(state): State<OrchestratorState>,
        claims: Option<axum::Extension<Claims>>,
        headers: HeaderMap,
        Path(session_id): Path<Uuid>,
        Json(body): Json<AddAnchorBody>,
    ) -> Result<Response, AppError> {
        let if_match = parse_if_match(&headers)?;
        let principal = principal_of(&state, &claims, &headers);
        let target_type = parse_target_type(&body.target_type)?;
        let roles: BTreeSet<AnchorRole> = if body.roles.is_empty() {
            [AnchorRole::Mention].into()
        } else {
            body.roles
                .iter()
                .map(|r| parse_role(r))
                .collect::<Result<_, _>>()?
        };
        let mut new = NewAnchor::new(
            target_type,
            body.target_id,
            roles,
            principal.by,
            principal.actor,
        );
        new.snapshot_name = body.snapshot_name;
        new.snapshot_path = body.snapshot_path;
        new.snapshot_type = body.snapshot_type;
        new.rev = body.rev;
        match apply(&state, session_id, AnchorOp::Add(new), if_match).await {
            Ok(applied) => {
                let status = if applied.change.created {
                    StatusCode::CREATED
                } else {
                    StatusCode::OK
                };
                Ok(change_response(status, applied))
            }
            Err(resp) => Ok(resp),
        }
    }

    /// PATCH /api/chat/sessions/{id}/anchors/{anchor_id} — give (`promote`) or take
    /// away (`demote`) one role.
    pub async fn update_anchor(
        State(state): State<OrchestratorState>,
        claims: Option<axum::Extension<Claims>>,
        headers: HeaderMap,
        Path((session_id, anchor_id)): Path<(Uuid, Uuid)>,
        Json(body): Json<UpdateAnchorBody>,
    ) -> Result<Response, AppError> {
        let if_match = parse_if_match(&headers)?;
        let principal = principal_of(&state, &claims, &headers);
        let role = parse_role(&body.role)?;
        let set = load_set(&state, session_id).await?;
        let expected_version = anchor_version(&set, anchor_id, body.version)?;
        let op = match body.action.as_str() {
            "promote" => AnchorOp::Promote {
                anchor_id,
                role,
                expected_version,
                by: principal.by,
                actor: principal.actor,
            },
            "demote" => AnchorOp::Demote {
                anchor_id,
                role,
                expected_version,
                by: principal.by,
                actor: principal.actor,
            },
            other => {
                return Err(AppError::BadRequest(format!(
                    "unknown action `{other}` (expected promote or demote)"
                )));
            }
        };
        match apply(&state, session_id, op, if_match).await {
            Ok(applied) => Ok(change_response(StatusCode::OK, applied)),
            Err(resp) => Ok(resp),
        }
    }

    /// DELETE /api/chat/sessions/{id}/anchors/{anchor_id} — remove an anchor (never
    /// the origin one). The target is left alone.
    pub async fn remove_anchor(
        State(state): State<OrchestratorState>,
        claims: Option<axum::Extension<Claims>>,
        headers: HeaderMap,
        Path((session_id, anchor_id)): Path<(Uuid, Uuid)>,
        Query(query): Query<RemoveAnchorQuery>,
    ) -> Result<Response, AppError> {
        let if_match = parse_if_match(&headers)?;
        let principal = principal_of(&state, &claims, &headers);
        let set = load_set(&state, session_id).await?;
        let expected_version = anchor_version(&set, anchor_id, query.version)?;
        let op = AnchorOp::Remove {
            anchor_id,
            expected_version,
            by: principal.by,
            actor: principal.actor,
        };
        match apply(&state, session_id, op, if_match).await {
            Ok(applied) => Ok(change_response(StatusCode::OK, applied)),
            Err(resp) => Ok(resp),
        }
    }

    /// GET /api/chat/anchored-sessions?target_type=&target_id= — the conversations
    /// anchored on one entity, keyset-paginated (page ≤ 100, `next_cursor`).
    pub async fn list_anchored_sessions(
        State(state): State<OrchestratorState>,
        Query(q): Query<AnchoredSessionsQuery>,
    ) -> Result<Json<AnchoredSessionsPage>, AppError> {
        let target_type = parse_target_type(&q.target_type)?;
        let target_id = validate_target_id(target_type, &q.target_id)
            .map_err(|e| AppError::BadRequest(e.to_string()))?;
        let anchor_state = q
            .state
            .as_deref()
            .map(|s| {
                AnchorState::parse(s)
                    .ok_or_else(|| AppError::BadRequest(format!("unknown anchor state `{s}`")))
            })
            .transpose()?;
        let limit = q.limit.unwrap_or(DEFAULT_PAGE);
        if !(1..=MAX_PAGE).contains(&limit) {
            return Err(AppError::BadRequest(format!(
                "limit must be between 1 and {MAX_PAGE}"
            )));
        }
        if let Some(c) = q.cursor.as_deref() {
            Uuid::parse_str(c).map_err(|_| AppError::BadRequest("invalid cursor".into()))?;
        }
        let graph = state.orchestrator.neo4j();
        let page = graph
            .list_sessions_for_target(
                target_type,
                &target_id,
                anchor_state,
                limit,
                q.cursor.as_deref(),
            )
            .await
            .map_err(AppError::Internal)?;
        let mut sessions = Vec::with_capacity(page.items.len());
        let mut anchors = Vec::with_capacity(page.items.len());
        for anchor in page.items {
            // A session deleted between the two reads is left out (its anchors go
            // with it).
            if let Some(node) = graph
                .get_chat_session(anchor.session_id)
                .await
                .map_err(AppError::Internal)?
            {
                sessions.push(session_node_to_response(node));
                anchors.push(anchor);
            }
        }
        stamp_activity(&state, &mut sessions).await;
        Ok(Json(AnchoredSessionsPage {
            items: sessions
                .into_iter()
                .zip(anchors)
                .map(|(session, anchor)| AnchoredSession { session, anchor })
                .collect(),
            next_cursor: page.next_cursor,
        }))
    }

    // ============================================================================
    // Tests — through the real router and the authentication middleware
    // ============================================================================

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::chat::anchor_resolver::resolve_session_scope;
        use crate::graph::neighborhood::RawNode;
        use crate::neo4j::mock::MockGraphStore;
        #[allow(unused_imports)]
        use crate::neo4j::traits::*;
        #[allow(unused_imports)]
        use crate::test_helpers::{
            router_with_auth_and_events, test_bearer_token, test_chat_session, test_project_named,
        };
        use axum::body::Body;
        use axum::http::Request;
        use serde_json::{Value, json};
        use std::sync::Arc;
        use tower::ServiceExt;

        const SECRET: &str = "test-secret-key-minimum-32-chars!!";

        struct Fx {
            app: axum::Router,
            bus: Arc<crate::events::HybridEmitter>,
            graph: Arc<MockGraphStore>,
            beta: Uuid,
        }

        /// Projects alpha and beta; the sessions created by [`Fx::session`] belong to alpha.
        async fn fx() -> Fx {
            let graph = Arc::new(MockGraphStore::new());
            let alpha = test_project_named("alpha");
            let beta = test_project_named("beta");
            graph.create_project(&alpha).await.unwrap();
            graph.create_project(&beta).await.unwrap();
            let (app, bus) = router_with_auth_and_events(graph.clone()).await;
            Fx {
                app,
                bus,
                graph,
                beta: beta.id,
            }
        }

        impl Fx {
            async fn session(&self) -> Uuid {
                let s = test_chat_session(Some("alpha"));
                self.graph.create_chat_session(&s).await.unwrap();
                s.id
            }
        }

        /// The backfill reports the `:Agent` nodes it rebuilt, not just the sessions it
        /// touched: a caller that cannot see them cannot tell « nothing to do » from « done ».
        #[tokio::test]
        async fn the_backfill_previews_reports_the_agents_it_found() {
            use crate::notes::{Note, NoteStatus, NoteType};

            let f = fx().await;
            let agent = Uuid::new_v4();
            let mut note = Note::new(
                None,
                NoteType::Guideline,
                "a foundation".into(),
                format!("agent:{agent}"),
            );
            note.status = NoteStatus::Active;
            f.graph.create_note(&note).await.unwrap();

            let ask = Request::builder()
                .method("POST")
                .uri("/api/chat/sessions/backfill-previews")
                .header("content-type", "application/json")
                .header("authorization", test_bearer_token())
                .body(Body::from("{}"))
                .unwrap();
            let res = f.app.clone().oneshot(ask).await.unwrap();
            assert_eq!(res.status(), axum::http::StatusCode::OK);
            let body = axum::body::to_bytes(res.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: Value = serde_json::from_slice(&body).unwrap();

            let agents = &json["agents"];
            assert_eq!(agents["from_notes"], 1, "{json}");
            assert!(
                agents["after"].as_u64().unwrap_or(0) >= 1,
                "the node was made and counted: {json}"
            );
            assert!(agents["authored"].is_number(), "{json}");
            assert!(agents["lived"].is_number(), "{json}");
        }

        /// A person's own session token.
        fn human() -> String {
            test_bearer_token()
        }

        /// The token of chat session `id`'s MCP server (an agent).
        fn agent(id: Uuid) -> String {
            let bare = test_bearer_token();
            let person =
                crate::auth::jwt::decode_jwt(bare.trim_start_matches("Bearer "), SECRET).unwrap();
            let binding = crate::auth::jwt::AgentSessionBinding {
                session_id: id.to_string(),
                ceiling: None,
                tool_profile: None,
                third_party: false,
            };
            let (token, jti) =
                crate::auth::jwt::generate_session_token(&person, Some(&binding), SECRET, 600)
                    .unwrap();
            crate::auth::agent_tokens::register(&jti, Some(&id.to_string()));
            format!("Bearer {token}")
        }

        struct Answer {
            status: StatusCode,
            etag: Option<String>,
            body: Value,
        }

        async fn call(
            app: &axum::Router,
            method: &str,
            uri: &str,
            token: &str,
            if_match: Option<&str>,
            body: Option<Value>,
        ) -> Answer {
            let mut req = Request::builder()
                .method(method)
                .uri(uri)
                .header("authorization", token);
            if let Some(v) = if_match {
                req = req.header("if-match", v);
            }
            let body = match body {
                Some(b) => {
                    req = req.header("content-type", "application/json");
                    Body::from(b.to_string())
                }
                None => Body::empty(),
            };
            let resp = app.clone().oneshot(req.body(body).unwrap()).await.unwrap();
            let status = resp.status();
            let etag = resp
                .headers()
                .get(header::ETAG)
                .map(|v| v.to_str().unwrap().to_string());
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            Answer {
                status,
                etag,
                body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
            }
        }

        fn anchors_uri(sid: Uuid) -> String {
            format!("/api/chat/sessions/{sid}/anchors")
        }

        /// A note of beta, with one neighbour, in the graph the resolver walks.
        async fn seed_beta_note(f: &Fx) -> String {
            let note = Uuid::new_v4().to_string();
            let near = Uuid::new_v4().to_string();
            for (id, label) in [(&note, "note de beta"), (&near, "voisin de beta")] {
                f.graph
                    .neighborhood_ownership
                    .write()
                    .await
                    .project_of
                    .insert(id.clone(), f.beta.to_string());
                f.graph.neighborhood_graph.write().await.add_node(RawNode {
                    id: id.clone(),
                    node_type: "note".into(),
                    label: label.into(),
                    subtitle: None,
                    weight: 1.0,
                });
            }
            f.graph
                .neighborhood_graph
                .write()
                .await
                .add_edge(&note, &near, "RELATES_TO", 1.0);
            note
        }

        /// Anchors `sid` on beta's note and on beta itself with `token`, the body
        /// claiming a human placed them; returns whether the note got admitted
        /// (beta opened to the conversation) and the stored `by` of the project anchor.
        async fn place_beta(f: &Fx, sid: Uuid, token: &str) -> (bool, String) {
            let note = seed_beta_note(f).await;
            let forged = |t: &str, id: &str| {
                json!({
                    "target_type": t, "target_id": id, "roles": ["mention"],
                    // never read: who placed the anchor is the token's business
                    "by": "user", "placed_by": "human", "inferred": false, "confidence": 1.0
                })
            };
            let a = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                token,
                None,
                Some(forged("note", &note)),
            )
            .await;
            assert_eq!(a.status, StatusCode::CREATED, "{}", a.body);
            let p = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                token,
                None,
                Some(forged("project", &f.beta.to_string())),
            )
            .await;
            assert_eq!(p.status, StatusCode::CREATED, "{}", p.body);
            let by = p.body["anchor"]["by"].as_str().unwrap().to_string();
            let scope = resolve_session_scope(f.graph.as_ref(), sid, b"secret")
                .await
                .unwrap();
            let admitted = scope
                .anchors
                .iter()
                .any(|x| x.target_type == AnchorTargetType::Note);
            (admitted, by)
        }

        /// The security property: an agent's token posting `placed_by: human` (and
        /// `by: user`) places as `agent`, so its project anchor opens nothing; the
        /// same request with a person's token opens beta.
        #[tokio::test]
        async fn an_agent_token_claiming_a_human_placement_places_as_agent_and_opens_no_project() {
            let f = fx().await;
            let by_agent = f.session().await;
            let (admitted, by) = place_beta(&f, by_agent, &agent(by_agent)).await;
            assert_eq!(by, "agent");
            assert!(!admitted, "an agent's project anchor must not open beta");
            let stored = f.graph.list_session_anchors(by_agent).await.unwrap();
            assert!(stored.iter().all(|a| a.by == AnchorActor::Agent));

            let by_human = f.session().await;
            let (admitted, by) = place_beta(&f, by_human, &human()).await;
            assert_eq!(by, "user");
            assert!(admitted, "a person's project anchor opens beta");
        }

        #[test]
        fn the_actor_comes_from_the_principal_only() {
            use crate::auth::jwt::{Claims, TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
            let person = Claims {
                sub: Uuid::new_v4().to_string(),
                email: "me@example.com".into(),
                ..Claims::anonymous()
            };
            let with_type = |t: &str| Claims {
                token_type: Some(t.into()),
                ..person.clone()
            };
            let by = |c: Option<&Claims>, header: Option<&str>, auth: bool| {
                anchor_principal(c, header, auth).by
            };
            assert_eq!(by(Some(&person), None, true), AnchorActor::User);
            // a session header changes nothing for a signed-in person
            assert_eq!(by(Some(&person), Some("s"), true), AnchorActor::User);
            for c in [
                with_type(TOKEN_TYPE_AGENT_SESSION),
                with_type(TOKEN_TYPE_MCP),
                with_type("vault"),
                Claims::anonymous(),
                Claims::service_account("runner-agent:x"),
            ] {
                assert_eq!(by(Some(&c), None, true), AnchorActor::Agent, "{c:?}");
            }
            assert_eq!(by(None, None, true), AnchorActor::Agent);
            // authentication off: a chat session presents itself by its header
            assert_eq!(
                by(Some(&Claims::anonymous()), None, false),
                AnchorActor::User
            );
            assert_eq!(
                by(Some(&Claims::anonymous()), Some("sid"), false),
                AnchorActor::Agent
            );
            assert_eq!(
                by(Some(&with_type(TOKEN_TYPE_AGENT_SESSION)), None, false),
                AnchorActor::Agent
            );
        }

        #[tokio::test]
        async fn the_same_anchor_twice_is_one_anchor_one_version_and_one_event() {
            let f = fx().await;
            let sid = f.session().await;
            let mut events = f.bus.subscribe();
            let body =
                json!({"target_type": "file", "target_id": "src/lib.rs", "roles": ["focus"]});
            let first = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                None,
                Some(body.clone()),
            )
            .await;
            assert_eq!(first.status, StatusCode::CREATED);
            assert_eq!(first.etag.as_deref(), Some("\"1\""));
            let again = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                None,
                Some(body),
            )
            .await;
            assert_eq!(again.status, StatusCode::OK);
            assert_eq!(again.body["changed"], json!(false));
            assert_eq!(again.body["anchor"]["id"], first.body["anchor"]["id"]);
            assert_eq!(again.etag.as_deref(), Some("\"1\""));
            let list = call(&f.app, "GET", &anchors_uri(sid), &human(), None, None).await;
            assert_eq!(list.body["anchors"].as_array().unwrap().len(), 1);
            assert_eq!(list.body["version"], json!(1));

            let ev = events.try_recv().expect("one event for the creation");
            assert_eq!(ev.entity_type, EntityType::ChatSession);
            assert_eq!(ev.action, CrudAction::Updated);
            assert_eq!(ev.entity_id, sid.to_string());
            assert_eq!(ev.payload["anchors"]["change"], json!("added"));
            assert_eq!(ev.payload["anchors"]["target_id"], json!("src/lib.rs"));
            assert_eq!(ev.payload["anchors"]["version"], json!(1));
            assert!(events.try_recv().is_err(), "the no-op emits nothing");
        }

        #[tokio::test]
        async fn a_stale_if_match_is_refused_with_409_and_the_current_set() {
            let f = fx().await;
            let sid = f.session().await;
            let v0 = call(&f.app, "GET", &anchors_uri(sid), &human(), None, None).await;
            assert_eq!(v0.etag.as_deref(), Some("\"0\""));
            let add = |id: &str| json!({"target_type": "file", "target_id": id});
            let ok = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                Some("\"0\""),
                Some(add("a.rs")),
            )
            .await;
            assert_eq!(ok.status, StatusCode::CREATED);
            let stale = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                Some("\"0\""),
                Some(add("b.rs")),
            )
            .await;
            assert_eq!(stale.status, StatusCode::CONFLICT);
            assert_eq!(stale.body["code"], json!("anchor_set_version_conflict"));
            assert_eq!(stale.body["current"]["version"], json!(1));
            assert_eq!(
                stale.body["current"]["anchors"].as_array().unwrap().len(),
                1
            );
            assert_eq!(stale.etag.as_deref(), Some("\"1\""));
            // a malformed If-Match is a 400, `*` means no check
            let bad = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                Some("abc"),
                Some(add("b.rs")),
            )
            .await;
            assert_eq!(bad.status, StatusCode::BAD_REQUEST);
            let any = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                Some("*"),
                Some(add("b.rs")),
            )
            .await;
            assert_eq!(any.status, StatusCode::CREATED);

            // promote, demote and remove go through the same check
            let id = ok.body["anchor"]["id"].as_str().unwrap().to_string();
            let one = format!("{}/{id}", anchors_uri(sid));
            let patch = json!({"action": "promote", "role": "focus"});
            let stale = call(
                &f.app,
                "PATCH",
                &one,
                &human(),
                Some("\"1\""),
                Some(patch.clone()),
            )
            .await;
            assert_eq!(stale.status, StatusCode::CONFLICT);
            let promoted = call(&f.app, "PATCH", &one, &human(), Some("\"2\""), Some(patch)).await;
            assert_eq!(promoted.status, StatusCode::OK, "{}", promoted.body);
            assert!(
                promoted.body["anchor"]["roles"]
                    .as_array()
                    .unwrap()
                    .contains(&json!("focus"))
            );
            let gone = call(&f.app, "DELETE", &one, &human(), Some("\"3\""), None).await;
            assert_eq!(gone.status, StatusCode::OK);
            assert_eq!(gone.etag.as_deref(), Some("\"4\""));
            let missing = call(&f.app, "DELETE", &one, &human(), None, None).await;
            assert_eq!(missing.status, StatusCode::NOT_FOUND);
        }

        /// Two concurrent changes on the same read: one wins, the other gets 409, and
        /// the cap of three focus anchors holds whatever the interleaving.
        #[tokio::test]
        async fn two_concurrent_changes_one_409_and_the_focus_cap_holds() {
            let f = fx().await;
            let sid = f.session().await;
            let focus =
                |id: &str| json!({"target_type": "file", "target_id": id, "roles": ["focus"]});
            for id in ["a.rs", "b.rs"] {
                let r = call(
                    &f.app,
                    "POST",
                    &anchors_uri(sid),
                    &human(),
                    None,
                    Some(focus(id)),
                )
                .await;
                assert_eq!(r.status, StatusCode::CREATED);
            }
            // same If-Match on both: exactly one passes
            let uri = anchors_uri(sid);
            let me = human();
            let (x, y) = tokio::join!(
                call(
                    &f.app,
                    "POST",
                    &uri,
                    &me,
                    Some("\"2\""),
                    Some(focus("c.rs"))
                ),
                call(
                    &f.app,
                    "POST",
                    &uri,
                    &me,
                    Some("\"2\""),
                    Some(focus("d.rs"))
                ),
            );
            let mut statuses = [x.status, y.status];
            statuses.sort();
            assert_eq!(statuses, [StatusCode::CREATED, StatusCode::CONFLICT]);
            // no If-Match, at the cap: the fourth focus is refused
            let (x, y) = tokio::join!(
                call(&f.app, "POST", &uri, &me, None, Some(focus("e.rs"))),
                call(&f.app, "POST", &uri, &me, None, Some(focus("f.rs"))),
            );
            for r in [&x, &y] {
                assert_eq!(r.status, StatusCode::CONFLICT);
                assert_eq!(r.body["code"], json!("focus_cap_reached"));
            }
            let set = f.graph.get_anchor_set(sid).await.unwrap().unwrap();
            let focus_count = set
                .anchors
                .iter()
                .filter(|a| a.has_role(AnchorRole::Focus))
                .count();
            assert_eq!(focus_count, 3);
        }

        #[tokio::test]
        async fn an_agent_writes_mentions_on_its_own_session_only() {
            let f = fx().await;
            let own = f.session().await;
            let other = f.session().await;
            let token = agent(own);
            let mention = json!({"target_type": "file", "target_id": "src/a.rs"});
            let ok = call(
                &f.app,
                "POST",
                &anchors_uri(own),
                &token,
                None,
                Some(mention.clone()),
            )
            .await;
            assert_eq!(ok.status, StatusCode::CREATED, "{}", ok.body);
            // not its session, nor one it spawned
            let refused = call(
                &f.app,
                "POST",
                &anchors_uri(other),
                &token,
                None,
                Some(mention),
            )
            .await;
            assert!(!refused.status.is_success(), "{}", refused.status);
            assert!(
                f.graph
                    .list_session_anchors(other)
                    .await
                    .unwrap()
                    .is_empty()
            );
            // never focus, nor origin
            for role in ["focus", "origin"] {
                let r = call(
                    &f.app,
                    "POST",
                    &anchors_uri(own),
                    &token,
                    None,
                    Some(json!({"target_type": "file", "target_id": "src/b.rs", "roles": [role]})),
                )
                .await;
                assert_eq!(r.status, StatusCode::FORBIDDEN, "{role}: {}", r.body);
            }
            // and a focus a person gave stays out of its reach
            let h = call(
                &f.app,
                "POST",
                &anchors_uri(own),
                &human(),
                None,
                Some(json!({"target_type": "file", "target_id": "src/c.rs", "roles": ["focus"]})),
            )
            .await;
            let id = h.body["anchor"]["id"].as_str().unwrap();
            let r = call(
                &f.app,
                "DELETE",
                &format!("{}/{id}", anchors_uri(own)),
                &token,
                None,
                None,
            )
            .await;
            assert_eq!(r.status, StatusCode::FORBIDDEN);
            assert_eq!(r.body["code"], json!("agent_role_forbidden"));
        }

        #[tokio::test]
        async fn the_reverse_read_is_paginated_by_cursor() {
            let f = fx().await;
            let plan = Uuid::new_v4().to_string();
            let mut expected = BTreeSet::new();
            for _ in 0..5 {
                let sid = f.session().await;
                expected.insert(sid.to_string());
                let r = call(
                    &f.app,
                    "POST",
                    &anchors_uri(sid),
                    &human(),
                    None,
                    Some(json!({"target_type": "plan", "target_id": plan})),
                )
                .await;
                assert_eq!(r.status, StatusCode::CREATED);
            }
            let mut seen = BTreeSet::new();
            let mut cursor: Option<String> = None;
            let mut pages = Vec::new();
            loop {
                let mut uri = format!(
                    "/api/chat/anchored-sessions?target_type=plan&target_id={}&limit=2",
                    plan.to_uppercase()
                );
                if let Some(c) = &cursor {
                    uri.push_str(&format!("&cursor={c}"));
                }
                let page = call(&f.app, "GET", &uri, &human(), None, None).await;
                assert_eq!(page.status, StatusCode::OK, "{}", page.body);
                let items = page.body["items"].as_array().unwrap().clone();
                pages.push(items.len());
                for it in &items {
                    assert_eq!(it["anchor"]["target_id"], json!(plan));
                    assert!(seen.insert(it["session"]["id"].as_str().unwrap().to_string()));
                }
                match page.body["next_cursor"].as_str() {
                    Some(c) => cursor = Some(c.to_string()),
                    None => break,
                }
            }
            assert_eq!(pages, vec![2, 2, 1]);
            assert_eq!(seen, expected);
            for bad in [
                format!("/api/chat/anchored-sessions?target_type=plan&target_id={plan}&limit=101"),
                format!("/api/chat/anchored-sessions?target_type=plan&target_id={plan}&limit=0"),
                "/api/chat/anchored-sessions?target_type=plan&target_id=nope".to_string(),
                format!("/api/chat/anchored-sessions?target_type=reflection&target_id={plan}"),
                format!("/api/chat/anchored-sessions?target_type=plan&target_id={plan}&cursor=x"),
            ] {
                let r = call(&f.app, "GET", &bad, &human(), None, None).await;
                assert_eq!(r.status, StatusCode::BAD_REQUEST, "{bad}");
            }
        }

        /// The scenario of `harness_neo4j::anchors::the_set_version_and_if_match_on_real_neo4j`,
        /// same numbers, on the mock: both stores count the version the same way.
        #[tokio::test]
        async fn the_set_version_scenario_on_the_mock() {
            let store = MockGraphStore::new();
            assert!(
                store
                    .get_anchor_set(Uuid::new_v4())
                    .await
                    .unwrap()
                    .is_none()
            );
            let s = test_chat_session(None);
            store.create_chat_session(&s).await.unwrap();
            let sid = s.id;
            let user = |id: &str| {
                NewAnchor::new(
                    AnchorTargetType::File,
                    id,
                    [AnchorRole::Mention],
                    AnchorActor::User,
                    "t",
                )
            };
            let typed = |e: anyhow::Error| e.downcast::<AnchorError>().unwrap();
            assert_eq!(store.get_anchor_set(sid).await.unwrap().unwrap().version, 0);
            let first = store
                .apply_anchor_op_if(sid, AnchorOp::Add(user("src/a.rs")), Some(0))
                .await
                .unwrap();
            assert_eq!((first.change.created, first.version), (true, 1));
            let again = store
                .apply_anchor_op_if(sid, AnchorOp::Add(user("src/a.rs")), Some(1))
                .await
                .unwrap();
            assert_eq!((again.change.event.is_none(), again.version), (true, 1));
            let stale = store
                .apply_anchor_op_if(sid, AnchorOp::Add(user("src/b.rs")), Some(0))
                .await
                .unwrap_err();
            assert_eq!(
                typed(stale),
                AnchorError::SetVersionConflict {
                    expected: 0,
                    actual: 1
                }
            );
            assert_eq!(store.list_session_anchors(sid).await.unwrap().len(), 1);
            let second = store
                .apply_anchor_op_if(sid, AnchorOp::Add(user("src/b.rs")), Some(1))
                .await
                .unwrap();
            assert_eq!(second.version, 2);
            let promoted = store
                .apply_anchor_op_if(
                    sid,
                    AnchorOp::Promote {
                        anchor_id: first.change.anchor.id,
                        role: AnchorRole::Focus,
                        expected_version: 1,
                        by: AnchorActor::User,
                        actor: "t".into(),
                    },
                    None,
                )
                .await
                .unwrap();
            assert_eq!(promoted.version, 3);
            let set = store.get_anchor_set(sid).await.unwrap().unwrap();
            assert_eq!(set.version, 3);
            let ids: Vec<Uuid> = set.anchors.iter().map(|x| x.id).collect();
            assert_eq!(ids, vec![first.change.anchor.id, second.change.anchor.id]);
            let seqs: Vec<u64> = store
                .list_anchor_events(sid)
                .await
                .unwrap()
                .iter()
                .map(|e| e.seq)
                .collect();
            assert_eq!(seqs, vec![1, 2, 3]);
            let removed = store
                .apply_anchor_op_if(
                    sid,
                    AnchorOp::Remove {
                        anchor_id: second.change.anchor.id,
                        expected_version: 1,
                        by: AnchorActor::User,
                        actor: "t".into(),
                    },
                    Some(3),
                )
                .await
                .unwrap();
            assert_eq!(removed.version, 4);
            assert!(store.delete_chat_session(sid).await.unwrap());
            assert!(store.get_anchor_set(sid).await.unwrap().is_none());
        }

        #[tokio::test]
        async fn an_unknown_session_is_a_404() {
            let f = fx().await;
            let sid = Uuid::new_v4();
            let r = call(&f.app, "GET", &anchors_uri(sid), &human(), None, None).await;
            assert_eq!(r.status, StatusCode::NOT_FOUND);
            let r = call(
                &f.app,
                "POST",
                &anchors_uri(sid),
                &human(),
                None,
                Some(json!({"target_type": "file", "target_id": "a.rs"})),
            )
            .await;
            assert_eq!(r.status, StatusCode::NOT_FOUND);
            assert_eq!(r.body["code"], json!("session_not_found"));
        }
    }
}
