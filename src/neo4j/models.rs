//! Neo4j graph models representing code structure and plans
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::chat::provider::policy::SessionAccess;
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::fmt;
use uuid::Uuid;

// ============================================================================
// Project Node (multi-project support)
// ============================================================================

/// What kind of work a project holds.
///
/// Drives which parts of the product are relevant, not what is possible: a
/// `work` project (a marketing plan, a budget, a hiring pipeline) has plans,
/// tasks, notes and attachments like any other, but no source tree to index.
/// Stored on the node as a lowercase string; a node with no `profile` property
/// predates the field and is `software`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectProfile {
    /// A codebase: has a root path, is synced, parsed and watched.
    #[default]
    Software,
    /// Knowledge work around documents and tasks; no code to analyse.
    Work,
}

impl ProjectProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Work => "work",
        }
    }
}

impl std::str::FromStr for ProjectProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "software" => Ok(Self::Software),
            "work" => Ok(Self::Work),
            other => Err(format!(
                "unknown project profile {other:?} (expected \"software\" or \"work\")"
            )),
        }
    }
}

/// Serialize an absent path as `null` rather than `""`.
fn serialize_root_path<S: serde::Serializer>(value: &str, s: S) -> Result<S::Ok, S::Error> {
    if value.is_empty() {
        s.serialize_none()
    } else {
        s.serialize_str(value)
    }
}

/// Accept `null` (and a missing key) as "no path".
fn deserialize_root_path<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

/// A project/codebase being tracked
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectNode {
    pub id: Uuid,
    pub name: String,
    pub slug: String, // URL-safe identifier
    /// Directory of the codebase. **Empty means the project has none** — a
    /// `work` project, or a software project not yet bound to a checkout. It is
    /// a `String` rather than an `Option` because the value is threaded through
    /// path arithmetic in a few dozen places that already treat `""` as "no
    /// root"; use [`ProjectNode::root_path_opt`] where absence must be handled
    /// explicitly. Serialized as `null` when empty.
    #[serde(
        default,
        serialize_with = "serialize_root_path",
        deserialize_with = "deserialize_root_path"
    )]
    pub root_path: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub last_synced: Option<DateTime<Utc>>,
    /// When GDS analytics (PageRank, Louvain, etc.) were last computed for this project.
    /// None if analytics have never been computed.
    pub analytics_computed_at: Option<DateTime<Utc>>,
    /// When CO_CHANGED relations were last computed from TOUCHES history.
    /// Used for incremental computation — only new commits since this date are processed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_co_change_computed_at: Option<DateTime<Utc>>,
    /// Default energy for new notes (0.0-1.0). Set by homeostasis when note_density
    /// is too high (ReduceInitialEnergy), reset to None (=1.0) when density normalizes.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub default_note_energy: Option<f64>,
    /// Manual scaffolding level override (0-4). When set, bypasses auto-computation.
    /// Biomimicry T8: allows forcing a specific cognitive level.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scaffolding_override: Option<u8>,
    /// Sharing policy for P2P knowledge exchange (RFC Privacy §2.4).
    /// Serialized as JSON string in Neo4j. None = sharing disabled (opt-in default).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub sharing_policy: Option<crate::episodes::distill_models::SharingPolicy>,
    /// Whether the file watcher should auto-start for this project at boot.
    /// Defaults to true for backward compatibility with existing projects.
    #[serde(default = "default_watch_enabled")]
    pub watch_enabled: bool,
    /// `software` (default, and what nodes without the property are) or `work`.
    #[serde(default)]
    pub profile: ProjectProfile,
}

impl ProjectNode {
    /// The root path, or `None` when the project has none.
    pub fn root_path_opt(&self) -> Option<&str> {
        let trimmed = self.root_path.trim();
        (!trimmed.is_empty()).then_some(self.root_path.as_str())
    }

    /// The root path with `~` expanded, or `None` when the project has none.
    pub fn expanded_root_path(&self) -> Option<String> {
        self.root_path_opt().map(crate::expand_tilde)
    }
}

fn default_watch_enabled() -> bool {
    true
}

// ============================================================================
// Workspace Node (multi-project grouping)
// ============================================================================

/// A workspace that groups related projects together
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceNode {
    pub id: Uuid,
    pub name: String,
    /// URL-safe unique identifier
    pub slug: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    /// Extensible metadata as JSON
    #[serde(default)]
    pub metadata: serde_json::Value,
}

// ============================================================================
// Chat Session Node
// ============================================================================

/// Where a chat session runs. It says what the working directory IS; it grants
/// nothing (tool permissions never read it).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPlace {
    /// The session was given a working directory by its caller (usually a project root).
    #[default]
    Project,
    /// The caller gave none: the host made an empty directory of its own for the session.
    Neutral,
}

impl ExecutionPlace {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Neutral => "neutral",
        }
    }

    /// Parses a stored value; anything unknown (or absent) is `project`.
    pub fn parse_stored(raw: &str) -> Self {
        if raw == "neutral" {
            Self::Neutral
        } else {
            Self::Project
        }
    }

    /// For `skip_serializing_if`: the default is left off the wire.
    pub fn is_project(&self) -> bool {
        *self == Self::Project
    }
}

/// One step in the life of an ephemeral worktree a delegated task runs in (T5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPlaceEventKind {
    /// A session (or a person) asked; PO resolved the place; a person must confirm.
    Requested,
    /// The person confirmed « exécute dans X ». Written BEFORE the worktree is made.
    Confirmed,
    /// The person said no.
    Rejected,
    /// The worktree was made and the child session opened in it.
    Launched,
    /// The worktree or the session could not be made after the confirmation.
    LaunchFailed,
    /// The task is over and the worktree was removed with its branch.
    Removed,
    /// The task is over and the worktree was KEPT (work that removing it would lose).
    Kept,
}

impl ExecutionPlaceEventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Requested => "requested",
            Self::Confirmed => "confirmed",
            Self::Rejected => "rejected",
            Self::Launched => "launched",
            Self::LaunchFailed => "launch_failed",
            Self::Removed => "removed",
            Self::Kept => "kept",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Some(match raw {
            "requested" => Self::Requested,
            "confirmed" => Self::Confirmed,
            "rejected" => Self::Rejected,
            "launched" => Self::Launched,
            "launch_failed" => Self::LaunchFailed,
            "removed" => Self::Removed,
            "kept" => Self::Kept,
            _ => return None,
        })
    }
}

/// An entry of the append-only audit of execution places (T5): who asked, who confirmed, what
/// X, when, for which task and session. Never updated, never deleted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlaceEvent {
    pub id: Uuid,
    /// The placement every event of one request shares.
    pub placement_id: Uuid,
    pub kind: ExecutionPlaceEventKind,
    pub task_id: Uuid,
    pub plan_id: Uuid,
    /// `session:<uuid>` or `person:<sub>`.
    pub requested_by: String,
    /// The person the placement waits for.
    pub owner: String,
    /// The person who answered (confirmed / rejected), when the event is an answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// The child session, once there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<Uuid>,
    /// X, as PO resolved it.
    pub path: String,
    pub repository: String,
    pub base_ref: String,
    pub base_sha: String,
    pub branch: String,
    /// Why a worktree was kept, why a launch failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub at: DateTime<Utc>,
}

/// A chat session with Claude Code CLI
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatSessionNode {
    pub id: Uuid,
    /// Claude CLI session ID (for --resume)
    pub cli_session_id: Option<String>,
    /// Associated project slug
    pub project_slug: Option<String>,
    /// Associated workspace slug (if session spans a workspace)
    #[serde(default)]
    pub workspace_slug: Option<String>,
    /// Working directory
    pub cwd: String,
    /// Session title (auto-generated or user-provided)
    pub title: Option<String>,
    /// Model used
    pub model: String,
    /// Creation timestamp
    pub created_at: DateTime<Utc>,
    /// Last update timestamp
    pub updated_at: DateTime<Utc>,
    /// Number of messages exchanged
    #[serde(default)]
    pub message_count: i64,
    /// Total cost in USD
    #[serde(default)]
    pub total_cost_usd: Option<f64>,
    /// Nexus conversation ID (for message history retrieval)
    #[serde(default)]
    pub conversation_id: Option<String>,
    /// Preview text (first user message, truncated to ~200 chars)
    #[serde(default)]
    pub preview: Option<String>,
    /// Permission mode override for this session (None = use global config)
    #[serde(default)]
    pub permission_mode: Option<String>,
    /// Additional directories exposed to Claude CLI (serialized as JSON array string in Neo4j)
    #[serde(default)]
    pub add_dirs: Option<Vec<String>>,
    /// Origin of the session — JSON string stored in Neo4j.
    /// Pattern: `{"type":"runner","run_id":"...","plan_id":"..."}` for PlanRunner sessions.
    /// None/empty for normal user-initiated sessions.
    #[serde(default)]
    pub spawned_by: Option<String>,
    /// Provider instance serving this session (`claude-code` when absent, which
    /// is every session written before the harness existed). Frozen at open.
    #[serde(default)]
    pub provider_id: Option<String>,
    /// Precedence level that chose the provider/model (A16), the serialised
    /// name of `chat::provider::RoutedBy`. Persisted so a resume never re-resolves.
    #[serde(default)]
    pub routed_by: Option<String>,
    /// Routing mode the conversation was OPENED with when the request named one
    /// (`primary` / `mixed` / `full`); absent = the settings in force decided.
    #[serde(default)]
    pub routing_mode: Option<String>,
    /// JSON list of the `{provider, model}` pairs the request restricted routing to.
    #[serde(default)]
    pub routing_pool: Option<String>,
    /// Reasoning effort the person chose for this conversation (`auto` or a level,
    /// `chat::effort`); absent = nobody chose, the engine keeps its default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Last level an engine confirmed for this conversation; absent = none, or unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_applied: Option<String>,
    /// Capability snapshot frozen at open (A4), JSON.
    #[serde(default)]
    pub capabilities: Option<String>,
    /// Engine the session was opened on, `agent` or `legacy`, written at creation BEFORE
    /// the provider opens (M2): a resume routes on it, never on whether the capability
    /// snapshot (a non-fatal write after the open) made it to the graph. Absent on a node
    /// written before it existed: `ChatSessionNode::opened_on_agent`.
    #[serde(default)]
    pub engine: Option<String>,
    /// Opaque provider resume token (A3), JSON.
    #[serde(default)]
    pub resume_token: Option<String>,
    /// Where the session runs: a project's directory, or the neutral directory the
    /// host made for it. Absent on every session written before it existed: `project`.
    #[serde(default)]
    pub execution_place: ExecutionPlace,
    /// `project_slug` was DEDUCED from the cwd (a session opened in all-projects mode),
    /// not chosen. Set by the server only, at open or resume — never read from a request.
    /// The deduced project gives the graph context; it is not a boundary: a parent with a
    /// workspace bounds its children to that workspace, not to the deduced project
    /// (ENV-WS). Absent on every session written before it existed: `false` (chosen),
    /// which keeps the strict rule.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub project_inferred: bool,
    /// What the session may do to the world, fixed at open and kept by every resume
    /// (`normal` | `read_only`). Absent on every session written before it existed: `normal`.
    #[serde(default, skip_serializing_if = "SessionAccess::is_normal")]
    pub access: SessionAccess,
    /// The person the session belongs to (the `sub` of the user who opened it, or of the
    /// person behind the agent session that opened it), fixed at open. Only that person
    /// answers its permission requests (P11b, review #679 finding 6). Absent on a session
    /// opened by the server itself (a plan run, a protocol) and on every session written
    /// before it existed: any signed-in person answers, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// A PERSON lifted this session's file scope (decision fce98b8a): they opened it in trust
    /// over REST, or its owner switched it to trust over the WebSocket. Only then does a native
    /// session in trust launch `nexus-tools --unscoped`. Never set by an agent, an MCP token, a
    /// service account, the runner, `delegate_task` or a protocol run; cleared when the session
    /// leaves trust. Absent on nodes written before it existed: not lifted.
    #[serde(default)]
    pub file_scope_lifted: bool,
    /// Set on a READ-ONLY mirror of a sub-agent another engine runs by itself
    /// (`chat::mirror`, P18c): `"claude_code"` for a sub-agent of Claude Code's own
    /// `Task`/`Agent` tool, copied from its parent's stream. Such a session has no process:
    /// a message sent to it is refused (409 `mirror_read_only`) and nothing resumes it.
    /// Absent on every other session (and on the wire: `skip_serializing_if`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror_of: Option<String>,
}

/// The person an `owner` field names, or nothing. THE one predicate for « does this session
/// belong to somebody? »: a blank value is nobody (the graph used to write `owner: ""` for
/// « nobody », and every node written before the field existed carries nothing), and so is the
/// anonymous user of a server without authentication.
///
/// It lives here, next to the field, so that a reader cannot answer the question its own way.
/// Measured 02/12/2026: 1 306 of 3 571 sessions read as owned by nobody, and two readers had
/// already decided it differently — `chat::place_confirmation::person_in_front` refused them a
/// worktree placement, `answerable_by` opened their permission requests to every signed-in
/// person. A node that reads as ownerless here reads as ownerless everywhere.
pub fn named_person(owner: Option<&str>) -> Option<&str> {
    owner
        .map(str::trim)
        .filter(|o| !o.is_empty() && *o != crate::auth::jwt::ANONYMOUS_USER_ID.to_string())
}

impl ChatSessionNode {
    /// Whether the person `sub` may answer this session's permission requests: its owner
    /// ([`named_person`]), or anyone on a session that belongs to nobody.
    pub fn answerable_by(&self, sub: &str) -> bool {
        named_person(self.owner.as_deref()).is_none_or(|owner| owner == sub)
    }

    /// The person this session belongs to, when its record names one ([`named_person`]).
    pub fn named_owner(&self) -> Option<&str> {
        named_person(self.owner.as_deref())
    }

    /// The `engine` a node is written with (M2).
    pub const ENGINE_AGENT: &'static str = "agent";
    /// See [`Self::ENGINE_AGENT`].
    pub const ENGINE_LEGACY: &'static str = "legacy";

    /// Whether this session was opened on the agent engine, and so resumes there.
    ///
    /// The explicit [`Self::engine`] decides, written before the open (M2); any value but
    /// `agent` is the historical engine. A node written before that field existed is legacy
    /// unless it carries the capability snapshot only the agent engine stored (the routing
    /// of its time; a provider other than Claude Code without one stays refused on resume,
    /// `provider_unavailable`).
    pub fn opened_on_agent(&self) -> bool {
        match self.engine.as_deref() {
            Some(engine) => engine == Self::ENGINE_AGENT,
            None => self.capabilities.is_some(),
        }
    }

    /// Whether the built-in Claude Code serves this session (`provider_id` absent on a
    /// node written before the harness).
    pub fn served_by_claude_code(&self) -> bool {
        self.provider_id
            .as_deref()
            .is_none_or(|p| p.is_empty() || p == "claude-code")
    }
}

// ============================================================================
// Session Tree Node (for discussion graph traversal)
// ============================================================================

/// A node in a session tree, representing a session and its position in
/// the SPAWNED_BY hierarchy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTreeNode {
    pub session_id: String,
    pub parent_session_id: Option<String>,
    pub spawn_type: Option<String>,
    pub run_id: Option<Uuid>,
    pub task_id: Option<Uuid>,
    pub depth: u32,
    pub created_at: Option<DateTime<Utc>>,
    /// Provider instance of the session; absent = claude-code. Filled by the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    /// Model of the session. Filled by the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Cost of this session alone; absent = unknown. Filled by the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// Cost of this session and every descendant, only when ALL are known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtree_cost_usd: Option<f64>,
    /// Depth limit of a delegation tree (root node only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<u32>,
    /// Live children limit per session (root node only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_children: Option<u32>,
    /// Whether the session is still live: `active` (in the chat manager) or
    /// `closed`. Filled by the API, never by the graph read.
    #[serde(default = "default_session_status")]
    pub status: String,
    /// Precedence level that chose the provider/model (A16), the serialised
    /// name of `chat::provider::RoutedBy`. Filled by the API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routed_by: Option<String>,
}

/// A session that is not live in the chat manager is `closed`.
fn default_session_status() -> String {
    "closed".to_string()
}

/// Lightweight session info for run-scoped queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session_id: String,
    pub title: Option<String>,
    pub model: String,
    pub spawn_type: Option<String>,
    pub task_id: Option<Uuid>,
    pub created_at: DateTime<Utc>,
}

// ============================================================================
// Chat Event Record (for WebSocket replay & persistence)
// ============================================================================

/// A persisted chat event with sequence number for replay support.
///
/// Events are stored as `(:ChatSession)-[:HAS_EVENT]->(:ChatEvent)` in Neo4j.
/// What a rebuild of the `:Agent` nodes found and made, published instead of assumed:
/// the number of model identities before and after, and where the ids were read.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentBackfill {
    /// `:Agent` nodes of kind `model` before the run.
    pub before: usize,
    /// The same, after: `after - before` is what the run created.
    pub after: usize,
    /// Distinct agent ids read from the `created_by` of notes.
    pub from_notes: usize,
    /// Distinct agent ids read from the session episodes.
    pub from_episodes: usize,
    /// `AUTHORED` edges drawn from the notes read (0 on a re-run: they already exist).
    pub authored: usize,
    /// `LIVED` edges drawn from the episodes read.
    pub lived: usize,
}

/// `stream_delta` events are NOT persisted (accumulated in memory, stored as
/// a single `assistant_text` at the end).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatEventRecord {
    pub id: Uuid,
    /// Session this event belongs to
    pub session_id: Uuid,
    /// Monotonically increasing sequence number (per session)
    pub seq: i64,
    /// Event type: "user_message", "assistant_text", "thinking", "tool_use",
    /// "tool_result", "permission_request", "ask_user_question", "result", "error"
    pub event_type: String,
    /// JSON-serialized event payload
    pub data: String,
    /// When this event was created
    pub created_at: DateTime<Utc>,
}

/// An entity discussed in a chat session (via DISCUSSED relation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscussedEntity {
    /// Entity type: "File", "Function", "Struct", "Trait", "Enum"
    pub entity_type: String,
    /// Entity identifier: file path (for File) or symbol name
    pub entity_id: String,
    /// Number of times the entity was mentioned in the session
    pub mention_count: i64,
    /// When the entity was last mentioned
    pub last_mentioned_at: Option<String>,
    /// Source file path (for symbols, not for File entities)
    pub file_path: Option<String>,
}

// ============================================================================
// Chat ↔ Plan/Task/RFC linking
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkedPlanInfo {
    pub id: Uuid,
    pub title: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkedTaskInfo {
    pub id: Uuid,
    pub title: String,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkedRfcInfo {
    pub id: Uuid,
    pub title: String,
}

impl LinkedRfcInfo {
    /// Its title is the first line of the note that is not blank, without the marks of a heading,
    /// 100 characters at most.
    pub(crate) fn of_note(id: Uuid, content: &str) -> Self {
        let first = content.lines().find(|l| !l.trim().is_empty());
        let first = first.unwrap_or("RFC").trim_start_matches('#').trim();
        Self {
            id,
            title: first.chars().take(100).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LinkedSessionInfo {
    #[serde(default)]
    pub linked_plans: Vec<LinkedPlanInfo>,
    #[serde(default)]
    pub linked_tasks: Vec<LinkedTaskInfo>,
    #[serde(default)]
    pub linked_rfcs: Vec<LinkedRfcInfo>,
}

/// Which stored relation a [`SessionLinkRow`] was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionLinkKind {
    /// `(:ChatSession)-[:SPAWNED_BY_RUN {run_id, plan_id, task_id}]->(:PlanRun)`
    RunRelation,
    /// `(:ChatSession)-[:ASSOCIATED_WITH]->(:Task)`
    TaskAssociation,
    /// `(:ChatSession)-[:ASSOCIATED_WITH]->(:Plan)`
    PlanAssociation,
    /// `(:ChatSession)-[:SPAWNED_BY {type, run_id, task_id}]->(:ChatSession)`:
    /// the plan is the one of the run carried by the relation, else the plan
    /// of the PARENT session (its run relation or plan association)
    SpawnedByRelation,
}

/// One stored session link, as read by the grouped
/// `GraphStore::get_session_link_rows` (one row per relation).
///
/// `plan_id` is the plan the link CARRIES (run relation, plan association);
/// `thread_plan_id` is the plan the link RESOLVES to (a task association
/// resolves through `(:Plan)-[:HAS_TASK]->(:Task)`), `None` when unknown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionLinkRow {
    pub session_id: Uuid,
    pub kind: SessionLinkKind,
    pub run_id: Option<Uuid>,
    pub task_id: Option<Uuid>,
    pub plan_id: Option<Uuid>,
    pub thread_plan_id: Option<Uuid>,
}

/// Tasks and dependency edges of SEVERAL plans, read in one grouped query
/// (the cockpit must not call `compute_waves` once per plan).
#[derive(Debug, Clone, Default)]
pub struct PlansTaskGraph {
    /// `(plan_id, task)` for every task of the requested plans.
    pub tasks: Vec<(Uuid, TaskNode)>,
    /// `(from, to)`: `from` DEPENDS_ON `to`, both in the same plan.
    pub edges: Vec<(Uuid, Uuid)>,
}

/// One project with the workspace it belongs to (grouped read of the
/// project -> lane map).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectWorkspaceRow {
    pub project_id: Uuid,
    pub project_slug: String,
    pub workspace_id: Uuid,
    pub workspace_slug: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionWithLinks {
    pub session: ChatSessionNode,
    pub links: LinkedSessionInfo,
    pub source: String,
}

// ============================================================================
// Graph visualization — PM layer lightweight structs
// ============================================================================

/// A PM entity for the graph visualization (plan, task, step, milestone, release, commit)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PmGraphNode {
    pub id: String,
    pub node_type: String,
    pub label: String,
    pub attributes: serde_json::Value,
}

/// What a [`PmGraphNode`] says beside its label.
#[derive(Debug, Clone, Default, Serialize)]
pub struct PmGraphDetails {
    /// As it is stored: each kind has its own spelling.
    pub status: Option<String>,
    pub priority: Option<i64>,
    pub target_date: Option<String>,
    pub version: Option<String>,
    /// Of a step, inside its task.
    pub order: Option<i64>,
    /// Of a commit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
}

impl PmGraphNode {
    /// Its label is the first line of what is said of it, cut past 80 characters.
    pub fn new(id: impl ToString, node_type: &str, said: &str, details: PmGraphDetails) -> Self {
        let line = said.lines().next().unwrap_or_default();
        let label = match line.chars().count() > 80 {
            true => line.chars().take(79).chain(['…']).collect(),
            false => line.to_string(),
        };
        Self {
            id: id.to_string(),
            node_type: node_type.to_string(),
            label,
            attributes: serde_json::to_value(details).unwrap_or_default(),
        }
    }
}

/// A PM edge for the graph visualization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PmGraphEdge {
    pub source: String,
    pub target: String,
    pub rel_type: String,
    pub attributes: Option<serde_json::Value>,
}

/// A chat session for the graph visualization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatGraphSession {
    pub id: String,
    pub title: String,
    pub model: Option<String>,
    pub message_count: i64,
    pub total_cost_usd: f64,
    pub created_at: String,
    /// The session that spawned this one (`SPAWNED_BY`): a sub-conversation, drawn as a
    /// link from the child to its parent instead of as an orphan dot.
    #[serde(default)]
    pub parent_session_id: Option<String>,
}

/// A DISCUSSED edge for the graph visualization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatGraphDiscussed {
    pub session_id: String,
    pub entity_type: String,
    pub entity_id: String,
    pub mention_count: i64,
}

// ============================================================================
// Code Structure Nodes (from Tree-sitter)
// ============================================================================

/// A source file in the codebase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileNode {
    pub path: String,
    pub language: String,
    pub hash: String,
    pub last_parsed: DateTime<Utc>,
    #[serde(default)]
    pub project_id: Option<Uuid>,
}

/// A module/namespace
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleNode {
    pub name: String,
    pub path: String,
    pub visibility: Visibility,
    pub file_path: String,
}

/// A struct/class definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructNode {
    pub name: String,
    pub visibility: Visibility,
    pub generics: Vec<String>,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub docstring: Option<String>,
    /// Parent class name (single inheritance: Java, Python, PHP, Ruby, etc.)
    #[serde(default)]
    pub parent_class: Option<String>,
    /// Implemented interfaces/protocols (Java implements, TS implements, Swift protocol conformance, etc.)
    #[serde(default)]
    pub interfaces: Vec<String>,
}

/// A trait/interface definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitNode {
    pub name: String,
    pub visibility: Visibility,
    pub generics: Vec<String>,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub docstring: Option<String>,
    /// Whether this trait is from an external crate (std, serde, etc.)
    #[serde(default)]
    pub is_external: bool,
    /// Source crate for external traits (e.g., "std", "serde", "tokio")
    #[serde(default)]
    pub source: Option<String>,
}

/// An enum definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnumNode {
    pub name: String,
    pub visibility: Visibility,
    pub variants: Vec<String>,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub docstring: Option<String>,
}

/// A function/method definition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionNode {
    pub name: String,
    pub visibility: Visibility,
    pub params: Vec<Parameter>,
    pub return_type: Option<String>,
    pub generics: Vec<String>,
    pub is_async: bool,
    pub is_unsafe: bool,
    pub complexity: u32,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub docstring: Option<String>,
    /// The block that owns this function when it is a method: the `impl` (Rust,
    /// Swift extension, Dart extension) or the class (every other language).
    /// `None` for a free function. It is part of the stable identity
    /// (`symbol_key::stable_symbol_key`): `impl A { fn new() }` and
    /// `impl B { fn new() }` in one file are two symbols, not one.
    #[serde(default)]
    pub owner: Option<SymbolOwner>,
}

/// The owner of a method: the type it is implemented on and, for a trait
/// implementation, the trait — `fmt` of `Display for A` and `fmt` of
/// `Debug for A` are two methods.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolOwner {
    pub type_name: String,
    #[serde(default)]
    pub trait_name: Option<String>,
}

impl SymbolOwner {
    /// A blank trait name is no trait at all — the graph stores `''` for
    /// "no trait" on `Impl` nodes, and the two shapes must be one owner.
    pub fn new(type_name: impl Into<String>, trait_name: Option<impl Into<String>>) -> Self {
        let trait_name = trait_name
            .map(Into::into)
            .filter(|t: &String| !t.trim().is_empty());
        Self {
            type_name: type_name.into(),
            trait_name,
        }
    }

    /// The qualifier that goes before the method name in its stable key:
    /// `Type` for an inherent method, `<Type as Trait>` (Rust's own fully
    /// qualified syntax) for a trait method.
    pub fn qualifier(&self) -> String {
        match &self.trait_name {
            Some(t) => format!("<{} as {}>", self.type_name, t),
            None => self.type_name.clone(),
        }
    }
}

/// A function parameter
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Parameter {
    pub name: String,
    pub type_name: Option<String>,
}

/// An impl block
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImplNode {
    pub for_type: String,
    pub trait_name: Option<String>,
    pub generics: Vec<String>,
    pub where_clause: Option<String>,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
}

/// A field in a struct
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldNode {
    pub name: String,
    pub type_name: String,
    pub visibility: Visibility,
    pub default_value: Option<String>,
}

/// An import/use statement
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportNode {
    pub path: String,
    pub alias: Option<String>,
    pub items: Vec<String>,
    pub file_path: String,
    pub line: u32,
    /// Rank of this import among the imports of the SAME path in the same
    /// file, in source order: 0 for the first (the usual case), 1 for a
    /// genuine duplicate (`use std::fmt;` at the top and again in
    /// `mod tests`). Part of the stable identity instead of the line, which
    /// changes with every edit above the import.
    #[serde(default)]
    pub occurrence: u32,
}

/// Visibility level
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Visibility {
    Public,
    #[default]
    Private,
    Crate,
    Super,
    InPath(String),
}

impl Visibility {
    /// The visibility that a node of the graph stores: its `Debug` form, whatever its case. Anything
    /// else is private.
    pub fn from_stored(stored: &str) -> Self {
        let in_path = stored
            .strip_prefix("InPath(\"")
            .and_then(|path| path.strip_suffix("\")"));
        if let Some(path) = in_path {
            return Self::InPath(path.to_string());
        }
        match stored.to_ascii_lowercase().as_str() {
            "public" => Self::Public,
            "crate" => Self::Crate,
            "super" => Self::Super,
            _ => Self::Private,
        }
    }
}

// ============================================================================
// Plan Nodes (for coordination)
// ============================================================================

/// A development plan containing tasks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanNode {
    pub id: Uuid,
    pub title: String,
    pub description: String,
    pub status: PlanStatus,
    pub created_at: DateTime<Utc>,
    pub created_by: String,
    pub priority: i32,
    #[serde(default)]
    pub project_id: Option<Uuid>,
    /// Pre-enriched execution context (JSON) — cached by plan enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_context: Option<String>,
    /// Pre-enriched persona profile (JSON) — cached by plan enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
}

/// Status of a plan
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    Draft,
    Approved,
    InProgress,
    Completed,
    Cancelled,
}

impl fmt::Display for PlanStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Draft => "draft",
            Self::Approved => "approved",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        })
    }
}

/// A task within a plan
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskNode {
    pub id: Uuid,
    /// Short title for the task
    pub title: Option<String>,
    /// Detailed description of what needs to be done
    pub description: String,
    pub status: TaskStatus,
    pub assigned_to: Option<String>,
    /// When the task became [`TaskStatus::Interrupted`]; cleared when it is resumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted_at: Option<DateTime<Utc>>,
    /// Why it was interrupted ("server restarted", "owner session ended", "plan completed").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted_reason: Option<String>,
    /// Priority (higher = more important)
    pub priority: Option<i32>,
    /// Labels/tags for categorization
    #[serde(default)]
    pub tags: Vec<String>,
    /// Acceptance criteria - conditions that must be met for task completion
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    /// Files expected to be modified by this task
    #[serde(default)]
    pub affected_files: Vec<String>,
    pub estimated_complexity: Option<u32>,
    pub actual_complexity: Option<u32>,
    /// Due date (a YYYY-MM-DD calendar day), stored as a plain string in Neo4j.
    /// Drives the /today "at risk" (overdue) view and the future agenda.
    pub due_date: Option<NaiveDate>,
    /// Estimated duration in minutes.
    pub estimated_minutes: Option<u32>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    /// Frustration score (0.0-1.0) — bio-inspired adaptive stress signal.
    /// Accumulates on blocked/failure events, decays on step completion.
    #[serde(default)]
    pub frustration_score: f64,
    /// Pre-enriched execution context (JSON) — cached by plan/task enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_context: Option<String>,
    /// Pre-enriched persona profile (JSON) — cached by plan/task enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
    /// Pre-built prompt cache — full prompt ready for the runner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<String>,
}

/// Status of a task
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    InProgress,
    Blocked,
    Completed,
    Failed,
    /// Work that was under way when whatever was driving it disappeared (the server stopped, a
    /// session ended). Neither `Pending` (the information that something was started would be
    /// lost) nor `Failed` (nothing failed). Never picked up by the scheduler on its own and never
    /// counted as done for the tasks that depend on it: it waits for somebody to resume it.
    Interrupted,
}

impl fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Blocked => "blocked",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        })
    }
}

/// Task counters for one entity (plan, project or milestone).
///
/// Returned in batch by `GET /api/progress` so list cards can show a progress
/// bar without one request per row.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskCounts {
    pub total: u32,
    pub completed: u32,
    pub in_progress: u32,
    pub blocked: u32,
    pub pending: u32,
    pub failed: u32,
    /// Work started and then left without an owner (see [`TaskStatus::Interrupted`]).
    #[serde(default)]
    pub interrupted: u32,
}

impl TaskCounts {
    /// Count tasks by status.
    pub fn from_tasks<'a>(tasks: impl IntoIterator<Item = &'a TaskNode>) -> Self {
        let mut c = Self::default();
        for t in tasks {
            c.total += 1;
            match t.status {
                TaskStatus::Completed => c.completed += 1,
                TaskStatus::InProgress => c.in_progress += 1,
                TaskStatus::Blocked => c.blocked += 1,
                TaskStatus::Pending => c.pending += 1,
                TaskStatus::Failed => c.failed += 1,
                TaskStatus::Interrupted => c.interrupted += 1,
            }
        }
        c
    }
}

/// What a project holds, in numbers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectCounts {
    pub files: usize,
    pub functions: usize,
    /// By what they are (`gotcha`, `pattern`...), whatever became of them.
    pub notes: std::collections::BTreeMap<String, usize>,
    /// Those to look at again: to review, or stale.
    pub to_review: usize,
    pub decisions: usize,
    pub plans: usize,
    pub tasks: TaskCounts,
    pub steps: usize,
    pub milestones: usize,
    pub releases: usize,
    pub conversations: usize,
    pub messages: i64,
    pub cost_usd: f64,
    /// The files, the symbols and the rest that its conversations mentioned, each once.
    pub discussed: usize,
}

/// Entity kind a batch progress request is computed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgressKind {
    Plan,
    Project,
    Milestone,
}

/// A task with its parent plan information (for global task queries)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskWithPlan {
    /// The task itself
    #[serde(flatten)]
    pub task: TaskNode,
    /// ID of the parent plan
    pub plan_id: Uuid,
    /// Title of the parent plan
    pub plan_title: String,
    /// Status of the parent plan (e.g. "draft", "in_progress", "completed")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_status: Option<String>,
}

/// A step within a task
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepNode {
    pub id: Uuid,
    pub order: u32,
    pub description: String,
    pub status: StepStatus,
    pub verification: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    /// Pre-enriched execution context (JSON) — cached by plan/task enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_context: Option<String>,
    /// Pre-enriched persona profile (JSON) — cached by plan/task enrich action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona: Option<String>,
}

/// What deleting a task removed along with it, and what it let go.
///
/// A task owns its steps: deleting the task deletes them. Its decisions
/// (`(Task)-[:INFORMED_BY]->(Decision)`) outlive it: the edge is removed, the
/// decision and its AFFECTS edges stay, and it then belongs to no task — a
/// decision records why something was decided, which a cleaned-up task does
/// not undo. They used to be deleted silently (issue #1189), then deleted and
/// reported (#1223); they are now detached and reported.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskDeletion {
    /// Steps deleted with the task.
    pub steps_deleted: usize,
    /// Decisions deleted with the task. Always empty since the decisions
    /// survive their task; kept so the wire contract stays additive.
    #[serde(default)]
    pub deleted_decision_ids: Vec<Uuid>,
    /// Decisions that were the task's and now belong to no task.
    #[serde(default)]
    pub detached_decision_ids: Vec<Uuid>,
}

/// Status of a step
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    InProgress,
    Completed,
    Skipped,
}

impl fmt::Display for StepStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Skipped => "skipped",
        })
    }
}

/// Decision status lifecycle: proposed → accepted → deprecated/superseded
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DecisionStatus {
    /// Newly created, not yet validated
    Proposed,
    /// Validated and active
    Accepted,
    /// No longer recommended but not replaced
    Deprecated,
    /// Replaced by another decision (via SUPERSEDES relation)
    Superseded,
}

impl std::fmt::Display for DecisionStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Proposed => write!(f, "proposed"),
            Self::Accepted => write!(f, "accepted"),
            Self::Deprecated => write!(f, "deprecated"),
            Self::Superseded => write!(f, "superseded"),
        }
    }
}

impl std::str::FromStr for DecisionStatus {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "proposed" => Ok(Self::Proposed),
            "accepted" => Ok(Self::Accepted),
            "deprecated" => Ok(Self::Deprecated),
            "superseded" => Ok(Self::Superseded),
            _ => Err(anyhow::anyhow!("Invalid decision status: {}", s)),
        }
    }
}

/// An architectural decision
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionNode {
    pub id: Uuid,
    pub description: String,
    pub rationale: String,
    pub alternatives: Vec<String>,
    pub chosen_option: Option<String>,
    pub decided_by: String,
    pub decided_at: DateTime<Utc>,
    /// Lifecycle status: proposed, accepted, deprecated, superseded
    #[serde(default = "default_decision_status")]
    pub status: DecisionStatus,
    /// Vector embedding (768d, nomic-embed-text) for semantic search.
    /// Stored via `db.create.setNodeVectorProperty` for HNSW index compatibility.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f64>>,
    /// Name of the embedding model used (for traceability on re-embed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// Scar intensity from negative reasoning feedback (0.0 = no scar, 1.0 = max).
    /// Biomimicry: Elun HypersphereIdentity.Scar — penalizes decisions in search scoring.
    #[serde(default)]
    pub scar_intensity: f64,
    /// Consent to share this decision beyond its project. `NotSet` for every
    /// node written before this field existed (absent property); the project
    /// policy decides for cross-project reads, see `sharing::consent_gate::may_read`.
    #[serde(default)]
    pub sharing_consent: crate::episodes::distill_models::SharingConsent,
}

fn default_decision_status() -> DecisionStatus {
    DecisionStatus::Proposed
}

/// An AFFECTS relation from a Decision to an entity
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffectsRelation {
    /// Type of the affected entity (File, Function, Struct, Trait, etc.)
    pub entity_type: String,
    /// Identifier of the affected entity (path for File, id for others)
    pub entity_id: String,
    /// Human-readable name of the entity
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity_name: Option<String>,
    /// Optional description of how the decision impacts this entity
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impact_description: Option<String>,
}

/// A decision as listed by status (cockpit "to decide" lane), with the
/// task that recorded it and the project that task belongs to so the caller
/// can attach it to a workspace lane without a second round trip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionListItem {
    #[serde(flatten)]
    pub decision: DecisionNode,
    /// Task that recorded the decision (INFORMED_BY), if still linked.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub task_id: Option<Uuid>,
    /// Project owning that task's plan, if any.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub project_id: Option<Uuid>,
}

/// A decision in a timeline view, with its supersession chain
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionTimelineEntry {
    pub decision: DecisionNode,
    /// IDs of decisions this one supersedes (chain from newest to oldest)
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub supersedes_chain: Vec<Uuid>,
    /// ID of the decision that supersedes this one (if any)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<Uuid>,
}

/// A constraint on a plan
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintNode {
    pub id: Uuid,
    pub constraint_type: ConstraintType,
    pub description: String,
    pub enforced_by: Option<String>,
}

/// Type of constraint
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintType {
    Performance,
    Compatibility,
    Security,
    Style,
    Testing,
    Other,
}

impl fmt::Display for ConstraintType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Performance => "performance",
            Self::Compatibility => "compatibility",
            Self::Security => "security",
            Self::Style => "style",
            Self::Testing => "testing",
            Self::Other => "other",
        })
    }
}

/// An agent that executes tasks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentNode {
    pub id: String,
    pub name: String,
    pub agent_type: String,
    pub capabilities: Vec<String>,
    pub current_task: Option<Uuid>,
    pub last_active: DateTime<Utc>,
}

/// A git commit
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitNode {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: DateTime<Utc>,
}

/// Info about a file changed in a commit (for TOUCHES relations).
///
/// Supports two JSON input formats (backward compatible):
/// - String: `"src/main.rs"` → `FileChangedInfo { path: "src/main.rs", additions: None, deletions: None }`
/// - Object: `{ "path": "src/main.rs", "additions": 10, "deletions": 3 }`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileChangedInfo {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub additions: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deletions: Option<i64>,
}

impl From<String> for FileChangedInfo {
    fn from(path: String) -> Self {
        Self {
            path,
            additions: None,
            deletions: None,
        }
    }
}

impl From<&str> for FileChangedInfo {
    fn from(path: &str) -> Self {
        Self {
            path: path.to_string(),
            additions: None,
            deletions: None,
        }
    }
}

/// Info about a file touched by a commit (returned by get_commit_files)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitFileInfo {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub additions: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deletions: Option<i64>,
}

/// A commit in the history of a file (returned by get_file_history)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileHistoryEntry {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub additions: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deletions: Option<i64>,
}

/// A pair of files that co-change (returned by get_co_change_graph)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoChangePair {
    pub file_a: String,
    pub file_b: String,
    pub count: i64,
    pub last_at: Option<String>,
}

/// A file that co-changes with a given file (returned by get_file_co_changers)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoChanger {
    pub path: String,
    pub count: i64,
    pub last_at: Option<String>,
}

/// A file that co-changes *transitively* with a given file.
///
/// Detected via BFS over the CO_CHANGED graph: if A↔B and B↔C co-change
/// frequently, then A~C has a transitive coupling even without direct co-change.
///
/// # References
/// - Rolfsnes et al. (2018) — "Detecting Evolutionary Coupling Using Transitive Association Rules"
/// - Oliva & Gerosa (2015) — transitive co-change correlates with software defects
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitiveCoChanger {
    /// The transitively co-changed file path
    pub path: String,
    /// Product of CO_CHANGED counts along the shortest path (exponential decay)
    pub score: f64,
    /// Number of hops in the CO_CHANGED graph (2 = A→B→C)
    pub depth: i64,
    /// The intermediate file(s) forming the transitive chain
    pub via: Vec<String>,
}

/// Configuration for transitive co-change computation.
///
/// # References
/// - Rolfsnes et al. (2018) — "Detecting Evolutionary Coupling Using Transitive Association Rules"
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitiveCoChangeConfig {
    /// Maximum BFS depth for transitive co-change detection (default: 2)
    pub max_transitive_depth: i64,
    /// Minimum transitive score to keep a relation (default: 0.1)
    /// Score = product of normalized edge weights along the path
    pub min_transitive_score: f64,
}

impl Default for TransitiveCoChangeConfig {
    fn default() -> Self {
        Self {
            max_transitive_depth: 2,
            min_transitive_score: 0.1,
        }
    }
}

/// Deserializes a list of file changes that can be either strings or objects.
/// This allows backward-compatible API: `["a.rs", "b.rs"]` or `[{"path": "a.rs", "additions": 10}]`
pub fn deserialize_files_changed<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<FileChangedInfo>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum FileEntry {
        Simple(String),
        Detailed(FileChangedInfo),
    }

    let opt: Option<Vec<FileEntry>> = Option::deserialize(deserializer)?;
    Ok(opt.map(|entries| {
        entries
            .into_iter()
            .map(|e| match e {
                FileEntry::Simple(path) => FileChangedInfo::from(path),
                FileEntry::Detailed(info) => info,
            })
            .collect()
    }))
}

// ============================================================================
// Release and Milestone Nodes
// ============================================================================

/// A detected business process (entry point → terminal through CALLS graph).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessNode {
    pub id: String,
    pub label: String,
    /// "intra_community" or "cross_community"
    pub process_type: String,
    pub step_count: u32,
    pub entry_point_id: String,
    pub terminal_id: String,
    pub communities: Vec<u32>,
    pub project_id: Option<Uuid>,
}

// ============================================================================

/// A release/version of the project
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseNode {
    pub id: Uuid,
    /// Version string (e.g., "1.0.0", "2.0.0-beta")
    pub version: String,
    /// Human-readable title (e.g., "Initial Release")
    pub title: Option<String>,
    pub description: Option<String>,
    pub status: ReleaseStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub released_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub project_id: Uuid,
}

/// Status of a release
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseStatus {
    Planned,
    InProgress,
    Released,
    Cancelled,
}

impl fmt::Display for ReleaseStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planned => "planned",
            Self::InProgress => "in_progress",
            Self::Released => "released",
            Self::Cancelled => "cancelled",
        })
    }
}

// ============================================================================
// Environments & deployments
// ============================================================================

/// A place where a project runs (dev, staging, production, ...).
///
/// `(Project)-[:HAS_ENVIRONMENT]->(Environment)`. The name is unique per project.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnvironmentNode {
    pub id: Uuid,
    pub project_id: Uuid,
    pub name: String,
    pub kind: EnvironmentKind,
    pub url: Option<String>,
    pub description: Option<String>,
    /// Free-form JSON string (host, region, runtime, ...)
    pub config: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Kind of environment
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentKind {
    Dev,
    Staging,
    Production,
    Other,
}

impl EnvironmentKind {
    /// Canonical snake_case name (also the value persisted in Neo4j)
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Staging => "staging",
            Self::Production => "production",
            Self::Other => "other",
        }
    }
}

impl std::fmt::Display for EnvironmentKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for EnvironmentKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "dev" => Ok(Self::Dev),
            "staging" => Ok(Self::Staging),
            "production" => Ok(Self::Production),
            "other" => Ok(Self::Other),
            _ => Err(format!(
                "Invalid environment kind '{}': expected dev, staging, production or other",
                s
            )),
        }
    }
}

/// One deployment of a project version/commit to an environment.
///
/// `(Environment)-[:HAS_DEPLOYMENT]->(Deployment)`, and optionally
/// `(Deployment)-[:DEPLOYS]->(Commit)` when a commit node with that sha exists.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeploymentNode {
    pub id: Uuid,
    pub environment_id: Uuid,
    pub version: Option<String>,
    pub commit_sha: Option<String>,
    pub status: DeploymentStatus,
    pub notes: Option<String>,
    pub created_by: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

/// Status of a deployment
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    RolledBack,
}

impl DeploymentStatus {
    /// Canonical snake_case name (also the value persisted in Neo4j)
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::RolledBack => "rolled_back",
        }
    }

    /// True once the deployment can no longer change on its own
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::RolledBack)
    }
}

impl std::fmt::Display for DeploymentStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for DeploymentStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "pending" => Ok(Self::Pending),
            "running" => Ok(Self::Running),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "rolled_back" => Ok(Self::RolledBack),
            _ => Err(format!(
                "Invalid deployment status '{}': expected pending, running, succeeded, failed or rolled_back",
                s
            )),
        }
    }
}

/// Number of recent statuses reported per environment in the deployment matrix
pub const DEPLOYMENT_MATRIX_RECENT: usize = 5;

/// One row of the deployment matrix: an environment and what was deployed there.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeploymentMatrixEntry {
    pub environment: EnvironmentNode,
    pub latest_deployment: Option<DeploymentNode>,
    /// Statuses of the last deployments, newest first (at most
    /// [`DEPLOYMENT_MATRIX_RECENT`])
    pub recent_statuses: Vec<DeploymentStatus>,
}

/// A milestone in the roadmap
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MilestoneNode {
    pub id: Uuid,
    pub title: String,
    pub description: Option<String>,
    pub status: MilestoneStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub closed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub project_id: Uuid,
}

/// Status of a milestone
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MilestoneStatus {
    Planned,
    Open,
    InProgress,
    Completed,
    Closed,
}

impl fmt::Display for MilestoneStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planned => "planned",
            Self::Open => "open",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Closed => "closed",
        })
    }
}

// ============================================================================
// Workspace Milestone Node (cross-project coordination)
// ============================================================================

/// A milestone that spans multiple projects in a workspace
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceMilestoneNode {
    pub id: Uuid,
    pub workspace_id: Uuid,
    pub title: String,
    pub description: Option<String>,
    pub status: MilestoneStatus,
    pub target_date: Option<DateTime<Utc>>,
    pub closed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub tags: Vec<String>,
}

// ============================================================================
// Resource Node (shared contracts/specs)
// ============================================================================

/// Type of shared resource
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResourceType {
    /// OpenAPI, Swagger, RAML
    ApiContract,
    /// Protocol buffers
    Protobuf,
    /// GraphQL schema
    GraphqlSchema,
    /// JSON Schema
    JsonSchema,
    /// Database migrations, DDL
    DatabaseSchema,
    /// Shared type definitions
    SharedTypes,
    /// Configuration files
    Config,
    /// Technical documentation
    Documentation,
    /// Other resource type
    Other,
}

impl std::str::FromStr for ResourceType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().replace("_", "").as_str() {
            "apicontract" | "api_contract" => Ok(ResourceType::ApiContract),
            "protobuf" => Ok(ResourceType::Protobuf),
            "graphqlschema" | "graphql_schema" | "graphql" => Ok(ResourceType::GraphqlSchema),
            "jsonschema" | "json_schema" => Ok(ResourceType::JsonSchema),
            "databaseschema" | "database_schema" | "database" => Ok(ResourceType::DatabaseSchema),
            "sharedtypes" | "shared_types" => Ok(ResourceType::SharedTypes),
            "config" => Ok(ResourceType::Config),
            "documentation" | "docs" => Ok(ResourceType::Documentation),
            "other" => Ok(ResourceType::Other),
            _ => Err(format!("Unknown ResourceType: {}", s)),
        }
    }
}

/// A shared resource (contract, spec, schema) referenced by file path
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceNode {
    pub id: Uuid,
    /// Workspace that owns this resource (if workspace-level)
    pub workspace_id: Option<Uuid>,
    /// Project that owns this resource (if project-level)
    pub project_id: Option<Uuid>,
    pub name: String,
    pub resource_type: ResourceType,
    /// Path to the spec file
    pub file_path: String,
    /// External URL (optional)
    pub url: Option<String>,
    /// Format hint (e.g., "openapi", "protobuf", "graphql")
    pub format: Option<String>,
    /// Version of the resource
    pub version: Option<String>,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    /// Extensible metadata as JSON
    #[serde(default)]
    pub metadata: serde_json::Value,
}

// ============================================================================
// Component Node (deployment topology)
// ============================================================================

/// Type of deployment component
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComponentType {
    /// Backend service/API
    Service,
    /// Frontend application
    Frontend,
    /// Background worker
    Worker,
    /// Database
    Database,
    /// Message queue (RabbitMQ, Kafka, etc.)
    MessageQueue,
    /// Cache (Redis, Memcached, etc.)
    Cache,
    /// API Gateway / Load balancer
    Gateway,
    /// External service (third-party)
    External,
    /// Library or framework consumed at build time, not deployed on its own.
    /// Without this, every library lands in `Other` beside genuine services.
    Library,
    /// Command-line tool. An entry point into the system like a frontend is,
    /// which is why typing one as `Service` misplaces it entirely.
    Cli,
    /// Other component type
    Other,
}

impl std::str::FromStr for ComponentType {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().replace("_", "").as_str() {
            "service" => Ok(ComponentType::Service),
            "frontend" => Ok(ComponentType::Frontend),
            "worker" => Ok(ComponentType::Worker),
            "database" | "db" => Ok(ComponentType::Database),
            "messagequeue" | "message_queue" | "queue" => Ok(ComponentType::MessageQueue),
            "cache" => Ok(ComponentType::Cache),
            "gateway" | "apigateway" | "api_gateway" => Ok(ComponentType::Gateway),
            "external" => Ok(ComponentType::External),
            "library" | "lib" | "framework" => Ok(ComponentType::Library),
            "cli" | "commandline" | "tool" => Ok(ComponentType::Cli),
            "other" => Ok(ComponentType::Other),
            _ => Err(format!("Unknown ComponentType: {}", s)),
        }
    }
}

/// A component as architecture derivation wants it written.
///
/// A struct rather than a parameter list: this carries two `Option<String>` and a
/// `Vec<String>` side by side, which is the shape that let `component_type` go
/// missing from the update path unnoticed in the first place.
#[derive(Debug, Clone)]
pub struct DerivedComponentWrite {
    pub workspace_id: Uuid,
    /// Identity, together with the workspace. The product name, not the client
    /// package: a Rust project and a TypeScript one reaching the same Neo4j must
    /// resolve to one node.
    pub name: String,
    pub component_type: ComponentType,
    pub description: Option<String>,
    pub runtime: Option<String>,
    pub tags: Vec<String>,
    /// Free-form config carrying the provenance of this derivation.
    pub config: serde_json::Value,
}

/// Fields to change on a component. `None` leaves a field untouched.
///
/// A named struct rather than a positional argument list: the update path carries
/// four `Option<String>` in a row, and two of them were once swappable without the
/// compiler noticing. `component_type` in particular was absent from this update
/// path entirely, so the API reported success while silently discarding it.
#[derive(Debug, Clone, Default)]
pub struct ComponentUpdate {
    pub name: Option<String>,
    pub component_type: Option<ComponentType>,
    pub description: Option<String>,
    pub runtime: Option<String>,
    pub config: Option<serde_json::Value>,
    pub tags: Option<Vec<String>>,
}

/// A component in the deployment topology
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentNode {
    pub id: Uuid,
    pub workspace_id: Uuid,
    pub name: String,
    pub component_type: ComponentType,
    pub description: Option<String>,
    /// Runtime environment (e.g., "docker", "kubernetes", "lambda")
    pub runtime: Option<String>,
    /// Configuration (env vars, ports, etc.) as JSON
    #[serde(default)]
    pub config: serde_json::Value,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// A dependency between components
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentDependency {
    pub from_id: Uuid,
    pub to_id: Uuid,
    /// Communication protocol (e.g., "http", "grpc", "amqp", "tcp")
    pub protocol: Option<String>,
    /// Whether this dependency is required for the component to function
    #[serde(default = "default_true")]
    pub required: bool,
}

fn default_true() -> bool {
    true
}

// ============================================================================
// Code exploration result types
// ============================================================================

/// Summary of a function for code exploration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionSummaryNode {
    pub name: String,
    pub signature: String,
    pub line: u32,
    pub is_async: bool,
    pub is_public: bool,
    pub complexity: u32,
    pub docstring: Option<String>,
}

impl FunctionNode {
    /// `async fn name(a: A, b) -> R`
    pub fn signature(&self) -> String {
        let param = |p: &Parameter| match &p.type_name {
            Some(type_name) => format!("{}: {type_name}", p.name),
            None => p.name.clone(),
        };
        let params: Vec<String> = self.params.iter().map(param).collect();
        let returned = self.return_type.as_ref();
        format!(
            "{}fn {}({}){}",
            if self.is_async { "async " } else { "" },
            self.name,
            params.join(", "),
            returned.map_or_else(String::new, |t| format!(" -> {t}")),
        )
    }
}

impl FunctionSummaryNode {
    /// What the summary of a file says of one of its functions.
    pub fn of(function: &FunctionNode) -> Self {
        Self {
            name: function.name.clone(),
            signature: function.signature(),
            line: function.line_start,
            is_async: function.is_async,
            is_public: function.visibility == Visibility::Public,
            complexity: function.complexity,
            docstring: function.docstring.clone(),
        }
    }
}

/// Summary of a struct for code exploration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructSummaryNode {
    pub name: String,
    pub line: u32,
    pub is_public: bool,
    pub docstring: Option<String>,
}

/// A reference to a symbol found in the codebase
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolReferenceNode {
    pub file_path: String,
    pub line: u32,
    pub context: String,
    pub reference_type: String,
}

/// What the layout of the code is made of: a file, with how much it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileShapeNode {
    pub path: String,
    /// None for a file that was read for no project.
    pub project_id: Option<Uuid>,
    pub language: String,
    pub functions: usize,
    pub structs: usize,
    /// Whether it imports a file, or a file imports it.
    pub linked: bool,
}

/// Where a function is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionPlaceNode {
    pub file_path: String,
    pub line: u32,
}

/// Language statistics for architecture overview
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageStatsNode {
    pub language: String,
    pub file_count: usize,
}

/// Trait metadata from the graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitInfoNode {
    pub is_external: bool,
    pub source: Option<String>,
}

/// A type that implements a trait
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitImplementorNode {
    pub type_name: String,
    pub file_path: String,
    pub line: u32,
}

/// Trait info for a type
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypeTraitInfoNode {
    pub name: String,
    pub full_path: Option<String>,
    pub file_path: String,
    pub is_external: bool,
    pub source: Option<String>,
}

/// Impl block detail with methods
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImplBlockDetailNode {
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub trait_name: Option<String>,
    pub methods: Vec<String>,
}

/// File import info
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileImportNode {
    pub path: String,
    pub language: String,
}

/// Aggregated symbol names for a file
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileSymbolNamesNode {
    pub functions: Vec<String>,
    pub structs: Vec<String>,
    pub traits: Vec<String>,
    pub enums: Vec<String>,
}

/// A file with connection counts (imports + dependents) and optional GDS analytics scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectedFileNode {
    pub path: String,
    pub imports: i64,
    pub dependents: i64,
    /// PageRank score from graph analytics (higher = more structurally important)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pagerank: Option<f64>,
    /// Betweenness centrality score (higher = more bridge-like)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub betweenness: Option<f64>,
    /// Human-readable community label (e.g., "MCP Tool Pipeline")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub community_label: Option<String>,
    /// Numeric community identifier
    #[serde(skip_serializing_if = "Option::is_none")]
    pub community_id: Option<i64>,
}

/// GDS analytics properties for a single node (File or Function).
/// Returned by `get_node_analytics()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeAnalyticsRow {
    pub pagerank: Option<f64>,
    pub betweenness: Option<f64>,
    pub community_id: Option<i64>,
    pub community_label: Option<String>,
}

/// A community row returned by `get_project_communities()`.
/// Represents a Louvain community detected by graph analytics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityRow {
    /// Numeric community identifier
    pub community_id: i64,
    /// Human-readable community label
    pub community_label: String,
    /// Number of files in this community
    pub file_count: usize,
    /// Top files in this community (by pagerank, up to 3)
    pub key_files: Vec<String>,
    /// Number of unique WL hash fingerprints in this community (structural diversity)
    pub unique_fingerprints: usize,
}

/// A "god function" — a function with too many callers/callees.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GodFunction {
    pub name: String,
    pub file: String,
    pub in_degree: usize,
    pub out_degree: usize,
}

/// Structural health report for a project's codebase.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeHealthReport {
    /// The first ten, those that the most functions call first.
    pub god_functions: Vec<GodFunction>,
    /// How many there are, those that are not told included.
    pub god_function_count: usize,
    /// The first twenty, by path.
    pub orphan_files: Vec<String>,
    pub orphan_file_count: usize,
    pub coupling_metrics: Option<CouplingMetrics>,
    /// WorldModel prediction accuracy (biomimicry T7)
    pub prediction_accuracy: Option<PredictionAccuracy>,
}

/// WorldModel prediction accuracy metrics (biomimicry T7).
/// Measures how well CO_CHANGED/DISCUSSED patterns predict file access.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionAccuracy {
    /// Number of correctly predicted file accesses
    pub hits: i64,
    /// Total file accesses measured
    pub total: i64,
    /// Hit rate (hits / total), or 0.0 if total == 0
    pub accuracy: f64,
    /// Number of sessions analyzed
    pub sessions_analyzed: i64,
}

/// Snapshot of key health metrics before/after a maintenance cycle (biomimicry T11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenanceSnapshot {
    /// Composite health score (god_functions penalty + orphan penalty + coupling bonus)
    pub health_score: f64,
    /// Number of synapses with strength > 0
    pub active_synapses: i64,
    /// Average energy across all notes
    pub mean_energy: f64,
    /// Total number of active skills
    pub skill_count: i64,
    /// Total number of active notes
    pub note_count: i64,
    /// Timestamp of the snapshot
    pub captured_at: String,
}

/// Report comparing pre/post maintenance snapshots (biomimicry T11).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenanceReport {
    pub before: MaintenanceSnapshot,
    pub after: MaintenanceSnapshot,
    /// Delta for each metric (after - before)
    pub delta_health_score: f64,
    pub delta_active_synapses: i64,
    pub delta_mean_energy: f64,
    pub delta_skill_count: i64,
    pub delta_note_count: i64,
    /// Success rate: fraction of metrics that improved or stayed stable
    pub success_rate: f64,
    /// Maintenance level that was run
    pub maintenance_level: String,
    /// Duration in milliseconds
    pub duration_ms: u64,
}

/// Scaffolding level for adaptive task complexity (biomimicry T8).
/// Inspired by Elun's DifficultyAdjustment and 5 cognitive levels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaffoldingLevel {
    /// Level 0-4 (L0=reflexe, L1=associatif, L2=contextuel, L3=stratégique, L4=méta-cognitif)
    pub level: u8,
    /// Human-readable label
    pub label: String,
    /// Recommended steps per task at this level
    pub recommended_steps: String,
    /// Task success rate over last N tasks (completed / (completed + failed))
    pub task_success_rate: f64,
    /// Average frustration score across recent tasks (0.0-1.0)
    pub avg_frustration: f64,
    /// Scar density: average scar_intensity across project notes
    pub scar_density: f64,
    /// Homeostatic pain: fraction of homeostasis ratios out of equilibrium
    pub homeostasis_pain: f64,
    /// Composite competence score (0.0-1.0) combining all metrics
    pub competence_score: f64,
    /// Whether the level was manually overridden
    pub is_overridden: bool,
    /// Number of tasks analyzed
    pub tasks_analyzed: i64,
}

/// Deep maintenance report — aggressive cleanup when stagnation is detected (biomimicry T12).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepMaintenanceReport {
    /// Stagnation report that triggered deep maintenance
    pub stagnation: StagnationReport,
    /// Regular maintenance result from "full" level
    pub maintenance: Option<serde_json::Value>,
    /// Number of stale notes flagged for review
    pub stale_notes_flagged: usize,
    /// Number of stuck tasks identified (in_progress > 48h)
    pub stuck_tasks_found: usize,
    /// Number of note→entity LINKED_TO relations (re)created by knowledge reconstruction
    #[serde(default)]
    pub notes_relinked: usize,
    /// Number of decision→entity AFFECTS relations (re)created by knowledge reconstruction
    #[serde(default)]
    pub affects_created: usize,
    /// Recommendations generated
    pub recommendations: Vec<String>,
}

/// Global stagnation report — detects when an entire project is stuck (biomimicry T12).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagnationReport {
    /// Whether global stagnation is detected
    pub is_stagnating: bool,
    /// Number of tasks completed in the last 48h
    pub tasks_completed_48h: i64,
    /// Average frustration across in-progress tasks (0.0-1.0)
    pub avg_frustration: f64,
    /// Mean note energy trend: negative = declining
    pub energy_trend: f64,
    /// Number of new TOUCHES commits in the last 48h
    pub commits_48h: i64,
    /// Number of stagnation signals triggered (0-4)
    pub signals_triggered: u8,
    /// Human-readable recommendations
    pub recommendations: Vec<String>,
}

impl StagnationReport {
    /// What the four signals say: three of them make a project stagnate. `mean_energy` is that of the
    /// active notes, 1.0 when there is none.
    pub fn of(
        tasks_completed_48h: i64,
        avg_frustration: f64,
        mean_energy: f64,
        commits_48h: i64,
    ) -> Self {
        // Negative below the middle: a proxy, there is no history of the energy.
        let energy_trend = mean_energy - 0.5;
        let mut recommendations: Vec<String> = Vec::new();
        if tasks_completed_48h == 0 {
            recommendations.push(
                "No tasks completed in 48h — consider reviewing blocked tasks or splitting large tasks."
                    .to_string(),
            );
        }
        if avg_frustration > 0.6 {
            recommendations.push(format!(
                "High avg frustration ({avg_frustration:.2}) — consider abandoning stuck tasks or \
                 reassessing scope."
            ));
        }
        if energy_trend < 0.0 {
            recommendations.push(format!(
                "Note energy declining (mean: {mean_energy:.2}) — run deep_maintenance to \
                 consolidate knowledge."
            ));
        }
        if commits_48h == 0 {
            recommendations
                .push("No commits in 48h — project may be abandoned or blocked.".to_string());
        }
        let signals = recommendations.len() as u8;
        let is_stagnating = signals >= 3;
        if is_stagnating {
            recommendations.push(
                "⚠️ Global stagnation detected — recommend running deep_maintenance.".to_string(),
            );
        }
        Self {
            is_stagnating,
            tasks_completed_48h,
            avg_frustration,
            energy_trend,
            commits_48h,
            signals_triggered: signals,
            recommendations,
        }
    }
}

/// Coupling metrics from clustering coefficients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CouplingMetrics {
    pub avg_clustering_coefficient: f64,
    pub max_clustering_coefficient: f64,
    pub most_coupled_file: Option<String>,
}

/// What nothing is linked to in a project: how many of each kind, and the first of them, each by the beginning of
/// its identifier and of its text.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuditGapsReport {
    pub total_gaps: usize,
    /// The notes that are about nothing.
    pub orphan_notes: Vec<String>,
    pub orphan_notes_total: usize,
    pub decisions_without_affects: Vec<String>,
    pub decisions_without_affects_total: usize,
    /// The commits of its plans and of its tasks whose files are not known.
    pub commits_without_touches: Vec<String>,
    pub commits_without_touches_total: usize,
    pub skills_without_members: Vec<String>,
    pub skills_without_members_total: usize,
}

impl AuditGapsReport {
    /// Of the notes, of the decisions, of the commits, then of the skills.
    pub fn of([notes, decisions, commits, skills]: [(usize, Vec<String>); 4]) -> Self {
        Self {
            total_gaps: notes.0 + decisions.0 + commits.0 + skills.0,
            orphan_notes_total: notes.0,
            orphan_notes: notes.1,
            decisions_without_affects_total: decisions.0,
            decisions_without_affects: decisions.1,
            commits_without_touches_total: commits.0,
            commits_without_touches: commits.1,
            skills_without_members_total: skills.0,
            skills_without_members: skills.1,
        }
    }
}

/// A relationship type and its count in the graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelTypeCount {
    pub rel_type: String,
    pub count: i64,
}

// ============================================================================
// Homeostasis Report (biomimicry — auto-regulation)
// ============================================================================

/// Severity level for a homeostatic ratio out of equilibrium.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HomeostasisSeverity {
    Ok,
    Warning,
    Critical,
}

/// A single homeostatic ratio with its equilibrium zone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeostasisRatio {
    /// Human-readable name of the ratio
    pub name: String,
    /// Current measured value
    pub value: f64,
    /// Target equilibrium range [min, max]
    pub target_range: (f64, f64),
    /// Absolute distance to nearest edge of the target range (0 = in zone)
    pub distance_to_equilibrium: f64,
    /// Severity based on distance
    pub severity: HomeostasisSeverity,
    /// Textual recommendation if out of zone
    pub recommendation: Option<String>,
}

/// Full homeostasis report for a project's knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeostasisReport {
    /// Individual ratios
    pub ratios: Vec<HomeostasisRatio>,
    /// Aggregated pain score (0.0 = perfect equilibrium, 1.0 = max pain)
    pub pain_score: f64,
    /// Overall recommendations
    pub recommendations: Vec<String>,
    /// Total number of active notes in the project (used by adaptive backfill).
    pub total_notes_count: i64,
}

// ============================================================================
// Identity Manifold — Community structural identity & drift detection
// ============================================================================

/// Structural identity of a Louvain community (centroid of member fingerprints).
/// Biomimicry: maps to Elun's HypersphereIdentity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityIdentity {
    /// Louvain community identifier
    pub community_id: i64,
    /// Community label (human-readable)
    pub community_label: String,
    /// Centroid: mean of all member fingerprints (17-dims)
    pub centroid: Vec<f64>,
    /// Number of files in this community with fingerprints
    pub member_count: usize,
    /// Timestamp of last computation
    pub last_computed: chrono::DateTime<chrono::Utc>,
}

/// A file that has drifted from its community's structural identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralDrift {
    /// File path
    pub file_path: String,
    /// Community this file belongs to
    pub community_id: i64,
    /// Community label
    pub community_label: String,
    /// Euclidean distance from file fingerprint to community centroid
    pub drift_distance: f64,
    /// Severity based on threshold (ok, warning, critical)
    pub severity: HomeostasisSeverity,
    /// Suggestion if drift is critical (e.g., migrate to closer community)
    pub suggestion: Option<String>,
}

/// Report of structural drift across all communities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralDriftReport {
    /// Files sorted by drift distance (descending)
    pub drifting_files: Vec<StructuralDrift>,
    /// Community centroids computed
    pub centroids: Vec<CommunityIdentity>,
    /// Mean drift across all files
    pub mean_drift: f64,
    /// Number of files above warning threshold
    pub warning_count: usize,
    /// Number of files above critical threshold
    pub critical_count: usize,
}

// ============================================================================
// P2P Coupling (Biomimicry — inter-project influence field)
// ============================================================================

/// Coupling breakdown between two projects — 4 signals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CouplingSignals {
    /// Number of structural twins (files with similar fingerprints) across the two projects.
    pub structural_twins: usize,
    /// Number of skills imported from one project to the other.
    pub imported_skills: usize,
    /// Number of notes shared/propagated between projects.
    pub shared_notes: usize,
    /// Jaccard overlap of note tags between the two projects.
    pub tag_overlap: f64,
}

/// Coupling entry between two projects.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectCoupling {
    /// First project ID.
    pub project_a_id: Uuid,
    /// First project name.
    pub project_a_name: String,
    /// Second project ID.
    pub project_b_id: Uuid,
    /// Second project name.
    pub project_b_name: String,
    /// Combined coupling strength ∈ [0, 1].
    pub coupling_strength: f64,
    /// Breakdown by signal.
    pub signals: CouplingSignals,
}

/// Full coupling matrix for a workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CouplingMatrix {
    /// Workspace ID.
    pub workspace_id: Uuid,
    /// All pairwise coupling entries.
    pub entries: Vec<ProjectCoupling>,
    /// Number of projects in the workspace.
    pub project_count: usize,
}

/// GDS metrics for a single node (file or function).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeGdsMetrics {
    pub node_path: String,
    pub node_type: String, // "file" or "function"
    pub pagerank: Option<f64>,
    pub betweenness: Option<f64>,
    pub clustering_coefficient: Option<f64>,
    pub community_id: Option<i64>,
    pub community_label: Option<String>,
    pub in_degree: i64,
    pub out_degree: i64,
    /// Fabric PageRank — computed on multi-layer graph (IMPORTS + CO_CHANGED + ...)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fabric_pagerank: Option<f64>,
    /// Fabric betweenness centrality — computed on multi-layer graph
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fabric_betweenness: Option<f64>,
    /// Fabric community ID — Louvain on multi-layer graph
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fabric_community_id: Option<i64>,
    /// Fabric community label — human-readable
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fabric_community_label: Option<String>,
}

/// Statistical percentiles for a project's GDS metrics distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectPercentiles {
    pub pagerank_p50: f64,
    pub pagerank_p80: f64,
    pub pagerank_p95: f64,
    pub betweenness_p50: f64,
    pub betweenness_p80: f64,
    pub betweenness_p95: f64,
    pub betweenness_mean: f64,
    pub betweenness_stddev: f64,
}

/// Interpretation of a node's structural importance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInterpretation {
    pub importance: String, // "critical", "high", "medium", "low"
    pub is_bridge: bool,
    pub risk_level: String, // "critical", "high", "medium", "low"
    pub summary: String,
}

/// A file with high betweenness centrality (bridge between communities).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeFile {
    pub path: String,
    pub betweenness: f64,
    pub community_label: Option<String>,
}

/// Neural network metrics for a project's SYNAPSE layer.
///
/// Summarizes the state of the note-level neural connections:
/// active synapses, average energy, weak synapse ratio, and dead notes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralMetrics {
    pub active_synapses: i64,
    pub avg_energy: f64,
    pub weak_synapses_ratio: f64,
    pub dead_notes_count: i64,
    /// Total number of notes linked to the project's files.
    /// Used to compute accurate dead_notes_ratio = dead_notes_count / total_notes_count.
    pub total_notes_count: i64,
    /// Average reactivation rate across active notes.
    /// High value = knowledge routes are frequently useful and stable.
    pub avg_reactivation_rate: f64,
}

/// A note with its embedding vector, for UMAP 2D projection.
/// Lightweight struct returned by `get_note_embeddings_for_project`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteEmbeddingPoint {
    pub id: Uuid,
    pub embedding: Vec<f32>,
    pub note_type: String,
    pub importance: String,
    pub energy: f64,
    pub tags: Vec<String>,
    pub content_preview: String,
}

/// A feature graph — a named subgraph capturing all code entities related to a feature.
/// Reusable across sessions to avoid re-exploring the same feature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphNode {
    pub id: Uuid,
    pub name: String,
    pub description: Option<String>,
    pub project_id: Uuid,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    /// Number of entities included in this feature graph (via INCLUDES_ENTITY).
    /// Populated by list_feature_graphs; None when not computed.
    pub entity_count: Option<i64>,
    /// Entry function used for auto_build (None for manually created graphs).
    pub entry_function: Option<String>,
    /// BFS depth used for auto_build.
    pub build_depth: Option<u32>,
    /// Relation types traversed during auto_build (None = all).
    pub include_relations: Option<Vec<String>>,
    /// Whether auto_build stayed in the community of the entry function (None = it did).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_community: Option<bool>,
}

/// Role of an entity within a feature graph.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FeatureRole {
    /// The function used as entry point for the feature
    EntryPoint,
    /// Core functions reached via CALLS
    CoreLogic,
    /// Structs/enums used in the feature
    DataModel,
    /// Traits defining interfaces
    TraitContract,
    /// Handlers/routes exposed as API surface
    ApiSurface,
    /// Imported files and utility modules
    Support,
}

/// An entity included in a feature graph (file, function, struct, trait).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FeatureGraphEntity {
    pub entity_type: String,
    pub entity_id: String,
    /// Human-readable name (function name, struct name, file path)
    pub name: Option<String>,
    /// Role of this entity in the feature (entry_point, core_logic, data_model, etc.)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Normalized PageRank score (0.0–1.0) if GDS analytics are available.
    /// Allows visualizing the most important nodes in the feature graph.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub importance_score: Option<f64>,
    /// Source file: the path itself for files, the containing file for
    /// functions/structs/traits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    /// Doc comment of the entity (trimmed, capped at ~400 chars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docstring: Option<String>,
    /// Rust-like signature, e.g. `pub async fn foo(a: T) -> R`, `struct Foo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    /// First line of the definition in its file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_start: Option<u32>,
    /// Normalized visibility (`public`, `private`, `crate`, `super`, `restricted`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility: Option<String>,
}

/// Maximum number of characters kept from a docstring in feature graph entities.
pub const FEATURE_GRAPH_DOCSTRING_MAX_CHARS: usize = 400;

/// Trim a docstring and cap it at [`FEATURE_GRAPH_DOCSTRING_MAX_CHARS`] chars
/// (adding an ellipsis when truncated). Returns `None` for empty/blank input.
pub fn clean_entity_docstring(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if t.chars().count() <= FEATURE_GRAPH_DOCSTRING_MAX_CHARS {
        return Some(t.to_string());
    }
    let cut: String = t.chars().take(FEATURE_GRAPH_DOCSTRING_MAX_CHARS).collect();
    Some(format!("{}…", cut.trim_end()))
}

/// Normalize a visibility as stored in Neo4j (`format!("{:?}", Visibility)`,
/// e.g. `Public`, `InPath("crate::x")`) to a lowercase label.
pub fn normalize_visibility(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    Some(if t.starts_with("InPath") {
        "restricted".to_string()
    } else {
        t.to_lowercase()
    })
}

fn visibility_prefix(vis: Option<&str>) -> &'static str {
    match vis {
        Some("public") => "pub ",
        Some("crate") => "pub(crate) ",
        Some("super") => "pub(super) ",
        Some("restricted") => "pub(in ..) ",
        _ => "",
    }
}

/// Build a function signature from stored node properties.
/// `params_json` is the JSON array stored in `Function.params`
/// (`[{"name":..,"type_name":..}]`); invalid/empty JSON yields no params.
pub fn build_function_signature(
    name: &str,
    visibility: Option<&str>,
    is_async: bool,
    is_unsafe: bool,
    params_json: Option<&str>,
    return_type: Option<&str>,
) -> String {
    let params: Vec<Parameter> = params_json
        .and_then(|j| serde_json::from_str(j).ok())
        .unwrap_or_default();
    let params = params
        .iter()
        .map(|p| match p.type_name.as_deref().map(str::trim) {
            Some(t) if !t.is_empty() => format!("{}: {}", p.name, t),
            _ => p.name.clone(),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let mut sig = String::from(visibility_prefix(visibility));
    if is_async {
        sig.push_str("async ");
    }
    if is_unsafe {
        sig.push_str("unsafe ");
    }
    sig.push_str(&format!("fn {}({})", name, params));
    if let Some(r) = return_type.map(str::trim).filter(|r| !r.is_empty()) {
        sig.push_str(&format!(" -> {}", r));
    }
    sig
}

/// Build `pub struct Name` / `trait Name` style signatures.
pub fn build_type_signature(keyword: &str, name: &str, visibility: Option<&str>) -> String {
    format!("{}{} {}", visibility_prefix(visibility), keyword, name)
}

/// A relationship between two entities inside a feature graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphRelation {
    pub source_type: String,
    pub source_id: String,
    pub target_type: String,
    pub target_id: String,
    pub relation_type: String,
}

/// Full feature graph with its included entities and intra-graph relations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphDetail {
    #[serde(flatten)]
    pub graph: FeatureGraphNode,
    pub entities: Vec<FeatureGraphEntity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<FeatureGraphRelation>,
}

/// Statistics for a feature graph — coupling, cohesion and complexity metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphStatistics {
    /// Feature graph UUID
    pub id: Uuid,
    /// Feature graph name
    pub name: String,
    /// Total entity count
    pub entity_count: usize,
    /// Breakdown by entity type: {"file": 3, "function": 12, ...}
    pub entity_breakdown: std::collections::HashMap<String, usize>,
    /// Breakdown by role: {"core_logic": 8, "support": 4, ...}
    pub role_breakdown: std::collections::HashMap<String, usize>,
    /// Number of intra-graph relations (edges between entities in the graph)
    pub internal_edge_count: usize,
    /// Number of external dependencies (edges going out of the graph)
    pub external_edge_count: usize,
    /// Cohesion score: internal_edges / (entity_count * (entity_count - 1) / 2)
    /// Higher = more tightly coupled internally
    pub cohesion: f64,
    /// Coupling score: external_edges / (internal_edges + external_edges)
    /// Lower = more self-contained
    pub coupling: f64,
    /// Average importance score of entities (PageRank-based, if available)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avg_importance: Option<f64>,
    /// Number of entry points (entities with incoming edges from outside but no outgoing to outside)
    pub entry_points: Vec<String>,
    /// Number of exit points (entities with outgoing edges to outside but no incoming from outside)
    pub exit_points: Vec<String>,
}

/// Result of comparing two feature graphs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphComparison {
    /// First feature graph
    pub graph_a: FeatureGraphComparisonSide,
    /// Second feature graph
    pub graph_b: FeatureGraphComparisonSide,
    /// Entities shared by both graphs (entity_type, entity_id)
    pub shared_entities: Vec<FeatureGraphEntity>,
    /// Entities only in graph A
    pub unique_to_a: Vec<FeatureGraphEntity>,
    /// Entities only in graph B
    pub unique_to_b: Vec<FeatureGraphEntity>,
    /// Jaccard similarity: |shared| / |A ∪ B|
    pub similarity: f64,
}

/// Summary info for one side of a comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphComparisonSide {
    pub id: Uuid,
    pub name: String,
    pub entity_count: usize,
}

/// A feature graph that overlaps with a reference graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureGraphOverlap {
    pub id: Uuid,
    pub name: String,
    pub entity_count: usize,
    /// Number of shared entities with the reference graph
    pub shared_count: usize,
    /// Shared entity identifiers (entity_type:entity_id)
    pub shared_entities: Vec<String>,
    /// Overlap ratio: shared_count / min(ref_count, this_count)
    pub overlap_ratio: f64,
}

// ============================================================================
// Relationship types
// ============================================================================

/// Types of relationships in the graph
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RelationType {
    // Project
    BelongsTo,

    // Code structure
    Contains,
    Imports,
    HasField,
    Implements,
    ImplementsFor,
    ImplementsTrait,
    Calls,
    UsesType,
    Returns,

    // Plans
    HasTask,
    HasStep,
    HasPlan,
    DependsOn,
    Modifies,
    InformedBy,
    ConstrainedBy,
    VerifiedBy,
    Affects,

    // History
    Executed,
    Made,
    ResultedIn,

    // Workspace relationships
    /// Project belongs to a workspace
    BelongsToWorkspace,
    /// Workspace has a workspace-level milestone
    HasWorkspaceMilestone,
    /// Workspace milestone includes a task (from any project)
    IncludesTask,
    /// Workspace milestone includes a project milestone
    IncludesProjectMilestone,
    /// Workspace or project has a resource
    HasResource,
    /// Project implements (provides) a resource/contract
    ImplementsResource,
    /// Project uses (consumes) a resource/contract
    UsesResource,
    /// Workspace has a deployment component
    HasComponent,
    /// Component depends on another component
    DependsOnComponent,
    /// Component maps to a project (source code)
    MapsToProject,

    // Feature graphs
    /// FeatureGraph includes an entity (File, Function, Struct, Trait)
    IncludesEntity,
}

// ============================================================================
// User / Auth
// ============================================================================

/// Authentication provider type
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AuthProvider {
    /// Password-based authentication (root account or registered users)
    Password,
    /// OIDC/OAuth provider (Google, Microsoft, Okta, etc.)
    Oidc,
}

impl std::fmt::Display for AuthProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthProvider::Password => write!(f, "password"),
            AuthProvider::Oidc => write!(f, "oidc"),
        }
    }
}

impl std::str::FromStr for AuthProvider {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "password" => Ok(AuthProvider::Password),
            "oidc" | "google" | "oauth" => Ok(AuthProvider::Oidc),
            _ => Err(format!("Unknown AuthProvider: {}", s)),
        }
    }
}

/// A user in the system (supports multiple auth providers)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserNode {
    pub id: Uuid,
    pub email: String,
    pub name: String,
    pub picture_url: Option<String>,
    /// How this user authenticates
    pub auth_provider: AuthProvider,
    /// External identifier from the auth provider (e.g., Google "sub" claim).
    /// Present for OIDC users, absent for password users.
    #[serde(default)]
    pub external_id: Option<String>,
    /// Bcrypt hash of the password. Present for password users, absent for OIDC users.
    #[serde(default, skip_serializing)]
    pub password_hash: Option<String>,
    pub created_at: DateTime<Utc>,
    pub last_login_at: DateTime<Utc>,
}

/// A refresh token stored in the database (hashed).
///
/// The raw token is never stored — only its SHA-256 hash.
/// Used for the dual-token auth model (short-lived JWT + long-lived refresh cookie).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefreshTokenNode {
    /// SHA-256 hash of the raw token (primary lookup key)
    pub token_hash: String,
    /// User who owns this token
    pub user_id: Uuid,
    /// When this token expires
    pub expires_at: DateTime<Utc>,
    /// When this token was created
    pub created_at: DateTime<Utc>,
    /// Whether this token has been revoked (logout, rotation, etc.)
    pub revoked: bool,
}

/// A long-lived, revocable, scoped MCP access token record.
///
/// Unlike refresh tokens, the MCP token itself is a JWT (validated by
/// signature + expiry in the middleware); this node exists solely for
/// **revocation** and **inventory** — the JWT's `jti` claim is looked up
/// here on every authenticated MCP-token request. The JWT is never stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpTokenNode {
    /// JWT ID claim (`jti`) — primary lookup key for revocation
    pub jti: String,
    /// User who owns this token
    pub user_id: Uuid,
    /// Human label ("claude-code laptop", "claude.ai connector", ...)
    pub label: String,
    /// Space-separated OAuth-style scopes (e.g. "mcp:read mcp:write")
    pub scope: String,
    /// When this token expires (mirrors the JWT exp claim)
    pub expires_at: DateTime<Utc>,
    /// When this token was created
    pub created_at: DateTime<Utc>,
    /// Whether this token has been revoked
    pub revoked: bool,
}

// ============================================================================
// Analytics: Churn, Knowledge Density, Risk Score (T5.5, T5.6, T5.7)
// ============================================================================

/// Churn score for a file based on commit frequency and co-change patterns.
/// Computed from TOUCHES relations between Commit and File nodes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileChurnScore {
    pub path: String,
    pub commit_count: i64,
    pub total_churn: i64, // additions + deletions
    pub co_change_count: i64,
    pub churn_score: f64, // normalized 0.0-1.0
}

/// Knowledge density for a file based on associated notes and decisions.
/// Files with low density are "knowledge gaps" that may need documentation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileKnowledgeDensity {
    pub path: String,
    pub note_count: i64,
    pub decision_count: i64,
    pub knowledge_density: f64, // normalized 0.0-1.0
}

/// Composite risk score for a file combining structural importance, churn, and knowledge gaps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRiskScore {
    pub path: String,
    pub risk_score: f64,
    pub risk_level: String, // "low", "medium", "high", "critical"
    pub factors: RiskFactors,
}

/// Individual risk factor contributions for a file's composite risk score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskFactors {
    pub pagerank: f64,
    pub churn: f64,
    pub knowledge_gap: f64, // 1 - density
    pub betweenness: f64,
}

// ============================================================================
// Persona Node (Living Personas — Adaptive Knowledge Agents)
// ============================================================================

/// Origin of a persona: how it was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaOrigin {
    /// Created automatically from graph analysis (communities, call graph, etc.)
    AutoBuild,
    /// Created manually by the user or agent
    #[default]
    Manual,
    /// Imported from another project via PersonaPackage
    Imported,
}

impl std::fmt::Display for PersonaOrigin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AutoBuild => write!(f, "auto_build"),
            Self::Manual => write!(f, "manual"),
            Self::Imported => write!(f, "imported"),
        }
    }
}

impl std::str::FromStr for PersonaOrigin {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "auto_build" => Ok(Self::AutoBuild),
            "manual" => Ok(Self::Manual),
            "imported" => Ok(Self::Imported),
            _ => Err(format!("Unknown PersonaOrigin: {s}")),
        }
    }
}

/// Status of a persona lifecycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersonaStatus {
    /// Recently used, ready for activation
    Active,
    /// Not used recently, still available
    Dormant,
    /// Newly created, accumulating knowledge
    #[default]
    Emerging,
    /// Archived, no longer available for activation
    Archived,
}

impl std::fmt::Display for PersonaStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Active => write!(f, "active"),
            Self::Dormant => write!(f, "dormant"),
            Self::Emerging => write!(f, "emerging"),
            Self::Archived => write!(f, "archived"),
        }
    }
}

impl std::str::FromStr for PersonaStatus {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "active" => Ok(Self::Active),
            "dormant" => Ok(Self::Dormant),
            "emerging" => Ok(Self::Emerging),
            "archived" => Ok(Self::Archived),
            _ => Err(format!("Unknown PersonaStatus: {s}")),
        }
    }
}

/// A Living Persona — an adaptive knowledge agent connected to the graph.
///
/// Personas aggregate domain-specific knowledge (skills, protocols, files,
/// notes, decisions) into a coherent "expert profile" that evolves over time.
/// They form a runtime stack (PersonaStack) that switches dynamically based
/// on what files/functions the agent is touching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaNode {
    pub id: Uuid,
    /// Project this persona belongs to. None = global/portable persona.
    pub project_id: Option<Uuid>,
    /// Human-readable name (e.g., "neo4j-expert", "threejs-specialist")
    pub name: String,
    /// Description of the persona's domain of expertise
    #[serde(default)]
    pub description: String,
    /// Current lifecycle status
    #[serde(default)]
    pub status: PersonaStatus,

    // --- Execution parameters ---
    /// Default complexity classification: "simple", "complex", "creative"
    #[serde(default)]
    pub complexity_default: Option<String>,
    /// Guard timeout in seconds (overrides RunnerConfig.task_timeout_secs)
    pub timeout_secs: Option<u64>,
    /// Maximum cost in USD for tasks using this persona
    pub max_cost_usd: Option<f64>,
    /// Preferred model (e.g., "opus", "sonnet"). None = use default.
    pub model_preference: Option<String>,
    /// System prompt override/addition. None = use default.
    pub system_prompt_override: Option<String>,

    // --- Living metrics (evolve over time) ---
    /// Energy level [0,1] — reinforced on success, decayed on failure
    #[serde(default = "default_energy")]
    pub energy: f64,
    /// Knowledge cohesion [0,1] — how tightly connected its knowledge subgraph is
    #[serde(default)]
    pub cohesion: f64,
    /// Number of times this persona has been activated
    #[serde(default)]
    pub activation_count: i64,
    /// Success rate of tasks executed with this persona [0,1]
    #[serde(default)]
    pub success_rate: f64,
    /// Average task duration in seconds when this persona is active
    #[serde(default)]
    pub avg_duration_secs: f64,
    /// Last time this persona was activated
    pub last_activated: Option<DateTime<Utc>>,

    // --- Rate-limiting & history ---
    /// Accumulated energy boost this maintenance cycle (reset each cycle)
    #[serde(default)]
    pub energy_boost_accumulated: f64,
    /// Last 5 energy values for stagnation detection
    #[serde(default)]
    pub energy_history: Vec<f64>,

    // --- Bootstrap tracking ---
    /// How this persona was created
    #[serde(default)]
    pub origin: PersonaOrigin,

    // --- Timestamps ---
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
}

fn default_energy() -> f64 {
    0.5
}

/// A weighted relation from a Persona to a knowledge entity.
///
/// Used for KNOWS (File/Function), USES (Note/Decision) relations
/// that carry a relevance weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaWeightedRelation {
    /// Target entity type (e.g., "file", "function", "note", "decision")
    pub entity_type: String,
    /// Target entity identifier (path for files/functions, UUID string for notes/decisions)
    pub entity_id: String,
    /// Relevance weight [0,1] — evolves with usage
    pub weight: f64,
}

/// Summary of a persona's knowledge subgraph — the full "expert context".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaSubgraph {
    /// Persona identity
    pub persona_id: Uuid,
    pub persona_name: String,
    /// Files this persona KNOWS (with weights)
    pub files: Vec<PersonaWeightedRelation>,
    /// Functions this persona KNOWS (with weights)
    pub functions: Vec<PersonaWeightedRelation>,
    /// Notes this persona USES (with weights)
    pub notes: Vec<PersonaWeightedRelation>,
    /// Decisions this persona USES (with weights)
    pub decisions: Vec<PersonaWeightedRelation>,
    /// Skills this persona MASTERS (with entity_type = "skill")
    pub skills: Vec<PersonaWeightedRelation>,
    /// Protocols this persona FOLLOWS (with entity_type = "protocol")
    pub protocols: Vec<PersonaWeightedRelation>,
    /// FeatureGraph this persona is SCOPED_TO (if any)
    pub feature_graph_id: Option<Uuid>,
    /// Parent personas via EXTENDS chain (with entity_type = "persona")
    pub parents: Vec<PersonaWeightedRelation>,
    /// Children personas that EXTEND this one (with entity_type = "persona")
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<PersonaWeightedRelation>,
    /// Statistics
    pub stats: PersonaSubgraphStats,
}

/// Statistics about a persona's knowledge subgraph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaSubgraphStats {
    /// Total number of entities in the subgraph
    pub total_entities: usize,
    /// Coverage score: how much of the project this persona covers [0,1]
    pub coverage_score: f64,
    /// Freshness: average recency of relations (based on last_activated and note timestamps)
    pub freshness: f64,
}

/// Portable persona package for export/import across projects.
///
/// Contains the persona definition and all its portable knowledge
/// (notes, decisions). Files/functions are project-specific and NOT included —
/// they are reconstructed on import via `auto_bind`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaPackage {
    /// Schema version for forward compatibility
    pub schema_version: u32,
    /// Persona identity (without project-specific IDs)
    pub persona: PortablePersona,
    /// Notes this persona USES (content, not IDs)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<PortablePersonaNote>,
    /// Decisions this persona USES (content, not IDs)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<PortablePersonaDecision>,
    /// Skill names this persona MASTERS (for re-linking on import)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skill_names: Vec<String>,
    /// Source metadata for provenance tracking
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<PersonaPackageSource>,
}

/// Portable persona definition (no project-specific IDs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortablePersona {
    pub name: String,
    pub description: String,
    pub complexity_default: Option<String>,
    pub timeout_secs: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub model_preference: Option<String>,
    pub system_prompt_override: Option<String>,
    pub energy: f64,
    pub cohesion: f64,
    pub activation_count: i64,
    pub success_rate: f64,
}

/// A note carried inside a PersonaPackage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortablePersonaNote {
    pub note_type: String,
    pub content: String,
    pub importance: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Weight of the USES relation
    pub weight: f64,
}

/// A decision carried inside a PersonaPackage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortablePersonaDecision {
    pub description: String,
    pub rationale: String,
    pub chosen_option: String,
    /// Weight of the USES relation
    pub weight: f64,
}

/// Source metadata for provenance tracking in PersonaPackage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaPackageSource {
    pub project_name: Option<String>,
    pub exported_at: DateTime<Utc>,
}

/// Result of importing a PersonaPackage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaImportResult {
    pub persona_id: Uuid,
    pub persona_name: String,
    pub notes_imported: usize,
    pub decisions_imported: usize,
    pub skills_linked: usize,
}

// ============================================================================
// Alert Node (Heartbeat Engine alerts)
// ============================================================================

/// Severity level for heartbeat alerts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertSeverity {
    Info,
    Warning,
    Critical,
}

impl std::fmt::Display for AlertSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Info => write!(f, "info"),
            Self::Warning => write!(f, "warning"),
            Self::Critical => write!(f, "critical"),
        }
    }
}

impl std::str::FromStr for AlertSeverity {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "info" => Ok(Self::Info),
            "warning" => Ok(Self::Warning),
            "critical" => Ok(Self::Critical),
            _ => Err(format!("Unknown AlertSeverity: {s}")),
        }
    }
}

/// An alert raised by a HeartbeatCheck.
///
/// Stored as `(:Alert)` node in Neo4j, optionally linked to a project
/// via `(:Project)-[:HAS_ALERT]->(:Alert)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertNode {
    pub id: Uuid,
    /// Type of check that raised this alert (e.g., "git_drift", "stagnation").
    pub alert_type: String,
    /// Severity level.
    pub severity: AlertSeverity,
    /// Human-readable alert message.
    pub message: String,
    /// Optional project this alert relates to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<Uuid>,
    /// Whether this alert has been acknowledged by a user.
    pub acknowledged: bool,
    /// Who acknowledged the alert (if any).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acknowledged_by: Option<String>,
    /// When the alert was acknowledged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acknowledged_at: Option<DateTime<Utc>>,
    /// When the alert was created (first occurrence).
    pub created_at: DateTime<Utc>,
    /// Stable identity of the *condition* this alert reports, independent of
    /// how the message is worded on any given run. Alerts sharing a dedup_key
    /// collapse onto a single node whose `occurrence_count` is incremented.
    ///
    /// Built as `{alert_type}:{project|global}:{subject}`. When no explicit
    /// subject is supplied it falls back to the message, which restores the
    /// old one-node-per-distinct-message behaviour rather than exploding.
    #[serde(default)]
    pub dedup_key: String,
    /// How many times this condition has been observed.
    #[serde(default = "default_occurrence_count")]
    pub occurrence_count: u64,
    /// First time this condition was seen.
    #[serde(default)]
    pub first_seen: Option<DateTime<Utc>>,
    /// Most recent time this condition was seen.
    #[serde(default)]
    pub last_seen: Option<DateTime<Utc>>,
    /// Triage score in [0,1]; see `AlertNode::compute_priority`.
    #[serde(default)]
    pub priority: f64,
}

fn default_occurrence_count() -> u64 {
    1
}

impl AlertSeverity {
    /// Base weight used by the triage score.
    pub fn weight(&self) -> f64 {
        match self {
            Self::Info => 0.2,
            Self::Warning => 0.5,
            Self::Critical => 1.0,
        }
    }
}

impl AlertNode {
    /// Build the dedup key for a condition.
    ///
    /// `subject` must identify *what* the alert is about (a project, a file, a
    /// node id) and must NOT embed volatile values such as counts or
    /// timestamps — that is precisely what caused 1.36M near-duplicate
    /// `git_drift` nodes, where the commit count lived in the message.
    pub fn make_dedup_key(alert_type: &str, project_id: Option<Uuid>, subject: &str) -> String {
        let scope = project_id
            .map(|id| id.to_string())
            .unwrap_or_else(|| "global".to_string());
        format!("{alert_type}:{scope}:{subject}")
    }

    /// Triage score in [0,1], ordering what a human should look at first.
    ///
    /// Severity dominates. Chronicity raises a recurring condition, but only
    /// logarithmically, so 100k repeats cannot outrank a fresh critical.
    /// Staleness decays a condition nothing has re-observed. Acknowledged
    /// alerts score 0 and drop out of triage entirely.
    pub fn compute_priority(
        severity: AlertSeverity,
        occurrence_count: u64,
        last_seen: DateTime<Utc>,
        acknowledged: bool,
        now: DateTime<Utc>,
    ) -> f64 {
        if acknowledged {
            return 0.0;
        }
        let base = severity.weight();
        let chronicity = 1.0 + ((occurrence_count.max(1) as f64).ln() / 10.0).min(0.5);
        let age_days = (now - last_seen).num_seconds().max(0) as f64 / 86_400.0;
        let recency = 1.0 / (1.0 + age_days / 7.0);
        (base * chronicity * recency).clamp(0.0, 1.0)
    }

    /// Create a pending alert whose identity is the message (legacy behaviour).
    pub fn new(
        alert_type: String,
        severity: AlertSeverity,
        message: String,
        project_id: Option<Uuid>,
    ) -> Self {
        let subject = message.clone();
        Self::new_for_subject(alert_type, severity, message, project_id, &subject)
    }

    /// Create a pending alert with an explicit, stable subject. Prefer this:
    /// it is what makes deduplication actually collapse.
    pub fn new_for_subject(
        alert_type: String,
        severity: AlertSeverity,
        message: String,
        project_id: Option<Uuid>,
        subject: &str,
    ) -> Self {
        let now = Utc::now();
        let dedup_key = Self::make_dedup_key(&alert_type, project_id, subject);
        Self {
            id: Uuid::new_v4(),
            alert_type,
            severity,
            message,
            project_id,
            acknowledged: false,
            acknowledged_by: None,
            acknowledged_at: None,
            created_at: now,
            dedup_key,
            occurrence_count: 1,
            first_seen: Some(now),
            last_seen: Some(now),
            priority: Self::compute_priority(severity, 1, now, false, now),
        }
    }
}

// ============================================================================
// MCP Federation nodes
// ============================================================================

/// An external MCP server registered in the knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerNode {
    pub id: Uuid,
    /// Project this server is associated with.
    pub project_id: Uuid,
    /// Unique server identifier (used as key in registry, e.g., "grafeo").
    pub server_id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Transport type: "stdio", "sse", or "streamable_http".
    pub transport_type: String,
    /// Transport URL (for SSE/StreamableHTTP).
    pub transport_url: Option<String>,
    /// Transport command (for Stdio).
    pub transport_command: Option<String>,
    /// Transport args (for Stdio, JSON array as string).
    pub transport_args: Option<String>,
    /// Stdio env vars / HTTP headers needed to reconnect after a restart, as JSON
    /// `{"env":{..},"headers":{..}}`. May hold secrets: never serialised to API output.
    #[serde(default, skip_serializing)]
    pub transport_secrets: Option<String>,
    /// Current connection status: "connected", "disconnected", "error".
    pub status: String,
    /// MCP protocol version reported by the server.
    pub protocol_version: Option<String>,
    /// Server name reported during initialization.
    pub server_name: Option<String>,
    /// Number of tools discovered on this server.
    pub tool_count: usize,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
    pub last_connected_at: Option<DateTime<Utc>>,
}

/// An external MCP tool discovered on a federated server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolNode {
    pub id: Uuid,
    /// The server this tool belongs to.
    pub server_id: String,
    /// Tool name (local to the server).
    pub name: String,
    /// Fully-qualified name: `server_id::tool_name`.
    pub fqn: String,
    /// Tool description from the server.
    pub description: String,
    /// JSON Schema of the tool's input parameters (stored as JSON string).
    pub input_schema: String,
    /// Inferred category: "query", "mutation", "action", "analysis", "unknown".
    pub category: String,
    /// Optional embedding vector (stored as JSON array).
    pub embedding: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    // ── Projects ──

    #[test]
    fn a_project_from_before_the_profiles_has_code() {
        let mut said = serde_json::to_value(crate::test_helpers::test_project()).unwrap();
        said.as_object_mut().unwrap().remove("profile");
        let read = |said: &serde_json::Value| serde_json::from_value::<ProjectNode>(said.clone());
        assert_eq!(read(&said).unwrap().profile, ProjectProfile::Software);

        // No directory is said by a `null`, by nothing, or by an empty text.
        said["root_path"] = serde_json::Value::Null;
        assert_eq!(read(&said).unwrap().root_path_opt(), None);
        said.as_object_mut().unwrap().remove("root_path");
        let project = read(&said).unwrap();
        assert_eq!(project.root_path_opt(), None);
        assert_eq!(project.root_path, "");
        let said = serde_json::to_value(&project).unwrap();
        assert!(said["root_path"].is_null());
    }

    #[test]
    fn a_profile_is_read_whatever_its_case() {
        assert_eq!("work".parse(), Ok(ProjectProfile::Work));
        assert_eq!(" Software ".parse(), Ok(ProjectProfile::Software));
        assert!("nope".parse::<ProjectProfile>().is_err());
    }

    // ── FeatureGraphEntity enrichment ──

    #[test]
    fn test_signature_pub_async_with_params_and_return() {
        let sig = build_function_signature(
            "run",
            Some("public"),
            true,
            false,
            Some(r#"[{"name":"a","type_name":"T"},{"name":"b","type_name":"U"}]"#),
            Some("R"),
        );
        assert_eq!(sig, "pub async fn run(a: T, b: U) -> R");
    }

    #[test]
    fn test_signature_no_params_private() {
        assert_eq!(
            build_function_signature("go", Some("private"), false, false, Some("[]"), None),
            "fn go()"
        );
        assert_eq!(
            build_function_signature("go", None, false, false, Some("not json"), Some("")),
            "fn go()"
        );
    }

    #[test]
    fn test_signature_untyped_param_and_unsafe_crate() {
        let sig = build_function_signature(
            "f",
            Some("crate"),
            false,
            true,
            Some(r#"[{"name":"self","type_name":null}]"#),
            None,
        );
        assert_eq!(sig, "pub(crate) unsafe fn f(self)");
    }

    #[test]
    fn test_signature_struct_and_trait() {
        assert_eq!(
            build_type_signature("struct", "Foo", Some("public")),
            "pub struct Foo"
        );
        assert_eq!(build_type_signature("trait", "Bar", None), "trait Bar");
    }

    #[test]
    fn test_normalize_visibility_and_docstring() {
        assert_eq!(normalize_visibility("Public").as_deref(), Some("public"));
        assert_eq!(
            normalize_visibility("InPath(\"crate::x\")").as_deref(),
            Some("restricted")
        );
        assert_eq!(normalize_visibility(" "), None);
        assert_eq!(clean_entity_docstring("  \n "), None);
        assert_eq!(clean_entity_docstring(" hi \n").as_deref(), Some("hi"));
        let long = "x".repeat(1000);
        let c = clean_entity_docstring(&long).unwrap();
        assert_eq!(c.chars().count(), FEATURE_GRAPH_DOCSTRING_MAX_CHARS + 1);
        assert!(c.ends_with('…'));
    }

    #[test]
    fn test_feature_graph_entity_new_fields_serialization() {
        let bare = FeatureGraphEntity {
            entity_type: "function".into(),
            entity_id: "f".into(),
            ..Default::default()
        };
        let v = serde_json::to_value(&bare).unwrap();
        for k in [
            "file_path",
            "docstring",
            "signature",
            "line_start",
            "visibility",
        ] {
            assert!(v.get(k).is_none(), "{k} should be absent");
        }
        let full = FeatureGraphEntity {
            file_path: Some("src/a.rs".into()),
            docstring: Some("doc".into()),
            signature: Some("fn f()".into()),
            line_start: Some(3),
            visibility: Some("public".into()),
            ..bare
        };
        let v = serde_json::to_value(&full).unwrap();
        assert_eq!(v["file_path"], "src/a.rs");
        assert_eq!(v["docstring"], "doc");
        assert_eq!(v["signature"], "fn f()");
        assert_eq!(v["line_start"], 3);
        assert_eq!(v["visibility"], "public");
        // Old payloads without the new fields still deserialize.
        let old: FeatureGraphEntity =
            serde_json::from_str(r#"{"entity_type":"file","entity_id":"a","name":null}"#).unwrap();
        assert!(old.signature.is_none());
    }

    #[test]
    fn test_workspace_node_serialization() {
        let workspace = WorkspaceNode {
            id: Uuid::new_v4(),
            name: "Test Workspace".to_string(),
            slug: "test-workspace".to_string(),
            description: Some("A test workspace".to_string()),
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({"key": "value"}),
        };

        let json = serde_json::to_string(&workspace).unwrap();
        let deserialized: WorkspaceNode = serde_json::from_str(&json).unwrap();

        assert_eq!(workspace.id, deserialized.id);
        assert_eq!(workspace.name, deserialized.name);
        assert_eq!(workspace.slug, deserialized.slug);
        assert_eq!(workspace.description, deserialized.description);
    }

    #[test]
    fn test_workspace_milestone_node_serialization() {
        let milestone = WorkspaceMilestoneNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            title: "Q1 Launch".to_string(),
            description: Some("Cross-project milestone".to_string()),
            status: MilestoneStatus::Open,
            target_date: Some(Utc::now()),
            closed_at: None,
            created_at: Utc::now(),
            tags: vec!["launch".to_string(), "q1".to_string()],
        };

        let json = serde_json::to_string(&milestone).unwrap();
        let deserialized: WorkspaceMilestoneNode = serde_json::from_str(&json).unwrap();

        assert_eq!(milestone.id, deserialized.id);
        assert_eq!(milestone.title, deserialized.title);
        assert_eq!(milestone.tags, deserialized.tags);
    }

    #[test]
    fn test_resource_node_serialization() {
        let resource = ResourceNode {
            id: Uuid::new_v4(),
            workspace_id: Some(Uuid::new_v4()),
            project_id: None,
            name: "User API".to_string(),
            resource_type: ResourceType::ApiContract,
            file_path: "specs/openapi/users.yaml".to_string(),
            url: Some("https://api.example.com/spec".to_string()),
            format: Some("openapi".to_string()),
            version: Some("1.0.0".to_string()),
            description: Some("User service contract".to_string()),
            created_at: Utc::now(),
            updated_at: None,
            metadata: serde_json::json!({}),
        };

        let json = serde_json::to_string(&resource).unwrap();
        let deserialized: ResourceNode = serde_json::from_str(&json).unwrap();

        assert_eq!(resource.id, deserialized.id);
        assert_eq!(resource.name, deserialized.name);
        assert_eq!(resource.resource_type, deserialized.resource_type);
        assert_eq!(resource.file_path, deserialized.file_path);
    }

    #[test]
    fn test_component_node_serialization() {
        let component = ComponentNode {
            id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            name: "API Gateway".to_string(),
            component_type: ComponentType::Gateway,
            description: Some("Main entry point".to_string()),
            runtime: Some("kubernetes".to_string()),
            config: serde_json::json!({"port": 8080, "replicas": 3}),
            created_at: Utc::now(),
            tags: vec!["infrastructure".to_string()],
        };

        let json = serde_json::to_string(&component).unwrap();
        let deserialized: ComponentNode = serde_json::from_str(&json).unwrap();

        assert_eq!(component.id, deserialized.id);
        assert_eq!(component.name, deserialized.name);
        assert_eq!(component.component_type, deserialized.component_type);
        assert_eq!(component.runtime, deserialized.runtime);
    }

    #[test]
    fn test_resource_type_from_str() {
        assert_eq!(
            "api_contract".parse::<ResourceType>().unwrap(),
            ResourceType::ApiContract
        );
        assert_eq!(
            "apicontract".parse::<ResourceType>().unwrap(),
            ResourceType::ApiContract
        );
        assert_eq!(
            "protobuf".parse::<ResourceType>().unwrap(),
            ResourceType::Protobuf
        );
        assert_eq!(
            "graphql_schema".parse::<ResourceType>().unwrap(),
            ResourceType::GraphqlSchema
        );
        assert_eq!(
            "graphql".parse::<ResourceType>().unwrap(),
            ResourceType::GraphqlSchema
        );
        assert_eq!(
            "json_schema".parse::<ResourceType>().unwrap(),
            ResourceType::JsonSchema
        );
        assert_eq!(
            "database_schema".parse::<ResourceType>().unwrap(),
            ResourceType::DatabaseSchema
        );
        assert_eq!(
            "database".parse::<ResourceType>().unwrap(),
            ResourceType::DatabaseSchema
        );
        assert_eq!(
            "shared_types".parse::<ResourceType>().unwrap(),
            ResourceType::SharedTypes
        );
        assert_eq!(
            "config".parse::<ResourceType>().unwrap(),
            ResourceType::Config
        );
        assert_eq!(
            "documentation".parse::<ResourceType>().unwrap(),
            ResourceType::Documentation
        );
        assert_eq!(
            "docs".parse::<ResourceType>().unwrap(),
            ResourceType::Documentation
        );
        assert_eq!(
            "other".parse::<ResourceType>().unwrap(),
            ResourceType::Other
        );

        // Test invalid
        assert!("invalid".parse::<ResourceType>().is_err());
    }

    #[test]
    fn test_component_type_from_str() {
        assert_eq!(
            "service".parse::<ComponentType>().unwrap(),
            ComponentType::Service
        );
        assert_eq!(
            "frontend".parse::<ComponentType>().unwrap(),
            ComponentType::Frontend
        );
        assert_eq!(
            "worker".parse::<ComponentType>().unwrap(),
            ComponentType::Worker
        );
        assert_eq!(
            "database".parse::<ComponentType>().unwrap(),
            ComponentType::Database
        );
        assert_eq!(
            "db".parse::<ComponentType>().unwrap(),
            ComponentType::Database
        );
        assert_eq!(
            "message_queue".parse::<ComponentType>().unwrap(),
            ComponentType::MessageQueue
        );
        assert_eq!(
            "queue".parse::<ComponentType>().unwrap(),
            ComponentType::MessageQueue
        );
        assert_eq!(
            "cache".parse::<ComponentType>().unwrap(),
            ComponentType::Cache
        );
        assert_eq!(
            "gateway".parse::<ComponentType>().unwrap(),
            ComponentType::Gateway
        );
        assert_eq!(
            "api_gateway".parse::<ComponentType>().unwrap(),
            ComponentType::Gateway
        );
        assert_eq!(
            "external".parse::<ComponentType>().unwrap(),
            ComponentType::External
        );
        for library in ["library", "framework"] {
            assert_eq!(
                library.parse::<ComponentType>().unwrap(),
                ComponentType::Library
            );
        }
        assert_eq!("cli".parse::<ComponentType>().unwrap(), ComponentType::Cli);
        assert_eq!(
            "other".parse::<ComponentType>().unwrap(),
            ComponentType::Other
        );

        // Test invalid
        assert!("invalid".parse::<ComponentType>().is_err());
    }

    #[test]
    fn test_component_dependency_serialization() {
        let dep = ComponentDependency {
            from_id: Uuid::new_v4(),
            to_id: Uuid::new_v4(),
            protocol: Some("http".to_string()),
            required: true,
        };

        let json = serde_json::to_string(&dep).unwrap();
        let deserialized: ComponentDependency = serde_json::from_str(&json).unwrap();

        assert_eq!(dep.from_id, deserialized.from_id);
        assert_eq!(dep.to_id, deserialized.to_id);
        assert_eq!(dep.protocol, deserialized.protocol);
        assert_eq!(dep.required, deserialized.required);
    }

    #[test]
    fn test_component_dependency_default_required() {
        // Test that required defaults to true when not specified
        let json = r#"{"from_id":"00000000-0000-0000-0000-000000000001","to_id":"00000000-0000-0000-0000-000000000002","protocol":"grpc"}"#;
        let dep: ComponentDependency = serde_json::from_str(json).unwrap();
        assert!(dep.required);
    }

    #[test]
    fn test_chat_session_node_with_workspace_and_add_dirs() {
        let session = ChatSessionNode {
            effort: None,
            effort_applied: None,
            file_scope_lifted: false,
            mirror_of: None,
            routing_pool: None,
            routing_mode: None,
            id: Uuid::new_v4(),
            cli_session_id: None,
            project_slug: Some("proj".to_string()),
            workspace_slug: Some("my-ws".to_string()),
            cwd: "/tmp".to_string(),
            title: None,
            model: "model".to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            message_count: 0,
            total_cost_usd: Some(0.0),
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: Some(vec!["/dir/a".to_string(), "/dir/b".to_string()]),
            spawned_by: None,
            provider_id: None,
            routed_by: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: Default::default(),
            project_inferred: false,
            access: Default::default(),
            owner: None,
        };

        let json = serde_json::to_string(&session).unwrap();
        let de: ChatSessionNode = serde_json::from_str(&json).unwrap();
        assert_eq!(de.workspace_slug.as_deref(), Some("my-ws"));
        assert_eq!(de.add_dirs.as_ref().unwrap().len(), 2);
        assert_eq!(de.add_dirs.as_ref().unwrap()[0], "/dir/a");
    }

    #[test]
    fn test_chat_session_node_workspace_fields_default() {
        let session = ChatSessionNode {
            effort: None,
            effort_applied: None,
            file_scope_lifted: false,
            mirror_of: None,
            routing_pool: None,
            routing_mode: None,
            id: Uuid::new_v4(),
            cli_session_id: None,
            project_slug: None,
            workspace_slug: None,
            cwd: "/tmp".to_string(),
            title: None,
            model: "model".to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            message_count: 0,
            total_cost_usd: Some(0.0),
            conversation_id: None,
            preview: None,
            permission_mode: None,
            add_dirs: None,
            spawned_by: None,
            provider_id: None,
            routed_by: None,
            capabilities: None,
            engine: None,
            resume_token: None,
            execution_place: Default::default(),
            project_inferred: false,
            access: Default::default(),
            owner: None,
        };

        let json = serde_json::to_string(&session).unwrap();
        let de: ChatSessionNode = serde_json::from_str(&json).unwrap();
        assert!(de.workspace_slug.is_none());
        assert!(de.add_dirs.is_none());
    }

    #[test]
    fn test_chat_session_node_deserialize_missing_workspace_fields() {
        // Backward compatibility: JSON without workspace_slug/add_dirs should deserialize fine
        let json = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "cwd": "/tmp",
            "model": "claude-opus-4-6",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "message_count": 0,
            "total_cost_usd": 0.0
        }"#;
        let session: ChatSessionNode = serde_json::from_str(json).unwrap();
        assert!(session.workspace_slug.is_none());
        assert!(session.add_dirs.is_none());
    }

    // ========================================================================
    // Persona model tests
    // ========================================================================

    #[test]
    fn test_persona_origin_display_and_from_str() {
        for (variant, expected_str) in [
            (PersonaOrigin::AutoBuild, "auto_build"),
            (PersonaOrigin::Manual, "manual"),
            (PersonaOrigin::Imported, "imported"),
        ] {
            assert_eq!(variant.to_string(), expected_str);
            let parsed: PersonaOrigin = expected_str.parse().unwrap();
            assert_eq!(parsed, variant);
        }
        // Unknown value should error
        assert!("unknown".parse::<PersonaOrigin>().is_err());
    }

    #[test]
    fn test_persona_origin_default() {
        assert_eq!(PersonaOrigin::default(), PersonaOrigin::Manual);
    }

    #[test]
    fn test_persona_status_display_and_from_str() {
        for (variant, expected_str) in [
            (PersonaStatus::Active, "active"),
            (PersonaStatus::Dormant, "dormant"),
            (PersonaStatus::Emerging, "emerging"),
            (PersonaStatus::Archived, "archived"),
        ] {
            assert_eq!(variant.to_string(), expected_str);
            let parsed: PersonaStatus = expected_str.parse().unwrap();
            assert_eq!(parsed, variant);
        }
        assert!("invalid".parse::<PersonaStatus>().is_err());
    }

    #[test]
    fn test_persona_status_default() {
        assert_eq!(PersonaStatus::default(), PersonaStatus::Emerging);
    }

    #[test]
    fn test_persona_node_serialization_roundtrip() {
        let persona = PersonaNode {
            id: Uuid::new_v4(),
            project_id: Some(Uuid::new_v4()),
            name: "neo4j-expert".to_string(),
            description: "Expert in Neo4j graph queries".to_string(),
            status: PersonaStatus::Active,
            complexity_default: Some("complex".to_string()),
            timeout_secs: Some(300),
            max_cost_usd: Some(0.50),
            model_preference: Some("opus".to_string()),
            system_prompt_override: None,
            energy: 0.8,
            cohesion: 0.65,
            activation_count: 42,
            success_rate: 0.95,
            avg_duration_secs: 120.5,
            last_activated: Some(Utc::now()),
            energy_boost_accumulated: 0.0,
            energy_history: vec![],
            origin: PersonaOrigin::Manual,
            created_at: Utc::now(),
            updated_at: Some(Utc::now()),
        };

        let json = serde_json::to_string(&persona).unwrap();
        let de: PersonaNode = serde_json::from_str(&json).unwrap();

        assert_eq!(persona.id, de.id);
        assert_eq!(persona.name, de.name);
        assert_eq!(persona.status, de.status);
        assert_eq!(persona.energy, de.energy);
        assert_eq!(persona.activation_count, de.activation_count);
        assert_eq!(persona.origin, de.origin);
        assert_eq!(persona.complexity_default, de.complexity_default);
        assert_eq!(persona.model_preference, de.model_preference);
    }

    #[test]
    fn test_persona_node_defaults_on_minimal_json() {
        // Ensure serde defaults work for optional/defaulted fields
        let json = r#"{
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "name": "minimal-persona",
            "description": "",
            "created_at": "2026-01-01T00:00:00Z"
        }"#;
        let persona: PersonaNode = serde_json::from_str(json).unwrap();
        assert_eq!(persona.status, PersonaStatus::Emerging);
        assert_eq!(persona.origin, PersonaOrigin::Manual);
        assert!((persona.energy - 0.5).abs() < f64::EPSILON); // default_energy()
        assert_eq!(persona.cohesion, 0.0);
        assert_eq!(persona.activation_count, 0);
        assert!(persona.project_id.is_none());
        assert!(persona.complexity_default.is_none());
    }

    #[test]
    fn test_persona_node_global_persona_no_project_id() {
        let persona = PersonaNode {
            id: Uuid::new_v4(),
            project_id: None,
            name: "global-expert".to_string(),
            description: "A global persona".to_string(),
            status: PersonaStatus::Active,
            complexity_default: None,
            timeout_secs: None,
            max_cost_usd: None,
            model_preference: None,
            system_prompt_override: None,
            energy: 0.5,
            cohesion: 0.0,
            activation_count: 0,
            success_rate: 0.0,
            avg_duration_secs: 0.0,
            last_activated: None,
            energy_boost_accumulated: 0.0,
            energy_history: vec![],
            origin: PersonaOrigin::Manual,
            created_at: Utc::now(),
            updated_at: None,
        };
        let json = serde_json::to_string(&persona).unwrap();
        let de: PersonaNode = serde_json::from_str(&json).unwrap();
        assert!(de.project_id.is_none());
    }

    #[test]
    fn test_persona_weighted_relation_serialization() {
        let rel = PersonaWeightedRelation {
            entity_type: "file".to_string(),
            entity_id: "/src/main.rs".to_string(),
            weight: 0.85,
        };
        let json = serde_json::to_string(&rel).unwrap();
        let de: PersonaWeightedRelation = serde_json::from_str(&json).unwrap();
        assert_eq!(de.entity_type, "file");
        assert_eq!(de.entity_id, "/src/main.rs");
        assert!((de.weight - 0.85).abs() < f64::EPSILON);
    }

    #[test]
    fn test_persona_subgraph_stats_serialization() {
        let stats = PersonaSubgraphStats {
            total_entities: 42,
            coverage_score: 0.73,
            freshness: 0.91,
        };
        let json = serde_json::to_string(&stats).unwrap();
        let de: PersonaSubgraphStats = serde_json::from_str(&json).unwrap();
        assert_eq!(de.total_entities, 42);
        assert!((de.coverage_score - 0.73).abs() < f64::EPSILON);
    }

    #[test]
    fn test_persona_subgraph_serialization() {
        let subgraph = PersonaSubgraph {
            persona_id: Uuid::new_v4(),
            persona_name: "test-persona".to_string(),
            files: vec![PersonaWeightedRelation {
                entity_type: "file".to_string(),
                entity_id: "/src/lib.rs".to_string(),
                weight: 1.0,
            }],
            functions: vec![],
            notes: vec![],
            decisions: vec![],
            skills: vec![],
            protocols: vec![],
            feature_graph_id: None,
            parents: vec![],
            children: vec![],
            stats: PersonaSubgraphStats {
                total_entities: 1,
                coverage_score: 0.1,
                freshness: 1.0,
            },
        };
        let json = serde_json::to_string(&subgraph).unwrap();
        let de: PersonaSubgraph = serde_json::from_str(&json).unwrap();
        assert_eq!(de.persona_name, "test-persona");
        assert_eq!(de.files.len(), 1);
        assert!(de.children.is_empty());
    }

    #[test]
    fn test_persona_package_serialization_roundtrip() {
        let package = PersonaPackage {
            schema_version: 1,
            persona: PortablePersona {
                name: "neo4j-expert".to_string(),
                description: "Expert in graph queries".to_string(),
                complexity_default: Some("complex".to_string()),
                timeout_secs: None,
                max_cost_usd: Some(1.0),
                model_preference: None,
                system_prompt_override: None,
                energy: 0.8,
                cohesion: 0.7,
                activation_count: 10,
                success_rate: 0.9,
            },
            notes: vec![PortablePersonaNote {
                note_type: "gotcha".to_string(),
                content: "Use run() not execute() for writes".to_string(),
                importance: "critical".to_string(),
                tags: vec!["neo4j".to_string()],
                weight: 1.0,
            }],
            decisions: vec![PortablePersonaDecision {
                description: "Use neo4rs".to_string(),
                rationale: "Best async driver".to_string(),
                chosen_option: "neo4rs".to_string(),
                weight: 0.9,
            }],
            skill_names: vec!["graph-queries".to_string()],
            source: Some(PersonaPackageSource {
                project_name: Some("project-orchestrator".to_string()),
                exported_at: Utc::now(),
            }),
        };

        let json = serde_json::to_string(&package).unwrap();
        let de: PersonaPackage = serde_json::from_str(&json).unwrap();
        assert_eq!(de.schema_version, 1);
        assert_eq!(de.persona.name, "neo4j-expert");
        assert_eq!(de.notes.len(), 1);
        assert_eq!(de.decisions.len(), 1);
        assert_eq!(de.skill_names, vec!["graph-queries"]);
        assert!(de.source.is_some());
    }

    #[test]
    fn test_persona_package_minimal() {
        // Empty notes/decisions/skills should be omitted from JSON
        let package = PersonaPackage {
            schema_version: 1,
            persona: PortablePersona {
                name: "minimal".to_string(),
                description: "".to_string(),
                complexity_default: None,
                timeout_secs: None,
                max_cost_usd: None,
                model_preference: None,
                system_prompt_override: None,
                energy: 0.5,
                cohesion: 0.0,
                activation_count: 0,
                success_rate: 0.0,
            },
            notes: vec![],
            decisions: vec![],
            skill_names: vec![],
            source: None,
        };
        let json = serde_json::to_string(&package).unwrap();
        // skip_serializing_if = "Vec::is_empty" should omit empty vecs
        assert!(!json.contains("\"notes\""));
        assert!(!json.contains("\"decisions\""));
        assert!(!json.contains("\"skill_names\""));
        assert!(!json.contains("\"source\""));
    }

    #[test]
    fn test_persona_import_result_serialization() {
        let result = PersonaImportResult {
            persona_id: Uuid::new_v4(),
            persona_name: "imported-expert".to_string(),
            notes_imported: 3,
            decisions_imported: 2,
            skills_linked: 1,
        };
        let json = serde_json::to_string(&result).unwrap();
        let de: PersonaImportResult = serde_json::from_str(&json).unwrap();
        assert_eq!(de.persona_name, "imported-expert");
        assert_eq!(de.notes_imported, 3);
        assert_eq!(de.skills_linked, 1);
    }

    #[test]
    fn test_persona_origin_serde_snake_case() {
        // Verify serde rename_all = "snake_case" works correctly
        let json = r#""auto_build""#;
        let origin: PersonaOrigin = serde_json::from_str(json).unwrap();
        assert_eq!(origin, PersonaOrigin::AutoBuild);

        let serialized = serde_json::to_string(&PersonaOrigin::AutoBuild).unwrap();
        assert_eq!(serialized, r#""auto_build""#);
    }

    #[test]
    fn test_mcp_server_node_serialization_roundtrip() {
        let node = McpServerNode {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            server_id: "grafeo".to_string(),
            display_name: "Grafeo Knowledge Graph".to_string(),
            transport_type: "sse".to_string(),
            transport_url: Some("http://localhost:8080/sse".to_string()),
            transport_command: None,
            transport_args: None,
            transport_secrets: None,
            status: "connected".to_string(),
            protocol_version: Some("2025-03-26".to_string()),
            server_name: Some("Grafeo".to_string()),
            tool_count: 5,
            created_at: Utc::now(),
            updated_at: None,
            last_connected_at: Some(Utc::now()),
        };

        let json = serde_json::to_string(&node).unwrap();
        let de: McpServerNode = serde_json::from_str(&json).unwrap();

        assert_eq!(de.id, node.id);
        assert_eq!(de.project_id, node.project_id);
        assert_eq!(de.server_id, "grafeo");
        assert_eq!(de.display_name, "Grafeo Knowledge Graph");
        assert_eq!(de.transport_type, "sse");
        assert_eq!(
            de.transport_url.as_deref(),
            Some("http://localhost:8080/sse")
        );
        assert!(de.transport_command.is_none());
        assert!(de.transport_args.is_none());
        assert_eq!(de.status, "connected");
        assert_eq!(de.protocol_version.as_deref(), Some("2025-03-26"));
        assert_eq!(de.server_name.as_deref(), Some("Grafeo"));
        assert_eq!(de.tool_count, 5);
        assert!(de.updated_at.is_none());
        assert!(de.last_connected_at.is_some());
    }

    #[test]
    fn test_mcp_server_node_stdio_transport() {
        let node = McpServerNode {
            id: Uuid::new_v4(),
            project_id: Uuid::new_v4(),
            server_id: "github-mcp".to_string(),
            display_name: "GitHub".to_string(),
            transport_type: "stdio".to_string(),
            transport_url: None,
            transport_command: Some("npx".to_string()),
            transport_args: Some(r#"["-y","@modelcontextprotocol/server-github"]"#.to_string()),
            transport_secrets: None,
            status: "connected".to_string(),
            protocol_version: Some("2024-11-05".to_string()),
            server_name: None,
            tool_count: 10,
            created_at: Utc::now(),
            updated_at: None,
            last_connected_at: None,
        };

        let json = serde_json::to_string(&node).unwrap();
        let de: McpServerNode = serde_json::from_str(&json).unwrap();
        assert_eq!(de.transport_type, "stdio");
        assert_eq!(de.transport_command.as_deref(), Some("npx"));
        assert!(de.transport_url.is_none());
        assert!(de.server_name.is_none());
    }

    #[test]
    fn test_mcp_tool_node_serialization_roundtrip() {
        let tool = McpToolNode {
            id: Uuid::new_v4(),
            server_id: "grafeo".to_string(),
            name: "run_cypher".to_string(),
            fqn: "grafeo::run_cypher".to_string(),
            description: "Execute a Cypher query against the knowledge graph".to_string(),
            input_schema:
                r#"{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}"#
                    .to_string(),
            category: "query".to_string(),
            embedding: Some("[0.1,0.2,0.3]".to_string()),
            created_at: Utc::now(),
            updated_at: None,
        };

        let json = serde_json::to_string(&tool).unwrap();
        let de: McpToolNode = serde_json::from_str(&json).unwrap();

        assert_eq!(de.id, tool.id);
        assert_eq!(de.server_id, "grafeo");
        assert_eq!(de.name, "run_cypher");
        assert_eq!(de.fqn, "grafeo::run_cypher");
        assert!(de.description.contains("Cypher query"));
        assert!(de.input_schema.contains("query"));
        assert_eq!(de.category, "query");
        assert!(de.embedding.is_some());
        assert!(de.updated_at.is_none());
    }

    #[test]
    fn test_mcp_tool_node_without_embedding() {
        let tool = McpToolNode {
            id: Uuid::new_v4(),
            server_id: "srv".to_string(),
            name: "ping".to_string(),
            fqn: "srv::ping".to_string(),
            description: "Health check".to_string(),
            input_schema: "{}".to_string(),
            category: "action".to_string(),
            embedding: None,
            created_at: Utc::now(),
            updated_at: Some(Utc::now()),
        };

        let json = serde_json::to_string(&tool).unwrap();
        let de: McpToolNode = serde_json::from_str(&json).unwrap();
        assert!(de.embedding.is_none());
        assert!(de.updated_at.is_some());
    }

    #[test]
    fn test_mcp_tool_node_all_categories() {
        for category in &[
            "query", "search", "mutation", "create", "delete", "action", "analysis", "unknown",
        ] {
            let tool = McpToolNode {
                id: Uuid::new_v4(),
                server_id: "srv".to_string(),
                name: "tool".to_string(),
                fqn: "srv::tool".to_string(),
                description: "desc".to_string(),
                input_schema: "{}".to_string(),
                category: category.to_string(),
                embedding: None,
                created_at: Utc::now(),
                updated_at: None,
            };
            let json = serde_json::to_string(&tool).unwrap();
            let de: McpToolNode = serde_json::from_str(&json).unwrap();
            assert_eq!(de.category, *category);
        }
    }

    #[test]
    fn test_persona_status_serde_snake_case() {
        for (json_str, expected) in [
            (r#""active""#, PersonaStatus::Active),
            (r#""dormant""#, PersonaStatus::Dormant),
            (r#""emerging""#, PersonaStatus::Emerging),
            (r#""archived""#, PersonaStatus::Archived),
        ] {
            let de: PersonaStatus = serde_json::from_str(json_str).unwrap();
            assert_eq!(de, expected);
        }
    }

    #[test]
    fn test_default_watch_enabled_is_true() {
        assert!(super::default_watch_enabled());
    }

    #[test]
    fn test_project_node_watch_enabled_defaults_to_true_on_deserialize() {
        // Simulate a ProjectNode JSON without watch_enabled (old data in Neo4j)
        let json = r#"{
            "id": "00000000-0000-0000-0000-000000000001",
            "name": "test",
            "slug": "test",
            "root_path": "/tmp/test",
            "created_at": "2026-01-01T00:00:00Z"
        }"#;
        let project: ProjectNode = serde_json::from_str(json).unwrap();
        assert!(
            project.watch_enabled,
            "watch_enabled should default to true for backward compatibility"
        );
    }

    #[test]
    fn test_project_node_watch_enabled_respects_explicit_false() {
        let json = r#"{
            "id": "00000000-0000-0000-0000-000000000001",
            "name": "test",
            "slug": "test",
            "root_path": "/tmp/test",
            "created_at": "2026-01-01T00:00:00Z",
            "watch_enabled": false
        }"#;
        let project: ProjectNode = serde_json::from_str(json).unwrap();
        assert!(
            !project.watch_enabled,
            "watch_enabled should be false when explicitly set"
        );
    }
}

#[cfg(test)]
mod status_display_tests {
    use super::*;
    /// Regression: status Display must use snake_case (matching serde), not
    /// Debug (PascalCase). Before the fix, `format!("{:?}", TaskStatus::Failed)`
    /// produced `"Failed"` which leaked into WS CrudEvent payloads and compaction
    /// prompts, breaking both the reactions cascade and the model's reading of
    /// the task status.
    ///
    /// This test would fail on the old code because Debug gave `"Failed"` not
    /// `"failed"` and `"InProgress"` not `"in_progress"`.
    #[test]
    fn task_status_display_is_snake_case() {
        assert_eq!(TaskStatus::Pending.to_string(), "pending");
        assert_eq!(TaskStatus::InProgress.to_string(), "in_progress");
        assert_eq!(TaskStatus::Blocked.to_string(), "blocked");
        assert_eq!(TaskStatus::Completed.to_string(), "completed");
        assert_eq!(TaskStatus::Failed.to_string(), "failed");
    }

    #[test]
    fn plan_status_display_is_snake_case() {
        assert_eq!(PlanStatus::Draft.to_string(), "draft");
        assert_eq!(PlanStatus::Approved.to_string(), "approved");
        assert_eq!(PlanStatus::InProgress.to_string(), "in_progress");
        assert_eq!(PlanStatus::Completed.to_string(), "completed");
        assert_eq!(PlanStatus::Cancelled.to_string(), "cancelled");
    }

    #[test]
    fn step_status_display_is_snake_case() {
        assert_eq!(StepStatus::Pending.to_string(), "pending");
        assert_eq!(StepStatus::InProgress.to_string(), "in_progress");
        assert_eq!(StepStatus::Completed.to_string(), "completed");
        assert_eq!(StepStatus::Skipped.to_string(), "skipped");
    }

    #[test]
    fn constraint_type_display_is_snake_case() {
        assert_eq!(ConstraintType::Performance.to_string(), "performance");
        assert_eq!(ConstraintType::Compatibility.to_string(), "compatibility");
        assert_eq!(ConstraintType::Security.to_string(), "security");
        assert_eq!(ConstraintType::Style.to_string(), "style");
        assert_eq!(ConstraintType::Testing.to_string(), "testing");
        assert_eq!(ConstraintType::Other.to_string(), "other");
    }

    #[test]
    fn release_status_display_is_snake_case() {
        assert_eq!(ReleaseStatus::Planned.to_string(), "planned");
        assert_eq!(ReleaseStatus::InProgress.to_string(), "in_progress");
        assert_eq!(ReleaseStatus::Released.to_string(), "released");
        assert_eq!(ReleaseStatus::Cancelled.to_string(), "cancelled");
    }

    #[test]
    fn milestone_status_display_is_snake_case() {
        assert_eq!(MilestoneStatus::Planned.to_string(), "planned");
        assert_eq!(MilestoneStatus::Open.to_string(), "open");
        assert_eq!(MilestoneStatus::InProgress.to_string(), "in_progress");
        assert_eq!(MilestoneStatus::Completed.to_string(), "completed");
        assert_eq!(MilestoneStatus::Closed.to_string(), "closed");
    }

    /// Every enum that gained a Display impl must print exactly what serde writes,
    /// variant by variant: a variant added to one side only fails here.
    #[test]
    fn display_matches_serde_for_every_variant() {
        fn serde_str<T: serde::Serialize>(v: &T) -> String {
            serde_json::to_value(v)
                .unwrap()
                .as_str()
                .unwrap()
                .to_string()
        }
        for v in [
            PlanStatus::Draft,
            PlanStatus::Approved,
            PlanStatus::InProgress,
            PlanStatus::Completed,
            PlanStatus::Cancelled,
        ] {
            assert_eq!(v.to_string(), serde_str(&v), "PlanStatus {v:?}");
        }
        for v in [
            StepStatus::Pending,
            StepStatus::InProgress,
            StepStatus::Completed,
            StepStatus::Skipped,
        ] {
            assert_eq!(v.to_string(), serde_str(&v), "StepStatus {v:?}");
        }
        for v in [
            ConstraintType::Performance,
            ConstraintType::Compatibility,
            ConstraintType::Security,
            ConstraintType::Style,
            ConstraintType::Testing,
            ConstraintType::Other,
        ] {
            assert_eq!(v.to_string(), serde_str(&v), "ConstraintType {v:?}");
        }
        for v in [
            ReleaseStatus::Planned,
            ReleaseStatus::InProgress,
            ReleaseStatus::Released,
            ReleaseStatus::Cancelled,
        ] {
            assert_eq!(v.to_string(), serde_str(&v), "ReleaseStatus {v:?}");
        }
        for v in [
            MilestoneStatus::Planned,
            MilestoneStatus::Open,
            MilestoneStatus::InProgress,
            MilestoneStatus::Completed,
            MilestoneStatus::Closed,
        ] {
            assert_eq!(v.to_string(), serde_str(&v), "MilestoneStatus {v:?}");
        }
    }

    /// Regression: the serde snake_case serialization must agree with Display.
    /// They describe the same wire format; if they drift the status in a JSON
    /// response body and the status in a WS event differ.
    #[test]
    fn task_status_display_matches_serde() {
        for s in [
            TaskStatus::Interrupted,
            TaskStatus::Pending,
            TaskStatus::InProgress,
            TaskStatus::Blocked,
            TaskStatus::Completed,
            TaskStatus::Failed,
        ] {
            let serde_str = serde_json::to_value(&s)
                .unwrap()
                .as_str()
                .unwrap()
                .to_string();
            assert_eq!(
                s.to_string(),
                serde_str,
                "Display and serde disagree for {s:?}: Display={s}, serde={serde_str}"
            );
        }
    }

    #[test]
    fn interrupted_has_its_own_counter_and_is_not_counted_as_anything_else() {
        let mut tasks: Vec<TaskNode> = ["a", "b", "c", "d"]
            .iter()
            .map(|d| TaskNode::new((*d).to_owned()))
            .collect();
        tasks[0].status = TaskStatus::Interrupted;
        tasks[1].status = TaskStatus::Interrupted;
        tasks[2].status = TaskStatus::Completed;
        let c = TaskCounts::from_tasks(&tasks);
        assert_eq!(
            (c.total, c.interrupted, c.completed, c.pending),
            (4, 2, 1, 1)
        );
        assert_eq!(c.in_progress + c.blocked + c.failed, 0);
    }

    #[test]
    fn task_data_written_before_the_status_existed_still_reads_and_does_not_grow_new_fields() {
        // An older server, a stored payload or a fixture without the new fields.
        let mut json = serde_json::to_value(TaskNode::new("x".into())).unwrap();
        let object = json.as_object_mut().unwrap();
        assert!(
            !object.contains_key("interrupted_at"),
            "absent while not interrupted"
        );
        assert!(!object.contains_key("interrupted_reason"));
        let back: TaskNode = serde_json::from_value(json).unwrap();
        assert_eq!(back.status, TaskStatus::Pending);
        assert!(back.interrupted_at.is_none() && back.interrupted_reason.is_none());

        // And counters written before the new one.
        let counts: TaskCounts = serde_json::from_str(
            r#"{"total":3,"completed":1,"in_progress":1,"blocked":0,"pending":1,"failed":0}"#,
        )
        .unwrap();
        assert_eq!(counts.interrupted, 0);
    }

    #[test]
    fn the_status_round_trips_through_the_wire_forms_the_store_uses() {
        // The store writes the Debug form ("Interrupted") and reads it back through snake_case.
        assert_eq!(format!("{:?}", TaskStatus::Interrupted), "Interrupted");
        let read: TaskStatus = serde_json::from_str("\"interrupted\"").unwrap();
        assert_eq!(read, TaskStatus::Interrupted);
        assert_eq!(
            serde_json::to_string(&TaskStatus::Interrupted).unwrap(),
            "\"interrupted\""
        );
    }
}

// ============================================================================
// Scoped propagation over SYNAPSE — INTERNAL test oracle: `cfg(test)` only, no public
// entry point, no route. These types exist for the witness in `src/obrain/propagation.rs`.
// ============================================================================

/// The ATTESTED scope of a scoped propagation: the caller (the authorization layer)
/// vouches for it, the store checks that it holds it and resolves it. Only the notes of
/// the resolved projects may be reached; a note without a project never is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
#[cfg(test)]
pub enum PropagationScope {
    /// One project, which the store must hold.
    Project(Uuid),
    /// A workspace, which the store must hold: its projects are those linked to it by
    /// `BELONGS_TO_WORKSPACE`, read in the same snapshot as the walk.
    Workspace(Uuid),
}

/// A scoped propagation request: attested scope, seeds, the rule, and the budget.
///
/// The rule is the one of `crate::neurons::activation::apply_hop` (bounded sum of
/// `parent × weight × energy × decay × scar penalty`, a node reached once, ties broken
/// by id). The budget is a hard bound: past `max_edges_examined` the call REFUSES (a
/// truncated walk would be a partial map, and an order-dependent one); `max_results`
/// cuts a COMPLETE result by rank (score descending, id ascending) and says how many it
/// cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg(test)]
pub struct ScopedPropagation {
    pub scope: PropagationScope,
    /// Seed notes and their activation, in `(0, 1]`. Their origin (a vector search, a
    /// mention) is the caller's: the store checks only that each is a note of the scope.
    pub seeds: Vec<(Uuid, f64)>,
    /// The instant note energies are decayed to (`Note::computed_energy_at`): fixed by
    /// the caller, so the same request on the same base answers the same.
    pub at: DateTime<Utc>,
    pub max_hops: usize,
    pub decay_per_hop: f64,
    pub min_activation: f64,
    pub min_energy: f64,
    pub max_seeds: usize,
    /// Edges listed from the frontier (every type, read by degree BEFORE any is listed).
    pub max_edges_examined: usize,
    pub max_results: usize,
}

/// One note of a scoped activation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg(test)]
pub struct ActivatedNote {
    pub note_id: Uuid,
    pub score: f64,
    /// The strongest parent; `None` for a seed.
    pub via: Option<Uuid>,
    /// 0 for a seed.
    pub hops: usize,
}

/// The answer of a scoped propagation: complete over the scope, ranked, cut to
/// `max_results`, with what was left out counted by reason (edges, not nodes).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg(test)]
pub struct ScopedActivation {
    pub activated: Vec<ActivatedNote>,
    /// Notes reached but cut by `max_results`.
    pub truncated: usize,
    pub edges_examined: usize,
    /// `SYNAPSE` edges towards a note of a project outside the scope.
    pub excluded_foreign: usize,
    /// `SYNAPSE` edges towards a note with no project, or whose project the store does
    /// not hold.
    pub excluded_unscoped: usize,
    /// `SYNAPSE` edges towards a node that is not a note (a decision, anything else).
    pub excluded_not_note: usize,
}
