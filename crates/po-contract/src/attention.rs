//! What asks for somebody, what runs, and what waits to be read: the answer of `GET /api/attention`.
//!
//! - Unknown fields are refused: one that is added on one side only is seen by the tests of the shared fixtures.
//! - A field that has nothing is there and says `null`, but for [`AttentionResponse::source_errors`].
//! - Every list is told by how long it waits, the oldest first ([`AttentionResponse::sort_by_age`]).
//! - `age_secs` is counted by the server, at `generated_at`: the clock of who reads does not matter.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A workspace as shown in lanes and referenced by threads / requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WorkspaceRef {
    pub id: Uuid,
    pub slug: String,
    pub name: String,
}

/// The four bands of the cockpit. A thread sits in exactly one band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    /// A LIVE agent is stopped on the user (permission / question).
    Waiting,
    /// Active run, streaming sessions, running protocols.
    Running,
    /// Failed / over budget run, blocked task, orphan request.
    Stuck,
    /// RFCs, decisions, notes to review, alerts — nobody is blocked.
    Thinking,
}

/// Status of one dot in a thread's mini-graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WavePointStatus {
    Done,
    Running,
    Pending,
    /// A live agent is waiting on the user for this task.
    Waiting,
    Failed,
    Blocked,
}

/// Status of a plan run, as far as the cockpit needs to tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    Completed,
    Failed,
    BudgetExceeded,
    Cancelled,
}

/// Why a thread is in the `stuck` band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StuckReason {
    Failed,
    BudgetExceeded,
    TaskBlocked,
    SessionError,
    /// A request whose CLI died (see `orphans`).
    OrphanRequest,
}

/// Kind of an actionable request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestKind {
    Permission,
    Question,
}

/// Whether the plan runner is free.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunnerStatus {
    Free,
    Busy,
}

/// Kind of an item of the "thinking" band.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingKind {
    Rfc,
    Decision,
    NoteReview,
    Alert,
}

/// Which mechanism attaches a chat session to a thread. A session may be
/// attached by several mechanisms at once (one link per mechanism); a session
/// with none is reported in `unattached`, never dropped nor filed at random.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkVia {
    /// `(:ChatSession)-[:SPAWNED_BY_RUN {run_id, plan_id, task_id}]->(:PlanRun)`,
    /// written by `ChatManager::create_session` for every runner session (a
    /// runner has no parent session, so the parent-based `SPAWNED_BY` cannot
    /// carry it). Carries `run_id` and `plan_id` (and `task_id` if known).
    RunnerRun,
    /// `ChatSession.spawned_by` JSON written by the runner
    /// (`{"type":"runner","run_id","plan_id"}`).
    SpawnedByJson,
    /// Explicit session -> task association. Carries `task_id`.
    TaskAssociation,
    /// Explicit session -> plan association. Carries `plan_id`.
    PlanAssociation,
}

/// Liveness of a chat session's CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    /// The CLI is running.
    Live,
    /// The CLI is stopped (a pending request is then an orphan).
    Dead,
}

/// One dot of a wave.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WavePoint {
    pub task_id: Uuid,
    pub status: WavePointStatus,
}

/// One wave of the embedded summary (avoids N calls to `/plans/{id}/waves`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WaveSummaryDto {
    /// 1-indexed wave number.
    pub wave_number: u32,
    pub points: Vec<WavePoint>,
}

/// Reference to a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct PlanRef {
    pub id: Uuid,
    pub title: String,
}

/// Reference to a task (used to NAME blocked tasks, never just count them).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct TaskRef {
    pub id: Uuid,
    pub title: String,
}

/// The plan run attached to a thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct RunRef {
    pub id: Uuid,
    pub status: RunStatus,
    pub started_at: DateTime<Utc>,
    pub duration_secs: u64,
    /// Cost so far; updated in place by clients, never interpolated.
    pub cost_usd: f64,
    /// Where `cost_usd` comes from (`reported`, `priced`, `free`, `subscription`,
    /// `unknown`). Absent on a client that predates it. Until the runner records
    /// the basis per execution (A22) this is derived: a non-zero amount is
    /// `reported`, a zero is `unknown` (never shown as a true `$0.00`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_basis: Option<String>,
}

/// What "Resume" would do — announced BEFORE the click: the runner skips
/// done AND blocked tasks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ResumePreview {
    pub done_count: u32,
    /// Blocked tasks the runner will skip — named, to push to unblock first.
    pub skipped_blocked: Vec<TaskRef>,
    pub rerun_count: u32,
}

/// One link between a session and a thread, with its provenance kept.
///
/// `run_id` / `task_id` / `plan_id` are those of the mechanism (always
/// emitted, `null` when the mechanism does not carry them). For a resumed
/// run, an old session keeps the OLD `run_id` while the thread shows the new
/// run: the thread stays the one of the same plan.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SessionLink {
    pub via: LinkVia,
    pub run_id: Option<Uuid>,
    pub task_id: Option<Uuid>,
    pub plan_id: Option<Uuid>,
}

/// A chat session of a thread, with every link that attaches it. `links` is
/// de-duplicated (one entry per distinct link) and never empty.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ThreadSession {
    pub id: Uuid,
    pub title: String,
    pub state: SessionState,
    pub links: Vec<SessionLink>,
}

/// The unit of the cockpit: a thread of work (plan + run + sessions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct Thread {
    pub id: Uuid,
    pub title: String,
    /// Slug of the workspace lane (matches `lanes[].slug`).
    pub workspace: String,
    pub band: Band,
    /// Set when `band == stuck`.
    pub stuck_reason: Option<StuckReason>,
    pub plan: Option<PlanRef>,
    pub run: Option<RunRef>,
    /// Chat sessions linked to the thread (same order as `sessions`).
    pub session_ids: Vec<Uuid>,
    /// The same sessions, each with the links (provenance) that attach it.
    pub sessions: Vec<ThreadSession>,
    /// Since when the thread has been in its band.
    pub since: DateTime<Utc>,
    /// Waiting age in seconds at `generated_at`.
    pub age_secs: u64,
    pub waves: Vec<WaveSummaryDto>,
    /// Blocked tasks of the plan (named).
    pub blocked_tasks: Vec<TaskRef>,
    /// Set when the thread can be resumed.
    pub resume: Option<ResumePreview>,
}

impl Thread {
    /// Canonical form of the sessions: links sorted (mechanism order, then
    /// ids) and de-duplicated, `session_ids` kept in step with `sessions`.
    /// The order of the sessions themselves is the aggregator's (creation).
    pub fn sort_sessions(&mut self) {
        for s in &mut self.sessions {
            s.links.sort();
            s.links.dedup();
        }
        self.session_ids = self.sessions.iter().map(|s| s.id).collect();
    }
}

/// An option offered by a question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct QuestionOption {
    pub label: String,
    pub description: Option<String>,
}

/// An actionable request: a LIVE agent is stopped on the user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WaitingRequest {
    /// Permission request id, or id of the question event.
    pub request_id: String,
    pub kind: RequestKind,
    pub session_id: Uuid,
    pub thread_id: Option<Uuid>,
    pub workspace: String,
    /// Tool asking for permission (`kind == permission`).
    pub tool_name: Option<String>,
    /// EXACT text: the command to authorize or the question — never truncated.
    pub text: String,
    /// Offered answers (`kind == question`); empty otherwise.
    pub options: Vec<QuestionOption>,
    /// Sequence number of the stored event (ordering / answered-after check).
    pub seq: u64,
    pub requested_at: DateTime<Utc>,
    pub age_secs: u64,
}

/// A request whose CLI is dead: same shape as [`WaitingRequest`], plus since
/// when the CLI is stopped. Never offers "Allow" — only "Continue".
///
/// (Fields are repeated rather than `flatten`ed: `deny_unknown_fields` does
/// not work through `flatten`.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct OrphanRequest {
    pub request_id: String,
    pub kind: RequestKind,
    pub session_id: Uuid,
    pub thread_id: Option<Uuid>,
    pub workspace: String,
    pub tool_name: Option<String>,
    pub text: String,
    pub options: Vec<QuestionOption>,
    pub seq: u64,
    pub requested_at: DateTime<Utc>,
    pub age_secs: u64,
    /// Since when the CLI is stopped; `null` when unknown.
    pub cli_stopped_at: Option<DateTime<Utc>>,
}

/// What occupies the (single) plan runner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct RunnerOccupant {
    pub plan_id: Uuid,
    pub plan_title: String,
    pub run_id: Uuid,
    pub workspace: String,
    pub since: DateTime<Utc>,
}

/// State of the plan runner: one active plan run per server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct RunnerState {
    pub status: RunnerStatus,
    /// `Some` iff `status == busy`.
    pub busy_with: Option<RunnerOccupant>,
}

/// An item of the "thinking" band (RFC, decision, note to review, alert).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ThinkingItem {
    pub id: String,
    pub kind: ThinkingKind,
    pub title: String,
    /// Workspace slug when the item belongs to one.
    pub workspace: Option<String>,
    /// Entity status as stored (`proposed`, `needs_review`, ...).
    pub status: String,
    pub thread_id: Option<Uuid>,
    pub since: DateTime<Utc>,
    pub age_secs: u64,
}

/// A chat session with NO link to any thread (free conversation). It is never
/// ignored: it comes out in its workspace lane with its pending requests, so
/// a question or permission it is waiting on cannot get lost. Its pending
/// requests are listed here only (not repeated in `waiting` / `orphans`);
/// `state` tells whether the CLI is alive (answer) or dead (resume).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct UnattachedSession {
    pub id: Uuid,
    /// Slug of the lane (matches `lanes[].slug`).
    pub workspace_slug: String,
    pub title: String,
    pub state: SessionState,
    /// Pending requests (`thread_id` is always `null`); empty when none.
    pub pending: Vec<WaitingRequest>,
    /// Since when the session waits (oldest pending request, else last activity).
    pub since: DateTime<Utc>,
    pub age_secs: u64,
}

/// A source the aggregator could not read. The response is still served:
/// the bands that depend on that source are degraded, the others are intact.
///
/// Emitted ONLY when something failed (`source_errors` is skipped when empty),
/// so the shared fixtures, which describe the healthy case, stay valid as is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SourceError {
    /// Name of the source (`plans`, `runs`, `sessions`, `decisions`, ...).
    pub source: String,
    /// Bands whose content is incomplete because of it.
    pub bands: Vec<Band>,
    pub message: String,
}

/// Full response of `GET /api/attention`: everything the page displays,
/// without a second call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct AttentionResponse {
    pub generated_at: DateTime<Utc>,
    /// Workspace lanes (all workspaces that have something to show).
    pub lanes: Vec<WorkspaceRef>,
    pub threads: Vec<Thread>,
    /// Actionable requests (live session) — band 1.
    pub waiting: Vec<WaitingRequest>,
    /// Requests whose CLI is dead — band 3.
    pub orphans: Vec<OrphanRequest>,
    pub runner: RunnerState,
    pub thinking: Vec<ThinkingItem>,
    /// Sessions without any link, grouped by lane — never dropped.
    pub unattached: Vec<UnattachedSession>,
    /// Sources that failed (absent when every source answered).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_errors: Vec<SourceError>,
}

impl AttentionResponse {
    /// Sort every list by waiting age, oldest first (ties broken by id so the
    /// order is deterministic). Lanes are sorted by name. By the instant where there
    /// is one: two ages in seconds are equal or not according to when one reads.
    pub fn sort_by_age(&mut self) {
        self.lanes
            .sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
        self.threads
            .sort_by(|a, b| a.since.cmp(&b.since).then(a.id.cmp(&b.id)));
        self.waiting.sort_by(|a, b| {
            b.age_secs
                .cmp(&a.age_secs)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });
        self.orphans.sort_by(|a, b| {
            b.age_secs
                .cmp(&a.age_secs)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });
        self.thinking
            .sort_by(|a, b| a.since.cmp(&b.since).then_with(|| a.id.cmp(&b.id)));
        for t in &mut self.threads {
            t.sort_sessions();
        }
        // Unattached: grouped by lane (lane order = sorted by name), then
        // oldest first, ties broken by id. Unknown lane slug sorts last.
        let lane_ix = |slug: &str| {
            self.lanes
                .iter()
                .position(|l| l.slug == slug)
                .unwrap_or(usize::MAX)
        };
        let mut un = std::mem::take(&mut self.unattached);
        un.sort_by(|a, b| {
            lane_ix(&a.workspace_slug)
                .cmp(&lane_ix(&b.workspace_slug))
                .then(a.since.cmp(&b.since))
                .then(a.id.cmp(&b.id))
        });
        self.unattached = un;
    }
}
