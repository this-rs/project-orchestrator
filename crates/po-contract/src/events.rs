//! What changed, as it is said on `/ws/events`.

use serde::{Deserialize, Serialize};

/// The type of entity that was mutated.
///
/// Each variant corresponds to a Neo4j node label. Serialized as `snake_case`
/// for JSON (e.g., `FeatureGraph` → `"feature_graph"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityType {
    /// Tracked codebase — emitters: modules/projects.rs (Created, Updated, Deleted), orchestrator/indexing.rs (Synced), orchestrator/runner.rs (Updated: its analytics)
    Project,
    /// Development objective — emitters: modules/plans.rs (Created, Updated, Deleted, StatusChanged, Linked), runner/runner.rs (Updated, StatusChanged: by its run)
    Plan,
    /// Unit of work within a plan — emitters: modules/tasks.rs (Created, Updated, Deleted, StatusChanged, Linked), modules/plan_runs.rs and runner/runner.rs (Updated: by a run)
    Task,
    /// A user's ordered per-day task list — emitters: modules/day_plan.rs (Updated, Linked, Unlinked)
    DayPlan,
    /// Atomic sub-step within a task — emitters: modules/tasks.rs (Created, Updated, Deleted, StatusChanged)
    Step,
    /// Architectural decision record — emitters: modules/decisions.rs (Created, Updated, Deleted)
    Decision,
    /// Plan constraint (performance, security, etc.) — emitters: modules/constraints.rs, plan/manager.rs
    Constraint,
    /// Git commit record — emitters: modules/commits.rs (Created, Linked to Task/Plan)
    Commit,
    /// Deliverable version — emitters: modules/releases.rs (Created, Updated, Deleted, StatusChanged, Linked)
    Release,
    /// Progress marker — emitters: modules/milestones.rs (Created, Updated, Deleted, StatusChanged, Linked)
    Milestone,
    /// Place where a project runs (dev/staging/production) — emitters: modules/environments.rs (Created, Updated, Deleted)
    Environment,
    /// Deployment of a version to an environment — emitters: modules/environments.rs (Created, Updated, StatusChanged)
    Deployment,
    /// Multi-project container — emitters: modules/workspaces.rs (Created, Updated, Deleted, Linked)
    Workspace,
    /// Cross-project milestone — emitters: modules/workspace_milestones.rs (Created, Updated, Deleted, Linked)
    WorkspaceMilestone,
    /// Shared API contract or schema — emitters: modules/resources.rs (Created, Updated, Deleted, Linked)
    Resource,
    /// Service/library/database in workspace topology — emitters: modules/components.rs (Created, Updated, Deleted, Linked)
    Component,
    /// File attached to a project, a conversation, a task… — emitters: modules/documents.rs (Created, Deleted)
    Document,
    /// Knowledge note (guideline, gotcha, pattern, etc.) — emitters: notes/manager.rs (Created, Updated, Deleted, Linked, Unlinked)
    Note,
    /// Conversation session — emitters: modules/chats/
    ChatSession,
    /// FSM protocol execution instance — emitters: modules/protocol_runs.rs (Created, Updated, Deleted, Progress), modules/rfcs.rs and notes/manager.rs (Updated: that of an RFC)
    ProtocolRun,
    /// Autonomous plan execution agent — emitters: runner/runner.rs, modules/plan_runs.rs (Updated: taken away by force)
    Runner,
    /// System-generated alert
    Alert,
    /// Adaptive knowledge agent — emitters: modules/personas.rs (Created, Updated, Deleted, StatusChanged, Linked)
    Persona,
    /// Emergent knowledge cluster — emitters: modules/skills.rs (CRUD + member links + StatusChanged + split/merge), modules/protocols.rs (Created: with a protocol)
    Skill,
    /// FSM definition (states + transitions) — emitters: modules/protocols.rs (CRUD + state/transition/skill links), modules/skills.rs (Created: an import)
    Protocol,
    /// Code feature subgraph — emitters: modules/feature_graphs.rs (Created, Deleted)
    FeatureGraph,
    /// Cognitive snapshot from protocol run — emitters: modules/episodes.rs (Created)
    Episode,
    /// Edge/fusion weight preset — emitters: modules/analysis_profiles.rs (Created, Deleted)
    AnalysisProfile,
    /// Automated plan trigger (schedule/webhook/event) — emitters: modules/event_triggers.rs, modules/triggers.rs (Created, Updated, Deleted)
    Trigger,
    /// Graph topology constraint rule — emitters: modules/topology.rs (Created, Deleted)
    TopologyRule,
    /// Lifecycle hook (automatic action on status change) — emitters: modules/lifecycle_hooks.rs (Created, Updated, Deleted)
    LifecycleHook,
    /// Learning system — emitters: reactions.rs (PatternsDetected after episode analysis)
    Learning,
    /// A thread entered or left an attention band (waiting on the user, orphan,
    /// plan/task failure...) — emitters: chat manager, runner. Payload is
    /// minimal (ids + `workspace_slug` + `reasons`), NEVER the text of a command
    /// or question: consumers refetch `/api/attention`.
    AttentionChanged,
    /// Activity of the ingestion pipeline itself (scan, parse, store, index):
    /// `Progress` while a sync runs, `Synced` once at the end.
    ///
    /// Not an entity in the graph — a subject for the orchestrator's own work,
    /// so that a client can show "the orchestrator is indexing" instead of
    /// waiting for the single `Project/Synced` that used to be the only signal.
    /// Emitters: `orchestrator/runner.rs` via `crate::events::IngestionReporter`.
    Ingestion,
}

/// The CRUD action performed on an entity.
///
/// Serialized as `snake_case` for JSON. Each action has specific semantics
/// for the frontend and the EventReactor system.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrudAction {
    /// Entity was created — frontend should add it to lists/caches
    Created,
    /// Entity fields were updated (NOT status) — frontend should refresh the entity
    Updated,
    /// Entity was deleted — frontend should remove it from lists/caches
    Deleted,
    /// Entity was linked to another entity — payload contains `related` field
    Linked,
    /// Entity was unlinked from another entity — payload contains `related` field
    Unlinked,
    /// In-flight progress update for long-running operations (e.g., protocol state execution).
    /// Payload contains `processed`, `total`, `elapsed_ms`.
    Progress,
    /// Entity has been synchronized from an external source (e.g., project sync from filesystem).
    /// Payload contains sync stats: `files_parsed`, `duration_ms`, `is_first_sync`.
    Synced,
    /// Entity status has changed (distinct from a field update).
    /// Payload contains `old_status` and `new_status` strings.
    /// Used for lifecycle transitions (plan: draft→approved, task: pending→in_progress, etc.).
    StatusChanged,
    /// An episode has been collected from a completed run.
    /// Payload contains `episode_id`, `run_id`, `project_id`.
    /// Used by the learning loop to trigger pattern detection (T2).
    Collected,
    /// Patterns have been detected from collected episodes.
    /// Payload contains `project_id`, `patterns_count`.
    /// Used by the learning loop to trigger materialization (T3).
    PatternsDetected,
    /// Feedback patterns detected from runner observation notes.
    /// Payload contains `project_id`, `patterns_count`, `suggestion_note_ids`.
    /// Emitted by the FeedbackAnalyzer reaction for frontend notification.
    FeedbackPatternsDetected,
}

/// A related entity for Linked/Unlinked actions
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelatedEntity {
    pub entity_type: EntityType,
    pub entity_id: String,
}

/// A CRUD event emitted after a successful mutation
///
/// Sent to WebSocket clients for real-time UI updates.
/// Must be Clone for `tokio::sync::broadcast`.
#[must_use = "a change whose event is dropped is one that nobody hears of"]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrudEvent {
    /// The type of entity that was mutated
    pub entity_type: EntityType,
    /// The action performed
    pub action: CrudAction,
    /// The ID of the mutated entity
    pub entity_id: String,
    /// Related entity (for Linked/Unlinked actions)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub related: Option<RelatedEntity>,
    /// Optional payload with entity data (e.g. new status, title)
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub payload: serde_json::Value,
    /// ISO 8601 timestamp
    pub timestamp: String,
    /// Optional project ID for client-side filtering
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
}

impl CrudEvent {
    /// Create a new CrudEvent with the current timestamp
    #[cfg(feature = "make")]
    pub fn new(entity_type: EntityType, action: CrudAction, entity_id: impl Into<String>) -> Self {
        Self {
            entity_type,
            action,
            entity_id: entity_id.into(),
            related: None,
            payload: serde_json::Value::Null,
            timestamp: chrono::Utc::now().to_rfc3339(),
            project_id: None,
        }
    }

    /// Set the related entity (for Linked/Unlinked)
    pub fn with_related(mut self, entity_type: EntityType, entity_id: impl Into<String>) -> Self {
        self.related = Some(RelatedEntity {
            entity_type,
            entity_id: entity_id.into(),
        });
        self
    }

    /// Set the payload
    pub fn with_payload(mut self, payload: serde_json::Value) -> Self {
        self.payload = payload;
        self
    }

    /// Set the project ID
    pub fn with_project_id(mut self, project_id: impl Into<String>) -> Self {
        self.project_id = Some(project_id.into());
        self
    }

    /// The project whose followers it goes to; none: it goes to everyone.
    pub fn in_project(mut self, project: Option<uuid::Uuid>) -> Self {
        self.project_id = project.map(|project| project.to_string());
        self
    }
}
