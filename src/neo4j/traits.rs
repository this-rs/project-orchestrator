//! GraphStore trait definition
//!
//! Defines the abstract interface for all Neo4j graph operations.
//! This trait mirrors all public async methods of `Neo4jClient`,
//! enabling testing with mock implementations and future backend swaps.

use crate::epistemic::model::{
    ConsultOutcome, ConsultRun, ConsultRunUpdate, ConsultScope, ConsultTrace, ScopeEntities,
};
use crate::epistemic::{Deduction, Ingestion, Observation, RevisionRecord, Source, Standing};
use crate::events::trigger::EventTrigger;
use crate::graph::models::{
    AnalysisProfile, FabricFileAnalyticsUpdate, FileAnalyticsUpdate, FunctionAnalyticsUpdate,
    TopologyRule, TopologyViolation,
};
use crate::lifecycle::{LifecycleHook, LifecycleScope, UpdateLifecycleHookRequest};
use crate::neo4j::document::{Document, DocumentChunk, DocumentChunkHit};
use crate::neo4j::models::*;
use crate::notes::{
    EntityType, Note, NoteAnchor, NoteFilters, NoteImportance, NoteStatus, PropagatedNote,
};
use crate::parser::FunctionCall;
use crate::plan::models::{TaskDetails, UpdatePlanRequest, UpdateStepRequest, UpdateTaskRequest};
use crate::protocol::{
    Holds, Protocol, ProtocolRun, ProtocolState, ProtocolTransition, ProtocolsWanted, RunStatus,
    RuntimeState,
};
use crate::skills::{ActivatedSkillContext, SkillNode, SkillStatus, SkillsWanted};
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

/// What a call names is not there, and nothing was written. The API answers 404 with these words, where any other failure of
/// a store is a 500 that says nothing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Missing(String);

impl Missing {
    pub fn new(what: &str, named: impl std::fmt::Display) -> Self {
        Self(format!("{what} {named} not found"))
    }
}

/// Nothing can be written, or nothing can be asked at all. Whoever looks after PO can act on it, so the API says which one,
/// with these words (507, 503).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Unavailable {
    /// Nothing was written, and what is read is still read. In MB.
    #[error(
        "The disk of the base is full: {left} MB are left, and PO keeps {kept} MB free. Nothing was written. Make room: PO \
         writes again by itself"
    )]
    NoRoom { left: u64, kept: u64 },
    /// What the disk holds is not known until the base is opened again.
    #[error("The base could not keep a write, and answers nothing until PO is started again")]
    Stopped,
}

/// Manifest of the storage capabilities an adapter actually provides.
///
/// Each flag describes one concrete feature of the underlying engine. Adapters
/// fill this in from what their own code really does (see the `capabilities`
/// implementations, which cite the exact file and line proving each value). A
/// `false` flag means the feature is absent, or applied differently than the
/// flag describes (for example a filter applied after the vector search rather
/// than inside it).
///
/// The [`Default`] is the conservative value — every flag `false` — so that a
/// store which does not override [`GraphStore::capabilities`] advertises no
/// capability at all instead of claiming one it does not have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreCapabilities {
    /// The engine can search by embedding similarity (a vector index or an
    /// in-memory cosine scan both qualify).
    pub vector_search: bool,
    /// Whether a filter (project / status / …) is applied *inside* the vector
    /// search rather than after the nearest neighbours are returned.
    pub vector_filter: bool,
    /// The engine enforces single-property uniqueness constraints.
    pub unique_constraints: bool,
    /// The engine enforces composite (multi-property) uniqueness constraints.
    pub composite_unique: bool,
    /// The engine evaluates variable-length path patterns (`-[:R*..5]->`).
    pub variable_length_paths: bool,
    /// The engine can compute shortest paths (`shortestPath`).
    pub shortest_path: bool,
    /// The engine supports subqueries (`CALL { … }`).
    pub subqueries: bool,
    /// The engine performs datetime arithmetic inside queries
    /// (`datetime() - duration(...)`).
    pub datetime_arithmetic: bool,
    /// The engine can index relationship properties.
    pub relationship_property_index: bool,
    /// The engine exposes explicit transactions (begin / commit / rollback).
    pub explicit_transactions: bool,
}

impl Default for StoreCapabilities {
    /// Conservative default: no capability is assumed. Every concrete adapter
    /// must override [`GraphStore::capabilities`] to advertise what it really
    /// supports.
    fn default() -> Self {
        Self {
            vector_search: false,
            vector_filter: false,
            unique_constraints: false,
            composite_unique: false,
            variable_length_paths: false,
            shortest_path: false,
            subqueries: false,
            datetime_arithmetic: false,
            relationship_property_index: false,
            explicit_transactions: false,
        }
    }
}

/// A single capability a caller can require of a store, drawn from the three
/// whose absence would otherwise yield silently-wrong results rather than a
/// loud failure. Deliberately narrower than the full [`StoreCapabilities`]
/// manifest: these are the only capabilities a method must assert before
/// building a query that depends on them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Capability {
    /// The engine can search by embedding similarity (a vector index or an
    /// in-memory cosine scan both qualify).
    VectorSearch,
    /// The engine enforces composite (multi-property) uniqueness constraints.
    CompositeUnique,
    /// The engine performs datetime arithmetic inside queries
    /// (`datetime() - duration(...)`).
    DatetimeArithmetic,
}

impl Capability {
    /// The manifest key this capability corresponds to, for diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Capability::VectorSearch => "vector_search",
            Capability::CompositeUnique => "composite_unique",
            Capability::DatetimeArithmetic => "datetime_arithmetic",
        }
    }
}

impl std::fmt::Display for Capability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A required capability the backend does not provide. Names the backend *and*
/// the capability, so the failure is loud and attributable instead of a silent
/// wrong answer.
#[derive(Debug, Clone, thiserror::Error)]
#[error("backend `{backend}` does not support the `{capability}` capability")]
pub struct MissingCapability {
    /// The name of the backend that refused (e.g. `"Neo4j"`, `"mock"`).
    pub backend: String,
    /// The capability that was required but is not supported.
    pub capability: Capability,
}

impl StoreCapabilities {
    /// Whether this manifest declares the given capability.
    pub fn supports(&self, cap: Capability) -> bool {
        match cap {
            Capability::VectorSearch => self.vector_search,
            Capability::CompositeUnique => self.composite_unique,
            Capability::DatetimeArithmetic => self.datetime_arithmetic,
        }
    }

    /// Assert that `cap` is supported, naming `backend` in the error so the
    /// refusal is attributable.
    pub fn require(&self, backend: &str, cap: Capability) -> Result<(), MissingCapability> {
        if self.supports(cap) {
            Ok(())
        } else {
            Err(MissingCapability {
                backend: backend.to_owned(),
                capability: cap,
            })
        }
    }
}

/// Abstract interface for all graph database operations.
///
/// Every public async method of `Neo4jClient` (excluding `new`, `init_schema`,
/// `execute`, `execute_with_params`, and private helpers) is represented here.
#[async_trait]
pub trait GraphStore:
    ProjectStore
    + WorkspaceStore
    + CodeStore
    + PlanStore
    + DecisionStore
    + CommitStore
    + ReleaseStore
    + NoteStore
    + AnalyticsStore
    + TriggerStore
    + FeatureGraphStore
    + SharingStore
    + PlanRunStore
    + ProtocolRunStore
    + FederationStore
    + ProtocolStore
    + PersonaStore
    + SkillStore
    + AuthStore
    + ChatStore
    + Send
    + Sync
{
    /// Manifest of what this store actually supports.
    ///
    /// Every adapter states it explicitly, with the values its own code proves;
    /// there is deliberately no default, so a new adapter cannot inherit a
    /// flattering manifest by accident.
    fn capabilities(&self) -> StoreCapabilities;

    /// When the process ends: nothing more is asked of the store. What was written is safe without that; a base whose files
    /// are its own has nothing to finish at its next start.
    async fn close(&self) -> Result<()> {
        Ok(())
    }

    /// Why nothing can be written at the moment, if it is so.
    fn refuses_writes(&self) -> Option<Unavailable> {
        None
    }

    /// Takes away a link that was set by hand. Says whether it was there.
    async fn unlink(&self, link: &crate::graph::links::HandLink) -> Result<bool>;

    /// Task counters for many entities at once (one round trip for list cards).
    ///
    /// The default implementation loops over the per-entity task getters so
    /// every store (including mocks) supports it; `Neo4jClient` overrides it
    /// with a single aggregated query.
    async fn get_progress_batch(
        &self,
        kind: ProgressKind,
        ids: &[Uuid],
    ) -> Result<std::collections::HashMap<Uuid, TaskCounts>> {
        let mut out = std::collections::HashMap::with_capacity(ids.len());
        for id in ids {
            let tasks = match kind {
                ProgressKind::Plan => self.get_plan_tasks(*id).await?,
                ProgressKind::Project => self.get_project_tasks(*id).await?,
                ProgressKind::Milestone => self.get_milestone_tasks(*id).await?,
                ProgressKind::WorkspaceMilestone => {
                    let tasks = self.get_workspace_milestone_tasks(*id).await?;
                    tasks.into_iter().map(|it| it.task).collect()
                }
            };
            out.insert(*id, TaskCounts::from_tasks(&tasks));
        }
        Ok(out)
    }
}

// ============================================================================
// Project management domain
// ============================================================================

/// The project-management domain: the project entity and its lifecycle.
///
/// `GraphStore` is its supertrait, so a consumer keeps calling these methods
/// on a `dyn GraphStore` without knowing the domain exists.
#[async_trait]
pub trait ProjectStore: Send + Sync {
    // ========================================================================
    // Project operations
    // ========================================================================

    /// Create a new project
    async fn create_project(&self, project: &ProjectNode) -> Result<()>;

    /// Get a project by ID
    async fn get_project(&self, id: Uuid) -> Result<Option<ProjectNode>>;

    /// The stored form of this project's file paths (see `file_uid::PathPolicy`):
    /// canonical until `migrate file-paths --apply` marks the project, declared
    /// after. Every site that writes or reads a `File.path` goes through it.
    async fn path_policy(&self, id: Uuid) -> Result<crate::neo4j::file_uid::PathPolicy>;

    /// Get a project by slug
    async fn get_project_by_slug(&self, slug: &str) -> Result<Option<ProjectNode>>;

    /// List all projects
    async fn list_projects(&self) -> Result<Vec<ProjectNode>>;

    /// Update project fields (name, description, root_path)
    async fn update_project(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<Option<String>>,
        root_path: Option<String>,
        profile: Option<ProjectProfile>,
    ) -> Result<()>;

    /// Update project last_synced timestamp
    async fn update_project_synced(&self, id: Uuid) -> Result<()>;

    /// Update project analytics_computed_at timestamp
    async fn update_project_analytics_timestamp(&self, id: Uuid) -> Result<()>;

    /// Delete a project with its work and its code. Its notes and decisions are archived, tagged with
    /// `project_name`; a plan or a decision that another project has too, and a commit that another one
    /// knows, stay.
    async fn delete_project(&self, id: Uuid, project_name: &str) -> Result<()>;
}

// ============================================================================
// Workspace domain
// ============================================================================

/// The workspace domain: workspaces, their milestones, resources and components.
///
/// `GraphStore` is its supertrait: a consumer keeps calling these methods on a
/// `dyn GraphStore` without knowing the domain exists.
#[async_trait]
pub trait WorkspaceStore: Send + Sync {
    // ========================================================================
    // Workspace operations
    // ========================================================================

    /// Create a new workspace
    async fn create_workspace(&self, workspace: &WorkspaceNode) -> Result<()>;

    /// Get a workspace by ID
    async fn get_workspace(&self, id: Uuid) -> Result<Option<WorkspaceNode>>;

    /// Get a workspace by slug
    async fn get_workspace_by_slug(&self, slug: &str) -> Result<Option<WorkspaceNode>>;

    /// List all workspaces
    async fn list_workspaces(&self) -> Result<Vec<WorkspaceNode>>;

    /// Update a workspace
    async fn update_workspace(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<String>,
        metadata: Option<serde_json::Value>,
        slug: Option<String>,
    ) -> Result<()>;

    /// Delete a workspace and all its data
    async fn delete_workspace(&self, id: Uuid) -> Result<()>;

    /// Add a project to a workspace
    async fn add_project_to_workspace(&self, workspace_id: Uuid, project_id: Uuid) -> Result<()>;

    /// Remove a project from a workspace
    async fn remove_project_from_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> Result<()>;

    /// List all projects in a workspace
    async fn list_workspace_projects(&self, workspace_id: Uuid) -> Result<Vec<ProjectNode>>;

    /// Get the workspace a project belongs to
    async fn get_project_workspace(&self, project_id: Uuid) -> Result<Option<WorkspaceNode>>;

    /// Compute the P2P coupling matrix for all projects in a workspace.
    async fn compute_coupling_matrix(
        &self,
        workspace_id: Uuid,
    ) -> Result<crate::neo4j::models::CouplingMatrix>;
    // ========================================================================
    // Workspace Milestone operations
    // ========================================================================

    /// Create a workspace milestone
    async fn create_workspace_milestone(&self, milestone: &WorkspaceMilestoneNode) -> Result<()>;

    /// Get a workspace milestone by ID
    async fn get_workspace_milestone(&self, id: Uuid) -> Result<Option<WorkspaceMilestoneNode>>;

    /// List workspace milestones (unpaginated, used internally)
    async fn list_workspace_milestones(
        &self,
        workspace_id: Uuid,
    ) -> Result<Vec<WorkspaceMilestoneNode>>;

    /// List workspace milestones with pagination and status filter
    ///
    /// Returns (milestones, total_count)
    async fn list_workspace_milestones_filtered(
        &self,
        workspace_id: Uuid,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<WorkspaceMilestoneNode>, usize)>;

    /// List all workspace milestones across all workspaces with filters and pagination
    ///
    /// Returns (milestones_with_workspace_info, total_count)
    async fn list_all_workspace_milestones_filtered(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<(WorkspaceMilestoneNode, String, String, String)>>;

    /// Count all workspace milestones across workspaces with optional filters
    async fn count_all_workspace_milestones(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
    ) -> Result<usize>;

    /// Update a workspace milestone
    ///
    /// Returns `false` when no milestone has this id (nothing was written).
    async fn update_workspace_milestone(
        &self,
        id: Uuid,
        title: Option<String>,
        description: Option<String>,
        status: Option<MilestoneStatus>,
        target_date: DateChange,
        closed_at: DateChange,
    ) -> Result<bool>;

    /// Delete a workspace milestone
    async fn delete_workspace_milestone(&self, id: Uuid) -> Result<()>;

    /// Add a task to a workspace milestone
    async fn add_task_to_workspace_milestone(
        &self,
        milestone_id: Uuid,
        task_id: Uuid,
    ) -> Result<()>;

    /// Link a plan to a workspace milestone
    async fn link_plan_to_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()>;

    /// Unlink a plan from a workspace milestone
    async fn unlink_plan_from_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> Result<()>;

    /// Get workspace milestone progress
    async fn get_workspace_milestone_progress(
        &self,
        milestone_id: Uuid,
    ) -> Result<(u32, u32, u32, u32)>;

    /// Get tasks linked to a workspace milestone (with plan info)
    async fn get_workspace_milestone_tasks(&self, milestone_id: Uuid) -> Result<Vec<TaskWithPlan>>;

    /// Get all steps for all tasks linked to a workspace milestone (batch)
    async fn get_workspace_milestone_steps(
        &self,
        milestone_id: Uuid,
    ) -> Result<std::collections::HashMap<Uuid, Vec<StepNode>>>;

    // ========================================================================
    // Resource operations
    // ========================================================================

    /// Create a resource
    async fn create_resource(&self, resource: &ResourceNode) -> Result<()>;

    /// Get a resource by ID
    async fn get_resource(&self, id: Uuid) -> Result<Option<ResourceNode>>;

    /// List workspace resources
    async fn list_workspace_resources(&self, workspace_id: Uuid) -> Result<Vec<ResourceNode>>;

    /// Update a resource
    ///
    /// Returns `false` when no resource has this id (nothing was written).
    async fn update_resource(
        &self,
        id: Uuid,
        name: Option<String>,
        file_path: Option<String>,
        url: Option<String>,
        version: Option<String>,
        description: Option<String>,
    ) -> Result<bool>;

    /// Delete a resource
    async fn delete_resource(&self, id: Uuid) -> Result<()>;

    /// Link a project as implementing a resource
    async fn link_project_implements_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> Result<()>;

    /// Link a project as using a resource
    async fn link_project_uses_resource(&self, project_id: Uuid, resource_id: Uuid) -> Result<()>;

    /// Get projects that implement a resource
    async fn get_resource_implementers(&self, resource_id: Uuid) -> Result<Vec<ProjectNode>>;

    /// Get projects that use a resource
    async fn get_resource_consumers(&self, resource_id: Uuid) -> Result<Vec<ProjectNode>>;

    // ========================================================================
    // Component operations (Topology)
    // ========================================================================

    /// Create a component
    async fn create_component(&self, component: &ComponentNode) -> Result<()>;

    /// Get a component by ID
    async fn get_component(&self, id: Uuid) -> Result<Option<ComponentNode>>;

    /// List components in a workspace
    async fn list_components(&self, workspace_id: Uuid) -> Result<Vec<ComponentNode>>;

    /// Update a component
    ///
    /// Returns `false` when no component has this id (nothing was written).
    async fn update_component(&self, id: Uuid, patch: ComponentUpdate) -> Result<bool>;

    /// Create the component if absent, refresh it if present, and return its id.
    /// Identity is (workspace, name). Used by architecture derivation, which runs
    /// on every sync and must not stack duplicates the way `create_component` would.
    async fn upsert_derived_component(&self, write: DerivedComponentWrite) -> Result<Uuid>;

    /// Delete a component
    async fn delete_component(&self, id: Uuid) -> Result<()>;

    /// Add a dependency between components
    async fn add_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
        protocol: Option<String>,
        required: bool,
    ) -> Result<()>;

    /// Remove a dependency between components
    async fn remove_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
    ) -> Result<()>;

    /// Map a component to a project
    async fn map_component_to_project(&self, component_id: Uuid, project_id: Uuid) -> Result<()>;

    /// Get the workspace topology (all components with their dependencies)
    async fn get_workspace_topology(
        &self,
        workspace_id: Uuid,
    ) -> Result<Vec<(ComponentNode, Option<String>, Vec<ComponentDependency>)>>;
}

// ============================================================================
// Code domain
// ============================================================================

/// The code domain: files, symbols, their batch ingestion, heritage, processes
/// and the exploration queries built on top of them.
///
/// `GraphStore` is its supertrait: a consumer keeps calling these methods on a
/// `dyn GraphStore` without knowing the domain exists.
#[async_trait]
pub trait CodeStore: Send + Sync {
    // ========================================================================
    // File operations
    // ========================================================================

    /// Get all file paths for a project
    async fn get_project_file_paths(&self, project_id: Uuid) -> Result<Vec<String>>;

    /// Delete a file and all its symbols
    async fn delete_file(&self, path: &str) -> Result<()>;

    /// Delete files that are no longer on the filesystem.
    /// Returns `(files_deleted, symbols_deleted, deleted_paths)`.
    async fn delete_stale_files(
        &self,
        project_id: Uuid,
        valid_paths: &[String],
    ) -> Result<(usize, usize, Vec<String>)>;

    /// Link a file to a project (create CONTAINS relationship)
    async fn link_file_to_project(&self, file_path: &str, project_id: Uuid) -> Result<()>;

    /// Create or update a file node
    async fn upsert_file(&self, file: &FileNode) -> Result<()>;

    /// Batch create or update file nodes (UNWIND)
    async fn batch_upsert_files(&self, files: &[FileNode]) -> Result<()>;

    /// Get a file by path
    async fn get_file(&self, path: &str) -> Result<Option<FileNode>>;

    /// `(path, project_id)` of the files whose path ends with `suffix` (at most
    /// `limit`). Used to resolve a relative file path to its owning project(s).
    /// Defaults to no match for stores without file storage.
    async fn find_files_by_path_suffix(
        &self,
        _suffix: &str,
        _limit: usize,
    ) -> Result<Vec<(String, Option<Uuid>)>> {
        Ok(Vec::new())
    }

    /// Paths of the files CONTAINED by one project whose path ends with `suffix`
    /// (at most `limit`, in path order). The project filter is part of the query:
    /// applied after a `LIMIT`, files of other projects with the same suffix could
    /// fill the page and hide the project's own (issue #1189). Membership is the
    /// `CONTAINS` relation, as in the other project reads: with nested roots one
    /// file node is contained by several projects, while its `project_id`
    /// property holds only the last one that wrote it.
    /// Defaults to no match for stores without file storage.
    async fn find_project_files_by_path_suffix(
        &self,
        _project_id: Uuid,
        _suffix: &str,
        _limit: usize,
    ) -> Result<Vec<String>> {
        Ok(Vec::new())
    }

    /// Does the project contain the file at this exact `path` (the `CONTAINS`
    /// relation)? Defaults to `false` for stores without file storage.
    async fn project_contains_file(&self, _project_id: Uuid, _path: &str) -> Result<bool> {
        Ok(false)
    }

    /// List files for a project
    async fn list_project_files(&self, project_id: Uuid) -> Result<Vec<FileNode>>;

    /// Count files for a project (lightweight, no data transfer)
    async fn count_project_files(&self, project_id: Uuid) -> Result<i64>;

    /// Count orphan files for a project (lightweight — avoids the full health
    /// report and its distribution fitting). Used by the real-time overview.
    async fn count_orphan_files(&self, project_id: Uuid) -> Result<i64>;

    /// Count CO_CHANGED pairs for a project (lightweight — no row transfer).
    async fn count_co_change_pairs(&self, project_id: Uuid, min_count: i64) -> Result<i64>;

    /// Count total protocol states and transitions across a project's protocols
    /// in a single query (replaces the per-protocol N+1 in the overview).
    async fn count_protocol_states_transitions(&self, project_id: Uuid) -> Result<(i64, i64)>;

    /// Invalidate pre-computed GraIL properties on changed files and their neighbors.
    ///
    /// Sets `*_version = -1` on:
    /// - Direct files: `cc_version`, `structural_dna_version`, `wl_hash_version`
    /// - 1-2 hop neighbors: `cc_version` (1-hop), `wl_hash_version` (2-hop)
    ///
    /// Returns the total number of File nodes marked as stale.
    async fn invalidate_computed_properties(
        &self,
        project_id: Uuid,
        paths: &[String],
    ) -> Result<u64>;

    // ========================================================================
    // Symbol operations
    // ========================================================================

    /// Create or update a function node
    async fn upsert_function(&self, func: &FunctionNode) -> Result<()>;

    /// Create or update a struct node
    async fn upsert_struct(&self, s: &StructNode) -> Result<()>;

    /// Create or update a trait node
    async fn upsert_trait(&self, t: &TraitNode) -> Result<()>;

    /// Find a trait by name (searches across all files)
    async fn find_trait_by_name(&self, name: &str) -> Result<Option<String>>;

    /// Create or update an enum node
    async fn upsert_enum(&self, e: &EnumNode) -> Result<()>;

    /// Create or update an impl block node
    async fn upsert_impl(&self, impl_node: &ImplNode) -> Result<()>;

    /// Create an import relationship between files
    async fn create_import_relationship(
        &self,
        from_file: &str,
        to_file: &str,
        import_path: &str,
    ) -> Result<()>;

    /// Store an import node (for tracking even unresolved imports)
    async fn upsert_import(&self, import: &ImportNode) -> Result<()>;

    /// Create an IMPORTS_SYMBOL relationship from an Import to a matching Struct/Enum/Trait
    async fn create_imports_symbol_relationship(
        &self,
        import_id: &str,
        symbol_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<()>;

    /// Create a CALLS relationship between functions, scoped to the same project.
    /// When project_id is provided, the callee is matched only within the same project
    /// to prevent cross-project CALLS pollution.
    /// Sets `confidence` (0.0-1.0) and `reason` properties on the CALLS relationship.
    async fn create_call_relationship(
        &self,
        caller_id: &str,
        callee_name: &str,
        project_id: Option<Uuid>,
        confidence: f64,
        reason: &str,
    ) -> Result<()>;

    // ========================================================================
    // Batch upsert operations (UNWIND)
    // ========================================================================

    /// Batch upsert functions using UNWIND for a single Neo4j transaction per call.
    async fn batch_upsert_functions(&self, functions: &[FunctionNode]) -> Result<()>;

    /// Batch upsert structs using UNWIND.
    async fn batch_upsert_structs(&self, structs: &[StructNode]) -> Result<()>;

    /// Batch upsert traits using UNWIND.
    async fn batch_upsert_traits(&self, traits: &[TraitNode]) -> Result<()>;

    /// Batch upsert enums using UNWIND.
    async fn batch_upsert_enums(&self, enums: &[EnumNode]) -> Result<()>;

    /// Batch upsert impl blocks using UNWIND — 3 phases matching upsert_impl behavior.
    async fn batch_upsert_impls(&self, impls: &[ImplNode]) -> Result<()>;

    /// Batch upsert imports using UNWIND.
    async fn batch_upsert_imports(&self, imports: &[ImportNode]) -> Result<()>;

    /// Batch create File→IMPORTS→File relationships using UNWIND.
    async fn batch_create_import_relationships(
        &self,
        relationships: &[(String, String, String)],
    ) -> Result<()>;

    /// Batch create Import→IMPORTS_SYMBOL→(Struct|Enum|Trait) relationships using UNWIND.
    async fn batch_create_imports_symbol_relationships(
        &self,
        relationships: &[(String, String, Option<Uuid>)],
    ) -> Result<()>;

    /// Batch create CALLS relationships using UNWIND — 2-phase strategy.
    async fn batch_create_call_relationships(
        &self,
        calls: &[FunctionCall],
        project_id: Option<Uuid>,
    ) -> Result<()>;

    /// Batch create EXTENDS relationships (class inheritance) using UNWIND.
    /// Takes (child_name, child_file_path, parent_name, project_id) tuples.
    /// Phase 1: same-file match. Phase 2: project-scoped fallback.
    async fn batch_create_extends_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> Result<()>;

    /// Batch create IMPLEMENTS relationships (interface/protocol implementation) using UNWIND.
    /// Takes (struct_name, struct_file_path, interface_name, project_id) tuples.
    async fn batch_create_implements_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> Result<()>;

    /// Delete all CALLS relationships where caller and callee belong to different projects.
    /// Returns the number of deleted relationships.
    async fn cleanup_cross_project_calls(&self) -> Result<i64>;

    /// Delete all CALLS relationships where the callee function name is a known built-in.
    /// Returns the number of deleted relationships.
    async fn cleanup_builtin_calls(&self) -> Result<i64>;

    /// Migrate existing CALLS: set default confidence=0.50 and reason='fuzzy-global'
    /// for relationships missing these properties.
    async fn migrate_calls_confidence(&self) -> Result<i64>;

    /// Clean up ALL sync-generated data (File, Function, Struct, Trait, Enum, Impl, Import, FeatureGraph).
    /// Returns the total number of deleted entities/relationships.
    async fn cleanup_sync_data(&self) -> Result<i64>;

    /// Get all functions called by a function
    async fn get_callees(&self, function_id: &str, depth: u32) -> Result<Vec<FunctionNode>>;

    /// Create a USES_TYPE relationship from a function to a type
    async fn create_uses_type_relationship(&self, function_id: &str, type_name: &str)
        -> Result<()>;

    /// Find types that implement a specific trait
    async fn find_trait_implementors(&self, trait_name: &str) -> Result<Vec<String>>;

    /// Get all traits implemented by a type, each once, by name.
    async fn get_type_traits(&self, type_name: &str) -> Result<Vec<String>>;

    /// Get all impl blocks for a type
    async fn get_impl_blocks(&self, type_name: &str) -> Result<Vec<serde_json::Value>>;

    // ========================================================================
    // Heritage navigation queries (EXTENDS + IMPLEMENTS)
    // ========================================================================

    /// Get the full class hierarchy (parents + children) for a type
    async fn get_class_hierarchy(
        &self,
        type_name: &str,
        max_depth: u32,
    ) -> Result<serde_json::Value>;

    /// Find all subclasses of a given class (via EXTENDS)
    async fn find_subclasses(&self, class_name: &str) -> Result<Vec<serde_json::Value>>;

    /// Find all classes that implement a given interface (via IMPLEMENTS)
    async fn find_interface_implementors(
        &self,
        interface_name: &str,
    ) -> Result<Vec<serde_json::Value>>;

    // ========================================================================
    // Process queries
    // ========================================================================

    /// List all detected processes for a project
    async fn list_processes(&self, project_id: uuid::Uuid) -> Result<Vec<serde_json::Value>>;

    /// Get details of a specific process including ordered steps
    async fn get_process_detail(&self, process_id: &str) -> Result<Option<serde_json::Value>>;

    /// Get scored entry points for a project
    async fn get_entry_points(
        &self,
        project_id: uuid::Uuid,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>>;

    // ========================================================================
    // Code exploration queries
    // ========================================================================

    /// Get the language of a file by path
    async fn get_file_language(&self, path: &str) -> Result<Option<String>>;

    /// Get function summaries for a file
    async fn get_file_functions_summary(&self, path: &str) -> Result<Vec<FunctionSummaryNode>>;

    /// Get struct summaries for a file
    async fn get_file_structs_summary(&self, path: &str) -> Result<Vec<StructSummaryNode>>;

    /// Get import paths for a file
    async fn get_file_import_paths_list(&self, path: &str) -> Result<Vec<String>>;

    /// Find references to a symbol (function callers, struct importers, file importers).
    /// When project_id is provided, results are scoped to the same project.
    async fn find_symbol_references(
        &self,
        symbol: &str,
        limit: usize,
        project_id: Option<Uuid>,
    ) -> Result<Vec<SymbolReferenceNode>>;

    /// Get files directly imported by a file
    async fn get_file_direct_imports(&self, path: &str) -> Result<Vec<FileImportNode>>;

    /// The functions that call those of this name, up to `depth` calls away: the name and the file of each, once. With a
    /// project, both ends are of it.
    async fn get_function_callers_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String)>>;

    /// The functions that those of this name call, up to `depth` calls away, as
    /// [`CodeStore::get_function_callers_by_name`] tells them.
    async fn get_function_callees_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String)>>;

    /// Get direct callers with confidence scores (depth 1 only).
    /// Returns (name, file_path, confidence, reason) tuples.
    async fn get_callers_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64, String)>>;

    /// Get direct callees with confidence scores (depth 1 only).
    async fn get_callees_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64, String)>>;

    /// The files of a project, or all of them, by path: how much each holds, and whether it is linked to others.
    async fn describe_files(&self, project_id: Option<Uuid>) -> Result<Vec<FileShapeNode>>;

    /// Where the functions of this name are, by path then by line: those that a project contains, when one is given.
    async fn find_functions(
        &self,
        name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<FunctionPlaceNode>>;

    /// Get language statistics across all files
    async fn get_language_stats(&self) -> Result<Vec<LanguageStatsNode>>;

    /// Get language statistics for a specific project
    async fn get_language_stats_for_project(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<LanguageStatsNode>>;

    /// Get most connected files (highest in-degree from imports)
    async fn get_most_connected_files(&self, limit: usize) -> Result<Vec<String>>;

    /// Get most connected files with import/dependent counts
    async fn get_most_connected_files_detailed(
        &self,
        limit: usize,
    ) -> Result<Vec<ConnectedFileNode>>;

    /// Get most connected files with import/dependent counts for a specific project
    async fn get_most_connected_files_for_project(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<ConnectedFileNode>>;

    /// Get distinct communities for a project (from graph analytics Louvain clustering)
    async fn get_project_communities(&self, project_id: Uuid) -> Result<Vec<CommunityRow>>;

    /// Get GDS analytics properties for a node (File by path, or Function by name).
    /// Returns None if the node doesn't exist or has no analytics properties.
    async fn get_node_analytics(
        &self,
        identifier: &str,
        node_type: &str,
    ) -> Result<Option<NodeAnalyticsRow>>;

    /// Get distinct community labels for a list of file paths.
    /// Returns only non-null community_label values.
    async fn get_affected_communities(&self, file_paths: &[String]) -> Result<Vec<String>>;

    /// Get a structural health report: god functions, orphan files, coupling metrics.
    async fn get_code_health_report(
        &self,
        project_id: Uuid,
        god_function_threshold: usize,
    ) -> Result<crate::neo4j::models::CodeHealthReport>;

    /// Capture a lightweight maintenance snapshot (biomimicry T11).
    async fn compute_maintenance_snapshot(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::models::MaintenanceSnapshot>;

    /// Compute scaffolding level for adaptive task complexity (biomimicry T8).
    async fn compute_scaffolding_level(
        &self,
        project_id: Uuid,
        scaffolding_override: Option<u8>,
    ) -> Result<crate::neo4j::models::ScaffoldingLevel>;

    /// Set or clear the scaffolding level override on a project (biomimicry T8).
    async fn set_scaffolding_override(&self, project_id: Uuid, level: Option<u8>) -> Result<()>;

    /// Set the watch_enabled flag on a project.
    async fn set_watch_enabled(&self, project_id: Uuid, enabled: bool) -> Result<()>;

    /// Set or clear the default note energy on a project (homeostasis).
    /// When `Some(energy)`, new notes created in this project start at this energy.
    /// When `None`, new notes start at the default energy (1.0).
    async fn set_default_note_energy(&self, project_id: Uuid, energy: Option<f64>) -> Result<()>;

    /// Detect global stagnation across a project (biomimicry T12).
    async fn detect_global_stagnation(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::models::StagnationReport>;

    /// Detect circular dependencies between files (import cycles).
    async fn get_circular_dependencies(&self, project_id: Uuid) -> Result<Vec<Vec<String>>>;

    /// What the analysis says of a `file` of a project, by its path, or of a `function`, by its name: of several, the
    /// most central. Its degrees are the imports of a file, by others and of others, and the calls of a function.
    async fn get_node_gds_metrics(
        &self,
        node_path: &str,
        node_type: &str,
        project_id: Uuid,
    ) -> Result<Option<NodeGdsMetrics>>;

    /// How the ranks of the files of a project are spread, or those of its functions (`node_type`: `file`,
    /// `function`). The two are not to be compared: a function is one of many more.
    async fn get_project_percentiles(
        &self,
        project_id: Uuid,
        node_type: &str,
    ) -> Result<ProjectPercentiles>;

    /// Get top N files by betweenness centrality (bridge files).
    async fn get_top_bridges_by_betweenness(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<BridgeFile>>;

    /// Get aggregated symbol names for a file (functions, structs, traits, enums)
    async fn get_file_symbol_names(&self, path: &str) -> Result<FileSymbolNamesNode>;

    /// Get the number of callers for a function by name.
    /// When project_id is provided, only counts callers from the same project.
    async fn get_function_caller_count(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<i64>;

    /// Get trait info (is_external, source)
    async fn get_trait_info(&self, trait_name: &str) -> Result<Option<TraitInfoNode>>;

    /// Get trait implementors with file locations
    async fn get_trait_implementors_detailed(
        &self,
        trait_name: &str,
    ) -> Result<Vec<TraitImplementorNode>>;

    /// Get all traits implemented by a type, with details, by name.
    async fn get_type_trait_implementations(
        &self,
        type_name: &str,
    ) -> Result<Vec<TypeTraitInfoNode>>;

    /// Get all impl blocks for a type with methods
    async fn get_type_impl_blocks_detailed(
        &self,
        type_name: &str,
    ) -> Result<Vec<ImplBlockDetailNode>>;
}

// ============================================================================
// Plan domain
// ============================================================================

/// Champ de tri de [`PlanStore::list_plan_tasks_scoped`]. Exactement les champs que le
/// QuerySchema du pin `99e58ed` accepte pour `task` : `priority` et `due_date` (déclarés
/// triables), `created_at` et `updated_at` (champs de base triables, non redéclarés).
/// `status` n'a PAS de variante : son refus est porté par le QuerySchema de l'hôte, avant
/// l'appel au store (`this.query.field_not_sortable`), et le type ne l'admet pas non plus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChampTri {
    /// `COALESCE(priority, 0)` : null vaut 0, comme dans l'ordre historique PO.
    Priorite,
    /// `due_date`. Null avant les valeurs, quel que soit le sens.
    DateEcheance,
    /// `created_at`, jamais null.
    CreeLe,
    /// `updated_at`. Null avant les valeurs, quel que soit le sens.
    MisAJourLe,
}

/// Sens d'un champ de tri.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensTri {
    Asc,
    Desc,
}

/// Tri demandé : clés ordonnées, puis `id` ASC en dernier recours, toujours.
///
/// `cles` vide = ordre historique PO : `priority` coalesce 0 DESC, `created_at` ASC, `id`
/// ASC (celui de `get_plan_tasks`). Une clé répétée est ignorée (la première compte).
/// Aucun texte client n'entre dans une requête : chaque clé est un variant fixe.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TriTaches {
    pub cles: Vec<(ChampTri, SensTri)>,
}

impl TriTaches {
    /// Clés effectives, dédoublonnées, sans l'`id` (implicite) ; l'ordre historique si vide.
    pub fn effectives(&self) -> Vec<(ChampTri, SensTri)> {
        if self.cles.is_empty() {
            return vec![
                (ChampTri::Priorite, SensTri::Desc),
                (ChampTri::CreeLe, SensTri::Asc),
            ];
        }
        let mut vues: Vec<ChampTri> = Vec::new();
        let mut out = Vec::new();
        for (champ, sens) in &self.cles {
            if !vues.contains(champ) {
                vues.push(*champ);
                out.push((*champ, *sens));
            }
        }
        out
    }
}

/// The planning domain: plans and their tasks, steps, day plan and constraints.
///
/// `GraphStore` is its supertrait: a consumer keeps calling these methods on a
/// `dyn GraphStore` without knowing the domain exists.
#[async_trait]
pub trait PlanStore: Send + Sync {
    // ========================================================================
    // Plan operations
    // ========================================================================

    /// Create a new plan
    async fn create_plan(&self, plan: &PlanNode) -> Result<()>;

    /// Get a plan by ID
    async fn get_plan(&self, id: Uuid) -> Result<Option<PlanNode>>;

    /// List all active plans
    async fn list_active_plans(&self) -> Result<Vec<PlanNode>>;

    /// List active plans for a specific project
    async fn list_project_plans(&self, project_id: Uuid) -> Result<Vec<PlanNode>>;

    /// Count plans for a project (lightweight, no data transfer)
    async fn count_project_plans(&self, project_id: Uuid) -> Result<i64>;

    /// List plans for a project with filters
    async fn list_plans_for_project(
        &self,
        project_id: Uuid,
        status_filter: Option<Vec<String>>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PlanNode>, usize)>;

    /// Update plan fields (title, description, priority)
    async fn update_plan(&self, id: Uuid, updates: &UpdatePlanRequest) -> Result<()>;

    /// Update plan status
    async fn update_plan_status(&self, id: Uuid, status: PlanStatus) -> Result<()>;

    /// Link a plan to a project (creates HAS_PLAN relationship)
    async fn link_plan_to_project(&self, plan_id: Uuid, project_id: Uuid) -> Result<()>;

    /// Slugs of every project the plan belongs to (HAS_PLAN edges + plan.project_id).
    /// Used to scope task-context retrieval to the plan's own projects.
    async fn list_plan_project_slugs(&self, plan_id: Uuid) -> Result<Vec<String>>;

    /// Unlink a plan from its project
    async fn unlink_plan_from_project(&self, plan_id: Uuid) -> Result<()>;

    /// Delete a plan, its tasks, steps and constraints. The tasks' decisions survive: detached
    /// (and kept in the plan's project by `HAS_DECISION`), as in `delete_task`.
    async fn delete_plan(&self, plan_id: Uuid) -> Result<()>;

    // ========================================================================
    // Task operations
    // ========================================================================

    /// Create a task for a plan
    async fn create_task(&self, plan_id: Uuid, task: &TaskNode) -> Result<()>;

    /// Get tasks for a plan
    async fn get_plan_tasks(&self, plan_id: Uuid) -> Result<Vec<TaskNode>>;

    /// La plus petite lecture scopée des tâches d'un plan, sur le **même snapshot** :
    /// l'intersection d'un projet **attesté** (identité du porteur résolue par l'hôte —
    /// jamais un getter, ni un claim PO inexistant, ni un filtre demandé au SDK) et d'un
    /// plan, triée et paginée en un seul passage.
    ///
    /// * `None` : la portée est invisible (projet absent, plan absent, plan hors projet,
    ///   ou plan sans projet) → l'hôte répond `NotFound`.
    /// * `Some((page, total))` : la portée est visible ; `page` est la page triée selon
    ///   `tri` (ordre historique PO si `tri` est vide : `priority` coalesce 0 DESC,
    ///   `created_at` ASC, `id` ASC), `total` le compte complet (fiable).
    ///
    /// Défaut : **non porté**. Chaque moteur fournit sa version — Obrain en une seule
    /// `lire` de l'index publié (`plans.par_id`, `projets.contient`, `Entree::appartient_a`,
    /// `IndexTaches::plan_complet`, refs par plan), Neo4j en une requête paramétrée
    /// intersectant projet attesté et plan. Aucune API globale ni large trait.
    async fn list_plan_tasks_scoped(
        &self,
        projet_atteste: Uuid,
        plan_id: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> Result<Option<(Vec<TaskNode>, usize)>> {
        let _ = (projet_atteste, plan_id, tri, limite, decalage);
        Err(anyhow::anyhow!(
            "PlanStore::list_plan_tasks_scoped non porté (source-only)"
        ))
    }

    /// Get full task details including steps, decisions, dependencies, and modified files
    async fn get_task_with_full_details(&self, task_id: Uuid) -> Result<Option<TaskDetails>>;

    /// Analyze the impact of a task on the codebase (files it modifies + their dependents)
    async fn analyze_task_impact(&self, task_id: Uuid) -> Result<Vec<String>>;

    /// Find pending tasks in a plan that are blocked by uncompleted dependencies
    async fn find_blocked_tasks(&self, plan_id: Uuid) -> Result<Vec<(TaskNode, Vec<TaskNode>)>>;

    /// Update task status
    async fn update_task_status(&self, task_id: Uuid, status: TaskStatus) -> Result<()>;

    /// Marks a task `Interrupted` with a reason. Finished work (completed, failed) is left alone:
    /// the answer says whether anything changed.
    async fn interrupt_task(&self, task_id: Uuid, reason: &str) -> Result<bool>;

    /// Add task dependency
    async fn add_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()>;

    /// Remove task dependency
    async fn remove_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()>;

    /// Get tasks that block this task (dependencies that are not completed)
    async fn get_task_blockers(&self, task_id: Uuid) -> Result<Vec<TaskNode>>;

    /// Get tasks blocked by this task (tasks depending on this one)
    async fn get_tasks_blocked_by(&self, task_id: Uuid) -> Result<Vec<TaskNode>>;

    /// Get all dependencies for a task (all tasks it depends on, regardless of status)
    async fn get_task_dependencies(&self, task_id: Uuid) -> Result<Vec<TaskNode>>;

    /// Get dependency graph for a plan (all tasks and their dependencies)
    async fn get_plan_dependency_graph(
        &self,
        plan_id: Uuid,
    ) -> Result<(Vec<TaskNode>, Vec<(Uuid, Uuid)>)>;

    /// Batch-fetch step counts, note counts, and decision counts for a list of task IDs.
    async fn get_task_enrichment_counts(
        &self,
        task_ids: &[String],
    ) -> Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentCounts>>;

    /// Batch-fetch full enrichment data (counts + individual step details) for dependency graph.
    async fn get_task_enrichment_data(
        &self,
        task_ids: &[String],
    ) -> Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentData>>;

    /// Find critical path in a plan (longest chain of dependencies)
    async fn get_plan_critical_path(&self, plan_id: Uuid) -> Result<Vec<TaskNode>>;

    /// Compute execution waves for a plan (topological sort + level grouping)
    async fn compute_waves(
        &self,
        plan_id: Uuid,
    ) -> Result<crate::neo4j::plan::WaveComputationResult>;

    /// Get next available task (no unfinished dependencies)
    async fn get_next_available_task(&self, plan_id: Uuid) -> Result<Option<TaskNode>>;

    /// Get a single task by ID
    async fn get_task(&self, task_id: Uuid) -> Result<Option<TaskNode>>;

    /// Update a task with new values
    async fn update_task(&self, task_id: Uuid, updates: &UpdateTaskRequest) -> Result<()>;

    /// Update pre-enrichment fields on a task (execution_context, persona, prompt_cache).
    async fn update_task_enrichment(
        &self,
        task_id: Uuid,
        execution_context: Option<&str>,
        persona: Option<&str>,
        prompt_cache: Option<&str>,
    ) -> Result<()>;

    /// Delete a task and its steps, detach its decisions (they survive, with
    /// their AFFECTS, and belong to no task), and report both. An id that names no task deletes nothing and reports
    /// an empty [`TaskDeletion`](crate::neo4j::models::TaskDeletion).
    async fn delete_task(&self, task_id: Uuid) -> Result<crate::neo4j::models::TaskDeletion>;

    /// Get the project that owns a task (via Task→Plan→Project chain).
    ///
    /// Traverses: `(Task)-[:PART_OF]->(Plan)-[:BELONGS_TO]->(Project)`
    /// Returns `None` if the task doesn't exist or has no linked project.
    async fn get_project_for_task(&self, task_id: Uuid) -> Result<Option<ProjectNode>>;

    /// Get the plan UUID that owns a given task.
    ///
    /// Traverses: `(Plan)-[:HAS_TASK]->(Task {id: task_id})`
    /// Returns `None` if the task doesn't exist or has no parent plan.
    async fn get_plan_id_for_task(&self, task_id: Uuid) -> Result<Option<Uuid>>;

    // ========================================================================
    // Day plan operations
    // ========================================================================

    /// Read one user's ordered day plan as `(task_id, order)` pairs.
    async fn get_day_plan(&self, user_id: Uuid, date: &str) -> Result<Vec<(Uuid, u32)>>;

    /// Replace the whole day plan (idempotent). Position in `ids` = order.
    async fn set_day_plan(&self, user_id: Uuid, date: &str, ids: &[Uuid]) -> Result<()>;

    /// Append one task to the end of the day plan (no-op when already present).
    async fn add_to_day(&self, user_id: Uuid, date: &str, task_id: Uuid) -> Result<()>;

    /// Remove one task from the day plan (no-op when absent).
    async fn remove_from_day(&self, user_id: Uuid, date: &str, task_id: Uuid) -> Result<()>;

    // ========================================================================
    // Step operations
    // ========================================================================

    /// Create a step for a task
    async fn create_step(&self, task_id: Uuid, step: &StepNode) -> Result<()>;

    /// Get steps for a task
    async fn get_task_steps(&self, task_id: Uuid) -> Result<Vec<StepNode>>;

    /// Update step fields (description, verification)
    async fn update_step(&self, step_id: Uuid, updates: &UpdateStepRequest) -> Result<()>;

    /// Update step status
    async fn update_step_status(&self, step_id: Uuid, status: StepStatus) -> Result<()>;

    /// Get count of completed steps for a task
    async fn get_task_step_progress(&self, task_id: Uuid) -> Result<(u32, u32)>;

    /// Get a single step by ID
    async fn get_step(&self, step_id: Uuid) -> Result<Option<StepNode>>;

    /// Delete a step
    async fn delete_step(&self, step_id: Uuid) -> Result<()>;

    /// Complete all pending/in_progress steps for a task (cascade on task completion)
    async fn complete_pending_steps_for_task(&self, task_id: Uuid) -> Result<u32>;

    // ========================================================================
    // Constraint operations
    // ========================================================================

    /// Create a constraint for a plan
    async fn create_constraint(&self, plan_id: Uuid, constraint: &ConstraintNode) -> Result<()>;

    /// Get constraints for a plan, by type then by description: they have no date, and an agent reads
    /// them in this order.
    async fn get_plan_constraints(&self, plan_id: Uuid) -> Result<Vec<ConstraintNode>>;

    /// Get a single constraint by ID
    async fn get_constraint(&self, constraint_id: Uuid) -> Result<Option<ConstraintNode>>;

    /// Update a constraint
    async fn update_constraint(
        &self,
        constraint_id: Uuid,
        description: Option<String>,
        constraint_type: Option<ConstraintType>,
        enforced_by: Option<String>,
    ) -> Result<()>;

    /// Delete a constraint
    async fn delete_constraint(&self, constraint_id: Uuid) -> Result<()>;
}

// ============================================================================
// Decision domain
// ============================================================================

/// The decision domain: architectural decisions and their links to the graph.
#[async_trait]
pub trait DecisionStore: Send + Sync {
    // ========================================================================
    // Decision operations
    // ========================================================================

    /// Record a decision
    async fn create_decision(&self, task_id: Uuid, decision: &DecisionNode) -> Result<()>;

    /// Record a decision attached to NO task (infrastructure choice made outside
    /// any plan). The task-bound path keeps its integrity check: a decision
    /// naming a task that does not exist is still rejected (bug 3693617b).
    ///
    /// With a `project_id`, the decision is attached to that project directly
    /// (`(Project)-[:HAS_DECISION]->(Decision)`), so every project-scoped read of
    /// decisions finds it. A project that does not exist is an error (`not found`):
    /// nothing is created.
    async fn create_decision_global(
        &self,
        decision: &DecisionNode,
        project_id: Option<Uuid>,
    ) -> Result<()>;

    /// Get a single decision by ID
    async fn get_decision(&self, decision_id: Uuid) -> Result<Option<DecisionNode>>;

    /// Get the project ID for a decision (traverses Decision←Task←Plan←Project).
    async fn get_decision_project_id(&self, decision_id: Uuid) -> Result<Option<String>>;

    /// Project of each decision in one batched lookup (same traversal as
    /// `get_decision_project_id`). Decisions whose project is not verifiable
    /// (plan without project, unknown id) are absent from the map.
    async fn get_decision_project_ids(
        &self,
        decision_ids: &[Uuid],
    ) -> Result<std::collections::HashMap<Uuid, Uuid>>;

    /// Update a decision
    async fn update_decision(
        &self,
        decision_id: Uuid,
        description: Option<String>,
        rationale: Option<String>,
        chosen_option: Option<String>,
        status: Option<DecisionStatus>,
    ) -> Result<()>;

    /// Delete a decision
    async fn delete_decision(&self, decision_id: Uuid) -> Result<()>;

    /// Get decisions related to an entity (via AFFECTS or task linkage)
    async fn get_decisions_for_entity(
        &self,
        entity_type: &str,
        entity_id: &str,
        limit: u32,
    ) -> Result<Vec<DecisionNode>>;

    /// Store a vector embedding on a Decision node
    async fn set_decision_embedding(
        &self,
        decision_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> Result<()>;

    /// Retrieve the stored vector embedding for a Decision node
    async fn get_decision_embedding(&self, decision_id: Uuid) -> Result<Option<Vec<f32>>>;

    /// Every decision of the base, once, the latest first.
    async fn list_every_decision(&self) -> Result<Vec<DecisionNode>>;

    /// Get all Decision IDs that have no embedding yet (for backfill)
    async fn get_decisions_without_embedding(&self) -> Result<Vec<(Uuid, String, String)>>;

    /// Semantic search over Decision embeddings using Neo4j vector index.
    /// When `project_id` is provided, filters results to that project (post-query).
    async fn search_decisions_by_vector(
        &self,
        query_embedding: &[f32],
        limit: usize,
        project_id: Option<&str>,
    ) -> Result<Vec<(DecisionNode, f64)>>;

    /// Get decisions that AFFECT a given entity (reverse AFFECTS lookup)
    async fn get_decisions_affecting(
        &self,
        entity_type: &str,
        entity_id: &str,
        status_filter: Option<&str>,
    ) -> Result<Vec<DecisionNode>>;

    /// Create an AFFECTS relation from a Decision to any entity in the graph
    async fn add_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        impact_description: Option<&str>,
    ) -> Result<()>;

    /// Remove an AFFECTS relation from a Decision to an entity
    async fn remove_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<()>;

    /// List all entities affected by a Decision
    async fn list_decision_affects(&self, decision_id: Uuid) -> Result<Vec<AffectsRelation>>;

    /// Mark a decision as superseded by a newer decision
    async fn supersede_decision(&self, new_decision_id: Uuid, old_decision_id: Uuid) -> Result<()>;

    /// One entry per decision, the latest first, optionally filtered by task and by
    /// date (both ends included)
    async fn get_decision_timeline(
        &self,
        task_id: Option<Uuid>,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Vec<DecisionTimelineEntry>>;

    /// List decisions having a given status, across all projects by default,
    /// newest first. `project_id` wins over `workspace_slug`. Returns (page, total).
    async fn list_decisions_by_status(
        &self,
        status: DecisionStatus,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<DecisionListItem>, usize)>;
}

// ============================================================================
// Commit domain
// ============================================================================

/// The commit domain: commits, what they touched and what changed together.
#[async_trait]
pub trait CommitStore: Send + Sync {
    // ========================================================================
    // Dependency analysis
    // ========================================================================

    /// Find all files that depend on a given file (IMPORTS-only traversal).
    /// When project_id is provided, only return dependents from the same project.
    async fn find_dependent_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<String>>;

    /// Find all files impacted by a change to a given file.
    /// Combines IMPORTS traversal (file→file) and CALLS traversal
    /// (functions in target ← called by functions in other files).
    /// When project_id is provided, only return files from the same project.
    async fn find_impacted_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> Result<Vec<String>>;

    // ========================================================================
    // Task-file linking
    // ========================================================================

    /// Link a task to files it modifies
    async fn link_task_to_files(&self, task_id: Uuid, file_paths: &[String]) -> Result<()>;

    // ========================================================================
    // Commit operations
    // ========================================================================

    /// Create a commit node
    async fn create_commit(&self, commit: &CommitNode) -> Result<()>;

    /// Get a commit by hash
    async fn get_commit(&self, hash: &str) -> Result<Option<CommitNode>>;

    /// Link a commit to a task (RESOLVED_BY relationship)
    async fn link_commit_to_task(&self, commit_hash: &str, task_id: Uuid) -> Result<()>;

    /// Link a commit to a task, recording WHERE the claim comes from — `merged`,
    /// `git_window` or `declared`.
    ///
    /// A store that does not model provenance drops it and writes the plain link, which
    /// keeps every implementation usable. The Neo4j store keeps it, and the reward only
    /// counts `merged` and `git_window`: an agent that declares its own link is not
    /// evidence of delivery (RM-2, RM-4, decision `c23f494b`).
    async fn link_commit_to_task_from(
        &self,
        commit_hash: &str,
        task_id: Uuid,
        source: &str,
    ) -> Result<()> {
        let _ = source;
        self.link_commit_to_task(commit_hash, task_id).await
    }

    /// Link a commit to a plan (RESULTED_IN relationship)
    async fn link_commit_to_plan(&self, commit_hash: &str, plan_id: Uuid) -> Result<()>;

    /// Get commits for a task
    async fn get_task_commits(&self, task_id: Uuid) -> Result<Vec<CommitNode>>;

    /// Get commits for a plan
    async fn get_plan_commits(&self, plan_id: Uuid) -> Result<Vec<CommitNode>>;

    /// Delete a commit
    async fn delete_commit(&self, hash: &str) -> Result<()>;

    // ========================================================================
    // TOUCHES operations (Commit → File)
    // ========================================================================

    /// Create TOUCHES relations between a Commit and its changed Files (batch UNWIND).
    /// Files that don't exist as nodes are silently skipped.
    async fn create_commit_touches(
        &self,
        commit_hash: &str,
        files: &[FileChangedInfo],
    ) -> Result<()>;

    /// Get all files touched by a commit
    async fn get_commit_files(&self, commit_hash: &str) -> Result<Vec<CommitFileInfo>>;

    /// Get the commit history for a specific file
    async fn get_file_history(
        &self,
        file_path: &str,
        limit: Option<i64>,
    ) -> Result<Vec<FileHistoryEntry>>;

    /// Ping freshness on all Notes LINKED_TO the given file paths.
    /// Returns the number of distinct notes pinged.
    async fn ping_freshness_for_files(&self, file_paths: &[String]) -> Result<usize>;

    // ========================================================================
    // CO_CHANGED operations (File ↔ File)
    // ========================================================================

    /// Compute CO_CHANGED relations from TOUCHES history (incremental).
    /// Returns the number of relations created/updated.
    async fn compute_co_changed(
        &self,
        project_id: Uuid,
        since: Option<chrono::DateTime<chrono::Utc>>,
        min_count: i64,
        max_relations: i64,
    ) -> Result<i64>;

    /// Update project last_co_change_computed_at timestamp
    async fn update_project_co_change_timestamp(&self, id: Uuid) -> Result<()>;

    /// Get the co-change graph for a project
    async fn get_co_change_graph(
        &self,
        project_id: Uuid,
        min_count: i64,
        limit: i64,
    ) -> Result<Vec<CoChangePair>>;

    /// Get files that co-change with a given file
    async fn get_file_co_changers(
        &self,
        file_path: &str,
        min_count: i64,
        limit: i64,
    ) -> Result<Vec<CoChanger>>;

    /// Compute CO_CHANGED_TRANSITIVE relations via BFS on the CO_CHANGED graph.
    ///
    /// # References
    /// - Rolfsnes et al. (2018) — "Detecting Evolutionary Coupling Using Transitive Association Rules"
    async fn compute_co_changed_transitive(
        &self,
        project_id: Uuid,
        max_depth: i64,
        min_score: f64,
    ) -> Result<i64>;

    /// Get files that are transitively co-changed with a given file.
    ///
    /// # References
    /// - Rolfsnes et al. (2018) — "Detecting Evolutionary Coupling Using Transitive Association Rules"
    async fn get_file_transitive_co_changers(
        &self,
        file_path: &str,
        min_score: f64,
        limit: i64,
    ) -> Result<Vec<TransitiveCoChanger>>;
}

// ============================================================================
// Release domain
// ============================================================================

/// The release domain: releases, environments and their deployments.
#[async_trait]
pub trait ReleaseStore: Send + Sync {
    // ========================================================================
    // Release operations
    // ========================================================================

    /// Create a release
    async fn create_release(&self, release: &ReleaseNode) -> Result<()>;

    /// Get a release by ID
    async fn get_release(&self, id: Uuid) -> Result<Option<ReleaseNode>>;

    /// List releases for a project
    async fn list_project_releases(&self, project_id: Uuid) -> Result<Vec<ReleaseNode>>;

    /// Update a release
    async fn update_release(
        &self,
        id: Uuid,
        status: Option<ReleaseStatus>,
        target_date: DateChange,
        released_at: DateChange,
        title: Option<String>,
        description: Option<String>,
    ) -> Result<()>;

    /// Add a task to a release
    async fn add_task_to_release(&self, release_id: Uuid, task_id: Uuid) -> Result<()>;

    /// Add a commit to a release
    async fn add_commit_to_release(&self, release_id: Uuid, commit_hash: &str) -> Result<()>;

    /// Remove a commit from a release
    async fn remove_commit_from_release(&self, release_id: Uuid, commit_hash: &str) -> Result<()>;

    /// Get release details with tasks and commits
    async fn get_release_details(
        &self,
        release_id: Uuid,
    ) -> Result<Option<(ReleaseNode, Vec<TaskNode>, Vec<CommitNode>)>>;

    /// Delete a release
    async fn delete_release(&self, release_id: Uuid) -> Result<()>;

    // ========================================================================
    // Environment & deployment operations
    // ========================================================================

    /// Create an environment. Errors when the project does not exist or when the
    /// name is already used by another environment of the project.
    async fn create_environment(&self, env: &EnvironmentNode) -> Result<()>;

    /// Get an environment by ID
    async fn get_environment(&self, id: Uuid) -> Result<Option<EnvironmentNode>>;

    /// List the environments of a project (oldest first)
    async fn list_project_environments(&self, project_id: Uuid) -> Result<Vec<EnvironmentNode>>;

    /// Update an environment (empty string clears url/description/config)
    async fn update_environment(
        &self,
        id: Uuid,
        name: Option<String>,
        kind: Option<EnvironmentKind>,
        url: Option<String>,
        description: Option<String>,
        config: Option<String>,
    ) -> Result<()>;

    /// Delete an environment and its deployments
    async fn delete_environment(&self, id: Uuid) -> Result<()>;

    /// Record a deployment (linked to the Commit node with the same sha, if any)
    async fn create_deployment(&self, deployment: &DeploymentNode) -> Result<()>;

    /// Get a deployment by ID
    async fn get_deployment(&self, id: Uuid) -> Result<Option<DeploymentNode>>;

    /// List deployments of an environment, newest first, with the total count
    async fn list_environment_deployments(
        &self,
        environment_id: Uuid,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<DeploymentNode>, usize)>;

    /// Update a deployment (status, finished_at, notes)
    async fn update_deployment(
        &self,
        id: Uuid,
        status: Option<DeploymentStatus>,
        finished_at: Option<chrono::DateTime<chrono::Utc>>,
        notes: Option<String>,
    ) -> Result<()>;

    /// Deployment matrix of a project: every environment with its latest
    /// deployment and the statuses of its last 5 deployments (newest first)
    async fn get_deployment_matrix(&self, project_id: Uuid) -> Result<Vec<DeploymentMatrixEntry>>;

    // ========================================================================
    // Milestone operations
    // ========================================================================

    /// Create a milestone
    async fn create_milestone(&self, milestone: &MilestoneNode) -> Result<()>;

    /// Get a milestone by ID
    async fn get_milestone(&self, id: Uuid) -> Result<Option<MilestoneNode>>;

    /// List milestones for a project
    async fn list_project_milestones(&self, project_id: Uuid) -> Result<Vec<MilestoneNode>>;

    /// Update a milestone
    async fn update_milestone(
        &self,
        id: Uuid,
        status: Option<MilestoneStatus>,
        target_date: DateChange,
        closed_at: DateChange,
        title: Option<String>,
        description: Option<String>,
    ) -> Result<()>;

    /// Add a task to a milestone
    async fn add_task_to_milestone(&self, milestone_id: Uuid, task_id: Uuid) -> Result<()>;

    /// Link a plan to a project milestone
    async fn link_plan_to_milestone(&self, plan_id: Uuid, milestone_id: Uuid) -> Result<()>;

    /// Unlink a plan from a project milestone
    async fn unlink_plan_from_milestone(&self, plan_id: Uuid, milestone_id: Uuid) -> Result<()>;

    /// The plans that are linked to a milestone, whether they have tasks or not: the latest first, then by id
    async fn list_plans_of_milestone(&self, milestone: MilestoneRef) -> Result<Vec<PlanNode>>;

    /// The milestones that a plan targets, or where a task was put by itself: those of a project first, then by id. A task
    /// that is in one by its plan is not told to be there.
    async fn list_milestones_of(&self, of: WorksToward) -> Result<Vec<MilestoneRef>>;

    /// Get milestone details with tasks
    async fn get_milestone_details(
        &self,
        milestone_id: Uuid,
    ) -> Result<Option<(MilestoneNode, Vec<TaskNode>)>>;

    /// Get milestone progress (total, completed, in_progress, pending)
    async fn get_milestone_progress(&self, milestone_id: Uuid) -> Result<(u32, u32, u32, u32)>;

    /// Get tasks linked to a project milestone (with plan info)
    async fn get_milestone_tasks_with_plans(&self, milestone_id: Uuid)
        -> Result<Vec<TaskWithPlan>>;

    /// Get all steps for all tasks linked to a project milestone (batch)
    async fn get_milestone_steps_batch(
        &self,
        milestone_id: Uuid,
    ) -> Result<std::collections::HashMap<Uuid, Vec<StepNode>>>;

    /// Delete a milestone
    async fn delete_milestone(&self, milestone_id: Uuid) -> Result<()>;

    /// Get tasks for a milestone
    async fn get_milestone_tasks(&self, milestone_id: Uuid) -> Result<Vec<TaskNode>>;

    /// Get tasks for a release
    async fn get_release_tasks(&self, release_id: Uuid) -> Result<Vec<TaskNode>>;

    // ========================================================================
    // Project stats
    // ========================================================================

    /// Get project progress stats (total, completed, in_progress, pending)
    async fn get_project_progress(&self, project_id: Uuid) -> Result<(u32, u32, u32, u32)>;

    /// The task dependencies with both ends in the project, inside a plan or between two of
    /// them: `(task, the task it depends on)`, each one once, by id.
    async fn get_project_task_dependencies(&self, project_id: Uuid) -> Result<Vec<(Uuid, Uuid)>>;

    /// Get all tasks for a project (across all plans)
    async fn get_project_tasks(&self, project_id: Uuid) -> Result<Vec<TaskNode>>;

    // ========================================================================
    // Filtered list operations with pagination
    // ========================================================================

    /// List plans with filters and pagination
    ///
    /// Returns (plans, total_count)
    #[allow(clippy::too_many_arguments)]
    async fn list_plans_filtered(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        statuses: Option<Vec<String>>,
        priority_min: Option<i32>,
        priority_max: Option<i32>,
        search: Option<&str>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<PlanNode>, usize)>;

    /// List all tasks across all plans with filters and pagination
    ///
    /// Returns (tasks_with_plan_info, total_count)
    #[allow(clippy::too_many_arguments)]
    async fn list_all_tasks_filtered(
        &self,
        plan_id: Option<Uuid>,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        statuses: Option<Vec<String>>,
        priority_min: Option<i32>,
        priority_max: Option<i32>,
        tags: Option<Vec<String>>,
        assigned_to: Option<&str>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<TaskWithPlan>, usize)>;

    /// List project releases with filters and pagination
    async fn list_releases_filtered(
        &self,
        project_id: Uuid,
        statuses: Option<Vec<String>>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<ReleaseNode>, usize)>;

    /// List project milestones with filters and pagination
    async fn list_milestones_filtered(
        &self,
        project_id: Uuid,
        statuses: Option<Vec<String>>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<MilestoneNode>, usize)>;

    /// A page of the projects. The words that are searched are in the name, the slug or the
    /// description of a project, whatever the case.
    async fn list_projects_filtered(
        &self,
        search: Option<&str>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<ProjectNode>, usize)>;
}

// ============================================================================
// Note domain
// ============================================================================

/// The note domain: documents, knowledge notes and what links them.
#[async_trait]
pub trait NoteStore: Send + Sync {
    // ========================================================================
    // Document operations
    // ========================================================================

    /// Create a document and all of its chunks (batched, one UNWIND per 10K).
    async fn create_document(&self, document: &Document, chunks: &[DocumentChunk]) -> Result<()>;

    /// Write an epistemic [`Source`] (idempotent on its id).
    async fn create_epistemic_source(&self, source: &Source) -> Result<()>;

    /// Write an [`Ingestion`]. Fails when its source is absent.
    async fn create_ingestion(&self, ingestion: &Ingestion) -> Result<()>;

    /// Write an epistemic [`Observation`]. Fails when its source or ingestion is absent.
    async fn create_observation(&self, observation: &Observation) -> Result<()>;

    /// Write a [`Deduction`]. Fails, writing nothing, when a premise is absent.
    ///
    /// Provenance: when `deduction.produced_by` names a chat session, the
    /// deduction is linked `(:Deduction)-[:PRODUCED_BY]->(:ChatSession)`; an
    /// absent session refuses the write, writing nothing. A replay naming
    /// another session replaces the edge (one producer per deduction). `None`
    /// writes no edge: a deduction without provenance stays valid.
    async fn create_deduction(&self, deduction: &Deduction) -> Result<()>;

    /// Withdraw or restore a node's support; returns the deductions resting on it.
    async fn set_retracted(&self, id: Uuid, retracted: bool, cause: &str) -> Result<Vec<Uuid>>;

    /// Open or resolve a contradiction; returns the deductions resting on either side.
    async fn set_contradiction(
        &self,
        a: Uuid,
        b: Uuid,
        open: bool,
        cause: &str,
    ) -> Result<Vec<Uuid>>;

    /// Whether a node can currently be relied on, derived from its whole support.
    async fn epistemic_standing(&self, id: Uuid) -> Result<Standing>;

    /// Every recorded change to a node, oldest first.
    async fn revision_journal(&self, id: Uuid) -> Result<Vec<RevisionRecord>>;

    // ========================================================================
    // Consultations (RFC 2026-12 « agents d'espace », §3.4)
    // ========================================================================

    /// Write a [`ConsultRun`] with `(:ConsultRun)-[:MOTIVATED_BY]->(:ChatSession)`
    /// (its `motivated_by`) and `(:ConsultRun)-[:CONSULTED]->(:Persona | :Project
    /// | :Workspace)` (its `scope`).
    ///
    /// Fails, writing nothing, when the parent session or the consulted node is
    /// absent, or when a spend is not a finite number. Idempotent on the id: a second call with the same id writes
    /// nothing over the existing run (a retry converges, a replay never resets
    /// a finished run).
    async fn create_consult_run(&self, run: &ConsultRun) -> Result<()>;

    /// Apply `update` to a run and return the run as stored afterwards.
    ///
    /// - `activated_tree` links `(:ConsultRun)-[:ACTIVATED]->(:PersistedReasoningTree)`;
    ///   the tree must already be persisted.
    /// - `add_voices` links `(:ConsultRun)-[:VOICED_BY]->(:ChatSession)`, one per
    ///   voice; each session must exist. Existing voices are kept.
    /// - Moving to a final status (`completed`, `refused`, `failed`) stamps
    ///   `completed_at` (RFC 3339 UTC, from the caller's clock like `created_at`).
    ///
    /// The final-status guard holds under concurrency: the run's write lock is
    /// taken before its status is read.
    ///
    /// Fails, writing nothing, when the run is unknown, when it already has a
    /// final status (a final status is never left), when a tree or voice
    /// session is absent, or when a spend is not a finite number.
    async fn update_consult_run(&self, id: Uuid, update: &ConsultRunUpdate) -> Result<ConsultRun>;

    /// Read a run back with everything it wrote, from its edges: parent
    /// session, consulted node, activated tree, voices (an edge goes with the
    /// node it reaches: a deleted session is no longer read back), and the deductions
    /// `PRODUCED_BY` one of its voices with the graph nodes they cite (through
    /// observations whose source is a [`crate::epistemic::SourceKind::GraphNode`]).
    /// `None` when the run is unknown. Lists are sorted by id.
    async fn get_consult_trace(&self, id: Uuid) -> Result<Option<ConsultTrace>>;

    /// The notes and decisions inside `scope`, the allowed set of a scoped activation:
    ///
    /// - persona: the notes `LINKED_TO` and the decisions that `AFFECTS` a file or
    ///   a function the persona `KNOWS` (distance ≤ 1 from what it knows);
    /// - project: the project's notes (`project_id`) and decisions (through its
    ///   tasks, or attached directly);
    /// - workspace: the union of its projects' notes and decisions.
    ///
    /// `excluded_projects` (the parent session's consent) is a property of the
    /// ENTITY, not of the scope nor of the path that reached it: an entity is
    /// dropped as soon as one project it is attached to is excluded. Attached
    /// means: a note's `project_id`; every project of a decision (through each
    /// of its tasks' plans, and attached directly); and the project of every
    /// file or function the entity is linked to (`LINKED_TO` for a note,
    /// `AFFECTS` for a decision), whether or not the persona `KNOWS` it.
    /// The rule is the same in the three scopes, so one entity gets one
    /// verdict for one excluded set: a note of A also linked to a file of an
    /// excluded B is out of A's persona scope, of A's project scope and of
    /// the workspace (decided on 22/12/2026, see PR #1465). A note attached
    /// to no project at all (no `project_id`, linked to files of no project)
    /// stays in scope: nothing excludes it. A workspace drops the excluded
    /// projects entirely. An unknown scope yields an empty set. Both lists
    /// are sorted by id.
    async fn scope_entities(
        &self,
        scope: &ConsultScope,
        excluded_projects: &[Uuid],
    ) -> Result<ScopeEntities>;

    /// The personas behind some notes and decisions: from each entity to the
    /// files and functions it is `LINKED_TO` (note) or `AFFECTS` (decision),
    /// then to the personas that `KNOWS` them. Each persona is ranked by the
    /// sum of the `KNOWS` weights over every path, highest first (ties by id).
    /// Unknown ids are ignored; an id given twice counts once.
    async fn personas_for_entities(&self, ids: &[Uuid]) -> Result<Vec<(Uuid, f64)>>;

    /// Fold one consultation outcome into a persona: `activation_count` + 1,
    /// `energy` and `success_rate` moved by
    /// [`crate::epistemic::model::persona_after_outcome`], both kept in `[0, 1]`,
    /// `last_activated` stamped. Returns the new `(energy, success_rate)`.
    /// Fails when the persona is unknown.
    async fn record_persona_outcome(
        &self,
        persona_id: Uuid,
        outcome: ConsultOutcome,
    ) -> Result<(f64, f64)>;

    /// Get a document by ID
    async fn get_document(&self, id: Uuid) -> Result<Option<Document>>;

    /// Find an already-ingested document by content hash, optionally scoped to
    /// a project. Used to reuse an ingestion instead of paying for it twice.
    async fn find_document_by_sha256(
        &self,
        sha256: &str,
        project_id: Option<Uuid>,
    ) -> Result<Option<Document>>;

    /// List the documents of a project, most recent first
    async fn list_project_documents(&self, project_id: Uuid) -> Result<Vec<Document>>;

    /// Get the chunks of a document, ordered by `ordinal`
    async fn get_document_chunks(&self, document_id: Uuid) -> Result<Vec<DocumentChunk>>;

    /// Write (or rewrite) the chunks of a document. Returns the number written.
    async fn upsert_document_chunks(
        &self,
        document_id: Uuid,
        chunks: &[DocumentChunk],
    ) -> Result<usize>;

    /// Store embeddings on chunks, in bulk. Returns the number written.
    async fn set_document_chunk_embeddings(
        &self,
        embeddings: &[(Uuid, Vec<f32>)],
        model: &str,
    ) -> Result<usize>;

    /// Search chunks by vector similarity (same mechanism as `vector_search_notes`)
    async fn vector_search_document_chunks(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        min_similarity: Option<f64>,
    ) -> Result<Vec<DocumentChunkHit>>;

    /// Delete a document and, in cascade, every chunk hanging off it
    async fn delete_document(&self, id: Uuid) -> Result<bool>;

    /// Link a document to any knowledge entity via `LINKED_TO` — the same
    /// relation `link_note_to_entity` writes, so documents live *in* the
    /// knowledge graph rather than beside it. `false` when one of them is not there: nothing is linked.
    async fn link_document_to_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<bool>;

    /// Remove the `LINKED_TO` edge between a document and an entity
    async fn unlink_document_from_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<()>;

    /// Documents attached to an entity, whichever side wrote the edge
    async fn get_documents_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<Vec<Document>>;

    /// Link a note to a document: `(:Note)-[:LINKED_TO]->(:Document)`
    async fn link_note_to_document(&self, note_id: Uuid, document_id: Uuid) -> Result<()>;

    // ========================================================================
    // Knowledge Note operations
    // ========================================================================

    /// Create a new note
    async fn create_note(&self, note: &Note) -> Result<()>;

    /// Get a note by ID
    async fn get_note(&self, id: Uuid) -> Result<Option<Note>>;

    /// Update a note
    async fn update_note(
        &self,
        id: Uuid,
        content: Option<String>,
        importance: Option<NoteImportance>,
        status: Option<NoteStatus>,
        tags: Option<Vec<String>>,
        staleness_score: Option<f64>,
    ) -> Result<Option<Note>>;

    /// Delete a note
    /// Re-scope a note: `None` makes it global, `Some(pid)` gives it that project.
    ///
    /// A note's project is stored TWICE — the `project_id` property, which every
    /// read filters on, and the `(p)-[:HAS_NOTE]->(n)` edge, which
    /// `project.delete` follows to archive "its" notes. Writing only one of them
    /// leaves a note that looks attached but that the old project reclaims on
    /// deletion, silently. Both move here, in one statement.
    async fn rescope_note(&self, note_id: Uuid, project_id: Option<Uuid>) -> Result<()>;

    async fn delete_note(&self, id: Uuid) -> Result<bool>;

    /// List notes with filters and pagination
    async fn list_notes(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        filters: &NoteFilters,
    ) -> Result<(Vec<Note>, usize)>;

    /// The page, its total and an optional opaque revision of the entire ordered
    /// result, independent of limit and offset. Compare revisions for equality
    /// only. A store that cannot witness a snapshot must return None.
    async fn list_notes_snapshot(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        filters: &NoteFilters,
    ) -> Result<(Vec<Note>, usize, Option<String>)> {
        let (notes, total) = self.list_notes(project_id, workspace_slug, filters).await?;
        Ok((notes, total, None))
    }

    /// Link a note to an entity (File, Function, Task, etc.), once however many times it is asked, and say
    /// whether it is linked: `false` when the note or the entity is not there.
    async fn link_note_to_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
        signature_hash: Option<&str>,
        body_hash: Option<&str>,
    ) -> Result<bool>;

    /// Propagate LINKED_TO relationships via structural code relations (IMPORTS, CALLS, CO_CHANGED).
    /// Returns the number of propagated links created.
    async fn propagate_structural_links(&self, project_id: Uuid) -> Result<usize>;

    /// Propagate LINKED_TO via high-level entities (FeatureGraph, Skill, Protocol).
    /// Returns the number of propagated links created.
    async fn propagate_high_level_links(&self, project_id: Uuid) -> Result<usize>;

    /// Propagate a single note linked to a FeatureGraph to its member files (event-driven).
    async fn propagate_note_via_feature_graph(
        &self,
        note_id: Uuid,
        feature_graph_id: &str,
    ) -> Result<usize>;

    /// Propagate a single note linked to a Skill to files of member notes (event-driven).
    async fn propagate_note_via_skill(&self, note_id: Uuid, skill_id: &str) -> Result<usize>;

    /// Propagate a single note linked to a Protocol via Skill to files (event-driven).
    async fn propagate_note_via_protocol(&self, note_id: Uuid, protocol_id: &str) -> Result<usize>;

    /// Propagate LINKED_TO relationships via semantic similarity (embeddings).
    /// For each File with an embedding, queries the note HNSW index for top-K
    /// nearest notes and creates links above `min_similarity` threshold.
    /// Returns the number of semantic links created.
    async fn propagate_semantic_links(
        &self,
        project_id: Uuid,
        min_similarity: f64,
    ) -> Result<usize>;

    /// Semantically anchor a single note to its most similar project files
    /// (creation-time fallback for notes with no file paths in their content).
    /// Returns the number of LINKED_TO relations created.
    async fn semantic_anchor_note(
        &self,
        note_id: Uuid,
        project_id: Uuid,
        min_similarity: f64,
    ) -> Result<usize>;

    /// Final-pass drainer: link every still-orphan note of a project to its
    /// Project node via LINKED_TO. Returns the number of fallback links created.
    async fn anchor_orphan_notes_to_project(&self, project_id: Uuid) -> Result<usize>;

    /// Unlink a note from an entity
    async fn unlink_note_from_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<()>;

    /// Get all notes attached to an entity
    async fn get_notes_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> Result<Vec<Note>>;

    /// Get propagated notes for an entity (traversing the graph).
    ///
    /// `relation_types` controls which graph relations to traverse.
    /// - `None` → default (CONTAINS|IMPORTS|CALLS) — backward compatible
    /// - `Some(&["CO_CHANGED", "IMPLEMENTS_TRAIT", ...])` → custom traversal
    /// Only whitelisted relation types are accepted (see `ALLOWED_PROPAGATION_RELATIONS`).
    #[allow(clippy::too_many_arguments)]
    async fn get_propagated_notes(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
        max_depth: u32,
        min_score: f64,
        relation_types: Option<&[String]>,
        source_project_id: Option<Uuid>,
        force_cross_project: bool,
    ) -> Result<Vec<PropagatedNote>>;

    /// Get workspace-level notes for a project (propagated from parent workspace)
    async fn get_workspace_notes_for_project(
        &self,
        project_id: Uuid,
        propagation_factor: f64,
    ) -> Result<Vec<PropagatedNote>>;

    /// Mark a note as superseded by another
    async fn supersede_note(&self, old_note_id: Uuid, new_note_id: Uuid) -> Result<()>;

    /// Confirm a note is still valid
    async fn confirm_note(&self, note_id: Uuid, confirmed_by: &str) -> Result<Option<Note>>;

    /// Get notes that need review (stale or needs_review status)
    async fn get_notes_needing_review(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
    ) -> Result<Vec<Note>>;

    /// Update staleness scores for all active notes
    async fn update_staleness_scores(&self) -> Result<usize>;

    /// Get anchors for a note
    async fn get_note_anchors(&self, note_id: Uuid) -> Result<Vec<NoteAnchor>>;

    /// Store a vector embedding on a Note node.
    ///
    /// Uses `db.create.setNodeVectorProperty` to ensure the correct type
    /// for the HNSW vector index. Also stores the model name for traceability.
    ///
    /// This is a separate method from `create_note`/`update_note` to:
    /// - Keep the CRUD API backward compatible (no signature changes)
    /// - Allow the NoteManager to call it after creation (T1.4)
    /// - Support the backfill use case (T1.5)
    async fn set_note_embedding(&self, note_id: Uuid, embedding: &[f32], model: &str)
        -> Result<()>;

    /// Retrieve the stored embedding vector for a note.
    ///
    /// Returns `None` if the note has no embedding yet.
    /// Used by the synapse backfill to get the vector and feed it
    /// into `vector_search_notes` for finding nearest neighbours.
    async fn get_note_embedding(&self, note_id: Uuid) -> Result<Option<Vec<f32>>>;

    /// Search notes by vector similarity using the HNSW index.
    ///
    /// Returns notes ordered by descending cosine similarity score,
    /// filtered by optional project_id or workspace_slug for data isolation.
    /// Only returns notes with status 'active' or 'needs_review'.
    ///
    /// Filtering priority: `project_id` > `workspace_slug` > global (no filter).
    async fn vector_search_notes(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        min_similarity: Option<f64>,
    ) -> Result<Vec<(Note, f64)>>;

    /// List notes that don't have an embedding yet.
    ///
    /// Used by the backfill process (T1.5) to find notes that need embedding.
    /// Returns (notes, total_count) where total_count is the total number of
    /// notes without embeddings. Results are ordered by created_at ASC.
    async fn list_notes_without_embedding(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Note>, usize)>;
}

// ============================================================================
// Analytics and neural domain
// ============================================================================

/// The analytics domain: embeddings, synapses, energy and the visualisation
/// batches built on top of them.
#[async_trait]
pub trait AnalyticsStore: Send + Sync {
    // ========================================================================
    // Code embedding operations (File & Function vector search)
    // ========================================================================

    /// Store a vector embedding on a File node.
    /// Uses `db.create.setNodeVectorProperty` to ensure the correct type
    /// for the HNSW vector index.
    async fn set_file_embedding(
        &self,
        file_path: &str,
        embedding: &[f32],
        model: &str,
    ) -> Result<()>;

    /// Store a vector embedding on a Function node.
    /// Identifies the function by name + file_path for uniqueness.
    async fn set_function_embedding(
        &self,
        function_name: &str,
        file_path: &str,
        embedding: &[f32],
        model: &str,
    ) -> Result<()>;

    /// The vectors of a file and of its functions, each by its name: in one write where the store can.
    /// What fails keeps nothing from the others, and the first failure is returned.
    async fn set_code_embeddings(
        &self,
        file_path: &str,
        file: &[f32],
        functions: &[(String, Vec<f32>)],
        model: &str,
    ) -> Result<()> {
        let mut done = self.set_file_embedding(file_path, file, model).await;
        for (name, embedding) in functions {
            let given = self
                .set_function_embedding(name, file_path, embedding, model)
                .await;
            done = done.and(given);
        }
        done
    }

    /// Search files by vector similarity using the HNSW index.
    /// Returns file paths with cosine similarity scores, ordered descending.
    /// Optionally filtered by project_id.
    async fn vector_search_files(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, f64)>>;

    /// Search functions by vector similarity using the HNSW index.
    /// Returns (function_name, file_path, score) tuples, ordered by score descending.
    /// Optionally filtered by project_id.
    async fn vector_search_functions(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
    ) -> Result<Vec<(String, String, f64)>>;

    // ========================================================================
    // Synapse operations (Phase 2 — Neural Network)
    // ========================================================================

    /// Create bidirectional SYNAPSE relationships between a note and its neighbors.
    ///
    /// Each neighbor is a tuple (neighbor_note_id, weight) where weight is the
    /// cosine similarity score (0.0 - 1.0). Uses MERGE for idempotence — calling
    /// this twice with the same data does not create duplicate relationships.
    ///
    /// Creates edges in both directions: (source)-[:SYNAPSE]->(neighbor)
    /// AND (neighbor)-[:SYNAPSE]->(source) with the same weight.
    async fn create_synapses(&self, note_id: Uuid, neighbors: &[(Uuid, f64)]) -> Result<usize>;

    /// Get all SYNAPSE relationships for a note.
    ///
    /// Returns a list of (neighbor_note_id, weight) tuples sorted by weight
    /// descending. Includes synapses in both directions (outgoing + incoming).
    async fn get_synapses(&self, note_id: Uuid) -> Result<Vec<(Uuid, f64)>>;

    /// Delete all SYNAPSE relationships for a note (both directions).
    ///
    /// Called when a note is deleted or when its content changes (before
    /// re-creating synapses with the updated embedding). Returns the number
    /// of deleted relationships.
    async fn delete_synapses(&self, note_id: Uuid) -> Result<usize>;

    // ========================================================================
    // Graph visualization batch queries (Intelligence Visualization)
    // ========================================================================

    /// What the notes of a project are linked to (`LINKED_TO`): `(note id, kind, id)`, the kind as an
    /// `EntityType` says it, and a file under its path. The knowledge layer of the graph.
    async fn get_project_note_entity_links(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(String, String, String)>>;

    /// Get all SYNAPSE edges between notes in a project.
    /// Returns Vec<(source_note_id, target_note_id, weight)>.
    /// Deduplicates bidirectional synapses (only returns one direction).
    /// Used by the graph visualization endpoint to build the Neural layer.
    async fn get_project_note_synapses(
        &self,
        project_id: Uuid,
        min_weight: f64,
    ) -> Result<Vec<(String, String, f64)>>;

    /// Get all decisions scoped to a project (via Plan→Task→Decision chain).
    /// Returns decisions with their AFFECTS relations.
    /// Used by the graph visualization endpoint to build the Knowledge layer.
    async fn get_project_decisions_for_graph(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(DecisionNode, Vec<AffectsRelation>)>>;

    // ========================================================================
    // Energy operations (Phase 2 — Neural Network)
    // ========================================================================

    /// Apply exponential energy decay to all active notes.
    ///
    /// For each note, computes: `energy = energy × exp(-days_idle / half_life)`
    /// where `days_idle = (now - last_activated).days()`.
    ///
    /// This formula is **temporally idempotent**: calling it once after 30 days
    /// gives the same result as calling it 30 times daily, because each call
    /// recomputes from `last_activated` (absolute reference) rather than
    /// multiplying a running value.
    ///
    /// Notes that decay below 0.05 are floored to 0.0 ("dead neuron").
    /// Returns the number of notes updated.
    async fn update_energy_scores(&self, half_life_days: f64) -> Result<usize>;

    /// Boost a note's energy by a given amount (capped at 1.0) and set
    /// `last_activated` to now. Used when a note is retrieved, confirmed, or
    /// reinforced through spreading activation.
    async fn boost_energy(&self, note_id: Uuid, amount: f64) -> Result<()>;

    /// Track re-activation of notes: increment `reactivation_count` and set `last_reactivated`.
    /// Used to measure route quality — notes that are frequently re-activated are more valuable.
    async fn track_reactivation(&self, note_ids: &[Uuid]) -> Result<usize>;

    /// Reinforce synapses between co-activated notes (Hebbian learning).
    ///
    /// For every pair (i, j) in `note_ids`, MERGE a bidirectional SYNAPSE:
    /// - **ON CREATE**: set weight = 0.5 (new connection)
    /// - **ON MATCH**: set weight = min(weight + `boost`, 1.0)
    ///
    /// A pair creates (or revives) an edge only when both notes have fewer
    /// outgoing synapses than `DecayPolicy::max_degree`; existing edges are
    /// reinforced whatever the degree
    /// ([`crate::notes::coactivation::plan_pairs`], shared by every store).
    ///
    /// Returns the number of synapses reinforced (created + updated).
    async fn reinforce_synapses(&self, note_ids: &[Uuid], boost: f64) -> Result<usize>;

    /// One forgetting pass over every synapse of the graph.
    ///
    /// The model lives in [`crate::neurons::forgetting`]: proportional to the
    /// ELAPSED TIME (never to the number of passes), protected by the edge's
    /// own reinforcement count, and archived as `:FORGOTTEN` instead of being
    /// deleted. See [`crate::neurons::forgetting::DecayPolicy`].
    async fn decay_synapses(
        &self,
        policy: &crate::neurons::forgetting::DecayPolicy,
    ) -> Result<crate::neurons::forgetting::PassReport>;

    // ------------------------------------------------------------------
    // Synaptic layer in shadow mode (`crate::neurons::synaptic_shadow`).
    // Only the `shadow_*` properties of EXISTING `SYNAPSE` edges between two
    // notes of one project: never `weight`, never an edge created or deleted.
    // ------------------------------------------------------------------

    /// Outgoing `SYNAPSE` edges of `from` towards notes of `project_id` (both
    /// ends in the project), with `shadow_weight` (the legacy `weight` while the
    /// edge has none) and the target's metadata.
    async fn shadow_synapse_edges(
        &self,
        project_id: Uuid,
        from: &[Uuid],
    ) -> Result<Vec<crate::neurons::synaptic_shadow::ShadowEdgeRow>>;

    /// Add `delta` to the shadow weight of the existing edges (both directions)
    /// of each unordered pair, both notes in `project_id`, clamped to [0, 1].
    /// Returns the number of directed edges written.
    async fn reward_shadow_synapses(
        &self,
        project_id: Uuid,
        pairs: &[(Uuid, Uuid)],
        delta: f64,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<usize>;

    /// Proportional decay of the shadow weights of the projects in `scope`:
    /// `w · 2^(−Δt / half_life)` since the edge's last shadow decay (an edge
    /// seen for the first time starts from its legacy weight, undecayed). A
    /// dormant project's edges are frozen (their clock advances, their weight
    /// does not). Returns the number of edges visited.
    async fn decay_shadow_synapses(
        &self,
        scope: &crate::neurons::synaptic_shadow::ShadowDecayScope,
        half_life_days: f64,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Result<usize>;

    /// Persist a shadow trace; keeps the latest `keep` traces of its session.
    async fn record_synapse_shadow_trace(
        &self,
        trace: &crate::neurons::synaptic_shadow::SynapseShadowTrace,
        keep: usize,
    ) -> Result<()>;

    /// Read shadow traces.
    async fn list_synapse_shadow_traces(
        &self,
        filter: &crate::neurons::synaptic_shadow::ShadowTraceFilter,
    ) -> Result<Vec<crate::neurons::synaptic_shadow::SynapseShadowTrace>>;

    /// One shadow trace by id.
    async fn get_synapse_shadow_trace(
        &self,
        id: Uuid,
    ) -> Result<Option<crate::neurons::synaptic_shadow::SynapseShadowTrace>>;

    /// Claim the reward `key` of a trace: `true` the first time only (the lock
    /// is taken before the check, so two concurrent claims cannot both win).
    async fn claim_shadow_trace_reward(&self, trace_id: Uuid, key: &str) -> Result<bool>;

    /// Traces not yet judged on their task's closure whose session's attempt
    /// closed before `cutoff`: `Restarted` when a later attempt of the task
    /// exists, `Quiet` when the task is completed (others are left for later).
    async fn shadow_trace_closures(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
        limit: usize,
    ) -> Result<Vec<(Uuid, crate::neurons::synaptic_shadow::TaskClosure)>>;

    /// Apply knowledge scars to notes/decisions after failed reasoning feedback.
    /// Biomimicry: Elun HypersphereIdentity.Scar — penalizes nodes in search scoring.
    /// `increment` is added to existing scar_intensity, capped at 1.0.
    /// Returns the number of nodes scarred.
    async fn apply_scars(&self, node_ids: &[Uuid], increment: f64) -> Result<usize>;

    /// Reset scar_intensity to 0.0 for a given note or decision node.
    /// Returns true if the node was found and healed.
    async fn heal_scars(&self, node_id: Uuid) -> Result<bool>;

    /// Consolidate memory: evaluate all non-consolidated notes for promotion,
    /// and archive stale ephemeral notes (>48h without reactivation).
    /// Returns (promoted_count, archived_count).
    async fn consolidate_memory(&self) -> Result<(usize, usize)>;

    /// What the heuristic authors (observation detector, RFC detector) wrote,
    /// by status × type × importance. Read-only.
    async fn auto_observed_report(
        &self,
        project_id: Option<Uuid>,
    ) -> Result<Vec<serde_json::Value>>;

    /// Archive — never delete — the detector notes no person has confirmed.
    async fn archive_unconfirmed_auto_observed(&self, project_id: Option<Uuid>) -> Result<usize>;

    /// Compute homeostasis report: 5 ratios measuring knowledge graph equilibrium.
    async fn compute_homeostasis(
        &self,
        project_id: Uuid,
        custom_ranges: Option<&[(String, f64, f64)]>,
    ) -> Result<crate::neo4j::models::HomeostasisReport>;

    // ========================================================================
    // Identity Manifold — Structural drift (Biomimicry)
    // ========================================================================

    /// Compute structural drift report for all files in a project.
    /// Returns community centroids and per-file drift distances.
    async fn compute_structural_drift(
        &self,
        project_id: Uuid,
        warning_threshold: Option<f64>,
        critical_threshold: Option<f64>,
    ) -> Result<crate::neo4j::models::StructuralDriftReport>;

    // ========================================================================
    // Frustration-Catharsis (Biomimicry)
    // ========================================================================

    /// Increment a task's frustration_score by delta (clamped to [0, 1]).
    /// Returns the new frustration_score.
    async fn increment_frustration(&self, task_id: Uuid, delta: f64) -> Result<f64>;

    /// Decrement a task's frustration_score by delta (clamped to [0, 1]).
    /// Returns the new frustration_score.
    async fn decrement_frustration(&self, task_id: Uuid, delta: f64) -> Result<f64>;

    /// Get the frustration_score for a task.
    async fn get_frustration(&self, task_id: Uuid) -> Result<f64>;

    /// Get the parent task ID for a step (via HAS_STEP relationship).
    async fn get_step_parent_task_id(&self, step_id: Uuid) -> Result<Option<Uuid>>;

    /// Initialize energy for all notes that don't have it set.
    /// Sets energy = 1.0 and last_activated = coalesce(last_confirmed_at, created_at).
    /// Idempotent. Returns the number of notes initialized.
    ///
    /// `project_id`: when `Some`, only notes of that project are touched;
    /// `None` keeps the global sweep.
    async fn init_note_energy(&self, project_id: Option<Uuid>) -> Result<usize>;

    /// List notes that have an embedding but no outgoing SYNAPSE.
    /// Used for synapse backfill. Returns (notes, total_count).
    ///
    /// `project_id`: when `Some`, restricts the scan to that project's notes
    /// (via `HAS_NOTE`) — used by on-demand, bounded self-heal callers (skill
    /// detection/maintenance) so a single call cannot balloon into a full
    /// multi-tenant rebuild. `None` preserves the original global sweep
    /// behavior used by the periodic heartbeat/homeostasis/admin backfill.
    async fn list_notes_needing_synapses(
        &self,
        limit: usize,
        offset: usize,
        project_id: Option<Uuid>,
    ) -> Result<(Vec<crate::notes::Note>, usize)>;

    // ========================================================================
    // Cross-entity SYNAPSE operations (Decision ↔ Note)
    // ========================================================================

    /// Create bidirectional SYNAPSE relationships between any two nodes (Note or Decision).
    /// Enables cross-entity neural linking for the Knowledge Fabric.
    async fn create_cross_entity_synapses(
        &self,
        source_id: Uuid,
        neighbors: &[(Uuid, f64)],
    ) -> Result<usize>;

    /// Get all SYNAPSE neighbors for any node (Note or Decision).
    /// Returns (neighbor_id, weight, entity_type) where entity_type is "Note" or "Decision".
    async fn get_cross_entity_synapses(&self, node_id: Uuid) -> Result<Vec<(Uuid, f64, String)>>;

    /// List Decision nodes that have embeddings but no SYNAPSE relationships.
    /// Used for cross-entity synapse backfill.
    async fn list_decisions_needing_synapses(
        &self,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<DecisionNode>, usize)>;

    /// Retrieve all SYNAPSE weights for a project (or globally when `project_id` is None).
    ///
    /// Used to calibrate adaptive thresholds (prune threshold, weak-synapse
    /// boundary, backfill min_similarity) from the real distribution instead of
    /// hardcoded constants. Returns an empty vec when no synapses exist yet.
    async fn get_all_synapse_weights(&self, project_id: Option<Uuid>) -> Result<Vec<f64>>;

    // ========================================================================
    // Graph visualization queries (PM + Chat layers)
    // ========================================================================

    /// What a project holds, in numbers: each one is exact, however much there is.
    async fn count_project(&self, project_id: Uuid) -> Result<ProjectCounts>;

    /// The work of a project for its graph: its plans, tasks, steps, milestones, releases, and the commits that came
    /// of the plans and of the tasks; at most `limit` of each kind, the plans by priority and the latest commits
    /// first. With what links them, and the files that the commits shown touched.
    async fn get_pm_graph_data(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<(Vec<PmGraphNode>, Vec<PmGraphEdge>)>;

    /// Get chat sessions that have DISCUSSED relations, along with those edges.
    /// Only returns sessions with at least 1 DISCUSSED relation.
    /// Returns (sessions, discussed_edges).
    async fn get_chat_graph_data(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<(Vec<ChatGraphSession>, Vec<ChatGraphDiscussed>)>;

    // ========================================================================
    // Bulk graph extraction (for graph analytics)
    // ========================================================================

    /// Get all IMPORTS edges between files in a project as (source_path, target_path) pairs.
    /// Single bulk query — used by the graph analytics engine for extraction.
    async fn get_project_import_edges(&self, project_id: Uuid) -> Result<Vec<(String, String)>>;

    /// Get all CALLS edges between functions in a project as (caller_id, callee_id) pairs.
    /// Scoped to the same project (no cross-project calls).
    /// Single bulk query — used by the graph analytics engine for extraction.
    async fn get_project_call_edges(&self, project_id: Uuid) -> Result<Vec<(String, String)>>;

    /// Get all EXTENDS edges between structs/classes in a project as (child_file, parent_file) pairs.
    /// Returns file-level edges for the graph analytics engine.
    async fn get_project_extends_edges(&self, project_id: Uuid) -> Result<Vec<(String, String)>>;

    /// Get all IMPLEMENTS edges between structs and traits in a project as (struct_file, trait_file) pairs.
    /// Returns file-level edges for the graph analytics engine.
    async fn get_project_implements_edges(&self, project_id: Uuid)
        -> Result<Vec<(String, String)>>;

    /// Batch-update analytics scores on File nodes.
    /// Uses UNWIND for single-query efficiency.
    async fn batch_update_file_analytics(&self, updates: &[FileAnalyticsUpdate]) -> Result<()>;

    /// Batch-update analytics scores on Function nodes.
    /// Uses UNWIND for single-query efficiency.
    async fn batch_update_function_analytics(
        &self,
        updates: &[FunctionAnalyticsUpdate],
    ) -> Result<()>;

    /// Batch-update **fabric** analytics scores on File nodes.
    /// Writes to `fabric_pagerank`, `fabric_betweenness`, `fabric_community_id`, etc.
    /// These are separate from the code-only scores written by `batch_update_file_analytics`.
    async fn batch_update_fabric_file_analytics(
        &self,
        updates: &[FabricFileAnalyticsUpdate],
    ) -> Result<()>;

    /// Batch-update structural DNA vectors on File nodes.
    /// Writes the `structural_dna` property (Vec<f64>) via UNWIND in chunks of 1000.
    /// DNA = K-dimensional distance vector to anchor nodes, normalized [0,1].
    async fn batch_update_structural_dna(
        &self,
        updates: &[crate::graph::models::StructuralDnaUpdate],
    ) -> Result<()>;

    /// Write predicted missing links for a project.
    /// Persists top-N link predictions as PREDICTED_LINK relationships in Neo4j.
    async fn write_predicted_links(
        &self,
        project_id: &str,
        links: &[crate::graph::models::LinkPrediction],
    ) -> Result<()>;

    /// Read structural DNA vectors for all File nodes in a project.
    /// Returns (file_path, dna_vector) pairs.
    async fn get_project_structural_dna(&self, project_id: &str)
        -> Result<Vec<(String, Vec<f64>)>>;

    /// Batch-update structural fingerprint vectors on File nodes.
    /// Writes the `structural_fingerprint` property (Vec<f64>, 17 dims) via UNWIND in chunks of 1000.
    /// Fingerprint = universal feature vector with fixed semantics, project-independent.
    async fn batch_update_structural_fingerprints(
        &self,
        updates: &[crate::graph::models::StructuralFingerprintUpdate],
    ) -> Result<()>;

    /// Read structural fingerprint vectors for all File nodes in a project.
    /// Returns (file_path, fingerprint_vector) pairs.
    async fn get_project_structural_fingerprints(
        &self,
        project_id: &str,
    ) -> Result<Vec<(String, Vec<f64>)>>;

    /// Read all file signals needed for multi-signal structural similarity.
    ///
    /// Returns fingerprint, WL hash, and function count for each file in one query.
    /// Used by `find_cross_project_twins` and `find_structural_twins` handlers.
    async fn get_project_file_signals(
        &self,
        project_id: &str,
    ) -> Result<Vec<crate::graph::models::FileSignalRecord>>;

    /// Read the structural DNA of ONE file.
    ///
    /// [`Self::get_project_structural_dna`] materialises every DNA vector of the
    /// project (one `f64` list per file) to look at a single one — hundreds of MB on a
    /// large project for one lookup. This is the targeted form; `None` when the file
    /// has no DNA yet (analytics not run, or file added since).
    async fn get_file_structural_dna(
        &self,
        project_id: &str,
        path: &str,
    ) -> Result<Option<Vec<f64>>>;

    /// IMPORTS edges of a project restricted to the given file paths. A file that imports itself is not
    /// one of them, nor of [`Self::get_project_import_edges`].
    ///
    /// The multi-layer graph endpoint used to load EVERY import edge of the project and
    /// drop the ones outside the requested window in Rust. Pushing the filter into
    /// Cypher makes the transfer proportional to the window, not to the project.
    async fn get_import_edges_among(
        &self,
        project_id: Uuid,
        paths: &[String],
    ) -> Result<Vec<(String, String)>>;

    /// CALLS edges among the given node ids.
    ///
    /// Same contract as [`Self::get_import_edges_among`], for the function graph.
    async fn get_call_edges_among(
        &self,
        project_id: Uuid,
        ids: &[String],
    ) -> Result<Vec<(String, String)>>;

    // ========================================================================
    // SYNAPSE (neural connections bridged to file-level)
    // ========================================================================

    /// Get SYNAPSE edges bridged from Note-level to File-level.
    /// Returns (source_file_path, target_file_path, avg_weight) tuples.
    async fn get_project_synapse_edges(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(String, String, f64)>>;

    /// Get neural network metrics for a project's SYNAPSE layer.
    async fn get_neural_metrics(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::models::NeuralMetrics>;

    // ========================================================================
    // T5.5 — Churn score (commit frequency per file)
    // ========================================================================

    /// Compute churn metrics per file via TOUCHES relations.
    async fn compute_churn_scores(&self, project_id: Uuid) -> Result<Vec<FileChurnScore>>;

    /// Batch-write churn scores to File nodes.
    async fn batch_update_churn_scores(&self, updates: &[FileChurnScore]) -> Result<()>;

    /// Get top N files by churn_score (pre-computed on File nodes).
    async fn get_top_hotspots(&self, project_id: Uuid, limit: usize)
        -> Result<Vec<FileChurnScore>>;

    // ========================================================================
    // T5.6 — Knowledge density score
    // ========================================================================

    /// Compute knowledge density per file based on linked notes and decisions.
    async fn compute_knowledge_density(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<FileKnowledgeDensity>>;

    /// Batch-write knowledge density scores to File nodes.
    async fn batch_update_knowledge_density(&self, updates: &[FileKnowledgeDensity]) -> Result<()>;

    /// Get top N files with lowest knowledge_density (knowledge gaps).
    async fn get_top_knowledge_gaps(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<FileKnowledgeDensity>>;

    // ========================================================================
    // T5.7 — Risk score composite
    // ========================================================================

    /// Compute composite risk scores for all files in a project.
    async fn compute_risk_scores(&self, project_id: Uuid) -> Result<Vec<FileRiskScore>>;

    /// Batch-write composite risk scores to File nodes.
    async fn batch_update_risk_scores(&self, updates: &[FileRiskScore]) -> Result<()>;

    /// Get risk assessment summary stats for a project.
    async fn get_risk_summary(&self, project_id: Uuid) -> Result<serde_json::Value>;

    // ========================================================================
    // Process detection
    // ========================================================================

    /// Batch upsert Process nodes using UNWIND.
    async fn batch_upsert_processes(&self, processes: &[ProcessNode]) -> Result<()>;

    /// Batch create STEP_IN_PROCESS relationships.
    /// Takes (process_id, function_id, step_number) tuples.
    async fn batch_create_step_relationships(&self, steps: &[(String, String, u32)]) -> Result<()>;

    /// Delete all Process nodes and their STEP_IN_PROCESS relationships for a project.
    /// Returns the number of deleted entities.
    async fn delete_project_processes(&self, project_id: Uuid) -> Result<u64>;

    // ========================================================================
    // Skill operations (Neural Skills)
    // ========================================================================

    /// Re-scope a protocol: `None` makes it transverse, `Some(pid)` attaches it.
    async fn rescope_protocol(&self, protocol_id: Uuid, project_id: Option<Uuid>) -> Result<()>;

    // ========================================================================
    // Skill membership operations
    // ========================================================================

    // ========================================================================
    // Skill query & activation operations
    // ========================================================================

    /// Run the pending one-time data migrations (see
    /// `neo4j::data_migrations`). Backends without migrations do nothing.
    async fn run_data_migrations(&self) -> Vec<crate::neo4j::data_migrations::MigrationOutcome> {
        Vec::new()
    }

    /// Fill `Project.canonical_path` where it is missing (see the Neo4j
    /// implementation): the `File.uid` backfill reads it, and it cannot be
    /// computed in Cypher. Returns `(scanned, updated)`.
    async fn ensure_project_canonical_paths(&self) -> Result<(usize, usize)> {
        Ok((0, 0))
    }

    /// One forgetting pass over ONE project's notes (see the Neo4j
    /// implementation). Per-project maintenance MUST use this rather than the
    /// global `decay_synapses`. Defaults to the global decay for stores
    /// without a project-scoped variant (test mocks).
    async fn decay_project_synapses(
        &self,
        _project_id: Uuid,
        policy: &crate::neurons::forgetting::DecayPolicy,
    ) -> Result<crate::neurons::forgetting::PassReport> {
        self.decay_synapses(policy).await
    }

    /// The `SYNAPSE` edges with an end that no longer keeps its links
    /// ([`crate::notes::LINK_KEEPING_NOTE_STATUSES`]): `(edges, of which reinforced
    /// `protected_after` times)`. Read-only. `project_id` restricts to the
    /// edges with an end in that project; `None` is the whole instance.
    async fn count_inactive_synapses(&self, project_id: Option<Uuid>) -> Result<(usize, usize)>;

    /// Archive — never destroy — the edges
    /// [`Self::count_inactive_synapses`] counts, as `:FORGOTTEN` with
    /// `forgotten_reason = 'endpoint_inactive'`. Bounded batches, idempotent.
    /// Returns how many edges moved.
    async fn archive_inactive_synapses(&self, project_id: Option<Uuid>) -> Result<usize>;

    /// Weaken one node's synapses (see the Neo4j implementation). Defaults to
    /// a no-op for stores without synapse storage.
    async fn weaken_node_synapses(
        &self,
        _node_id: Uuid,
        _amount: f64,
        _prune_threshold: f64,
    ) -> Result<usize> {
        Ok(0)
    }

    /// When each project last got a deep maintenance pass (persisted, so a
    /// restart does not re-run a full pass over every project).
    async fn get_deep_maintenance_times(
        &self,
    ) -> Result<Vec<(Uuid, chrono::DateTime<chrono::Utc>)>> {
        Ok(Vec::new())
    }

    /// Record that a project's deep maintenance pass started now.
    async fn mark_deep_maintenance(&self, _project_id: Uuid) -> Result<()> {
        Ok(())
    }

    // ========================================================================
    // Skill Detection — Graph Extraction
    // ========================================================================

    /// Extract the SYNAPSE graph for a project: all Note↔Note edges with weight > min_weight.
    /// Returns Vec<(from_note_id, to_note_id, weight)>.
    async fn get_synapse_graph(
        &self,
        project_id: Uuid,
        min_weight: f64,
    ) -> Result<Vec<(String, String, f64)>>;

    // ========================================================================
    // Persona operations (Living Personas)
    // ========================================================================

    // ========================================================================
    // Persona relation operations
    // ========================================================================

    // ========================================================================
    // Persona subgraph (knowledge assembly)
    // ========================================================================

    /// Auto-scope each persona to the FeatureGraph that best matches its KNOWS files.
    /// Returns the number of personas that were scoped.
    async fn auto_scope_to_feature_graphs(&self, project_id: Uuid) -> Result<usize>;

    /// Compute adaptive thresholds from actual KNOWS/USES weight distributions.
    /// Falls back to hardcoded defaults when there are fewer than 10 data points.
    async fn compute_adaptive_thresholds(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::persona::AdaptivePersonaThresholds>;

    /// Auto-grow: create a weak KNOWS relation between persona and file.
    async fn auto_grow_file_knows(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> Result<()>;

    // ========================================================================
    // Persona learning methods (CO_CHANGED, merge, SYNAPSE, energy)
    // ========================================================================

    /// Propagate KNOWS to co-changed files (attenuated weight).
    async fn propagate_knows_via_co_change(
        &self,
        persona_id: Uuid,
        file_path: &str,
        base_weight: f64,
    ) -> Result<usize>;

    /// Apply rate-limited energy boost to a persona. Returns true if applied.
    async fn rate_limited_energy_boost(
        &self,
        persona_id: Uuid,
        boost: f64,
        max_per_cycle: f64,
    ) -> Result<bool>;

    /// Get learning health metrics for a project's persona system.
    async fn get_learning_health(
        &self,
        project_id: Uuid,
    ) -> Result<crate::neo4j::analytics::LearningHealthReport>;

    // ========================================================================
    // Analysis Profile operations
    // ========================================================================

    /// Create or update an analysis profile.
    ///
    /// Uses MERGE on `id` so built-in profiles can be upserted idempotently.
    /// If `project_id` is Some, links the profile to the project via HAS_PROFILE.
    async fn create_analysis_profile(&self, profile: &AnalysisProfile) -> Result<()>;

    /// List analysis profiles visible to a project.
    ///
    /// Returns global profiles (project_id IS NULL) + project-specific profiles.
    /// If `project_id` is None, returns only global profiles.
    async fn list_analysis_profiles(
        &self,
        project_id: Option<&str>,
    ) -> Result<Vec<AnalysisProfile>>;

    /// Get a single analysis profile by id.
    async fn get_analysis_profile(&self, id: &str) -> Result<Option<AnalysisProfile>>;

    /// Delete an analysis profile by id.
    ///
    /// Returns an error if the profile is built-in (`is_builtin = true`).
    async fn delete_analysis_profile(&self, id: &str) -> Result<()>;

    // ========================================================================
    // Bridge subgraph extraction (GraIL Plan 1)
    // ========================================================================

    /// Extract the enclosing bridge subgraph between two nodes via bidirectional
    /// BFS intersection. Returns raw nodes and edges; double-radius labeling
    /// and bottleneck detection are done in Rust (see graph/algorithms.rs).
    ///
    /// - `source`/`target`: file paths within the project
    /// - `max_hops`: BFS radius (1..=5)
    /// - `relation_types`: edge types to traverse (e.g. ["IMPORTS", "CALLS"])
    /// - `project_id`: project UUID for scoping
    async fn find_bridge_subgraph(
        &self,
        source: &str,
        target: &str,
        max_hops: u32,
        relation_types: &[String],
        project_id: &str,
    ) -> Result<(
        Vec<crate::graph::models::BridgeRawNode>,
        Vec<crate::graph::models::BridgeRawEdge>,
    )>;

    // ========================================================================
    // Multi-signal impact queries
    // ========================================================================

    /// Get the knowledge density for a file: count of notes LINKED_TO + decisions AFFECTS,
    /// normalized by max count across all files in the project. Returns f64 in [0, 1].
    async fn get_knowledge_density(&self, file_path: &str, project_id: &str) -> Result<f64>;

    /// Get the PageRank score for a file node.
    /// Reads the `cc_pagerank` property set by GDS projection. Falls back to 0.0.
    async fn get_node_pagerank(&self, file_path: &str, project_id: &str) -> Result<f64>;

    /// Get bridge proximity scores for a file's top co-changers.
    /// For each co-changer, computes 1.0 / shortestPath distance to the target.
    /// Returns Vec<(path, score)> sorted by score descending.
    async fn get_bridge_proximity(
        &self,
        file_path: &str,
        project_id: &str,
    ) -> Result<Vec<(String, f64)>>;

    /// Compute the average multi-signal impact score across the top-10 files
    /// by PageRank. Uses GDS properties (pagerank, betweenness, churn_score,
    /// knowledge_density) to approximate the 5-signal fusion in a single query.
    /// Returns 0.0 if no files have GDS metrics computed.
    async fn get_avg_multi_signal_score(&self, project_id: Uuid) -> Result<f64>;

    // ========================================================================
    // Topology Firewall (GraIL Plan 3)
    // ========================================================================

    /// Create a topology rule.
    ///
    /// Stores the rule as a `TopologyRule` node in Neo4j with the given
    /// project_id, rule_type, source/target patterns, threshold, and severity.
    async fn create_topology_rule(&self, rule: &TopologyRule) -> Result<()>;

    /// List all topology rules for a project.
    async fn list_topology_rules(&self, project_id: &str) -> Result<Vec<TopologyRule>>;

    /// Delete a topology rule, and say which project it was of: none when it is not there.
    async fn delete_topology_rule(&self, rule_id: &str) -> Result<Option<String>>;

    /// Check all topology rules for a project and return violations.
    ///
    /// Iterates over all rules for the project and runs type-specific Cypher
    /// queries to detect violations:
    /// - `MustNotImport`: files matching source_pattern that IMPORTS files matching target_pattern
    /// - `MustNotCall`: functions matching source_pattern that CALLS functions matching target_pattern
    /// - `MaxFanOut`: files matching source_pattern with more than threshold IMPORTS
    /// - `NoCircular`: circular import chains (depth 2..6) among files matching source_pattern
    /// - `MaxDistance`: shortest path between source and target patterns >= threshold
    async fn check_topology_rules(&self, project_id: &str) -> Result<Vec<TopologyViolation>>;

    /// Check if a specific file's new imports would violate any topology rules.
    ///
    /// Designed for real-time pre-write validation (<50ms target).
    /// Only checks `MustNotImport` rules where `file_path` matches the source pattern
    /// and any of `new_imports` matches the target pattern.
    async fn check_file_topology(
        &self,
        project_id: &str,
        file_path: &str,
        new_imports: &[String],
    ) -> Result<Vec<TopologyViolation>>;

    // ========================================================================
    // Cognitive routing (bandit arms and decisions)
    // ========================================================================

    /// One bandit arm, `None` when it was never observed.
    async fn get_routing_arm(
        &self,
        key: &crate::chat::provider::cognitive::store::ArmKey,
    ) -> Result<Option<crate::chat::provider::cognitive::store::ArmStats>>;

    /// Every arm of a class of work.
    async fn list_routing_arms(
        &self,
        class: &str,
    ) -> Result<Vec<crate::chat::provider::cognitive::store::ArmStats>>;

    /// Records one observation, creating the arm with Beta(1, 1) when absent;
    /// returns the arm as updated. Atomic per arm.
    async fn observe_routing_arm(
        &self,
        key: &crate::chat::provider::cognitive::store::ArmKey,
        observation: &crate::chat::provider::cognitive::store::ArmObservation,
    ) -> Result<crate::chat::provider::cognitive::store::ArmStats>;

    /// Stores or replaces a routing decision, linked best effort to its
    /// session, task and run when they exist.
    async fn put_routing_decision(
        &self,
        decision: &crate::chat::provider::cognitive::decision::CognitiveDecision,
    ) -> Result<()>;

    /// One routing decision.
    async fn get_routing_decision(
        &self,
        id: Uuid,
    ) -> Result<Option<crate::chat::provider::cognitive::decision::CognitiveDecision>>;

    /// Routing decisions, newest first.
    async fn list_routing_decisions(
        &self,
        filter: &crate::chat::provider::cognitive::store::DecisionFilter,
    ) -> Result<Vec<crate::chat::provider::cognitive::decision::CognitiveDecision>>;

    /// Fills the outcome of a decision; `false` when it is unknown.
    async fn set_routing_decision_outcome(
        &self,
        id: Uuid,
        outcome: crate::chat::provider::cognitive::decision::DecisionOutcome,
    ) -> Result<bool>;

    // ========================================================================
    // Health check
    // ========================================================================

    /// Check connectivity to the graph database.
    /// Returns Ok(true) if the database is reachable, Ok(false) if not.
    async fn health_check(&self) -> Result<bool>;

    // ========================================================================
    // Context Cards persistence
    // ========================================================================

    /// Batch-write context cards as cc_* properties on File nodes.
    async fn batch_save_context_cards(
        &self,
        cards: &[crate::graph::models::ContextCard],
    ) -> Result<()>;

    /// Invalidate context cards for given file paths + their 1-hop neighbors.
    /// Sets cc_version = -1 on the target files and their direct neighbors.
    async fn invalidate_context_cards(&self, paths: &[String], project_id: &str) -> Result<()>;

    /// Read a single context card from Neo4j cc_* properties.
    /// Returns None if the file doesn't exist or has no cc_* properties.
    async fn get_context_card(
        &self,
        path: &str,
        project_id: &str,
    ) -> Result<Option<crate::graph::models::ContextCard>>;

    /// Batch-read context cards for multiple files.
    async fn get_context_cards_batch(
        &self,
        paths: &[String],
        project_id: &str,
    ) -> Result<Vec<crate::graph::models::ContextCard>>;

    /// Find groups of files with identical WL hash (isomorphic neighborhoods).
    /// Returns groups with at least `min_group_size` members.
    async fn find_isomorphic_groups(
        &self,
        project_id: &str,
        min_group_size: usize,
    ) -> Result<Vec<crate::graph::models::IsomorphicGroup>>;

    /// Check if any file in the project has GraIL analytics (context cards) computed.
    /// Used by staleness check to detect pre-GraIL projects needing first computation.
    async fn has_context_cards(&self, project_id: &str) -> Result<bool>;

    // ========================================================================
    // Embedding projection (UMAP visualization)
    // ========================================================================

    /// Get note embeddings for a project in a single batch query, at most `limit` of them.
    /// Returns (note_id, embedding_vec, note_type, importance, energy, tags, content_preview).
    /// Only returns notes that have embeddings. Used for UMAP 2D projection.
    ///
    /// `limit` is not optional: the caller copies every vector (`f32` here, `f64` for
    /// UMAP), so an unbounded read is 60 MB stored and 200 MB+ transients on a project
    /// of 20 000 notes at 768 dimensions — for a picture. The rows are ordered by note
    /// id so the same project always yields the same sample.
    async fn get_note_embeddings_for_project(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<NoteEmbeddingPoint>>;

    // ========================================================================
    // System Inference — Audit Gaps
    // ========================================================================

    /// What nothing is linked to in a project: the notes that are about nothing, the decisions that affect nothing,
    /// the commits of its plans and of its tasks that touch no file, the skills without a member.
    async fn audit_knowledge_gaps(&self, project_id: Uuid) -> Result<AuditGapsReport>;

    /// How many relationships of each type the whole base has, by name. It may walk them all: for a maintenance, not
    /// for a page.
    async fn count_relationships(&self) -> Result<Vec<RelTypeCount>>;

    // ========================================================================
    // Graph visualization helpers (sub-file symbols, inheritance, constraints)
    // ========================================================================

    /// List all sub-file symbols (Function, Struct, Trait, Enum) for a project.
    /// Returns tuples of (id, name, symbol_type, file_path, visibility, line_start).
    async fn list_project_symbols(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<(String, String, String, String, Option<String>, Option<i64>)>>;

    /// List EXTENDS and IMPLEMENTS edges between structs/traits in a project.
    /// Returns (source_id, target_id, relation_type).
    async fn get_project_inheritance_edges(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(String, String, String)>>;

    /// Get all constraints for a project (via Project → Plan → Constraint).
    /// Returns (constraint, plan_id) pairs for graph visualization.
    async fn get_project_constraints(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(crate::neo4j::models::ConstraintNode, Uuid)>>;

    // ========================================================================
    // UserProfile operations (adaptive behavioral profiles)
    // ========================================================================

    /// Create or get an existing user profile by user_id.
    /// Uses MERGE semantics — idempotent for the same user_id.
    async fn create_or_get_user_profile(
        &self,
        user_id: &str,
    ) -> Result<crate::profile::UserProfile>;

    /// Update a user profile with new dimension values.
    async fn update_user_profile(&self, profile: &crate::profile::UserProfile) -> Result<()>;

    /// Get a user profile by user_id.
    async fn get_user_profile(&self, user_id: &str) -> Result<Option<crate::profile::UserProfile>>;

    /// Upsert a WORKS_ON relationship between a user and a project.
    /// Increments frequency and updates last_active.
    async fn upsert_works_on(&self, user_id: &str, project_id: Uuid) -> Result<()>;

    /// Get all WORKS_ON relationships for a user.
    async fn get_works_on(&self, user_id: &str) -> Result<Vec<crate::profile::WorksOnRelation>>;

    // ========================================================================
    // Entity neighbourhood (ego-graph)
    // ========================================================================

    /// Bounded candidate neighbourhood around an entity, walked hop by hop
    /// over the relationship types of `params.layers` (see
    /// `crate::graph::neighborhood`). `Ok(None)` when the centre is unknown.
    async fn get_entity_neighborhood(
        &self,
        center_type: &str,
        center_id: &str,
        params: &crate::graph::neighborhood::NeighborhoodParams,
    ) -> Result<Option<crate::graph::neighborhood::RawNeighborhood>>;

    /// [`get_entity_neighborhood`](Self::get_entity_neighborhood) with the PROJECT
    /// filter applied inside each hop, before the fan-out limit (a neighbour of
    /// another project cannot evict a local one). The centre is always returned
    /// with its owner; neighbours carry theirs and their own consent, for the
    /// `may_read` post-filter. Used by the anchor resolver.
    async fn get_scoped_entity_neighborhood(
        &self,
        center_type: &str,
        center_id: &str,
        params: &crate::graph::neighborhood::NeighborhoodParams,
        filter: &crate::graph::neighborhood::ProjectFilter,
    ) -> Result<Option<crate::graph::neighborhood::ScopedNeighborhood>>;

    /// Makes the durable self `agent_id` a node of the graph, idempotently: `agent_id` must be
    /// the store's `(:Agent {kind:'self'})`, whose id is
    /// [`crate::neo4j::ChatStore::agent_identity_namespace`] (generated once, persisted, never derived from a model);
    /// any other id is refused. `model`, when known, is a dated `(:Agent {kind:'model'})` facet
    /// attached to the self by `FACET_OF`, recording `model` and `last_seen`, not the identity.
    /// Returns `true` when the node did not exist and was created by this call.
    async fn ensure_agent(&self, agent_id: Uuid, model: Option<&str>) -> Result<bool>;

    /// Rebuilds the agent nodes of what is already written: the distinct `agent:<id>` of the
    /// `created_by` of notes and the agent of each session episode. Idempotent (a second run
    /// creates nothing) and it reports what it found, before and after.
    async fn backfill_agents(&self) -> Result<crate::neo4j::models::AgentBackfill>;

    /// Draws `(:Agent)-[:AUTHORED]->(:Note)`: the note was written under that agent's
    /// name (`created_by = "agent:<id>"`). The writer is the *facet* node; `FACET_OF`
    /// carries the attribution up to the durable self. Returns `true` only when the edge
    /// was created by this call.
    async fn link_agent_authored(&self, agent_id: Uuid, note_id: Uuid) -> Result<bool>;

    /// Draws `(:Agent)-[:LIVED]->(:SessionEpisode)`: the session that produced this
    /// episode ran as that agent. Returns `true` only when the edge was created.
    async fn link_agent_lived(&self, agent_id: Uuid, episode_id: Uuid) -> Result<bool>;

    /// Draws `(:Agent)-[:KNOWS {rule, measure, at}]->(:Note)` — what a subject durably
    /// knows, as opposed to `(Persona)-[:KNOWS]->(File)`, which says what a persona
    /// covers. The provenance is written **on the edge**: an edge whose rule and measure
    /// cannot be read is indistinguishable from an accident. That is why the parameter is
    /// an [`crate::graph::rules::AccountableProvenance`], not a bare `Provenance`: the
    /// proof that rule, measure and date are named is made BEFORE this is callable, and an
    /// empty provenance is refused with a typed error instead of becoming an edge.
    ///
    /// A missing target draws nothing (`Ok(false)`), never a dangling edge: a pin naming
    /// a deleted note is a skip, not a failure.
    ///
    /// The SUBJECT must already exist: the statement MATCHes both ends, so an agent with no
    /// node yet is a silent no-op (`Ok(false)`). Callers make it first ([`Self::ensure_agent`])
    /// — the rules do, and a caller that forgets gets an empty run that looks successful.
    async fn link_agent_knows(
        &self,
        agent_id: Uuid,
        note_id: Uuid,
        scope: crate::graph::rules::KnowledgeScope,
        project: Option<Uuid>,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> Result<bool>;

    /// Draws `(:Agent)-[:USES {rule, measure, at}]->(:Persona|:Skill|:Protocol)` — what
    /// the subject actually applied to itself. The source is the activation registry: the
    /// stages record what they injected into a session, and this makes that a durable edge
    /// instead of a memory that dies with the process.
    ///
    /// `label` is one of [`crate::graph::rules::USABLE_LABELS`]; anything else is refused
    /// before a query is built. A target that does not exist draws nothing (`Ok(false)`).
    async fn link_agent_uses(
        &self,
        agent_id: Uuid,
        label: &str,
        target_id: Uuid,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> Result<bool>;

    /// Reinforces the `SYNAPSE` pairs among `notes` (all pairs, both directions), scoped to
    /// `project`, and records on each edge WHICH rule and WHICH measure produced the
    /// reinforcement — plus the session that did it. `last_session` is the last activator,
    /// never a claim about who created the edge.
    ///
    /// Same degree ceiling as [`Self::reinforce_synapses`]: no new edge for a note
    /// already at `DecayPolicy::max_degree` outgoing synapses.
    ///
    /// Returns the number of edges touched (created or reinforced).
    async fn coactivate_session(
        &self,
        project: Uuid,
        notes: &[Uuid],
        session: Uuid,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> Result<usize>;

    /// Releases the `KNOWS` edges that a RULE drew to notes that are no longer pinned.
    ///
    /// Only the edges whose `rule` property is the given one are touched: an edge a person
    /// placed by hand has no such rule and survives. This is the half of the rule that
    /// makes it a reconciliation instead of an accumulation — without it, unpinning a note
    /// leaves the self « knowing » something it no longer declares.
    ///
    /// Returns how many edges were removed.
    async fn release_agent_knows(&self, agent_id: Uuid, rule: &str, keep: &[Uuid])
        -> Result<usize>;

    /// Every stored value of one setting key, as `(scope, value)`, across all scopes.
    ///
    /// The pin rule needs the scopes that ACTUALLY hold a value, not a list of every project:
    /// enumerating projects made the reconciliation hostage to one unreadable `(:Project)`
    /// — a single malformed node silently disabled it for the whole instance.
    async fn llm_settings_by_key(&self, key: &str) -> Result<Vec<(String, String)>>;

    /// L'entité `kind:name` existe-t-elle dans le graphe ? `kind` est un type de cible
    /// (`file`, `function`, `struct`, `trait`, `enum`) ; tout autre type est cherché par id.
    ///
    /// C'est ce qui rend `Exists`/`NotExists` vérifiable sans le texte source.
    ///
    /// `project_id` borne la recherche au projet de la croyance. Sans lui, `Function.name`
    /// est **ambigu par nature** : deux projets, deux fichiers, deux fonctions du même nom.
    /// Une assertion « `helper` existe » se vérifierait alors contre l'homonyme d'un autre
    /// projet — vrai ici, faux là — et la re-vérification écraserait des croyances justes.
    /// `None` = pas de portée connue : on répond sur tout le graphe, et c'est dit.
    async fn entity_exists(
        &self,
        kind: &str,
        name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Option<bool>>;

    /// `(from)-[:edge]->(to)` existe-t-il ? Les deux bouts sont nommés `kind:name`.
    /// `edge` est validé contre une liste fermée : il est interpolé dans la requête.
    ///
    /// `project_id` borne **les deux bouts** au même projet, pour la même raison que
    /// [`Self::entity_exists`] : une arête `CALLS` entre l'homonyme d'un projet et celui
    /// d'un autre n'existe pas, et la lire quand même rendrait un verdict faux.
    async fn entities_linked(
        &self,
        from_kind: &str,
        from_name: &str,
        edge: &str,
        to_kind: &str,
        to_name: &str,
        project_id: Option<Uuid>,
    ) -> Result<Option<bool>>;

    /// Le code de ce projet a-t-il été synchronisé au moins une fois (`last_synced` posé) ?
    /// `None` = projet inconnu, donc on ne sait pas.
    ///
    /// C'est ce qui distingue « absent du graphe » de « pas encore indexé » : un projet
    /// jamais synchronisé ne peut pas RÉFUTER une croyance sur son code — son absence ne
    /// prouve rien. La présence, elle, reste digne de confiance même sur un graphe partiel
    /// (l'indexation n'ajoute que des nœuds, elle n'en retire pas).
    async fn project_synced(&self, project_id: Uuid) -> Result<Option<bool>>;

    /// Les croyances : les notes qui déclarent une procédure de vérification.
    async fn list_assertion_notes(&self, limit: usize) -> Result<Vec<crate::notes::Note>>;

    /// Persiste le verdict d'une vérification, et applique la sanction quand il y en a une.
    ///
    /// `status` à `None` laisse le statut de la note intact — une réfutation `Warn` trace
    /// sans casser. `reason` dit, SUR LE NŒUD, pourquoi la note a été révisée : une raison
    /// qui ne vit que dans les journaux est perdue au premier redémarrage, et « pourquoi
    /// cette croyance est tombée » devient alors indéchiffrable pour l'agent qui la lit.
    async fn record_assertion_check(
        &self,
        note_id: Uuid,
        result: &crate::notes::models::AssertionResult,
        status: Option<crate::notes::models::NoteStatus>,
        reason: Option<&str>,
    ) -> Result<()>;

    /// What that agent knows, bounded by `limit`, plus how many exist — « la part lue est
    /// dite ». Only `(:Agent)-[:KNOWS]->(:Note)` is read: a `KNOWS` reaching a `File` (the
    /// persona meaning) never leaks into this answer.
    async fn agent_knows(
        &self,
        agent_id: Uuid,
        project: Option<Uuid>,
        limit: usize,
    ) -> Result<crate::graph::rules::AgentKnowledge>;

    /// The notes a scope would put in a foundation, ranked, with the measurement that
    /// ranked them.
    ///
    /// `project = Some(p)` : la fondation de CE projet. `None` : l'échelle globale, qui
    /// n'est pas un fourre-tout — elle contient ce qui est ancré dans des fichiers de
    /// **plusieurs** projets (l'escalade), plus ce qui est né global.
    ///
    /// Le store remonte les éligibles et leur mesure ; le score
    /// ([`crate::graph::rules::rank_score`]), le tri et la troncature à `limit` ont UNE
    /// définition, [`crate::graph::rules::rank_foundation`], que chaque implémentation
    /// appelle. Aucun `ORDER BY … LIMIT` de requête ne doit choisir avant elle.
    async fn ranked_foundation(
        &self,
        project: Option<Uuid>,
        limit: usize,
    ) -> Result<Vec<crate::graph::rules::FoundationCandidate>>;

    /// The graph described as a catalog: its labels, and for each relationship type the
    /// label pairs it really connects, with measured counts. Measured, never declared.
    async fn schema_catalog(&self) -> Result<crate::graph::schema::SchemaCatalog>;

    /// Walks forward from one anchor along the causal family
    /// ([`crate::graph::schema::CAUSAL_TYPES`]), up to `max_depth` hops. `label` must be
    /// one of [`crate::graph::schema::CAUSAL_ANCHORS`]; anything else is an error, never a
    /// query built from caller input. An anchor that does not exist yields an empty walk
    /// (the chain does not exist), never an error.
    async fn causal_walk(
        &self,
        label: &str,
        id: &str,
        max_depth: u32,
    ) -> Result<crate::graph::schema::CausalWalk>;

    /// The shortest chain of causal relations from `(from_label, from_id)` to
    /// `(to_label, to_id)`, up to `max_depth` hops (clamped to 1..=4). Both labels must be
    /// in [`crate::graph::schema::CAUSAL_ANCHORS`]. A missing endpoint is reported in
    /// `endpoints_found`, never as an error; the same node at both ends is an error.
    /// Read-only: nothing in the graph is written.
    async fn typed_path(
        &self,
        from_label: &str,
        from_id: &str,
        to_label: &str,
        to_id: &str,
        max_depth: u32,
    ) -> Result<crate::graph::schema::TypedPath>;
}

// ============================================================================
// Chat domain
// ============================================================================

/// The chat domain: sessions, their anchors, the event log replayed over the
/// websocket, the entities a conversation discussed, and what it is linked to.
#[async_trait]
pub trait ChatStore: Send + Sync {
    // ========================================================================
    // Chat session operations
    // ========================================================================

    /// Create a new chat session
    async fn create_chat_session(&self, session: &ChatSessionNode) -> Result<()>;

    /// Get a chat session by ID
    async fn get_chat_session(&self, id: Uuid) -> Result<Option<ChatSessionNode>>;

    /// List chat sessions with optional project_slug filter and pagination
    ///
    /// Returns (sessions, total_count)
    async fn list_chat_sessions(
        &self,
        project_slug: Option<&str>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
        include_detached: bool,
    ) -> Result<(Vec<ChatSessionNode>, usize)>;

    /// Get child sessions spawned by a parent session
    async fn get_session_children(&self, parent_id: Uuid) -> Result<Vec<ChatSessionNode>>;

    /// How many [`GraphStore::get_session_children`] gives for each of these, in one read. One that has none is not in it.
    async fn count_session_children(
        &self,
        parents: &[Uuid],
    ) -> Result<std::collections::HashMap<Uuid, usize>>;

    /// Create a SPAWNED_BY relation between two chat sessions
    async fn create_spawned_by_relation(
        &self,
        child_session_id: &str,
        parent_session_id: &str,
        spawn_type: &str,
        run_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> Result<()>;

    /// Get the full session tree rooted at a session (recursive SPAWNED_BY traversal, max 10 levels)
    async fn get_session_tree(&self, session_id: &str) -> Result<Vec<SessionTreeNode>>;

    /// Follow SPAWNED_BY upward to find the root session
    async fn get_session_root(&self, session_id: &str) -> Result<Option<String>>;

    /// Link a runner-spawned session to its PlanRun:
    /// `(:ChatSession)-[:SPAWNED_BY_RUN {run_id, plan_id, task_id}]->(:PlanRun)`.
    /// Idempotent (MERGE). A runner has no parent session, so the parent-based
    /// `SPAWNED_BY` relation cannot be used (and pointing it at a PlanRun
    /// would break `get_session_root`). Returns `false` when the session or
    /// the run does not exist (nothing linked).
    async fn link_session_to_run(
        &self,
        session_id: &str,
        run_id: Uuid,
        plan_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> Result<bool>;

    /// Stored links (run relation, task / plan association) of many sessions,
    /// in ONE grouped query whatever the number of sessions.
    async fn get_session_link_rows(&self, session_ids: &[Uuid]) -> Result<Vec<SessionLinkRow>>;

    /// Tasks + dependency edges of many plans in ONE grouped read.
    async fn get_plans_task_graph(&self, plan_ids: &[Uuid]) -> Result<PlansTaskGraph>;

    /// Every project with its workspace, in ONE read (project -> lane map).
    async fn list_project_workspace_rows(&self) -> Result<Vec<ProjectWorkspaceRow>>;

    /// Get all sessions for a PlanRun via SPAWNED_BY relation metadata
    async fn get_run_sessions(&self, run_id: Uuid) -> Result<Vec<SessionInfo>>;

    /// Update a chat session (partial update, None fields are skipped)
    #[allow(clippy::too_many_arguments)]
    async fn update_chat_session(
        &self,
        id: Uuid,
        cli_session_id: Option<String>,
        title: Option<String>,
        message_count: Option<i64>,
        total_cost_usd: Option<f64>,
        conversation_id: Option<String>,
        preview: Option<String>,
    ) -> Result<Option<ChatSessionNode>>;

    /// Update the permission_mode field on a chat session node
    async fn update_chat_session_permission_mode(&self, id: Uuid, mode: &str) -> Result<()>;

    /// Bind the project a session actually works on, when the node carries none.
    ///
    /// Returns `true` when it was written. Never overwrites an existing slug: the
    /// explicit `project_slug` of a session, or one already bound before, wins.
    async fn bind_chat_session_project(&self, id: Uuid, project_slug: &str) -> Result<bool>;

    /// Adds `delta_usd` to the spend of the CHILDREN of a session (sub-agents of the `Agent`
    /// tool, PYSR-3) and returns the new children total. Kept APART from `total_cost_usd`, which
    /// stays the session's OWN cost: the routing decision of the parent is closed on its own
    /// cost only, the child's cost being carried by the child's own decision (AUTO-SUB).
    async fn add_chat_session_children_cost(&self, id: Uuid, delta_usd: f64) -> Result<f64>;

    /// The spend of the children of a session (`0.0` when none was recorded).
    async fn get_chat_session_children_cost(&self, id: Uuid) -> Result<f64>;

    /// Record whether a PERSON lifted the session's file scope (decision fce98b8a):
    /// [`ChatSessionNode::file_scope_lifted`].
    async fn update_chat_session_file_scope_lifted(&self, id: Uuid, lifted: bool) -> Result<()>;

    /// Record the person a session belongs to ([`ChatSessionNode::owner`], P11b).
    ///
    /// Written at opening, and once more ONLY for a session that names nobody
    /// ([`crate::neo4j::models::named_person`]): a person who resumes an ownerless conversation
    /// makes it theirs (`ChatManager::adopt_ownerless_session`). The rule lives there; this only
    /// writes — and it is CONDITIONAL, so two persons resuming the same ownerless session do not
    /// silently take it from each other. Answers `true` when the session existed and named nobody.
    async fn update_chat_session_owner(&self, id: Uuid, owner: &str) -> Result<bool>;

    /// Update the model field on a chat session node (so a mid-session model switch
    /// survives idle-cleanup and is honored on resume/respawn)
    async fn update_chat_session_model(&self, id: Uuid, model: &str) -> Result<()>;

    /// Records the resume fingerprint of a session (JSON of `ResumeFingerprint`): the MCP
    /// servers it was opened with (PYSR-2). Written at each opening and each in-place
    /// provider switch, so it always describes the servers the session last ran with.
    async fn set_chat_session_fingerprint(&self, id: Uuid, fingerprint: &str) -> Result<()>;

    /// The resume fingerprint recorded for a session; `None` for a session opened before
    /// PYSR-2 (never refused) or when nothing was recorded.
    async fn get_chat_session_fingerprint(&self, id: Uuid) -> Result<Option<String>>;

    /// Replace the routing of ONE conversation (`PUT /api/chat/sessions/{id}/routing`):
    /// mode, pool (JSON) and `routed_by`, `None` = cleared. Additive properties, read
    /// with defaults. `false` when the session does not exist.
    async fn update_chat_session_routing(
        &self,
        id: Uuid,
        routing_mode: Option<&str>,
        routing_pool: Option<&str>,
        routed_by: Option<&str>,
    ) -> Result<bool>;

    /// Replace the reasoning effort chosen for ONE conversation (`auto` or a level, `None` =
    /// cleared). `false` when the session does not exist.
    async fn update_chat_session_effort(&self, id: Uuid, effort: Option<&str>) -> Result<bool>;

    /// Record the reasoning effort an engine confirmed for a session (`None`: none).
    async fn set_chat_session_effort_applied(&self, id: Uuid, applied: Option<&str>) -> Result<()>;

    /// Record on the stored `result` event `seq` of a session what the turn it closes ran
    /// at (`chat::effort::TurnEffort`). A missing event is not an error.
    async fn record_turn_effort(
        &self,
        session_id: Uuid,
        seq: i64,
        turn: &crate::chat::effort::TurnEffort,
    ) -> Result<()>;

    /// The recorded turns grouped by effort, source and model.
    async fn turn_effort_stalls(&self) -> Result<Vec<crate::chat::effort::EffortStallRow>>;

    /// Re-target a chat session IN PLACE to another provider (B-SW phase 1): set
    /// `provider_id`, `model`, `routed_by` and `engine`, and clear the provider-specific
    /// fields that do not survive a move across provider families (`resume_token`,
    /// `capabilities`, `cli_session_id`). `engine` names the engine the target runs on
    /// (`agent` or `legacy`), so a later resume routes on the SAME branch the switch
    /// reopened with. `false` when the session does not exist.
    async fn update_chat_session_provider(
        &self,
        id: Uuid,
        provider_id: &str,
        model: &str,
        routed_by: &str,
        engine: &str,
    ) -> Result<bool>;

    /// Restore the provider fields of a chat session after a FAILED in-place re-target:
    /// `provider_id` is `provider_id` (the resolved id it was on), while `model`, `routed_by`
    /// and the provider-specific state [`Self::update_chat_session_provider`] cleared
    /// (`resume_token`, `capabilities`, `cli_session_id`, `engine`) come back from `node`
    /// (the session as it was before the re-target). `false` when the session does not exist.
    async fn restore_chat_session_provider(
        &self,
        node: &ChatSessionNode,
        provider_id: &str,
    ) -> Result<bool>;

    /// Settings of the provider harness (instances, consents, roles, aliases,
    /// policy), one JSON document per (scope, key). Scope is `global` or
    /// `project:<slug>`.
    async fn get_llm_setting(&self, scope: &str, key: &str) -> Result<Option<String>>;
    /// Creates or replaces a setting document.
    async fn put_llm_setting(&self, scope: &str, key: &str, value: &str) -> Result<()>;
    /// Deletes a setting document; `true` when it existed.
    async fn delete_llm_setting(&self, scope: &str, key: &str) -> Result<bool>;
    /// All documents of a scope whose key starts with `prefix`, as (key, value).
    async fn list_llm_settings(&self, scope: &str, prefix: &str) -> Result<Vec<(String, String)>>;

    /// Record what the provider reported at open: the frozen capability
    /// snapshot (JSON) and the resume token (wire form). `None` leaves a field as is.
    async fn update_chat_session_harness(
        &self,
        id: Uuid,
        capabilities: Option<&str>,
        resume_token: Option<&str>,
    ) -> Result<()>;

    /// Records that the session's shell may have left its project root (a command that is
    /// not one plain read-only command ran: `chat::session_grants::SessionGrants::observe_tool_use`).
    /// Never cleared: a resumed session keeps it, so its lasting rules still do not cover a
    /// command there.
    async fn set_chat_session_shell_moved(&self, id: Uuid) -> Result<()>;

    /// Whether the session's shell may have left its project root: `Some(false)` for a
    /// session created since the flag exists and whose shell never moved, `None` when the
    /// flag was never written (a session created before it existed, or no such session).
    async fn get_chat_session_shell_moved(&self, id: Uuid) -> Result<Option<bool>>;

    /// Backfill title and preview for sessions that don't have them yet
    async fn backfill_chat_session_previews(&self) -> Result<usize>;

    /// Delete a chat session
    async fn delete_chat_session(&self, id: Uuid) -> Result<bool>;

    // ------------------------------------------------------------------
    // Chat anchors (typed context anchors of a conversation). See
    // `crate::chat::anchor` for the model and the rules. Rule violations are
    // `AnchorError`s inside the `anyhow::Error` (`err.downcast_ref::<AnchorError>()`).
    // ------------------------------------------------------------------

    /// Apply one operation to the anchors of `session_id`: the rules of
    /// `crate::chat::anchor::apply_op`, the new state and its journal entry
    /// written in ONE transaction. Fails with `SessionNotFound` if the
    /// session does not exist.
    async fn apply_anchor_op(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
    ) -> Result<crate::chat::anchor::AnchorChange> {
        Ok(self.apply_anchor_op_if(session_id, op, None).await?.change)
    }

    /// [`Self::apply_anchor_op`] with an optimistic check on the whole anchor
    /// set: when `if_match` is `Some(v)` and the set of the session is no longer
    /// at version `v`, nothing is written and the error is
    /// `AnchorError::SetVersionConflict`. The check and the write happen in the
    /// same transaction, under the session's lock. Returns the version of the
    /// set after the operation.
    async fn apply_anchor_op_if(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
        if_match: Option<u64>,
    ) -> Result<crate::chat::anchor::AnchorSetChange>;

    /// The anchors of a session (oldest first) and the version of the set, read
    /// together. `None` when the session does not exist.
    async fn get_anchor_set(
        &self,
        session_id: Uuid,
    ) -> Result<Option<crate::chat::anchor::AnchorSet>>;

    /// Anchor a session on an entity (idempotent for a role set already held).
    async fn add_anchor(
        &self,
        session_id: Uuid,
        new: crate::chat::anchor::NewAnchor,
    ) -> Result<crate::chat::anchor::Anchor> {
        Ok(self
            .apply_anchor_op(session_id, crate::chat::anchor::AnchorOp::Add(new))
            .await?
            .anchor)
    }

    /// Give an anchor one more role (optimistic `expected_version`).
    async fn promote_anchor_role(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        role: crate::chat::anchor::AnchorRole,
        expected_version: u64,
        by: crate::chat::anchor::AnchorActor,
        actor: &str,
    ) -> Result<crate::chat::anchor::Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                crate::chat::anchor::AnchorOp::Promote {
                    anchor_id,
                    role,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    /// Take one role away from an anchor (optimistic `expected_version`).
    async fn demote_anchor_role(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        role: crate::chat::anchor::AnchorRole,
        expected_version: u64,
        by: crate::chat::anchor::AnchorActor,
        actor: &str,
    ) -> Result<crate::chat::anchor::Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                crate::chat::anchor::AnchorOp::Demote {
                    anchor_id,
                    role,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    /// Remove an anchor (never the origin one). The target is left alone.
    async fn remove_anchor(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        expected_version: u64,
        by: crate::chat::anchor::AnchorActor,
        actor: &str,
    ) -> Result<()> {
        self.apply_anchor_op(
            session_id,
            crate::chat::anchor::AnchorOp::Remove {
                anchor_id,
                expected_version,
                by,
                actor: actor.to_string(),
            },
        )
        .await?;
        Ok(())
    }

    /// Move an anchor to another state (live -> moved -> dangling ...).
    /// `expected_version = None` skips the optimistic check (system transitions).
    async fn set_anchor_state(
        &self,
        session_id: Uuid,
        anchor_id: Uuid,
        state: crate::chat::anchor::AnchorState,
        expected_version: Option<u64>,
        by: crate::chat::anchor::AnchorActor,
        actor: &str,
    ) -> Result<crate::chat::anchor::Anchor> {
        Ok(self
            .apply_anchor_op(
                session_id,
                crate::chat::anchor::AnchorOp::SetState {
                    anchor_id,
                    state,
                    expected_version,
                    by,
                    actor: actor.to_string(),
                },
            )
            .await?
            .anchor)
    }

    /// All anchors of a session, oldest first.
    async fn list_session_anchors(
        &self,
        session_id: Uuid,
    ) -> Result<Vec<crate::chat::anchor::Anchor>>;

    /// Reverse query: the anchors (hence the sessions) on one entity, ordered
    /// by anchor id, keyset-paginated (`cursor` = `next_cursor` of the previous page).
    async fn list_sessions_for_target(
        &self,
        target_type: crate::chat::anchor::AnchorTargetType,
        target_id: &str,
        state: Option<crate::chat::anchor::AnchorState>,
        limit: usize,
        cursor: Option<&str>,
    ) -> Result<crate::chat::anchor::AnchorPage>;

    /// The journal of a session, oldest first.
    async fn list_anchor_events(
        &self,
        session_id: Uuid,
    ) -> Result<Vec<crate::chat::anchor::AnchorEvent>>;

    /// Append one entry to the execution-place audit (T5). Never updates an entry.
    async fn create_execution_place_event(
        &self,
        event: &crate::neo4j::models::ExecutionPlaceEvent,
    ) -> Result<()>;

    /// The execution-place audit of a task, oldest first.
    async fn list_execution_place_events(
        &self,
        task_id: Uuid,
    ) -> Result<Vec<crate::neo4j::models::ExecutionPlaceEvent>>;

    /// Mark every anchor on a (deleted/archived) target `dangling`, with a
    /// journal entry each. Returns how many changed. Not wired to entity
    /// deletion yet. Anchors are never deleted by this.
    async fn mark_anchors_dangling(
        &self,
        target_type: crate::chat::anchor::AnchorTargetType,
        target_id: &str,
    ) -> Result<usize>;

    /// Migration (never run at startup): one inferred `project` anchor (focus,
    /// by system, confidence 1.0) per session whose `project_slug` resolves to
    /// exactly one project. Idempotent.
    async fn backfill_project_anchors(&self) -> Result<crate::chat::anchor::BackfillReport>;

    /// Migration (never run at startup): writes the `(:ChatSession)-[:SPAWNED_BY]->(:ChatSession)`
    /// edge for every session whose `spawned_by` JSON names a parent session
    /// and that has no such edge yet (sessions created before the edge existed).
    /// Idempotent: a second run creates nothing. Returns the edges written.
    async fn backfill_spawned_by_edges(&self) -> Result<usize>;

    /// Inverse of the backfill: deletes only the anchors it created and nobody
    /// modified since (inferred, by system, added by the migration, version 1),
    /// with their journal entries. Returns how many.
    async fn revert_inferred_anchors(&self) -> Result<usize>;

    // ========================================================================
    // Chat event operations (WebSocket replay & persistence)
    // ========================================================================

    /// Store a batch of chat events for a session
    async fn store_chat_events(&self, session_id: Uuid, events: Vec<ChatEventRecord>)
        -> Result<()>;

    /// Store ONE `user_message` row together with the provenance of its author, in the
    /// SAME write: never a second write, which a stop between the two would lose after
    /// the message was acknowledged. A store that cannot do it atomically refuses (this
    /// default): the caller keeps the unattributed [`Self::store_chat_events`], and the
    /// provenance is never written apart. Existing callers are unchanged.
    async fn store_attributed_chat_event(
        &self,
        session_id: Uuid,
        event: crate::chat::provenance::AttributedChatEvent,
    ) -> Result<()> {
        let _ = (session_id, event);
        Err(anyhow::anyhow!(
            "this store cannot store an attributed chat event atomically"
        ))
    }

    /// The provenance stored with the event `event_id` of `session_id`: a private read,
    /// scoped to that pair (another session's event id answers `None`). `None` too for
    /// every event stored without a provenance, which is all the history. `Err` when two
    /// lines carry the pair (ambiguous) or the stored value is partial or invalid
    /// (`crate::chat::provenance::decode_stored_provenance`): never read as an absence.
    /// The ordinary readers of the trace (`get_chat_events*`) never carry it.
    async fn get_chat_event_provenance(
        &self,
        session_id: Uuid,
        event_id: Uuid,
    ) -> Result<Option<crate::chat::provenance::StoredProvenance>> {
        let _ = (session_id, event_id);
        Ok(None)
    }

    /// Get chat events for a session after a given sequence number (for replay)
    async fn get_chat_events(
        &self,
        session_id: Uuid,
        after_seq: i64,
        limit: i64,
    ) -> Result<Vec<ChatEventRecord>>;

    /// Get chat events for a session with offset-based pagination (for REST/MCP).
    async fn get_chat_events_paginated(
        &self,
        session_id: Uuid,
        offset: i64,
        limit: i64,
    ) -> Result<Vec<ChatEventRecord>>;

    /// Count total chat events for a session.
    async fn count_chat_events(&self, session_id: Uuid) -> Result<i64>;

    /// Grouped read for the attention derivation: the events needed to decide
    /// what is still pending, for ALL the given sessions in ONE query (never
    /// one query per session).
    ///
    /// Returns, ordered by `(session_id, seq)`: `permission_request`,
    /// `permission_decision`, `ask_user_question` (full payload) and
    /// `user_message` (payload blanked: only its `seq` matters here) and
    /// `session_error` (the CLI died).
    /// `input_request` is deliberately NOT read: it is a dead type, never
    /// emitted in production, and counting it would invent phantom requests.
    async fn get_attention_events(&self, session_ids: &[Uuid]) -> Result<Vec<ChatEventRecord>>;

    /// What each turn of a session ended with (its `result` events), in order: a long conversation holds megabytes of
    /// what its tools said, and none of it is read.
    async fn get_turn_results(&self, session_id: Uuid) -> Result<Vec<ChatEventRecord>>;

    /// Get the latest sequence number for a session (0 if no events)
    async fn get_latest_chat_event_seq(&self, session_id: Uuid) -> Result<i64>;

    /// Delete all chat events for a session
    async fn delete_chat_events(&self, session_id: Uuid) -> Result<()>;

    // ========================================================================
    // Chat DISCUSSED relations (ChatSession → Entity)
    // ========================================================================

    /// Add DISCUSSED relations between a chat session and entities (MERGE-based, idempotent).
    /// Each entity is `(entity_type, entity_id)`.
    async fn add_discussed(&self, session_id: Uuid, entities: &[(String, String)])
        -> Result<usize>;

    /// Get all entities discussed in a chat session, optionally scoped by project_id.
    async fn get_session_entities(
        &self,
        session_id: Uuid,
        project_id: Option<Uuid>,
    ) -> Result<Vec<DiscussedEntity>>;

    /// WorldModel predictive context (biomimicry T7):
    /// Get co-changers of files discussed in the last N sessions.
    async fn get_discussed_co_changers(
        &self,
        project_id: Uuid,
        max_sessions: i64,
        max_results: i64,
    ) -> Result<Vec<CoChanger>>;

    /// Backfill DISCUSSED relations on all existing sessions.
    /// Returns `(sessions_processed, entities_found, relations_created)`.
    async fn backfill_discussed(&self) -> Result<(usize, usize, usize)>;

    // ========================================================================
    // Chat ↔ Plan/Task/RFC linking (ASSOCIATED_WITH relation)
    // ========================================================================

    /// Create an ASSOCIATED_WITH relation between a ChatSession and a Task or Plan.
    /// Uses MERGE for idempotence. `entity_type` must be "Task" or "Plan".
    async fn create_associated_with(
        &self,
        session_id: Uuid,
        entity_type: &str,
        entity_id: Uuid,
        source: &str,
    ) -> Result<bool>;

    /// Get all linked plans, tasks, and RFCs for a chat session (dual-path query).
    async fn get_session_links(&self, session_id: Uuid) -> Result<LinkedSessionInfo>;

    /// Get all chat sessions linked to a plan (via AgentExecution + ASSOCIATED_WITH).
    async fn get_sessions_for_plan(&self, plan_id: Uuid) -> Result<Vec<SessionWithLinks>>;

    /// Get all chat sessions linked to a specific task.
    async fn get_sessions_for_task(&self, task_id: Uuid) -> Result<Vec<SessionWithLinks>>;

    /// Batch get linked session info for multiple sessions (avoids N+1).
    async fn get_session_links_batch(
        &self,
        session_ids: &[Uuid],
    ) -> Result<std::collections::HashMap<Uuid, LinkedSessionInfo>>;

    // ========================================================================
    // Session episodes (the episode a chat session leaves at its close)
    // ========================================================================

    /// Store the episode of a chat session, `episode.session` naming it. One per
    /// session: a later close of the same session (after a resume) replaces it.
    /// Written only while the session exists, in one statement, so a session deleted
    /// meanwhile never gets an orphan episode. `Ok(false)`: the session is gone, or
    /// the episode names no session.
    async fn save_session_episode(
        &self,
        episode: &crate::episodes::models::Episode,
    ) -> Result<bool>;

    /// The session episodes of a project, most recent close first.
    async fn list_session_episodes(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<crate::episodes::models::Episode>>;

    /// The root the agent ids are derived from (`crate::notes::provenance`): created on the
    /// first call, atomically, and the same on every call after — two first calls at
    /// once still agree on one root.
    async fn agent_identity_namespace(&self) -> Result<Uuid>;

    // ========================================================================
    // Episode embedding search (ReflexEngine)
    // ========================================================================

    /// Search episodes by embedding similarity (cosine).
    ///
    /// Returns up to `limit` episodes with their cosine similarity score (0.0-1.0).
    /// Used by the ReflexEngine for episode recall suggestions.
    ///
    /// Default implementation returns an empty vec (graceful fallback for
    /// implementations that don't support embedding search yet).
    async fn search_episodes_by_embedding(
        &self,
        _project_id: Uuid,
        _embedding: &[f32],
        _limit: usize,
    ) -> Result<Vec<(crate::episodes::models::Episode, f64)>> {
        Ok(Vec::new())
    }
    // ========================================================================
    // Conversation segments (episodic memory)
    // ========================================================================

    /// Stores (replacing) the conversation segments of a conversation.
    async fn put_segments(
        &self,
        conversation: &str,
        segments: &[crate::chat::provider::cognitive::segment::Segment],
    ) -> Result<()>;

    /// The stored conversation segments of a conversation, empty when none.
    async fn get_segments(
        &self,
        conversation: &str,
    ) -> Result<Vec<crate::chat::provider::cognitive::segment::Segment>>;

    /// Stores (replacing) the boundaries of a conversation.
    async fn put_boundaries(
        &self,
        conversation: &str,
        boundaries: &[crate::chat::provider::cognitive::segment::Boundary],
    ) -> Result<()>;

    /// The stored boundaries of a conversation, empty when none.
    async fn get_boundaries(
        &self,
        conversation: &str,
    ) -> Result<Vec<crate::chat::provider::cognitive::segment::Boundary>>;
}

// ============================================================================
// Auth domain
// ============================================================================

/// The auth domain: users and works-on relations, refresh tokens, and the
/// long-lived scoped tokens used by the remote MCP transport.
#[async_trait]
pub trait AuthStore: Send + Sync {
    // ========================================================================
    // User / Auth operations
    // ========================================================================

    /// Upsert a user (create or update). Returns the resulting UserNode.
    ///
    /// For OIDC users: MERGE on (auth_provider + external_id).
    /// For password users: MERGE on (auth_provider + email).
    async fn upsert_user(&self, user: &UserNode) -> Result<UserNode>;

    /// Get a user by internal ID
    async fn get_user_by_id(&self, id: Uuid) -> Result<Option<UserNode>>;

    /// Get a user by provider and external ID (for OIDC lookups)
    async fn get_user_by_provider_id(
        &self,
        provider: &str,
        external_id: &str,
    ) -> Result<Option<UserNode>>;

    /// Get a user by email and auth provider
    async fn get_user_by_email_and_provider(
        &self,
        email: &str,
        provider: &str,
    ) -> Result<Option<UserNode>>;

    /// Get a user by email (any provider)
    async fn get_user_by_email(&self, email: &str) -> Result<Option<UserNode>>;

    /// Create a password-authenticated user
    async fn create_password_user(
        &self,
        email: &str,
        name: &str,
        password_hash: &str,
    ) -> Result<UserNode>;

    /// List all users
    async fn list_users(&self) -> Result<Vec<UserNode>>;

    // ================================================================
    // Refresh Tokens
    // ================================================================

    /// Store a new refresh token (hashed) linked to a user, in the place of those of the same user that open nothing any
    /// more: a session leaves one behind each time it is renewed, every quarter of an hour.
    async fn create_refresh_token(
        &self,
        user_id: Uuid,
        token_hash: &str,
        expires_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<()>;

    /// Validate a refresh token by its hash. Returns the token if valid
    /// (not expired, not revoked).
    async fn validate_refresh_token(
        &self,
        token_hash: &str,
    ) -> Result<Option<crate::neo4j::models::RefreshTokenNode>>;

    /// Revoke a single refresh token by its hash.
    async fn revoke_refresh_token(&self, token_hash: &str) -> Result<bool>;

    /// Validate AND revoke a refresh token in a single round trip, returning the
    /// token and its user row (when it exists in the graph).
    ///
    /// This is the rotation path of `POST /auth/refresh`: one pool checkout
    /// instead of three, and no window where two concurrent refreshes both see
    /// the token as still valid. `None` covers unknown, expired and already-used
    /// tokens alike.
    async fn consume_refresh_token(
        &self,
        token_hash: &str,
    ) -> Result<
        Option<(
            crate::neo4j::models::RefreshTokenNode,
            Option<crate::neo4j::models::UserNode>,
        )>,
    >;

    /// Revoke all refresh tokens for a given user (e.g. on password change).
    async fn revoke_all_user_tokens(&self, user_id: Uuid) -> Result<u64>;

    // ========================================================================
    // Episode embedding search (ReflexEngine)
    // ========================================================================

    // ================================================================
    // MCP Tokens (long-lived, revocable, scoped — remote MCP transport)
    // ================================================================

    /// Record a newly issued MCP token (keyed by its JWT `jti` claim).
    async fn create_mcp_token(
        &self,
        user_id: Uuid,
        jti: &str,
        label: &str,
        scope: &str,
        expires_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<()>;

    /// Check whether an MCP token (by `jti`) exists, is not revoked, and is
    /// not expired.
    async fn is_mcp_token_active(&self, jti: &str) -> Result<bool>;

    /// Revoke a single MCP token by `jti` (scoped to its owning user).
    async fn revoke_mcp_token(&self, user_id: Uuid, jti: &str) -> Result<bool>;

    /// List all MCP tokens for a user (inventory; includes revoked/expired).
    async fn list_mcp_tokens(
        &self,
        user_id: Uuid,
    ) -> Result<Vec<crate::neo4j::models::McpTokenNode>>;

    /// Permanently remove a user's dead MCP token records (revoked or
    /// expired). Never removes an active token. Returns the count removed.
    async fn purge_mcp_tokens(&self, user_id: Uuid) -> Result<u64>;
}

// ============================================================================
// Persona domain
// ============================================================================

/// The persona domain: the living personas, what they know, the files and
/// notes they are attached to, and the matching that links them to new work.
#[async_trait]
pub trait PersonaStore: Send + Sync {
    /// Create a new persona node. If project_id is Some, links it via BELONGS_TO.
    async fn create_persona(&self, persona: &PersonaNode) -> Result<()>;
    /// Get a persona by ID.
    async fn get_persona(&self, id: Uuid) -> Result<Option<PersonaNode>>;
    /// Update a persona node (replaces all mutable fields).
    async fn update_persona(&self, persona: &PersonaNode) -> Result<()>;
    /// Delete a persona and all its relationships.
    /// Returns true if the persona existed and was deleted.
    async fn delete_persona(&self, id: Uuid) -> Result<bool>;
    /// A page of the personas that are wanted, and how many there are in all.
    async fn list_personas_among(
        &self,
        wanted: &PersonasWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PersonaNode>, usize)>;
    /// List personas for a project with optional status filter and pagination.
    /// Returns (personas, total_count).
    async fn list_personas(
        &self,
        project_id: Uuid,
        status: Option<PersonaStatus>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PersonaNode>, usize)> {
        let wanted = PersonasWanted {
            projects: &[project_id],
            status,
            ..Default::default()
        };
        self.list_personas_among(&wanted, limit, offset).await
    }
    /// List global personas (project_id IS NULL) — portable personas.
    async fn list_global_personas(&self) -> Result<Vec<PersonaNode>> {
        let wanted = PersonasWanted {
            global: true,
            ..Default::default()
        };
        // Neo4j counts in i64.
        let (all, _) = self
            .list_personas_among(&wanted, i64::MAX as usize, 0)
            .await?;
        Ok(all)
    }
    /// How much each of these knows. One that is not there is not in the answer.
    async fn what_personas_know(&self, personas: &[Uuid]) -> Result<HashMap<Uuid, Knows>>;
    /// The files of a project that its analysis put together, by path.
    async fn get_community_files(&self, project_id: Uuid, community_id: i64)
        -> Result<Vec<String>>;
    /// Add MASTERS relation: Persona -> Skill
    async fn add_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> Result<()>;
    /// Remove MASTERS relation: Persona -> Skill
    async fn remove_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> Result<()>;
    /// Add FOLLOWS relation: Persona -> Protocol
    async fn add_persona_protocol(&self, persona_id: Uuid, protocol_id: Uuid) -> Result<()>;
    /// Remove FOLLOWS relation: Persona -> Protocol
    async fn remove_persona_protocol(&self, persona_id: Uuid, protocol_id: Uuid) -> Result<()>;
    /// Increment activation_count and update last_activated for a Persona.
    async fn increment_persona_activation(&self, persona_id: Uuid) -> Result<()>;
    /// Add SCOPED_TO relation: Persona -> FeatureGraph
    async fn set_persona_feature_graph(
        &self,
        persona_id: Uuid,
        feature_graph_id: Uuid,
    ) -> Result<()>;
    /// Remove SCOPED_TO relation: Persona -> FeatureGraph
    async fn remove_persona_feature_graph(&self, persona_id: Uuid) -> Result<()>;
    /// Add KNOWS relation: Persona -> File (with weight)
    async fn add_persona_file(&self, persona_id: Uuid, file_path: &str, weight: f64) -> Result<()>;
    /// Remove KNOWS relation: Persona -> File
    async fn remove_persona_file(&self, persona_id: Uuid, file_path: &str) -> Result<()>;
    /// Add KNOWS relation: Persona -> Function (with weight)
    async fn add_persona_function(
        &self,
        persona_id: Uuid,
        function_id: &str,
        weight: f64,
    ) -> Result<()>;
    /// Remove KNOWS relation: Persona -> Function
    async fn remove_persona_function(&self, persona_id: Uuid, function_id: &str) -> Result<()>;
    /// Add USES relation: Persona -> Note (with weight)
    async fn add_persona_note(&self, persona_id: Uuid, note_id: Uuid, weight: f64) -> Result<()>;
    /// Remove USES relation: Persona -> Note
    async fn remove_persona_note(&self, persona_id: Uuid, note_id: Uuid) -> Result<()>;
    /// Add USES relation: Persona -> Decision (with weight)
    async fn add_persona_decision(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> Result<()>;
    /// Remove USES relation: Persona -> Decision
    async fn remove_persona_decision(&self, persona_id: Uuid, decision_id: Uuid) -> Result<()>;
    /// Add EXTENDS relation: child Persona -> parent Persona
    async fn add_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> Result<()>;
    /// Remove EXTENDS relation: child Persona -> parent Persona
    async fn remove_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> Result<()>;
    /// Assemble the full knowledge subgraph for a persona.
    /// Includes all KNOWS, USES, MASTERS, FOLLOWS, SCOPED_TO, EXTENDS entities.
    async fn get_persona_subgraph(&self, persona_id: Uuid) -> Result<PersonaSubgraph>;
    /// Find personas that KNOW a given file (for activation by file match).
    /// Returns (persona, weight) sorted by weight descending.
    async fn find_personas_for_file(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> Result<Vec<(PersonaNode, f64)>>;
    /// Load ALL persona KNOWS relations for a project in a single query.
    /// Returns Vec<(PersonaNode, file_path, weight)> for building a complete
    /// PersonaFileIndex without cold-start issues.
    async fn get_all_persona_knows(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(PersonaNode, String, f64)>>;
    /// Maintain all personas for a project: decay weights, prune, recalculate cohesion.
    /// Returns (decayed_count, pruned_count, personas_updated).
    async fn maintain_personas(&self, project_id: Uuid) -> Result<(usize, usize, usize)>;
    /// Detect potential personas from Louvain communities.
    async fn detect_personas(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<crate::neo4j::persona::PersonaProposal>>;
    /// Find personas adjacent to a file (same dir or 1-hop IMPORTS).
    async fn find_adjacent_personas(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, String)>>;
    /// Find personas relevant to a note based on KNOWS file overlap.
    async fn find_relevant_personas_for_note(
        &self,
        file_paths: &[String],
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, f64)>>;
    /// Find personas relevant to a decision based on KNOWS overlap with AFFECTS entities.
    async fn find_relevant_personas_for_decision(
        &self,
        decision_id: Uuid,
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, f64)>>;
    /// Auto-link a note to an active persona (growth hook).
    async fn auto_link_note_to_persona(
        &self,
        persona_id: Uuid,
        note_id: Uuid,
        weight: f64,
    ) -> Result<()>;
    /// Auto-link a decision to an active persona (growth hook).
    async fn auto_link_decision_to_persona(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> Result<()>;
    /// Auto-link a file to an active persona (growth hook).
    async fn auto_link_file_to_persona(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> Result<()>;
    /// Compute affinity between two personas for merge detection.
    async fn compute_persona_affinity(
        &self,
        persona_a: Uuid,
        persona_b: Uuid,
    ) -> Result<crate::neo4j::persona::PersonaAffinityScore>;
    /// Merge persona B into persona A: transfer all KNOWS/USES, then delete B.
    async fn merge_personas(&self, keep_id: Uuid, merge_id: Uuid) -> Result<()>;
    /// Find personas linked via strong SYNAPSE connections between their USES notes.
    async fn find_synapse_linked_personas(
        &self,
        persona_id: Uuid,
    ) -> Result<Vec<(Uuid, String, f64)>>;
}

// ============================================================================
// Skill domain
// ============================================================================

/// The skill domain: skills, their members and activations, and the published
/// skills other projects can import.
#[async_trait]
pub trait SkillStore: Send + Sync {
    /// Create a new skill node with its BELONGS_TO relationship to project.
    async fn create_skill(&self, skill: &SkillNode) -> Result<()>;
    /// Get a skill by ID.
    async fn get_skill(&self, id: Uuid) -> Result<Option<SkillNode>>;
    /// Update a skill node (replaces all mutable fields).
    async fn update_skill(&self, skill: &SkillNode) -> Result<()>;
    /// Re-scope a skill: `None` makes it transverse, `Some(pid)` attaches it.
    ///
    /// Moves the `BELONGS_TO` edge (never adds a second one) and writes
    /// `project_id` in the same transaction, so a node is never left claiming a
    /// project it is not attached to.
    async fn rescope_skill(&self, skill_id: Uuid, project_id: Option<Uuid>) -> Result<()>;
    /// Delete a skill and all its relationships (CONTAINS, COVERS, BELONGS_TO).
    /// Returns true if the skill existed and was deleted.
    async fn delete_skill(&self, id: Uuid) -> Result<bool>;
    /// A page of the skills that are wanted, and how many there are in all.
    async fn list_skills_among(
        &self,
        wanted: &SkillsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<SkillNode>, usize)>;
    /// List skills for a project with optional status filter and pagination.
    /// Returns (skills, total_count).
    async fn list_skills(
        &self,
        project_id: Option<Uuid>,
        status: Option<SkillStatus>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<SkillNode>, usize)> {
        let wanted = SkillsWanted {
            projects: project_id.as_slice(),
            status,
            ..Default::default()
        };
        self.list_skills_among(&wanted, limit, offset).await
    }
    /// Get all member notes and decisions for a skill.
    async fn get_skill_members(&self, skill_id: Uuid) -> Result<(Vec<Note>, Vec<DecisionNode>)>;
    /// Add a note or decision as a member of a skill.
    /// `entity_type` must be "note" or "decision".
    /// Uses MERGE for idempotence — calling twice is safe.
    async fn add_skill_member(
        &self,
        skill_id: Uuid,
        entity_type: &str,
        entity_id: Uuid,
    ) -> Result<()>;
    /// Remove a member (note or decision) from a skill.
    /// Returns true if the relationship existed and was removed.
    async fn remove_skill_member(
        &self,
        skill_id: Uuid,
        entity_type: &str,
        entity_id: Uuid,
    ) -> Result<bool>;
    /// Remove all members (notes and decisions) from a skill.
    /// Used during evolution to clean up relationships before archiving.
    /// Returns the number of relationships removed.
    async fn remove_all_skill_members(&self, skill_id: Uuid) -> Result<i64>;
    /// Get all skills that contain a given note as member.
    async fn get_skills_for_note(&self, note_id: Uuid) -> Result<Vec<SkillNode>>;
    /// Get all skills belonging to a project (convenience for list without pagination).
    async fn get_skills_for_project(&self, project_id: Uuid) -> Result<Vec<SkillNode>>;
    /// Delete a project's archived skills that nothing references anymore
    /// (no member, persona, protocol, execution…) and that were archived
    /// before `archived_before`. Returns how many were deleted.
    async fn purge_archived_empty_skills(
        &self,
        _project_id: Uuid,
        _archived_before: chrono::DateTime<chrono::Utc>,
    ) -> Result<i64> {
        Ok(0)
    }
    /// Every non-archived skill of a project, uncapped.
    ///
    /// Skill evolution MUST compare new clusters against this set: the
    /// capped, energy-ordered `get_skills_for_project` lets archived skills
    /// crowd live ones out of the snapshot on large projects, and every
    /// cluster then gets re-created as a New skill on each pass.
    async fn get_live_skills_for_project(&self, project_id: Uuid) -> Result<Vec<SkillNode>> {
        Ok(self
            .get_skills_for_project(project_id)
            .await?
            .into_iter()
            .filter(|s| s.status != crate::skills::SkillStatus::Archived)
            .collect())
    }
    /// Activate a skill: collect member notes (above min energy) and relevant
    /// decisions, assemble context text. Returns the full activation payload.
    async fn activate_skill(&self, skill_id: Uuid, query: &str) -> Result<ActivatedSkillContext>;
    /// Increment a skill's activation_count and update last_activated.
    /// Used by hook activation paths (fire-and-forget, best-effort).
    async fn increment_skill_activation(&self, skill_id: Uuid) -> Result<()>;
    /// Match skills by evaluating trigger patterns against an input string.
    /// Returns matching skills with their confidence scores, sorted descending.
    /// Only matches Active/Emerging skills with reliable triggers.
    /// Rank the competences that answer `query`, transverse library included.
    ///
    /// Default implementation, composed from two methods every store already
    /// has — `list_skills` for the candidates, `match_skills_by_trigger` for the
    /// trigger channel — and fused by [`crate::skills::activation::rank_skills`].
    ///
    /// Deliberately not implemented per store: the ordering is the whole
    /// contract, so there is exactly one implementation, and the in-memory mock
    /// exercises the very code the Neo4j path runs.
    ///
    /// `project_id` follows the listing convention: `None` ranks the transverse
    /// library alone, `Some(pid)` ranks that project's competences **and** the
    /// transverse ones.
    async fn search_skills(
        &self,
        project_id: Option<Uuid>,
        query: &str,
        limit: usize,
    ) -> Result<Vec<crate::skills::activation::SkillMatch>> {
        self.search_skills_with_affinity(
            project_id,
            query,
            limit,
            &std::collections::HashMap::new(),
        )
        .await
    }
    /// Same ranking, with the note-affinity channel supplied by the caller.
    ///
    /// `affinity` maps a skill id to how strongly the query matched that skill's
    /// **member notes** (max over the matching notes, normalised to 0..1). It is a
    /// parameter rather than something read here because it needs the note search,
    /// which lives above the store: the store has no embedding provider.
    ///
    /// The channel matters for the transverse library: a competence whose name
    /// says nothing about the question ("UI/UX — design front" for "flake de test
    /// frontend") still scores, because its *notes* match.
    async fn search_skills_with_affinity(
        &self,
        project_id: Option<Uuid>,
        query: &str,
        limit: usize,
        affinity: &std::collections::HashMap<Uuid, f64>,
    ) -> Result<Vec<crate::skills::activation::SkillMatch>> {
        let (candidates, _) = self
            .list_skills(
                project_id,
                Some(crate::skills::models::SkillStatus::Active),
                500,
                0,
            )
            .await?;
        let triggered = self.match_skills_by_trigger(project_id, query).await?;
        Ok(crate::skills::activation::rank_skills(
            &candidates,
            &triggered,
            affinity,
            limit,
        ))
    }
    async fn match_skills_by_trigger(
        &self,
        project_id: Option<Uuid>,
        input: &str,
    ) -> Result<Vec<(SkillNode, f64)>>;
    /// Create or update a published skill in the registry.
    async fn upsert_published_skill(
        &self,
        published: &crate::skills::registry::PublishedSkill,
    ) -> Result<()>;
    /// Get a published skill by ID.
    async fn get_published_skill(
        &self,
        id: Uuid,
    ) -> Result<Option<crate::skills::registry::PublishedSkill>>;
    /// Search published skills with optional filters.
    /// Returns (matching entries, total count).
    async fn search_published_skills(
        &self,
        query: Option<&str>,
        min_trust: Option<f64>,
        tags: Option<&[String]>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<crate::skills::registry::PublishedSkill>, usize)>;
    /// Increment the import count for a published skill.
    async fn increment_published_skill_imports(&self, id: Uuid) -> Result<()>;
    /// Create a USED_SKILL relationship from AgentExecution to Skill.
    async fn create_used_skill_relation(
        &self,
        agent_execution_id: Uuid,
        skill_id: Uuid,
        result: &str,
    ) -> Result<()>;
    // ========================================================================
    // Skill Registry
    // ========================================================================
}

// ============================================================================
// ProtocolStore
// ============================================================================

/// The protocol domain: RFCs and their lifecycle FSM.
#[async_trait]
pub trait ProtocolStore: Send + Sync {
    // ========================================================================
    // Protocol operations (Pattern Federation)
    // ========================================================================

    /// Create a new protocol with its BELONGS_TO relationship to project.
    /// Also creates HAS_STATE and HAS_TRANSITION relationships for sub-entities.
    async fn upsert_protocol(&self, protocol: &Protocol) -> Result<()>;

    /// Get a protocol by ID, including its states and transitions.
    async fn get_protocol(&self, id: Uuid) -> Result<Option<Protocol>>;

    /// List protocols for a project with optional category filter and pagination.
    /// Returns (protocols, total_count).
    ///
    /// The scope rule is the one of the transverse library, the same skills follow: with
    /// a project, the listing is that project's protocols PLUS the instance's transverse
    /// ones (`project_id IS NULL`), and never another project's; with no project, the
    /// transverse set alone. `total_count` counts what the listing covers, transverse
    /// protocols included — it is NOT the size of one project's own set, so a caller that
    /// wants that count filters on `project_id` itself.
    async fn list_protocols(
        &self,
        project_id: Option<Uuid>,
        category: Option<crate::protocol::ProtocolCategory>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Protocol>, usize)> {
        let wanted = ProtocolsWanted {
            projects: project_id.as_slice(),
            category,
            ..Default::default()
        };
        self.list_protocols_among(&wanted, limit, offset).await
    }

    /// A page of the protocols that are wanted, and how many there are in all.
    async fn list_protocols_among(
        &self,
        wanted: &ProtocolsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<Protocol>, usize)>;

    /// What each of these is made of, and how it went last. One that is not there is not in the answer.
    async fn what_protocols_hold(&self, protocols: &[Uuid]) -> Result<HashMap<Uuid, Holds>>;

    /// What each of these is called.
    async fn protocol_names(&self, protocols: &[Uuid]) -> Result<HashMap<Uuid, String>>;

    /// Delete a protocol and all its states, transitions, and relationships.
    /// Returns true if the protocol existed and was deleted.
    async fn delete_protocol(&self, id: Uuid) -> Result<bool>;

    /// Upsert a protocol state and create its HAS_STATE relationship.
    async fn upsert_protocol_state(&self, state: &ProtocolState) -> Result<()>;

    /// Get all states for a protocol.
    async fn get_protocol_states(&self, protocol_id: Uuid) -> Result<Vec<ProtocolState>>;

    /// Check if a protocol with the given name already exists in the project.
    /// Returns the existing protocol's UUID if found.
    async fn get_protocol_by_name_and_project(
        &self,
        name: &str,
        project_id: Uuid,
    ) -> Result<Option<Uuid>>;

    /// Delete a protocol state and its relationships.
    async fn delete_protocol_state(&self, state_id: Uuid) -> Result<bool>;

    /// Upsert a protocol transition and create its HAS_TRANSITION relationship.
    async fn upsert_protocol_transition(&self, transition: &ProtocolTransition) -> Result<()>;

    /// Get all transitions for a protocol.
    async fn get_protocol_transitions(&self, protocol_id: Uuid) -> Result<Vec<ProtocolTransition>>;

    /// Delete a protocol transition.
    async fn delete_protocol_transition(&self, transition_id: Uuid) -> Result<bool>;
}

// ============================================================================
// FederationStore
// ============================================================================

/// The federation domain: remote MCP servers, their resources and tools as graph entities.
#[async_trait]
pub trait FederationStore: Send + Sync {
    // ========================================================================
    // MCP Federation operations
    // ========================================================================

    /// Create an MCP server node
    async fn create_mcp_server(&self, server: &McpServerNode) -> Result<()>;

    /// Get an MCP server by UUID
    async fn get_mcp_server(&self, id: Uuid) -> Result<Option<McpServerNode>>;

    /// List MCP servers for a project
    async fn list_mcp_servers(&self, project_id: Uuid) -> Result<Vec<McpServerNode>>;

    /// List ALL MCP servers across all projects (used for startup bootstrap)
    async fn list_all_mcp_servers(&self) -> Result<Vec<McpServerNode>>;

    /// Delete an MCP server and its tools
    async fn delete_mcp_server(&self, id: Uuid) -> Result<()>;

    /// Delete an MCP server by its string server_id (e.g. "discord")
    async fn delete_mcp_server_by_server_id(&self, server_id: &str) -> Result<()>;

    /// Update MCP server connection status
    async fn update_mcp_server_status(&self, id: Uuid, status: &str) -> Result<()>;

    /// Create an MCP tool node
    async fn create_mcp_tool(&self, tool: &McpToolNode) -> Result<()>;

    /// List tools for an MCP server
    async fn list_mcp_tools_for_server(&self, server_id: &str) -> Result<Vec<McpToolNode>>;

    /// Delete all tools for an MCP server
    async fn delete_mcp_tools_for_server(&self, server_id: &str) -> Result<()>;
}

// ============================================================================
// ProtocolRunStore
// ============================================================================

/// The protocol-run domain: FSM execution state and the dynamic states a generator produces.
#[async_trait]
pub trait ProtocolRunStore: Send + Sync {
    // ========================================================================
    // ProtocolRun operations (FSM Runtime)
    // ========================================================================

    /// Create a new protocol run node with INSTANCE_OF relationship to its protocol.
    async fn create_protocol_run(&self, run: &ProtocolRun) -> Result<()>;

    /// Get a protocol run by ID.
    async fn get_protocol_run(&self, run_id: Uuid) -> Result<Option<ProtocolRun>>;

    /// Update an existing protocol run (current_state, states_visited, status, etc.).
    /// On success, bumps `run.version` in-place to match the persisted value.
    /// Returns `OptimisticLockError` if the run was modified concurrently.
    async fn update_protocol_run(&self, run: &mut ProtocolRun) -> Result<()>;

    /// List protocol runs for a protocol with optional status filter and pagination.
    /// Returns (runs, total_count).
    async fn list_protocol_runs(
        &self,
        protocol_id: Uuid,
        status: Option<RunStatus>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<ProtocolRun>, usize)>;

    /// List protocol runs across ALL protocols (cross-cutting), newest first.
    ///
    /// `project_id` wins over `workspace_slug`; with neither, every project is
    /// included. A run is of the project that it was started in, else of that of
    /// its protocol. Returns (page, total).
    async fn list_all_protocol_runs(
        &self,
        status: Option<RunStatus>,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<ProtocolRun>, usize)>;

    /// List child runs for a given parent run.
    async fn list_child_runs(&self, parent_run_id: Uuid) -> Result<Vec<ProtocolRun>>;

    /// Count children for a given run.
    async fn count_child_runs(&self, parent_run_id: Uuid) -> Result<usize>;

    /// Get the full run tree rooted at a given run (recursive, depth limit 5).
    /// Returns root + all descendants, ordered by depth then started_at.
    async fn get_run_tree(&self, root_run_id: Uuid) -> Result<Vec<ProtocolRun>>;

    /// Delete a protocol run.
    /// Returns true if the run existed and was deleted.
    async fn delete_protocol_run(&self, run_id: Uuid) -> Result<bool>;

    /// Create a PRODUCED_DURING relation between a Note/Decision and a ProtocolRun.
    /// entity_type must be "Note" or "Decision".
    async fn create_produced_during(
        &self,
        entity_type: &str,
        entity_id: Uuid,
        run_id: Uuid,
    ) -> Result<bool>;

    /// Get all notes and decisions produced during a protocol run.
    async fn get_run_outcomes(
        &self,
        run_id: Uuid,
    ) -> Result<Vec<crate::neo4j::protocol::ProducedArtefact>>;

    /// Find the most recently started active (running) protocol run for a project.
    async fn find_active_run_for_project(&self, project_id: Uuid) -> Result<Option<Uuid>>;

    /// Persist a ReasoningTree to Neo4j as a PersistedReasoningTree node.
    /// Optionally links it to an entity via REASONING_FOR relation.
    async fn persist_reasoning_tree(
        &self,
        tree: &crate::reasoning::ReasoningTree,
        linked_entity_type: Option<&str>,
        linked_entity_id: Option<Uuid>,
    ) -> Result<Uuid>;

    /// Get the ID of a persisted reasoning tree linked to a protocol run.
    async fn get_run_reasoning_tree_id(&self, run_id: Uuid) -> Result<Option<Uuid>>;

    /// List completed protocol runs for a project (most recent first).
    async fn list_completed_runs_for_project(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<crate::protocol::models::ProtocolRun>>;

    // ========================================================================
    // RuntimeState operations (Generator-produced dynamic states)
    // ========================================================================

    /// Create a new RuntimeState node with HAS_RUNTIME_STATE and GENERATED_BY relationships.
    async fn create_runtime_state(&self, state: &RuntimeState) -> Result<()>;

    /// Get all RuntimeStates for a protocol run, ordered by index.
    async fn get_runtime_states(&self, run_id: Uuid) -> Result<Vec<RuntimeState>>;

    /// Delete all RuntimeStates for a protocol run.
    async fn delete_runtime_states(&self, run_id: Uuid) -> Result<()>;
}

// ============================================================================
// PlanRunStore
// ============================================================================

/// The plan-run domain: what the autonomous runner executes, task by task.
#[async_trait]
pub trait PlanRunStore: Send + Sync {
    // ========================================================================
    // PlanRun operations (Runner execution state)
    // ========================================================================

    /// Create a new PlanRun node linked to a Plan via (:PlanRun)-[:RUNS]->(:Plan).
    async fn create_plan_run(&self, state: &crate::runner::RunnerState) -> Result<()>;

    /// Update an existing PlanRun with current execution state.
    async fn update_plan_run(&self, state: &crate::runner::RunnerState) -> Result<()>;

    /// Get a PlanRun by its run_id.
    async fn get_plan_run(&self, run_id: Uuid) -> Result<Option<crate::runner::RunnerState>>;

    /// List all PlanRuns with status=Running (for crash recovery at boot).
    async fn list_active_plan_runs(&self) -> Result<Vec<crate::runner::RunnerState>>;

    /// List all PlanRuns across all plans, ordered by started_at desc.
    /// If `workspace_slug` is provided, only returns runs for plans belonging to
    /// projects in that workspace.
    async fn list_all_plan_runs(
        &self,
        limit: i64,
        offset: i64,
        status: Option<&str>,
        workspace_slug: Option<&str>,
    ) -> Result<Vec<crate::runner::RunnerState>>;

    /// List all PlanRuns for a given plan, ordered by started_at desc.
    async fn list_plan_runs(
        &self,
        plan_id: Uuid,
        limit: i64,
    ) -> Result<Vec<crate::runner::RunnerState>>;

    // ── Triggers ──────────────────────────────────────────────────────────

    /// Create a trigger node linked to a plan via (:Trigger)-[:TRIGGERS]->(:Plan).
    async fn create_trigger(
        &self,
        trigger: &crate::runner::Trigger,
    ) -> Result<crate::runner::Trigger>;

    /// Get a trigger by its UUID.
    async fn get_trigger(&self, trigger_id: Uuid) -> Result<Option<crate::runner::Trigger>>;

    /// List all triggers for a given plan.
    async fn list_triggers(&self, plan_id: Uuid) -> Result<Vec<crate::runner::Trigger>>;

    /// Disable a trigger, with the reason when the system does it (`None`:
    /// someone disabled it). The only way back is [`Self::enable_trigger_as`],
    /// which records who enables it: there is no enable without an author.
    async fn disable_trigger(
        &self,
        trigger_id: Uuid,
        reason: Option<&str>,
    ) -> Result<Option<crate::runner::Trigger>>;

    /// Record that a third-party session wrote `content` (the plan itself, or
    /// one of its tasks, steps, constraints or decisions): the plan it belongs
    /// to gets `third_party_written_at = now`. Returns that plan, `None` when
    /// the content belongs to no plan (or does not exist).
    async fn mark_third_party_write(
        &self,
        content: crate::runner::PlanContent,
    ) -> Result<Option<Uuid>>;

    /// When a third-party session last wrote the plan or its content (see
    /// [`Self::mark_third_party_write`]); `None` if never.
    async fn plan_third_party_written_at(
        &self,
        plan_id: Uuid,
    ) -> Result<Option<chrono::DateTime<chrono::Utc>>>;

    /// Delete a trigger by its UUID.
    async fn delete_trigger(&self, trigger_id: Uuid) -> Result<()>;

    /// Record a trigger firing event (`fire_count` + 1). `last_fired` is left
    /// to [`Self::reserve_trigger_signal`]: a firing refused before the
    /// reservation consumes no cooldown.
    async fn record_trigger_firing(&self, firing: &crate::runner::TriggerFiring) -> Result<()>;

    /// Enable a trigger and record `author` as the identity its runs start as,
    /// in one write. `None` when there is no such trigger.
    async fn enable_trigger_as(
        &self,
        trigger_id: Uuid,
        author: &crate::runner::TriggerAuthor,
    ) -> Result<Option<crate::runner::Trigger>>;

    /// Reserve the signal `key` of trigger `trigger_id`, atomically, across
    /// instances: `Reserved` for the one caller that sees `key` for the first
    /// time (one `TriggerSignal` per key, kept 24 h) AND finds the trigger out
    /// of its `cooldown_secs` — `last_fired` then moves to now in the same
    /// write; `Duplicate` when `key` was already reserved (or no such trigger);
    /// `Cooldown` when the trigger fired less than `cooldown_secs` ago.
    async fn reserve_trigger_signal(
        &self,
        trigger_id: Uuid,
        key: &str,
        cooldown_secs: u64,
    ) -> Result<crate::runner::SignalReservation>;

    /// List all triggers across all plans, optionally filtered by type.
    async fn list_all_triggers(
        &self,
        trigger_type: Option<&str>,
    ) -> Result<Vec<crate::runner::Trigger>>;

    /// List trigger firings for a given trigger, ordered by fired_at desc.
    async fn list_trigger_firings(
        &self,
        trigger_id: Uuid,
        limit: i64,
    ) -> Result<Vec<crate::runner::TriggerFiring>>;

    /// Journalise une livraison reçue (accepted ou rejected), sans son corps.
    async fn record_external_event(&self, event: &crate::ingress::ExternalEvent) -> Result<()>;

    /// Derniers événements externes journalisés pour un déclencheur, le plus récent d'abord.
    async fn list_external_events(
        &self,
        trigger_id: Uuid,
        limit: i64,
    ) -> Result<Vec<crate::ingress::ExternalEvent>>;

    /// Réserve la livraison `delivery_key` pour `trigger_id`: `true` au premier appel, `false` au rejeu.
    async fn claim_external_delivery(&self, trigger_id: Uuid, delivery_key: &str) -> Result<bool>;

    /// Libère une réservation de livraison (la livraison n'a pas pu être journalisée) :
    /// une relivraison sera de nouveau acceptée. `true` si une réservation existait.
    async fn release_external_delivery(&self, trigger_id: Uuid, delivery_key: &str)
        -> Result<bool>;

    /// Purge les événements externes reçus avant `before` (rétention). Rend le nombre
    /// d'événements supprimés. Les réservations de livraison sont conservées (sans
    /// elles, un corps signé capturé redeviendrait rejouable).
    async fn purge_external_events_before(
        &self,
        before: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64>;

    // ── AgentExecution ──────────────────────────────────────────────────────

    /// Create an AgentExecution node linked to a PlanRun and Task.
    async fn create_agent_execution(
        &self,
        ae: &crate::neo4j::agent_execution::AgentExecutionNode,
    ) -> Result<()>;

    /// Update an existing AgentExecution with final results.
    async fn update_agent_execution(
        &self,
        ae: &crate::neo4j::agent_execution::AgentExecutionNode,
    ) -> Result<()>;

    /// Get all AgentExecution nodes for a given PlanRun.
    async fn get_agent_executions_for_run(
        &self,
        run_id: Uuid,
    ) -> Result<Vec<crate::neo4j::agent_execution::AgentExecutionNode>>;

    /// Record the per-check verification result on one execution.
    ///
    /// A narrow write on purpose: verification runs after the attempt is
    /// closed, so rewriting the whole node from a stale copy would race with
    /// the close and could put `status` back to `running`.
    async fn record_agent_execution_verification(
        &self,
        agent_execution_id: Uuid,
        verification_json: &str,
    ) -> Result<()>;

    /// Every AgentExecution still `running`, across all runs (oldest first).
    ///
    /// Used by the reconciliation sweep to close the ones whose process is gone.
    async fn list_running_agent_executions(
        &self,
    ) -> Result<Vec<crate::neo4j::agent_execution::AgentExecutionNode>>;

    /// Cost, tokens, first-attempt verification and median duration of the
    /// executions started in `[from, to)`, one row per `group_by` key (B35).
    /// Marginal and notional amounts are summed apart and an unknown cost is
    /// counted, never summed (A21). Sorted by key.
    async fn agent_execution_cost_breakdown(
        &self,
        group_by: crate::neo4j::agent_execution::CostGroupBy,
        from: chrono::DateTime<chrono::Utc>,
        to: chrono::DateTime<chrono::Utc>,
    ) -> Result<Vec<crate::neo4j::agent_execution::CostBreakdownRow>>;

    // ========================================================================
    // rs-stats data providers — bulk metric retrieval for statistical analysis
    // ========================================================================

    /// Fetch all PageRank values for a project as a flat vector.
    async fn get_all_pagerank_values(&self, project_id: Uuid) -> Result<Vec<f64>>;

    /// Fetch risk scores grouped by community (for ANOVA analysis).
    async fn get_community_risk_vectors(&self, project_id: Uuid) -> Result<Vec<Vec<f64>>>;

    /// Fetch all risk scores for a project as a flat vector.
    async fn get_all_risk_score_values(&self, project_id: Uuid) -> Result<Vec<f64>>;
}

// ============================================================================
// SharingStore
// ============================================================================

/// The sharing domain: what a project exposes, to whom, under which consent.
#[async_trait]
pub trait SharingStore: Send + Sync {
    // ========================================================================
    // Sharing & Privacy operations (RFC Privacy MVP)
    // ========================================================================

    /// Get the sharing policy for a project. Returns None if no policy is set.
    async fn get_sharing_policy(
        &self,
        project_id: Uuid,
    ) -> Result<Option<crate::episodes::distill_models::SharingPolicy>>;

    /// Update the sharing policy for a project.
    async fn update_sharing_policy(
        &self,
        project_id: Uuid,
        policy: &crate::episodes::distill_models::SharingPolicy,
    ) -> Result<()>;

    /// Get the sharing consent for a note.
    async fn get_sharing_consent(
        &self,
        note_id: Uuid,
    ) -> Result<crate::episodes::distill_models::SharingConsent>;

    /// Update the sharing consent for a note.
    async fn update_sharing_consent(
        &self,
        note_id: Uuid,
        consent: &crate::episodes::distill_models::SharingConsent,
    ) -> Result<()>;

    /// Set the sharing consent of a decision (`NotSet` for every pre-existing one).
    async fn update_decision_sharing_consent(
        &self,
        decision_id: Uuid,
        consent: &crate::episodes::distill_models::SharingConsent,
    ) -> Result<()>;

    /// Count notes per consent value, optionally for one project. Measures the
    /// real `NotSet` population (read-only; no data is changed).
    async fn count_notes_by_consent(
        &self,
        project_id: Option<Uuid>,
    ) -> Result<crate::episodes::distill_models::ConsentCounts>;

    /// Create a sharing event (audit trail).
    async fn create_sharing_event(
        &self,
        event: &crate::episodes::distill_models::SharingEvent,
    ) -> Result<()>;

    /// The sharing events that a project's history tells, newest first: its own, and those written
    /// before an event said its project.
    async fn list_sharing_events(
        &self,
        project_id: Uuid,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<crate::episodes::distill_models::SharingEvent>>;

    /// Persist a signed tombstone to the graph.
    async fn persist_tombstone(
        &self,
        tombstone: &crate::reception::anchor::SignedTombstone,
    ) -> Result<()>;

    /// List all persisted tombstones.
    async fn list_tombstones(&self) -> Result<Vec<crate::reception::anchor::SignedTombstone>>;

    /// Check if a content hash has been tombstoned.
    async fn is_tombstoned(&self, content_hash: &str) -> Result<bool>;
}

// ============================================================================
// FeatureGraphStore
// ============================================================================

/// The feature-graph domain: the cross-cutting features a project declares, their code anchors and their similarity.
#[async_trait]
pub trait FeatureGraphStore: Send + Sync {
    // ================================================================
    // Feature Graphs
    // ================================================================

    /// Create a feature graph, under a project that is there.
    async fn create_feature_graph(&self, graph: &FeatureGraphNode) -> Result<()>;

    /// Get a feature graph by ID (without entities)
    async fn get_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphNode>>;

    /// Get a feature graph with all its included entities
    async fn get_feature_graph_detail(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>>;

    /// List feature graphs, optionally filtered by project
    async fn list_feature_graphs(&self, project_id: Option<Uuid>) -> Result<Vec<FeatureGraphNode>>;

    /// A page of the feature graphs that are wanted, each with how much it includes, and how many there are in all.
    async fn list_feature_graphs_among(
        &self,
        wanted: &FeatureGraphsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<FeatureGraphNode>, usize)>;

    /// Delete a feature graph and all its INCLUDES_ENTITY relationships
    async fn delete_feature_graph(&self, id: Uuid) -> Result<bool>;

    /// Add an entity (file, function, struct, trait, enum) to a feature graph.
    /// When `project_id` is provided, MATCH queries for Function/Struct/Trait/Enum
    /// are scoped to that project to avoid cross-project contamination.
    /// `false` when the code has no such entity, or when there is no such graph: nothing is added.
    async fn add_entity_to_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        role: Option<&str>,
        project_id: Option<Uuid>,
    ) -> Result<bool>;

    /// Remove an entity from a feature graph
    async fn remove_entity_from_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<bool>;

    /// Automatically build a feature graph from a function entry point.
    /// Uses the call graph (callers + callees) to discover related functions and files,
    /// creates a FeatureGraph, and populates it with the discovered entities.
    /// `None` when the project has no function of this name: nothing is created.
    #[allow(clippy::too_many_arguments)]
    async fn auto_build_feature_graph(
        &self,
        name: &str,
        description: Option<&str>,
        project_id: Uuid,
        entry_function: &str,
        depth: u32,
        include_relations: Option<&[String]>,
        filter_community: Option<bool>,
    ) -> Result<Option<FeatureGraphDetail>>;

    /// Build an auto-built feature graph again, as it was built (entry_function, depth, include_relations,
    /// filter_community), from what the code has become.
    /// Returns None if the graph was manually created (no entry_function).
    /// Returns Err if the graph doesn't exist, or if there is no such function any more: it stays as it is.
    async fn refresh_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>>;

    /// Get the top N most connected functions for a project, ranked by
    /// (callers + callees). Used for auto-generating feature graphs after sync.
    async fn get_top_entry_functions(&self, project_id: Uuid, limit: usize) -> Result<Vec<String>>;

    /// Compute statistics for a feature graph: coupling, cohesion, complexity metrics.
    async fn get_feature_graph_statistics(
        &self,
        id: Uuid,
    ) -> Result<Option<FeatureGraphStatistics>>;

    /// Compare two feature graphs: shared entities, unique entities, similarity score.
    async fn compare_feature_graphs(
        &self,
        id_a: Uuid,
        id_b: Uuid,
    ) -> Result<Option<FeatureGraphComparison>>;

    /// Find feature graphs that overlap with a reference graph (same project).
    async fn find_overlapping_feature_graphs(
        &self,
        id: Uuid,
        min_overlap: f64,
    ) -> Result<Vec<FeatureGraphOverlap>>;
}

// ============================================================================
// TriggerStore
// ============================================================================

/// The trigger domain: alerts raised by the heartbeat, event triggers and lifecycle hooks, and the budget they share.
#[async_trait]
pub trait TriggerStore: Send + Sync {
    // ========================================================================
    // Alert operations (Heartbeat Engine)
    // ========================================================================

    /// Raises an alert. The same one met again (its `dedup_key`) is counted once more, and written as it is now, under
    /// the id that it has: what is given back is the one that is kept.
    async fn create_alert(&self, alert: &AlertNode) -> Result<AlertNode>;

    /// List pending (unacknowledged) alerts, optionally filtered by project.
    /// Returns alerts ordered by created_at DESC.
    async fn list_pending_alerts(
        &self,
        project_id: Option<Uuid>,
        limit: usize,
    ) -> Result<Vec<AlertNode>>;

    /// Acknowledge an alert by ID. Sets acknowledged=true and records who/when. It presses no more: its priority is
    /// zero, and those that nobody has seen come before it in every list.
    async fn acknowledge_alert(&self, alert_id: Uuid, acknowledged_by: &str) -> Result<()>;

    /// Get a single alert by ID.
    async fn get_alert(&self, alert_id: Uuid) -> Result<Option<AlertNode>>;

    /// List all alerts (including acknowledged), optionally filtered by project.
    async fn list_alerts(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<AlertNode>, usize)>;

    // ========================================================================
    // EventTrigger operations
    // ========================================================================

    /// List EventTriggers, optionally filtered by project scope and/or enabled status.
    async fn list_event_triggers(
        &self,
        project_scope: Option<Uuid>,
        enabled_only: bool,
    ) -> Result<Vec<EventTrigger>>;

    /// Create an EventTrigger node. Returns the generated UUID.
    async fn create_event_trigger(&self, trigger: &EventTrigger) -> Result<Uuid>;

    /// Get an EventTrigger by its UUID.
    async fn get_event_trigger(&self, id: Uuid) -> Result<Option<EventTrigger>>;

    /// Update an EventTrigger's fields. Only provided fields are updated.
    /// Returns `true` if the trigger was found and updated, `false` if not found.
    #[allow(clippy::too_many_arguments)]
    async fn update_event_trigger(
        &self,
        id: Uuid,
        enabled: Option<bool>,
        name: Option<String>,
        entity_type_pattern: Option<Option<String>>,
        action_pattern: Option<Option<String>>,
        payload_conditions: Option<Option<serde_json::Value>>,
        cooldown_secs: Option<u32>,
        project_scope: Option<Option<Uuid>>,
    ) -> Result<bool>;

    /// Delete an EventTrigger by its UUID.
    /// Returns `true` if a node was deleted, `false` if not found.
    async fn delete_event_trigger(&self, id: Uuid) -> Result<bool>;

    // ========================================================================
    // LifecycleHook operations
    // ========================================================================

    /// Create a lifecycle hook
    async fn create_lifecycle_hook(&self, hook: &LifecycleHook) -> Result<()>;

    /// Get a lifecycle hook by ID
    async fn get_lifecycle_hook(&self, id: Uuid) -> Result<Option<LifecycleHook>>;

    /// List lifecycle hooks, optionally filtered by project_id
    async fn list_lifecycle_hooks(&self, project_id: Option<Uuid>) -> Result<Vec<LifecycleHook>>;

    /// Update a lifecycle hook
    async fn update_lifecycle_hook(
        &self,
        id: Uuid,
        updates: &UpdateLifecycleHookRequest,
    ) -> Result<()>;

    /// Delete a lifecycle hook (builtin hooks cannot be deleted)
    async fn delete_lifecycle_hook(&self, id: Uuid) -> Result<()>;

    /// List hooks matching scope and on_status, including global hooks
    async fn list_hooks_for_scope(
        &self,
        scope: &LifecycleScope,
        on_status: &str,
        project_id: Option<Uuid>,
    ) -> Result<Vec<LifecycleHook>>;
}

#[cfg(test)]
mod tests {
    use super::StoreCapabilities;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    /// The ten capabilities the manifest exposes, in declaration order. A field
    /// added to `StoreCapabilities` without updating this list (or a field
    /// renamed) is caught by `capabilities_manifest_serializes_all_keys`.
    const EXPECTED_KEYS: [&str; 10] = [
        "vector_search",
        "vector_filter",
        "unique_constraints",
        "composite_unique",
        "variable_length_paths",
        "shortest_path",
        "subqueries",
        "datetime_arithmetic",
        "relationship_property_index",
        "explicit_transactions",
    ];

    #[test]
    fn capabilities_manifest_serializes_all_keys() {
        let json = serde_json::to_value(StoreCapabilities::default()).expect("serialize");
        let obj = json.as_object().expect("object");
        assert_eq!(
            obj.len(),
            EXPECTED_KEYS.len(),
            "manifest key set changed (added or removed a capability): {:?}",
            obj.keys().collect::<Vec<_>>()
        );
        for key in EXPECTED_KEYS {
            assert!(obj.contains_key(key), "missing manifest key `{key}`");
        }
    }

    #[test]
    fn neo4j_adapter_declares_core_capabilities() {
        let caps = crate::neo4j::client::Neo4jClient::storage_capabilities();
        assert!(caps.unique_constraints, "unique_constraints must be true");
        assert!(caps.vector_search, "vector_search must be true");
        assert!(
            caps.variable_length_paths,
            "variable_length_paths must be true"
        );
    }

    #[test]
    fn default_is_conservative_and_exhaustive() {
        let default = StoreCapabilities::default();
        // Exhaustive literal: a field added to `StoreCapabilities` without being
        // listed here (and in the `Default` impl) fails to compile, so a
        // capability can never slip in with a silent implicit value.
        let exhaustive = StoreCapabilities {
            vector_search: false,
            vector_filter: false,
            unique_constraints: false,
            composite_unique: false,
            variable_length_paths: false,
            shortest_path: false,
            subqueries: false,
            datetime_arithmetic: false,
            relationship_property_index: false,
            explicit_transactions: false,
        };
        assert_eq!(
            default, exhaustive,
            "Default must list every capability explicitly"
        );
        // The conservative default advertises nothing at all.
        for key in EXPECTED_KEYS {
            let v = serde_json::to_value(default).expect("serialize")[key]
                .as_bool()
                .expect("bool");
            assert!(!v, "default capability `{key}` must be false");
        }
    }

    #[test]
    fn require_refuses_and_names_backend_and_capability() {
        let caps = StoreCapabilities::default(); // everything false
        let err = caps
            .require("test-backend", Capability::DatetimeArithmetic)
            .expect_err("a missing capability must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("test-backend"),
            "error must name the backend: {msg}"
        );
        assert!(
            msg.contains("datetime_arithmetic"),
            "error must name the capability: {msg}"
        );
    }

    #[test]
    fn require_accepts_a_supported_capability() {
        let caps = StoreCapabilities {
            vector_search: true,
            ..Default::default()
        };
        assert!(
            caps.require("test-backend", Capability::VectorSearch)
                .is_ok(),
            "a supported capability must be accepted"
        );
        assert!(
            caps.require("test-backend", Capability::CompositeUnique)
                .is_err(),
            "an unsupported capability must still refuse"
        );
    }

    #[test]
    fn supports_mirrors_the_manifest_flags() {
        let empty = StoreCapabilities::default();
        assert!(!empty.supports(Capability::VectorSearch));
        assert!(!empty.supports(Capability::CompositeUnique));
        assert!(!empty.supports(Capability::DatetimeArithmetic));
        let caps = StoreCapabilities {
            vector_search: true,
            composite_unique: true,
            datetime_arithmetic: true,
            ..Default::default()
        };
        assert!(caps.supports(Capability::VectorSearch));
        assert!(caps.supports(Capability::CompositeUnique));
        assert!(caps.supports(Capability::DatetimeArithmetic));
    }

    #[test]
    fn mock_backend_refuses_what_it_does_not_do() {
        // The mock advertises no datetime arithmetic and no composite
        // uniqueness (it is an in-memory store); `require` must refuse them by
        // name, while accepting the vector search it does perform.
        let caps = crate::neo4j::mock::MockGraphStore::default().capabilities();
        let err = caps
            .require("mock", Capability::CompositeUnique)
            .expect_err("the mock must refuse composite uniqueness");
        assert!(err.to_string().contains("mock"), "names the backend: {err}");
        assert!(
            err.to_string().contains("composite_unique"),
            "names the capability: {err}"
        );
        assert!(
            caps.require("mock", Capability::DatetimeArithmetic)
                .is_err(),
            "the mock must refuse datetime arithmetic"
        );
        assert!(
            caps.require("mock", Capability::VectorSearch).is_ok(),
            "the mock does perform vector search"
        );
    }
}
