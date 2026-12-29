//! `GraphStore` implementation for `Neo4jClient`.
//!
//! Every method simply delegates to the corresponding inherent method on `Neo4jClient`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use async_trait::async_trait;
use std::collections::HashMap;
use uuid::Uuid;

use super::client::Neo4jClient;
use super::document::{Document, DocumentChunk, DocumentChunkHit};
use super::models::*;
#[allow(unused_imports)]
use super::traits::*;
use crate::lifecycle::{LifecycleHook, LifecycleScope, UpdateLifecycleHookRequest};
use crate::notes::{
    EntityType, Note, NoteAnchor, NoteFilters, NoteImportance, NoteStatus, PropagatedNote,
};
use crate::plan::models::{TaskDetails, UpdatePlanRequest, UpdateStepRequest, UpdateTaskRequest};

#[async_trait]
impl GraphStore for Neo4jClient {
    fn capabilities(&self) -> StoreCapabilities {
        Neo4jClient::storage_capabilities()
    }

    async fn get_progress_batch(
        &self,
        kind: ProgressKind,
        ids: &[Uuid],
    ) -> anyhow::Result<std::collections::HashMap<Uuid, TaskCounts>> {
        self.get_progress_batch(kind, ids).await
    }

    async fn unlink(&self, link: &crate::graph::links::HandLink) -> anyhow::Result<bool> {
        self.unlink(link).await
    }
}

#[async_trait]
impl ProjectStore for Neo4jClient {
    // ========================================================================
    // Project operations
    // ========================================================================

    async fn create_project(&self, project: &ProjectNode) -> anyhow::Result<()> {
        self.create_project(project).await
    }

    async fn get_project(&self, id: Uuid) -> anyhow::Result<Option<ProjectNode>> {
        self.get_project(id).await
    }

    async fn path_policy(&self, id: Uuid) -> anyhow::Result<crate::neo4j::file_uid::PathPolicy> {
        self.path_policy(id).await
    }

    async fn get_project_by_slug(&self, slug: &str) -> anyhow::Result<Option<ProjectNode>> {
        self.get_project_by_slug(slug).await
    }

    async fn list_projects(&self) -> anyhow::Result<Vec<ProjectNode>> {
        self.list_projects().await
    }

    async fn update_project(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<Option<String>>,
        root_path: Option<String>,
        profile: Option<ProjectProfile>,
    ) -> anyhow::Result<()> {
        self.update_project(id, name, description, root_path, profile)
            .await
    }

    async fn update_project_synced(&self, id: Uuid) -> anyhow::Result<()> {
        self.update_project_synced(id).await
    }

    async fn update_project_analytics_timestamp(&self, id: Uuid) -> anyhow::Result<()> {
        self.update_project_analytics_timestamp(id).await
    }

    async fn delete_project(&self, id: Uuid, project_name: &str) -> anyhow::Result<()> {
        self.delete_project(id, project_name).await
    }
}

#[async_trait]
impl WorkspaceStore for Neo4jClient {
    // ========================================================================
    // Workspace operations
    // ========================================================================

    async fn create_workspace(&self, workspace: &WorkspaceNode) -> anyhow::Result<()> {
        self.create_workspace(workspace).await
    }

    async fn get_workspace(&self, id: Uuid) -> anyhow::Result<Option<WorkspaceNode>> {
        self.get_workspace(id).await
    }

    async fn get_workspace_by_slug(&self, slug: &str) -> anyhow::Result<Option<WorkspaceNode>> {
        self.get_workspace_by_slug(slug).await
    }

    async fn list_workspaces(&self) -> anyhow::Result<Vec<WorkspaceNode>> {
        self.list_workspaces().await
    }

    async fn update_workspace(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<String>,
        metadata: Option<serde_json::Value>,
        slug: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_workspace(id, name, description, metadata, slug)
            .await
    }

    async fn delete_workspace(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_workspace(id).await
    }

    async fn add_project_to_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> anyhow::Result<()> {
        self.add_project_to_workspace(workspace_id, project_id)
            .await
    }

    async fn remove_project_from_workspace(
        &self,
        workspace_id: Uuid,
        project_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_project_from_workspace(workspace_id, project_id)
            .await
    }

    async fn list_workspace_projects(
        &self,
        workspace_id: Uuid,
    ) -> anyhow::Result<Vec<ProjectNode>> {
        self.list_workspace_projects(workspace_id).await
    }

    async fn get_project_workspace(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Option<WorkspaceNode>> {
        self.get_project_workspace(project_id).await
    }

    async fn compute_coupling_matrix(
        &self,
        workspace_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::CouplingMatrix> {
        self.compute_coupling_matrix(workspace_id).await
    }
    // ========================================================================
    // Workspace Milestone operations
    // ========================================================================

    async fn create_workspace_milestone(
        &self,
        milestone: &WorkspaceMilestoneNode,
    ) -> anyhow::Result<()> {
        self.create_workspace_milestone(milestone).await
    }

    async fn get_workspace_milestone(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<WorkspaceMilestoneNode>> {
        self.get_workspace_milestone(id).await
    }

    async fn list_workspace_milestones(
        &self,
        workspace_id: Uuid,
    ) -> anyhow::Result<Vec<WorkspaceMilestoneNode>> {
        self.list_workspace_milestones(workspace_id).await
    }

    async fn list_workspace_milestones_filtered(
        &self,
        workspace_id: Uuid,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<WorkspaceMilestoneNode>, usize)> {
        self.list_workspace_milestones_filtered(workspace_id, status, limit, offset)
            .await
    }

    async fn list_all_workspace_milestones_filtered(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<Vec<(WorkspaceMilestoneNode, String, String, String)>> {
        self.list_all_workspace_milestones_filtered(workspace_id, status, limit, offset)
            .await
    }

    async fn count_all_workspace_milestones(
        &self,
        workspace_id: Option<Uuid>,
        status: Option<&str>,
    ) -> anyhow::Result<usize> {
        self.count_all_workspace_milestones(workspace_id, status)
            .await
    }

    async fn update_workspace_milestone(
        &self,
        id: Uuid,
        title: Option<String>,
        description: Option<String>,
        status: Option<MilestoneStatus>,
        target_date: DateChange,
        closed_at: DateChange,
    ) -> anyhow::Result<bool> {
        self.update_workspace_milestone(id, title, description, status, target_date, closed_at)
            .await
    }

    async fn delete_workspace_milestone(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_workspace_milestone(id).await
    }

    async fn add_task_to_workspace_milestone(
        &self,
        milestone_id: Uuid,
        task_id: Uuid,
    ) -> anyhow::Result<()> {
        self.add_task_to_workspace_milestone(milestone_id, task_id)
            .await
    }

    async fn link_plan_to_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> anyhow::Result<()> {
        self.link_plan_to_workspace_milestone(plan_id, milestone_id)
            .await
    }

    async fn unlink_plan_from_workspace_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> anyhow::Result<()> {
        self.unlink_plan_from_workspace_milestone(plan_id, milestone_id)
            .await
    }

    async fn get_workspace_milestone_progress(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<(u32, u32, u32, u32)> {
        self.get_workspace_milestone_progress(milestone_id).await
    }

    async fn get_workspace_milestone_tasks(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<Vec<TaskWithPlan>> {
        self.get_workspace_milestone_tasks(milestone_id).await
    }

    async fn get_workspace_milestone_steps(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<std::collections::HashMap<Uuid, Vec<StepNode>>> {
        self.get_workspace_milestone_steps(milestone_id).await
    }

    // ========================================================================
    // Resource operations
    // ========================================================================

    async fn create_resource(&self, resource: &ResourceNode) -> anyhow::Result<()> {
        self.create_resource(resource).await
    }

    async fn get_resource(&self, id: Uuid) -> anyhow::Result<Option<ResourceNode>> {
        self.get_resource(id).await
    }

    async fn list_workspace_resources(
        &self,
        workspace_id: Uuid,
    ) -> anyhow::Result<Vec<ResourceNode>> {
        self.list_workspace_resources(workspace_id).await
    }

    async fn update_resource(
        &self,
        id: Uuid,
        name: Option<String>,
        file_path: Option<String>,
        url: Option<String>,
        version: Option<String>,
        description: Option<String>,
    ) -> anyhow::Result<bool> {
        self.update_resource(id, name, file_path, url, version, description)
            .await
    }

    async fn delete_resource(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_resource(id).await
    }

    async fn link_project_implements_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> anyhow::Result<()> {
        self.link_project_implements_resource(project_id, resource_id)
            .await
    }

    async fn link_project_uses_resource(
        &self,
        project_id: Uuid,
        resource_id: Uuid,
    ) -> anyhow::Result<()> {
        self.link_project_uses_resource(project_id, resource_id)
            .await
    }

    async fn get_resource_implementers(
        &self,
        resource_id: Uuid,
    ) -> anyhow::Result<Vec<ProjectNode>> {
        self.get_resource_implementers(resource_id).await
    }

    async fn get_resource_consumers(&self, resource_id: Uuid) -> anyhow::Result<Vec<ProjectNode>> {
        self.get_resource_consumers(resource_id).await
    }

    // ========================================================================
    // Component operations (Topology)
    // ========================================================================

    async fn create_component(&self, component: &ComponentNode) -> anyhow::Result<()> {
        self.create_component(component).await
    }

    async fn get_component(&self, id: Uuid) -> anyhow::Result<Option<ComponentNode>> {
        self.get_component(id).await
    }

    async fn list_components(&self, workspace_id: Uuid) -> anyhow::Result<Vec<ComponentNode>> {
        self.list_components(workspace_id).await
    }

    async fn update_component(&self, id: Uuid, patch: ComponentUpdate) -> anyhow::Result<bool> {
        self.update_component(id, patch).await
    }

    async fn upsert_derived_component(&self, write: DerivedComponentWrite) -> anyhow::Result<Uuid> {
        self.upsert_derived_component(write).await
    }

    async fn delete_component(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_component(id).await
    }

    async fn add_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
        protocol: Option<String>,
        required: bool,
    ) -> anyhow::Result<()> {
        self.add_component_dependency(component_id, depends_on_id, protocol, required)
            .await
    }

    async fn remove_component_dependency(
        &self,
        component_id: Uuid,
        depends_on_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_component_dependency(component_id, depends_on_id)
            .await
    }

    async fn map_component_to_project(
        &self,
        component_id: Uuid,
        project_id: Uuid,
    ) -> anyhow::Result<()> {
        self.map_component_to_project(component_id, project_id)
            .await
    }

    async fn get_workspace_topology(
        &self,
        workspace_id: Uuid,
    ) -> anyhow::Result<Vec<(ComponentNode, Option<String>, Vec<ComponentDependency>)>> {
        self.get_workspace_topology(workspace_id).await
    }
}

#[async_trait]
impl CodeStore for Neo4jClient {
    // ========================================================================
    // File operations
    // ========================================================================

    async fn get_project_file_paths(&self, project_id: Uuid) -> anyhow::Result<Vec<String>> {
        self.get_project_file_paths(project_id).await
    }

    async fn delete_file(&self, path: &str) -> anyhow::Result<()> {
        self.delete_file(path).await
    }

    async fn delete_stale_files(
        &self,
        project_id: Uuid,
        valid_paths: &[String],
    ) -> anyhow::Result<(usize, usize, Vec<String>)> {
        self.delete_stale_files(project_id, valid_paths).await
    }

    async fn link_file_to_project(&self, file_path: &str, project_id: Uuid) -> anyhow::Result<()> {
        self.link_file_to_project(file_path, project_id).await
    }

    async fn upsert_file(&self, file: &FileNode) -> anyhow::Result<()> {
        self.upsert_file(file).await
    }

    async fn batch_upsert_files(&self, files: &[FileNode]) -> anyhow::Result<()> {
        self.batch_upsert_files(files).await
    }

    async fn get_file(&self, path: &str) -> anyhow::Result<Option<FileNode>> {
        self.get_file(path).await
    }

    async fn find_files_by_path_suffix(
        &self,
        suffix: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, Option<Uuid>)>> {
        self.find_files_by_path_suffix(suffix, limit).await
    }

    async fn find_project_files_by_path_suffix(
        &self,
        project_id: Uuid,
        suffix: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<String>> {
        self.find_project_files_by_path_suffix(project_id, suffix, limit)
            .await
    }

    async fn project_contains_file(&self, project_id: Uuid, path: &str) -> anyhow::Result<bool> {
        self.project_contains_file(project_id, path).await
    }

    async fn list_project_files(&self, project_id: Uuid) -> anyhow::Result<Vec<FileNode>> {
        self.list_project_files(project_id).await
    }

    async fn count_project_files(&self, project_id: Uuid) -> anyhow::Result<i64> {
        self.count_project_files(project_id).await
    }

    async fn count_orphan_files(&self, project_id: Uuid) -> anyhow::Result<i64> {
        self.count_orphan_files(project_id).await
    }

    async fn count_co_change_pairs(&self, project_id: Uuid, min_count: i64) -> anyhow::Result<i64> {
        self.count_co_change_pairs(project_id, min_count).await
    }

    async fn count_protocol_states_transitions(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<(i64, i64)> {
        self.count_protocol_states_transitions(project_id).await
    }

    async fn invalidate_computed_properties(
        &self,
        project_id: Uuid,
        paths: &[String],
    ) -> anyhow::Result<u64> {
        self.invalidate_computed_properties(project_id, paths).await
    }

    // ========================================================================
    // Symbol operations
    // ========================================================================

    async fn upsert_function(&self, func: &FunctionNode) -> anyhow::Result<()> {
        self.upsert_function(func).await
    }

    async fn upsert_struct(&self, s: &StructNode) -> anyhow::Result<()> {
        self.upsert_struct(s).await
    }

    async fn upsert_trait(&self, t: &TraitNode) -> anyhow::Result<()> {
        self.upsert_trait(t).await
    }

    async fn find_trait_by_name(&self, name: &str) -> anyhow::Result<Option<String>> {
        self.find_trait_by_name(name).await
    }

    async fn upsert_enum(&self, e: &EnumNode) -> anyhow::Result<()> {
        self.upsert_enum(e).await
    }

    async fn upsert_impl(&self, impl_node: &ImplNode) -> anyhow::Result<()> {
        self.upsert_impl(impl_node).await
    }

    async fn create_import_relationship(
        &self,
        from_file: &str,
        to_file: &str,
        import_path: &str,
    ) -> anyhow::Result<()> {
        self.create_import_relationship(from_file, to_file, import_path)
            .await
    }

    async fn upsert_import(&self, import: &ImportNode) -> anyhow::Result<()> {
        self.upsert_import(import).await
    }

    async fn create_imports_symbol_relationship(
        &self,
        import_id: &str,
        symbol_name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<()> {
        self.create_imports_symbol_relationship(import_id, symbol_name, project_id)
            .await
    }

    async fn create_call_relationship(
        &self,
        caller_id: &str,
        callee_name: &str,
        project_id: Option<Uuid>,
        confidence: f64,
        reason: &str,
    ) -> anyhow::Result<()> {
        self.create_call_relationship(caller_id, callee_name, project_id, confidence, reason)
            .await
    }

    // ========================================================================
    // Batch upsert operations (UNWIND)
    // ========================================================================

    async fn batch_upsert_functions(&self, functions: &[FunctionNode]) -> anyhow::Result<()> {
        self.batch_upsert_functions(functions).await
    }

    async fn batch_upsert_structs(&self, structs: &[StructNode]) -> anyhow::Result<()> {
        self.batch_upsert_structs(structs).await
    }

    async fn batch_upsert_traits(&self, traits: &[TraitNode]) -> anyhow::Result<()> {
        self.batch_upsert_traits(traits).await
    }

    async fn batch_upsert_enums(&self, enums: &[EnumNode]) -> anyhow::Result<()> {
        self.batch_upsert_enums(enums).await
    }

    async fn batch_upsert_impls(&self, impls: &[ImplNode]) -> anyhow::Result<()> {
        self.batch_upsert_impls(impls).await
    }

    async fn batch_upsert_imports(&self, imports: &[ImportNode]) -> anyhow::Result<()> {
        self.batch_upsert_imports(imports).await
    }

    async fn batch_create_import_relationships(
        &self,
        relationships: &[(String, String, String)],
    ) -> anyhow::Result<()> {
        self.batch_create_import_relationships(relationships).await
    }

    async fn batch_create_imports_symbol_relationships(
        &self,
        relationships: &[(String, String, Option<uuid::Uuid>)],
    ) -> anyhow::Result<()> {
        self.batch_create_imports_symbol_relationships(relationships)
            .await
    }

    async fn batch_create_call_relationships(
        &self,
        calls: &[crate::parser::FunctionCall],
        project_id: Option<uuid::Uuid>,
    ) -> anyhow::Result<()> {
        self.batch_create_call_relationships(calls, project_id)
            .await
    }

    async fn batch_create_extends_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> anyhow::Result<()> {
        self.batch_create_extends_relationships(rels).await
    }

    async fn batch_create_implements_relationships(
        &self,
        rels: &[(String, String, String, String)],
    ) -> anyhow::Result<()> {
        self.batch_create_implements_relationships(rels).await
    }

    async fn cleanup_cross_project_calls(&self) -> anyhow::Result<i64> {
        self.cleanup_cross_project_calls().await
    }

    async fn cleanup_builtin_calls(&self) -> anyhow::Result<i64> {
        self.cleanup_builtin_calls().await
    }

    async fn migrate_calls_confidence(&self) -> anyhow::Result<i64> {
        self.migrate_calls_confidence().await
    }

    async fn cleanup_sync_data(&self) -> anyhow::Result<i64> {
        self.cleanup_sync_data().await
    }

    async fn get_callees(
        &self,
        function_id: &str,
        depth: u32,
    ) -> anyhow::Result<Vec<FunctionNode>> {
        self.get_callees(function_id, depth).await
    }

    async fn create_uses_type_relationship(
        &self,
        function_id: &str,
        type_name: &str,
    ) -> anyhow::Result<()> {
        self.create_uses_type_relationship(function_id, type_name)
            .await
    }

    async fn find_trait_implementors(&self, trait_name: &str) -> anyhow::Result<Vec<String>> {
        self.find_trait_implementors(trait_name).await
    }

    async fn get_type_traits(&self, type_name: &str) -> anyhow::Result<Vec<String>> {
        self.get_type_traits(type_name).await
    }

    async fn get_impl_blocks(&self, type_name: &str) -> anyhow::Result<Vec<serde_json::Value>> {
        self.get_impl_blocks(type_name).await
    }

    // ========================================================================
    // Heritage navigation queries
    // ========================================================================

    async fn get_class_hierarchy(
        &self,
        type_name: &str,
        max_depth: u32,
    ) -> anyhow::Result<serde_json::Value> {
        self.get_class_hierarchy(type_name, max_depth).await
    }

    async fn find_subclasses(&self, class_name: &str) -> anyhow::Result<Vec<serde_json::Value>> {
        self.find_subclasses(class_name).await
    }

    async fn find_interface_implementors(
        &self,
        interface_name: &str,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        self.find_interface_implementors(interface_name).await
    }

    // ========================================================================
    // Process queries
    // ========================================================================

    async fn list_processes(
        &self,
        project_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        self.list_processes(project_id).await
    }

    async fn get_process_detail(
        &self,
        process_id: &str,
    ) -> anyhow::Result<Option<serde_json::Value>> {
        self.get_process_detail(process_id).await
    }

    async fn get_entry_points(
        &self,
        project_id: uuid::Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        self.get_entry_points(project_id, limit).await
    }

    // ========================================================================
    // Code exploration queries
    // ========================================================================

    async fn get_file_language(&self, path: &str) -> anyhow::Result<Option<String>> {
        self.get_file_language(path).await
    }

    async fn get_file_functions_summary(
        &self,
        path: &str,
    ) -> anyhow::Result<Vec<FunctionSummaryNode>> {
        self.get_file_functions_summary(path).await
    }

    async fn get_file_structs_summary(&self, path: &str) -> anyhow::Result<Vec<StructSummaryNode>> {
        self.get_file_structs_summary(path).await
    }

    async fn get_file_import_paths_list(&self, path: &str) -> anyhow::Result<Vec<String>> {
        self.get_file_import_paths_list(path).await
    }

    async fn find_symbol_references(
        &self,
        symbol: &str,
        limit: usize,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<SymbolReferenceNode>> {
        self.find_symbol_references(symbol, limit, project_id).await
    }

    async fn get_file_direct_imports(&self, path: &str) -> anyhow::Result<Vec<FileImportNode>> {
        self.get_file_direct_imports(path).await
    }

    async fn get_function_callers_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_function_callers_by_name(function_name, depth, project_id)
            .await
    }

    async fn get_function_callees_by_name(
        &self,
        function_name: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_function_callees_by_name(function_name, depth, project_id)
            .await
    }

    async fn get_callers_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, String, f64, String)>> {
        self.get_callers_with_confidence(function_name, project_id)
            .await
    }

    async fn get_callees_with_confidence(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, String, f64, String)>> {
        self.get_callees_with_confidence(function_name, project_id)
            .await
    }

    async fn describe_files(&self, project_id: Option<Uuid>) -> anyhow::Result<Vec<FileShapeNode>> {
        self.describe_files(project_id).await
    }

    async fn find_functions(
        &self,
        name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<FunctionPlaceNode>> {
        self.find_functions(name, project_id).await
    }

    async fn get_language_stats(&self) -> anyhow::Result<Vec<LanguageStatsNode>> {
        self.get_language_stats().await
    }

    async fn get_language_stats_for_project(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<LanguageStatsNode>> {
        self.get_language_stats_for_project(project_id).await
    }

    async fn get_most_connected_files(&self, limit: usize) -> anyhow::Result<Vec<String>> {
        self.get_most_connected_files(limit).await
    }

    async fn get_most_connected_files_detailed(
        &self,
        limit: usize,
    ) -> anyhow::Result<Vec<ConnectedFileNode>> {
        self.get_most_connected_files_detailed(limit).await
    }

    async fn get_most_connected_files_for_project(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<ConnectedFileNode>> {
        self.get_most_connected_files_for_project(project_id, limit)
            .await
    }

    async fn get_project_communities(&self, project_id: Uuid) -> anyhow::Result<Vec<CommunityRow>> {
        self.get_project_communities(project_id).await
    }

    async fn get_node_analytics(
        &self,
        identifier: &str,
        node_type: &str,
    ) -> anyhow::Result<Option<NodeAnalyticsRow>> {
        self.get_node_analytics(identifier, node_type).await
    }

    async fn get_affected_communities(&self, file_paths: &[String]) -> anyhow::Result<Vec<String>> {
        self.get_affected_communities(file_paths).await
    }

    async fn get_code_health_report(
        &self,
        project_id: Uuid,
        god_function_threshold: usize,
    ) -> anyhow::Result<crate::neo4j::models::CodeHealthReport> {
        self.get_code_health_report(project_id, god_function_threshold)
            .await
    }

    async fn compute_maintenance_snapshot(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::MaintenanceSnapshot> {
        self.compute_maintenance_snapshot(project_id).await
    }

    async fn compute_scaffolding_level(
        &self,
        project_id: Uuid,
        scaffolding_override: Option<u8>,
    ) -> anyhow::Result<crate::neo4j::models::ScaffoldingLevel> {
        self.compute_scaffolding_level(project_id, scaffolding_override)
            .await
    }

    async fn set_scaffolding_override(
        &self,
        project_id: Uuid,
        level: Option<u8>,
    ) -> anyhow::Result<()> {
        self.set_scaffolding_override(project_id, level).await
    }

    async fn set_watch_enabled(&self, project_id: Uuid, enabled: bool) -> anyhow::Result<()> {
        self.set_watch_enabled(project_id, enabled).await
    }

    async fn set_default_note_energy(
        &self,
        project_id: Uuid,
        energy: Option<f64>,
    ) -> anyhow::Result<()> {
        self.set_default_note_energy(project_id, energy).await
    }

    async fn detect_global_stagnation(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::StagnationReport> {
        self.detect_global_stagnation(project_id).await
    }

    async fn get_circular_dependencies(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<Vec<String>>> {
        self.get_circular_dependencies(project_id).await
    }

    async fn get_node_gds_metrics(
        &self,
        node_path: &str,
        node_type: &str,
        project_id: Uuid,
    ) -> anyhow::Result<Option<NodeGdsMetrics>> {
        self.get_node_gds_metrics(node_path, node_type, project_id)
            .await
    }

    async fn get_project_percentiles(
        &self,
        project_id: Uuid,
        node_type: &str,
    ) -> anyhow::Result<ProjectPercentiles> {
        self.get_project_percentiles(project_id, node_type).await
    }

    async fn get_top_bridges_by_betweenness(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<BridgeFile>> {
        self.get_top_bridges_by_betweenness(project_id, limit).await
    }

    async fn get_file_symbol_names(&self, path: &str) -> anyhow::Result<FileSymbolNamesNode> {
        self.get_file_symbol_names(path).await
    }

    async fn get_function_caller_count(
        &self,
        function_name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<i64> {
        self.get_function_caller_count(function_name, project_id)
            .await
    }

    async fn get_trait_info(&self, trait_name: &str) -> anyhow::Result<Option<TraitInfoNode>> {
        self.get_trait_info(trait_name).await
    }

    async fn get_trait_implementors_detailed(
        &self,
        trait_name: &str,
    ) -> anyhow::Result<Vec<TraitImplementorNode>> {
        self.get_trait_implementors_detailed(trait_name).await
    }

    async fn get_type_trait_implementations(
        &self,
        type_name: &str,
    ) -> anyhow::Result<Vec<TypeTraitInfoNode>> {
        self.get_type_trait_implementations(type_name).await
    }

    async fn get_type_impl_blocks_detailed(
        &self,
        type_name: &str,
    ) -> anyhow::Result<Vec<ImplBlockDetailNode>> {
        self.get_type_impl_blocks_detailed(type_name).await
    }
}

#[async_trait]
impl PlanStore for Neo4jClient {
    // ========================================================================
    // Plan operations
    // ========================================================================

    async fn create_plan(&self, plan: &PlanNode) -> anyhow::Result<()> {
        self.create_plan(plan).await
    }

    async fn get_plan(&self, id: Uuid) -> anyhow::Result<Option<PlanNode>> {
        self.get_plan(id).await
    }

    async fn list_active_plans(&self) -> anyhow::Result<Vec<PlanNode>> {
        self.list_active_plans().await
    }

    async fn list_project_plans(&self, project_id: Uuid) -> anyhow::Result<Vec<PlanNode>> {
        self.list_project_plans(project_id).await
    }

    async fn count_project_plans(&self, project_id: Uuid) -> anyhow::Result<i64> {
        self.count_project_plans(project_id).await
    }

    async fn list_plans_for_project(
        &self,
        project_id: Uuid,
        status_filter: Option<Vec<String>>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<PlanNode>, usize)> {
        self.list_plans_for_project(project_id, status_filter, limit, offset)
            .await
    }

    async fn update_plan(&self, id: Uuid, updates: &UpdatePlanRequest) -> anyhow::Result<()> {
        self.update_plan(id, updates).await
    }

    async fn update_plan_status(&self, id: Uuid, status: PlanStatus) -> anyhow::Result<()> {
        self.update_plan_status(id, status).await
    }

    async fn list_plan_project_slugs(&self, plan_id: Uuid) -> anyhow::Result<Vec<String>> {
        self.list_plan_project_slugs(plan_id).await
    }

    async fn link_plan_to_project(&self, plan_id: Uuid, project_id: Uuid) -> anyhow::Result<()> {
        self.link_plan_to_project(plan_id, project_id).await
    }

    async fn unlink_plan_from_project(&self, plan_id: Uuid) -> anyhow::Result<()> {
        self.unlink_plan_from_project(plan_id).await
    }

    async fn delete_plan(&self, plan_id: Uuid) -> anyhow::Result<()> {
        self.delete_plan(plan_id).await
    }

    // ========================================================================
    // Task operations
    // ========================================================================

    async fn create_task(&self, plan_id: Uuid, task: &TaskNode) -> anyhow::Result<()> {
        self.create_task(plan_id, task).await
    }

    async fn get_plan_tasks(&self, plan_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_plan_tasks(plan_id).await
    }
    async fn list_plan_tasks_scoped(
        &self,
        projet_atteste: Uuid,
        plan_id: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> anyhow::Result<Option<(Vec<TaskNode>, usize)>> {
        Neo4jClient::list_plan_tasks_scoped(self, projet_atteste, plan_id, tri, limite, decalage)
            .await
    }

    async fn get_task_with_full_details(
        &self,
        task_id: Uuid,
    ) -> anyhow::Result<Option<TaskDetails>> {
        self.get_task_with_full_details(task_id).await
    }

    async fn analyze_task_impact(&self, task_id: Uuid) -> anyhow::Result<Vec<String>> {
        self.analyze_task_impact(task_id).await
    }

    async fn find_blocked_tasks(
        &self,
        plan_id: Uuid,
    ) -> anyhow::Result<Vec<(TaskNode, Vec<TaskNode>)>> {
        self.find_blocked_tasks(plan_id).await
    }

    async fn update_task_status(&self, task_id: Uuid, status: TaskStatus) -> anyhow::Result<()> {
        self.update_task_status(task_id, status).await
    }

    async fn interrupt_task(&self, task_id: Uuid, reason: &str) -> anyhow::Result<bool> {
        self.interrupt_task(task_id, reason).await
    }

    async fn add_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> anyhow::Result<()> {
        self.add_task_dependency(task_id, depends_on_id).await
    }

    async fn remove_task_dependency(
        &self,
        task_id: Uuid,
        depends_on_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_task_dependency(task_id, depends_on_id).await
    }

    async fn get_task_blockers(&self, task_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_task_blockers(task_id).await
    }

    async fn get_tasks_blocked_by(&self, task_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_tasks_blocked_by(task_id).await
    }

    async fn get_task_dependencies(&self, task_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_task_dependencies(task_id).await
    }

    async fn get_plan_dependency_graph(
        &self,
        plan_id: Uuid,
    ) -> anyhow::Result<(Vec<TaskNode>, Vec<(Uuid, Uuid)>)> {
        self.get_plan_dependency_graph(plan_id).await
    }

    async fn get_task_enrichment_counts(
        &self,
        task_ids: &[String],
    ) -> anyhow::Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentCounts>>
    {
        self.get_task_enrichment_counts(task_ids).await
    }

    async fn get_task_enrichment_data(
        &self,
        task_ids: &[String],
    ) -> anyhow::Result<std::collections::HashMap<String, crate::neo4j::plan::TaskEnrichmentData>>
    {
        self.get_task_enrichment_data(task_ids).await
    }

    async fn get_plan_critical_path(&self, plan_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_plan_critical_path(plan_id).await
    }

    async fn compute_waves(
        &self,
        plan_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::plan::WaveComputationResult> {
        self.compute_waves(plan_id).await
    }

    async fn get_next_available_task(&self, plan_id: Uuid) -> anyhow::Result<Option<TaskNode>> {
        self.get_next_available_task(plan_id).await
    }

    async fn get_task(&self, task_id: Uuid) -> anyhow::Result<Option<TaskNode>> {
        self.get_task(task_id).await
    }

    async fn update_task(&self, task_id: Uuid, updates: &UpdateTaskRequest) -> anyhow::Result<()> {
        self.update_task(task_id, updates).await
    }

    async fn update_task_enrichment(
        &self,
        task_id: Uuid,
        execution_context: Option<&str>,
        persona: Option<&str>,
        prompt_cache: Option<&str>,
    ) -> anyhow::Result<()> {
        self.update_task_enrichment(task_id, execution_context, persona, prompt_cache)
            .await
    }

    async fn delete_task(
        &self,
        task_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::TaskDeletion> {
        self.delete_task(task_id).await
    }

    async fn get_project_for_task(&self, task_id: Uuid) -> anyhow::Result<Option<ProjectNode>> {
        self.get_project_for_task(task_id).await
    }

    async fn get_plan_id_for_task(&self, task_id: Uuid) -> anyhow::Result<Option<Uuid>> {
        self.get_plan_id_for_task(task_id).await
    }

    // ========================================================================
    // Day plan operations
    // ========================================================================

    async fn get_day_plan(&self, user_id: Uuid, date: &str) -> anyhow::Result<Vec<(Uuid, u32)>> {
        self.get_day_plan(user_id, date).await
    }

    async fn set_day_plan(&self, user_id: Uuid, date: &str, ids: &[Uuid]) -> anyhow::Result<()> {
        self.set_day_plan(user_id, date, ids).await
    }

    async fn add_to_day(&self, user_id: Uuid, date: &str, task_id: Uuid) -> anyhow::Result<()> {
        self.add_to_day(user_id, date, task_id).await
    }

    async fn remove_from_day(
        &self,
        user_id: Uuid,
        date: &str,
        task_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_from_day(user_id, date, task_id).await
    }

    // ========================================================================
    // Step operations
    // ========================================================================

    async fn create_step(&self, task_id: Uuid, step: &StepNode) -> anyhow::Result<()> {
        self.create_step(task_id, step).await
    }

    async fn get_task_steps(&self, task_id: Uuid) -> anyhow::Result<Vec<StepNode>> {
        self.get_task_steps(task_id).await
    }

    async fn update_step(&self, step_id: Uuid, updates: &UpdateStepRequest) -> anyhow::Result<()> {
        self.update_step(step_id, updates).await
    }

    async fn update_step_status(&self, step_id: Uuid, status: StepStatus) -> anyhow::Result<()> {
        self.update_step_status(step_id, status).await
    }

    async fn get_task_step_progress(&self, task_id: Uuid) -> anyhow::Result<(u32, u32)> {
        self.get_task_step_progress(task_id).await
    }

    async fn get_step(&self, step_id: Uuid) -> anyhow::Result<Option<StepNode>> {
        self.get_step(step_id).await
    }

    async fn delete_step(&self, step_id: Uuid) -> anyhow::Result<()> {
        self.delete_step(step_id).await
    }

    async fn complete_pending_steps_for_task(&self, task_id: Uuid) -> anyhow::Result<u32> {
        self.complete_pending_steps_for_task(task_id).await
    }

    // ========================================================================
    // Constraint operations
    // ========================================================================

    async fn create_constraint(
        &self,
        plan_id: Uuid,
        constraint: &ConstraintNode,
    ) -> anyhow::Result<()> {
        self.create_constraint(plan_id, constraint).await
    }

    async fn get_plan_constraints(&self, plan_id: Uuid) -> anyhow::Result<Vec<ConstraintNode>> {
        self.get_plan_constraints(plan_id).await
    }

    async fn get_constraint(&self, constraint_id: Uuid) -> anyhow::Result<Option<ConstraintNode>> {
        self.get_constraint(constraint_id).await
    }

    async fn update_constraint(
        &self,
        constraint_id: Uuid,
        description: Option<String>,
        constraint_type: Option<ConstraintType>,
        enforced_by: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_constraint(constraint_id, description, constraint_type, enforced_by)
            .await
    }

    async fn delete_constraint(&self, constraint_id: Uuid) -> anyhow::Result<()> {
        self.delete_constraint(constraint_id).await
    }
}

#[async_trait]
impl DecisionStore for Neo4jClient {
    // ========================================================================
    // Decision operations
    // ========================================================================

    async fn create_decision(&self, task_id: Uuid, decision: &DecisionNode) -> anyhow::Result<()> {
        self.create_decision(task_id, decision).await
    }

    async fn create_decision_global(
        &self,
        decision: &DecisionNode,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<()> {
        self.create_decision_global(decision, project_id).await
    }

    async fn get_decision(&self, decision_id: Uuid) -> anyhow::Result<Option<DecisionNode>> {
        self.get_decision(decision_id).await
    }

    async fn get_decision_project_id(&self, decision_id: Uuid) -> anyhow::Result<Option<String>> {
        self.get_decision_project_id(decision_id).await
    }

    async fn get_decision_project_ids(
        &self,
        decision_ids: &[Uuid],
    ) -> anyhow::Result<std::collections::HashMap<Uuid, Uuid>> {
        self.get_decision_project_ids(decision_ids).await
    }

    async fn update_decision(
        &self,
        decision_id: Uuid,
        description: Option<String>,
        rationale: Option<String>,
        chosen_option: Option<String>,
        status: Option<DecisionStatus>,
    ) -> anyhow::Result<()> {
        self.update_decision(decision_id, description, rationale, chosen_option, status)
            .await
    }

    async fn delete_decision(&self, decision_id: Uuid) -> anyhow::Result<()> {
        self.delete_decision(decision_id).await
    }

    async fn get_decisions_for_entity(
        &self,
        entity_type: &str,
        entity_id: &str,
        limit: u32,
    ) -> anyhow::Result<Vec<DecisionNode>> {
        self.get_decisions_for_entity(entity_type, entity_id, limit)
            .await
    }

    async fn set_decision_embedding(
        &self,
        decision_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> anyhow::Result<()> {
        self.set_decision_embedding(decision_id, embedding, model)
            .await
    }

    async fn get_decision_embedding(&self, decision_id: Uuid) -> anyhow::Result<Option<Vec<f32>>> {
        self.get_decision_embedding(decision_id).await
    }

    async fn list_every_decision(&self) -> anyhow::Result<Vec<DecisionNode>> {
        self.list_every_decision().await
    }

    async fn get_decisions_without_embedding(&self) -> anyhow::Result<Vec<(Uuid, String, String)>> {
        self.get_decisions_without_embedding().await
    }

    async fn search_decisions_by_vector(
        &self,
        query_embedding: &[f32],
        limit: usize,
        project_id: Option<&str>,
    ) -> anyhow::Result<Vec<(DecisionNode, f64)>> {
        self.search_decisions_by_vector(query_embedding, limit, project_id)
            .await
    }

    async fn get_decisions_affecting(
        &self,
        entity_type: &str,
        entity_id: &str,
        status_filter: Option<&str>,
    ) -> anyhow::Result<Vec<DecisionNode>> {
        self.get_decisions_affecting(entity_type, entity_id, status_filter)
            .await
    }

    async fn add_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        impact_description: Option<&str>,
    ) -> anyhow::Result<()> {
        self.add_decision_affects(decision_id, entity_type, entity_id, impact_description)
            .await
    }

    async fn remove_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> anyhow::Result<()> {
        self.remove_decision_affects(decision_id, entity_type, entity_id)
            .await
    }

    async fn list_decision_affects(
        &self,
        decision_id: Uuid,
    ) -> anyhow::Result<Vec<AffectsRelation>> {
        self.list_decision_affects(decision_id).await
    }

    async fn supersede_decision(
        &self,
        new_decision_id: Uuid,
        old_decision_id: Uuid,
    ) -> anyhow::Result<()> {
        self.supersede_decision(new_decision_id, old_decision_id)
            .await
    }

    async fn get_decision_timeline(
        &self,
        task_id: Option<Uuid>,
        from: Option<&str>,
        to: Option<&str>,
    ) -> anyhow::Result<Vec<DecisionTimelineEntry>> {
        self.get_decision_timeline(task_id, from, to).await
    }

    async fn list_decisions_by_status(
        &self,
        status: DecisionStatus,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<DecisionListItem>, usize)> {
        self.list_decisions_by_status(status, project_id, workspace_slug, limit, offset)
            .await
    }
}

#[async_trait]
impl CommitStore for Neo4jClient {
    // ========================================================================
    // Dependency analysis
    // ========================================================================

    async fn find_dependent_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<String>> {
        self.find_dependent_files(file_path, depth, project_id)
            .await
    }

    async fn find_impacted_files(
        &self,
        file_path: &str,
        depth: u32,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<String>> {
        self.find_impacted_files(file_path, depth, project_id).await
    }

    // ========================================================================
    // Task-file linking
    // ========================================================================

    async fn link_task_to_files(&self, task_id: Uuid, file_paths: &[String]) -> anyhow::Result<()> {
        self.link_task_to_files(task_id, file_paths).await
    }

    // ========================================================================
    // Commit operations
    // ========================================================================

    async fn create_commit(&self, commit: &CommitNode) -> anyhow::Result<()> {
        self.create_commit(commit).await
    }

    async fn get_commit(&self, hash: &str) -> anyhow::Result<Option<CommitNode>> {
        self.get_commit(hash).await
    }

    async fn link_commit_to_task(&self, commit_hash: &str, task_id: Uuid) -> anyhow::Result<()> {
        self.link_commit_to_task(commit_hash, task_id).await
    }

    async fn link_commit_to_task_from(
        &self,
        commit_hash: &str,
        task_id: Uuid,
        source: &str,
    ) -> anyhow::Result<()> {
        self.link_commit_to_task_from(commit_hash, task_id, source)
            .await
    }

    async fn link_commit_to_plan(&self, commit_hash: &str, plan_id: Uuid) -> anyhow::Result<()> {
        self.link_commit_to_plan(commit_hash, plan_id).await
    }

    async fn get_task_commits(&self, task_id: Uuid) -> anyhow::Result<Vec<CommitNode>> {
        self.get_task_commits(task_id).await
    }

    async fn get_plan_commits(&self, plan_id: Uuid) -> anyhow::Result<Vec<CommitNode>> {
        self.get_plan_commits(plan_id).await
    }

    async fn delete_commit(&self, hash: &str) -> anyhow::Result<()> {
        self.delete_commit(hash).await
    }

    // ========================================================================
    // TOUCHES operations (Commit → File)
    // ========================================================================

    async fn create_commit_touches(
        &self,
        commit_hash: &str,
        files: &[FileChangedInfo],
    ) -> anyhow::Result<()> {
        self.create_commit_touches(commit_hash, files).await
    }

    async fn get_commit_files(&self, commit_hash: &str) -> anyhow::Result<Vec<CommitFileInfo>> {
        self.get_commit_files(commit_hash).await
    }

    async fn get_file_history(
        &self,
        file_path: &str,
        limit: Option<i64>,
    ) -> anyhow::Result<Vec<FileHistoryEntry>> {
        self.get_file_history(file_path, limit).await
    }

    async fn ping_freshness_for_files(&self, file_paths: &[String]) -> anyhow::Result<usize> {
        self.ping_freshness_for_files(file_paths).await
    }

    // ========================================================================
    // CO_CHANGED operations (File ↔ File)
    // ========================================================================

    async fn compute_co_changed(
        &self,
        project_id: Uuid,
        since: Option<chrono::DateTime<chrono::Utc>>,
        min_count: i64,
        max_relations: i64,
    ) -> anyhow::Result<i64> {
        self.compute_co_changed(project_id, since, min_count, max_relations)
            .await
    }

    async fn update_project_co_change_timestamp(&self, id: Uuid) -> anyhow::Result<()> {
        self.update_project_co_change_timestamp(id).await
    }

    async fn get_co_change_graph(
        &self,
        project_id: Uuid,
        min_count: i64,
        limit: i64,
    ) -> anyhow::Result<Vec<CoChangePair>> {
        self.get_co_change_graph(project_id, min_count, limit).await
    }

    async fn get_file_co_changers(
        &self,
        file_path: &str,
        min_count: i64,
        limit: i64,
    ) -> anyhow::Result<Vec<CoChanger>> {
        self.get_file_co_changers(file_path, min_count, limit).await
    }

    async fn compute_co_changed_transitive(
        &self,
        project_id: Uuid,
        max_depth: i64,
        min_score: f64,
    ) -> anyhow::Result<i64> {
        self.compute_co_changed_transitive(project_id, max_depth, min_score)
            .await
    }

    async fn get_file_transitive_co_changers(
        &self,
        file_path: &str,
        min_score: f64,
        limit: i64,
    ) -> anyhow::Result<Vec<TransitiveCoChanger>> {
        self.get_file_transitive_co_changers(file_path, min_score, limit)
            .await
    }
}

#[async_trait]
impl ReleaseStore for Neo4jClient {
    // ========================================================================
    // Release operations
    // ========================================================================

    async fn create_release(&self, release: &ReleaseNode) -> anyhow::Result<()> {
        self.create_release(release).await
    }

    async fn get_release(&self, id: Uuid) -> anyhow::Result<Option<ReleaseNode>> {
        self.get_release(id).await
    }

    async fn list_project_releases(&self, project_id: Uuid) -> anyhow::Result<Vec<ReleaseNode>> {
        self.list_project_releases(project_id).await
    }

    async fn update_release(
        &self,
        id: Uuid,
        status: Option<ReleaseStatus>,
        target_date: DateChange,
        released_at: DateChange,
        title: Option<String>,
        description: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_release(id, status, target_date, released_at, title, description)
            .await
    }

    async fn add_task_to_release(&self, release_id: Uuid, task_id: Uuid) -> anyhow::Result<()> {
        self.add_task_to_release(release_id, task_id).await
    }

    async fn add_commit_to_release(
        &self,
        release_id: Uuid,
        commit_hash: &str,
    ) -> anyhow::Result<()> {
        self.add_commit_to_release(release_id, commit_hash).await
    }

    async fn remove_commit_from_release(
        &self,
        release_id: Uuid,
        commit_hash: &str,
    ) -> anyhow::Result<()> {
        self.remove_commit_from_release(release_id, commit_hash)
            .await
    }

    async fn get_release_details(
        &self,
        release_id: Uuid,
    ) -> anyhow::Result<Option<(ReleaseNode, Vec<TaskNode>, Vec<CommitNode>)>> {
        self.get_release_details(release_id).await
    }

    async fn delete_release(&self, release_id: Uuid) -> anyhow::Result<()> {
        self.delete_release(release_id).await
    }

    // ========================================================================
    // Environment & deployment operations
    // ========================================================================

    async fn create_environment(&self, env: &EnvironmentNode) -> anyhow::Result<()> {
        self.create_environment(env).await
    }

    async fn get_environment(&self, id: Uuid) -> anyhow::Result<Option<EnvironmentNode>> {
        self.get_environment(id).await
    }

    async fn list_project_environments(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<EnvironmentNode>> {
        self.list_project_environments(project_id).await
    }

    async fn update_environment(
        &self,
        id: Uuid,
        name: Option<String>,
        kind: Option<EnvironmentKind>,
        url: Option<String>,
        description: Option<String>,
        config: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_environment(id, name, kind, url, description, config)
            .await
    }

    async fn delete_environment(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_environment(id).await
    }

    async fn create_deployment(&self, deployment: &DeploymentNode) -> anyhow::Result<()> {
        self.create_deployment(deployment).await
    }

    async fn get_deployment(&self, id: Uuid) -> anyhow::Result<Option<DeploymentNode>> {
        self.get_deployment(id).await
    }

    async fn list_environment_deployments(
        &self,
        environment_id: Uuid,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<DeploymentNode>, usize)> {
        self.list_environment_deployments(environment_id, limit, offset)
            .await
    }

    async fn update_deployment(
        &self,
        id: Uuid,
        status: Option<DeploymentStatus>,
        finished_at: Option<chrono::DateTime<chrono::Utc>>,
        notes: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_deployment(id, status, finished_at, notes).await
    }

    async fn get_deployment_matrix(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<DeploymentMatrixEntry>> {
        self.get_deployment_matrix(project_id).await
    }

    // ========================================================================
    // Milestone operations
    // ========================================================================

    async fn create_milestone(&self, milestone: &MilestoneNode) -> anyhow::Result<()> {
        self.create_milestone(milestone).await
    }

    async fn get_milestone(&self, id: Uuid) -> anyhow::Result<Option<MilestoneNode>> {
        self.get_milestone(id).await
    }

    async fn list_project_milestones(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<MilestoneNode>> {
        self.list_project_milestones(project_id).await
    }

    async fn update_milestone(
        &self,
        id: Uuid,
        status: Option<MilestoneStatus>,
        target_date: DateChange,
        closed_at: DateChange,
        title: Option<String>,
        description: Option<String>,
    ) -> anyhow::Result<()> {
        self.update_milestone(id, status, target_date, closed_at, title, description)
            .await
    }

    async fn add_task_to_milestone(&self, milestone_id: Uuid, task_id: Uuid) -> anyhow::Result<()> {
        self.add_task_to_milestone(milestone_id, task_id).await
    }

    async fn link_plan_to_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> anyhow::Result<()> {
        self.link_plan_to_milestone(plan_id, milestone_id).await
    }

    async fn unlink_plan_from_milestone(
        &self,
        plan_id: Uuid,
        milestone_id: Uuid,
    ) -> anyhow::Result<()> {
        self.unlink_plan_from_milestone(plan_id, milestone_id).await
    }

    async fn list_plans_of_milestone(
        &self,
        milestone: MilestoneRef,
    ) -> anyhow::Result<Vec<PlanNode>> {
        self.list_plans_of_milestone(milestone).await
    }

    async fn list_milestones_of(&self, of: WorksToward) -> anyhow::Result<Vec<MilestoneRef>> {
        self.list_milestones_of(of).await
    }

    async fn get_milestone_details(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<Option<(MilestoneNode, Vec<TaskNode>)>> {
        self.get_milestone_details(milestone_id).await
    }

    async fn get_milestone_progress(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<(u32, u32, u32, u32)> {
        self.get_milestone_progress(milestone_id).await
    }

    async fn get_milestone_tasks_with_plans(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<Vec<TaskWithPlan>> {
        self.get_milestone_tasks_with_plans(milestone_id).await
    }

    async fn get_milestone_steps_batch(
        &self,
        milestone_id: Uuid,
    ) -> anyhow::Result<std::collections::HashMap<Uuid, Vec<StepNode>>> {
        self.get_milestone_steps_batch(milestone_id).await
    }

    async fn delete_milestone(&self, milestone_id: Uuid) -> anyhow::Result<()> {
        self.delete_milestone(milestone_id).await
    }

    async fn get_milestone_tasks(&self, milestone_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_milestone_tasks(milestone_id).await
    }

    async fn get_release_tasks(&self, release_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_release_tasks(release_id).await
    }

    // ========================================================================
    // Project stats
    // ========================================================================

    async fn get_project_progress(&self, project_id: Uuid) -> anyhow::Result<(u32, u32, u32, u32)> {
        self.get_project_progress(project_id).await
    }

    async fn get_project_task_dependencies(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, Uuid)>> {
        self.get_project_task_dependencies(project_id).await
    }

    async fn get_project_tasks(&self, project_id: Uuid) -> anyhow::Result<Vec<TaskNode>> {
        self.get_project_tasks(project_id).await
    }

    // ========================================================================
    // Filtered list operations with pagination
    // ========================================================================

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
    ) -> anyhow::Result<(Vec<PlanNode>, usize)> {
        self.list_plans_filtered(
            project_id,
            workspace_slug,
            statuses,
            priority_min,
            priority_max,
            search,
            limit,
            offset,
            sort_by,
            sort_order,
        )
        .await
    }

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
    ) -> anyhow::Result<(Vec<TaskWithPlan>, usize)> {
        self.list_all_tasks_filtered(
            plan_id,
            project_id,
            workspace_slug,
            statuses,
            priority_min,
            priority_max,
            tags,
            assigned_to,
            limit,
            offset,
            sort_by,
            sort_order,
        )
        .await
    }

    async fn list_releases_filtered(
        &self,
        project_id: Uuid,
        statuses: Option<Vec<String>>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> anyhow::Result<(Vec<ReleaseNode>, usize)> {
        self.list_releases_filtered(project_id, statuses, limit, offset, sort_by, sort_order)
            .await
    }

    async fn list_milestones_filtered(
        &self,
        project_id: Uuid,
        statuses: Option<Vec<String>>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> anyhow::Result<(Vec<MilestoneNode>, usize)> {
        self.list_milestones_filtered(project_id, statuses, limit, offset, sort_by, sort_order)
            .await
    }

    async fn list_projects_filtered(
        &self,
        search: Option<&str>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> anyhow::Result<(Vec<ProjectNode>, usize)> {
        self.list_projects_filtered(search, limit, offset, sort_by, sort_order)
            .await
    }
}

#[async_trait]
impl NoteStore for Neo4jClient {
    // ========================================================================
    // Document operations
    // ========================================================================

    async fn create_document(
        &self,
        document: &Document,
        chunks: &[DocumentChunk],
    ) -> anyhow::Result<()> {
        self.create_document(document, chunks).await
    }

    async fn create_epistemic_source(
        &self,
        source: &crate::epistemic::Source,
    ) -> anyhow::Result<()> {
        Neo4jClient::create_epistemic_source(self, source).await
    }

    async fn create_ingestion(
        &self,
        ingestion: &crate::epistemic::Ingestion,
    ) -> anyhow::Result<()> {
        Neo4jClient::create_ingestion(self, ingestion).await
    }

    async fn set_retracted(
        &self,
        id: Uuid,
        retracted: bool,
        cause: &str,
    ) -> anyhow::Result<Vec<Uuid>> {
        Neo4jClient::set_retracted(self, id, retracted, cause).await
    }

    async fn set_contradiction(
        &self,
        a: Uuid,
        b: Uuid,
        open: bool,
        cause: &str,
    ) -> anyhow::Result<Vec<Uuid>> {
        Neo4jClient::set_contradiction(self, a, b, open, cause).await
    }

    async fn epistemic_standing(&self, id: Uuid) -> anyhow::Result<crate::epistemic::Standing> {
        Neo4jClient::epistemic_standing(self, id).await
    }

    async fn revision_journal(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Vec<crate::epistemic::RevisionRecord>> {
        Neo4jClient::revision_journal(self, id).await
    }

    async fn create_observation(
        &self,
        observation: &crate::epistemic::Observation,
    ) -> anyhow::Result<()> {
        Neo4jClient::create_observation(self, observation).await
    }

    async fn create_deduction(
        &self,
        deduction: &crate::epistemic::Deduction,
    ) -> anyhow::Result<()> {
        Neo4jClient::create_deduction(self, deduction).await
    }

    async fn create_consult_run(
        &self,
        run: &crate::epistemic::model::ConsultRun,
    ) -> anyhow::Result<()> {
        Neo4jClient::create_consult_run(self, run).await
    }

    async fn update_consult_run(
        &self,
        id: Uuid,
        update: &crate::epistemic::model::ConsultRunUpdate,
    ) -> anyhow::Result<crate::epistemic::model::ConsultRun> {
        Neo4jClient::update_consult_run(self, id, update).await
    }

    async fn get_consult_trace(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::epistemic::model::ConsultTrace>> {
        Neo4jClient::get_consult_trace(self, id).await
    }

    async fn scope_entities(
        &self,
        scope: &crate::epistemic::model::ConsultScope,
        excluded_projects: &[Uuid],
    ) -> anyhow::Result<crate::epistemic::model::ScopeEntities> {
        Neo4jClient::scope_entities(self, scope, excluded_projects).await
    }

    async fn personas_for_entities(&self, ids: &[Uuid]) -> anyhow::Result<Vec<(Uuid, f64)>> {
        Neo4jClient::personas_for_entities(self, ids).await
    }

    async fn record_persona_outcome(
        &self,
        persona_id: Uuid,
        outcome: crate::epistemic::model::ConsultOutcome,
    ) -> anyhow::Result<(f64, f64)> {
        Neo4jClient::record_persona_outcome(self, persona_id, outcome).await
    }

    async fn get_document(&self, id: Uuid) -> anyhow::Result<Option<Document>> {
        self.get_document(id).await
    }

    async fn find_document_by_sha256(
        &self,
        sha256: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Option<Document>> {
        self.find_document_by_sha256(sha256, project_id).await
    }

    async fn list_project_documents(&self, project_id: Uuid) -> anyhow::Result<Vec<Document>> {
        self.list_project_documents(project_id).await
    }

    async fn get_document_chunks(&self, document_id: Uuid) -> anyhow::Result<Vec<DocumentChunk>> {
        self.get_document_chunks(document_id).await
    }

    async fn upsert_document_chunks(
        &self,
        document_id: Uuid,
        chunks: &[DocumentChunk],
    ) -> anyhow::Result<usize> {
        self.upsert_document_chunks(document_id, chunks).await
    }

    async fn set_document_chunk_embeddings(
        &self,
        embeddings: &[(Uuid, Vec<f32>)],
        model: &str,
    ) -> anyhow::Result<usize> {
        self.set_document_chunk_embeddings(embeddings, model).await
    }

    async fn vector_search_document_chunks(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        min_similarity: Option<f64>,
    ) -> anyhow::Result<Vec<DocumentChunkHit>> {
        self.vector_search_document_chunks(embedding, limit, project_id, min_similarity)
            .await
    }

    async fn delete_document(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_document(id).await
    }

    async fn link_document_to_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> anyhow::Result<bool> {
        self.link_document_to_entity(document_id, entity_type, entity_id)
            .await
    }

    async fn unlink_document_from_entity(
        &self,
        document_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> anyhow::Result<()> {
        self.unlink_document_from_entity(document_id, entity_type, entity_id)
            .await
    }

    async fn get_documents_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> anyhow::Result<Vec<Document>> {
        self.get_documents_for_entity(entity_type, entity_id).await
    }

    async fn link_note_to_document(&self, note_id: Uuid, document_id: Uuid) -> anyhow::Result<()> {
        self.link_note_to_document(note_id, document_id).await
    }

    // ========================================================================
    // Knowledge Note operations
    // ========================================================================

    async fn create_note(&self, note: &Note) -> anyhow::Result<()> {
        self.create_note(note).await
    }

    async fn get_note(&self, id: Uuid) -> anyhow::Result<Option<Note>> {
        self.get_note(id).await
    }

    async fn update_note(
        &self,
        id: Uuid,
        content: Option<String>,
        importance: Option<NoteImportance>,
        status: Option<NoteStatus>,
        tags: Option<Vec<String>>,
        staleness_score: Option<f64>,
    ) -> anyhow::Result<Option<Note>> {
        self.update_note(id, content, importance, status, tags, staleness_score)
            .await
    }

    async fn rescope_note(&self, note_id: Uuid, project_id: Option<Uuid>) -> anyhow::Result<()> {
        self.rescope_note(note_id, project_id).await
    }

    async fn delete_note(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_note(id).await
    }

    async fn list_notes(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        filters: &NoteFilters,
    ) -> anyhow::Result<(Vec<Note>, usize)> {
        self.list_notes(project_id, workspace_slug, filters).await
    }

    async fn link_note_to_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
        signature_hash: Option<&str>,
        body_hash: Option<&str>,
    ) -> anyhow::Result<bool> {
        self.link_note_to_entity(note_id, entity_type, entity_id, signature_hash, body_hash)
            .await
    }

    async fn unlink_note_from_entity(
        &self,
        note_id: Uuid,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> anyhow::Result<()> {
        self.unlink_note_from_entity(note_id, entity_type, entity_id)
            .await
    }

    async fn propagate_structural_links(&self, project_id: Uuid) -> anyhow::Result<usize> {
        self.propagate_structural_links(project_id).await
    }

    async fn propagate_high_level_links(&self, project_id: Uuid) -> anyhow::Result<usize> {
        self.propagate_high_level_links(project_id).await
    }

    async fn propagate_note_via_feature_graph(
        &self,
        note_id: Uuid,
        feature_graph_id: &str,
    ) -> anyhow::Result<usize> {
        self.propagate_note_via_feature_graph(note_id, feature_graph_id)
            .await
    }

    async fn propagate_note_via_skill(
        &self,
        note_id: Uuid,
        skill_id: &str,
    ) -> anyhow::Result<usize> {
        self.propagate_note_via_skill(note_id, skill_id).await
    }

    async fn propagate_note_via_protocol(
        &self,
        note_id: Uuid,
        protocol_id: &str,
    ) -> anyhow::Result<usize> {
        self.propagate_note_via_protocol(note_id, protocol_id).await
    }

    async fn propagate_semantic_links(
        &self,
        project_id: Uuid,
        min_similarity: f64,
    ) -> anyhow::Result<usize> {
        self.propagate_semantic_links(project_id, min_similarity)
            .await
    }

    async fn semantic_anchor_note(
        &self,
        note_id: Uuid,
        project_id: Uuid,
        min_similarity: f64,
    ) -> anyhow::Result<usize> {
        self.semantic_anchor_note(note_id, project_id, min_similarity)
            .await
    }

    async fn anchor_orphan_notes_to_project(&self, project_id: Uuid) -> anyhow::Result<usize> {
        self.anchor_orphan_notes_to_project(project_id).await
    }

    async fn get_notes_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
    ) -> anyhow::Result<Vec<Note>> {
        self.get_notes_for_entity(entity_type, entity_id).await
    }

    async fn get_propagated_notes(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
        max_depth: u32,
        min_score: f64,
        relation_types: Option<&[String]>,
        source_project_id: Option<Uuid>,
        force_cross_project: bool,
    ) -> anyhow::Result<Vec<PropagatedNote>> {
        self.get_propagated_notes(
            entity_type,
            entity_id,
            max_depth,
            min_score,
            relation_types,
            source_project_id,
            force_cross_project,
        )
        .await
    }

    async fn get_workspace_notes_for_project(
        &self,
        project_id: Uuid,
        propagation_factor: f64,
    ) -> anyhow::Result<Vec<PropagatedNote>> {
        self.get_workspace_notes_for_project(project_id, propagation_factor)
            .await
    }

    async fn supersede_note(&self, old_note_id: Uuid, new_note_id: Uuid) -> anyhow::Result<()> {
        self.supersede_note(old_note_id, new_note_id).await
    }

    async fn confirm_note(
        &self,
        note_id: Uuid,
        confirmed_by: &str,
    ) -> anyhow::Result<Option<Note>> {
        self.confirm_note(note_id, confirmed_by).await
    }

    async fn get_notes_needing_review(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
    ) -> anyhow::Result<Vec<Note>> {
        self.get_notes_needing_review(project_id, workspace_slug)
            .await
    }

    async fn update_staleness_scores(&self) -> anyhow::Result<usize> {
        self.update_staleness_scores().await
    }

    async fn get_note_anchors(&self, note_id: Uuid) -> anyhow::Result<Vec<NoteAnchor>> {
        self.get_note_anchors(note_id).await
    }

    async fn set_note_embedding(
        &self,
        note_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> anyhow::Result<()> {
        self.set_note_embedding(note_id, embedding, model).await
    }

    async fn get_note_embedding(&self, note_id: Uuid) -> anyhow::Result<Option<Vec<f32>>> {
        self.get_note_embedding(note_id).await
    }

    async fn vector_search_notes(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        min_similarity: Option<f64>,
    ) -> anyhow::Result<Vec<(Note, f64)>> {
        self.vector_search_notes(embedding, limit, project_id, workspace_slug, min_similarity)
            .await
    }

    async fn list_notes_without_embedding(
        &self,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<Note>, usize)> {
        self.list_notes_without_embedding(limit, offset).await
    }
}

#[async_trait]
impl AnalyticsStore for Neo4jClient {
    // ========================================================================
    // Code embedding operations (File & Function vector search)
    // ========================================================================

    async fn set_file_embedding(
        &self,
        file_path: &str,
        embedding: &[f32],
        model: &str,
    ) -> anyhow::Result<()> {
        self.set_file_embedding(file_path, embedding, model).await
    }

    async fn set_function_embedding(
        &self,
        function_name: &str,
        file_path: &str,
        embedding: &[f32],
        model: &str,
    ) -> anyhow::Result<()> {
        self.set_function_embedding(function_name, file_path, embedding, model)
            .await
    }

    async fn vector_search_files(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, f64)>> {
        self.vector_search_files(embedding, limit, project_id).await
    }

    async fn vector_search_functions(
        &self,
        embedding: &[f32],
        limit: usize,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<(String, String, f64)>> {
        self.vector_search_functions(embedding, limit, project_id)
            .await
    }

    // ========================================================================
    // Synapse operations (Phase 2 — Neural Network)
    // ========================================================================

    async fn create_synapses(
        &self,
        note_id: Uuid,
        neighbors: &[(Uuid, f64)],
    ) -> anyhow::Result<usize> {
        self.create_synapses(note_id, neighbors).await
    }

    async fn get_synapses(&self, note_id: Uuid) -> anyhow::Result<Vec<(Uuid, f64)>> {
        self.get_synapses(note_id).await
    }

    async fn delete_synapses(&self, note_id: Uuid) -> anyhow::Result<usize> {
        self.delete_synapses(note_id).await
    }

    async fn get_project_note_entity_links(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String, String)>> {
        self.get_project_note_entity_links(project_id).await
    }

    async fn get_project_note_synapses(
        &self,
        project_id: Uuid,
        min_weight: f64,
    ) -> anyhow::Result<Vec<(String, String, f64)>> {
        self.get_project_note_synapses(project_id, min_weight).await
    }

    async fn get_project_decisions_for_graph(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(DecisionNode, Vec<AffectsRelation>)>> {
        self.get_project_decisions_for_graph(project_id).await
    }

    // ========================================================================
    // Energy operations (Phase 2 — Neural Network)
    // ========================================================================

    async fn update_energy_scores(&self, half_life_days: f64) -> anyhow::Result<usize> {
        self.update_energy_scores(half_life_days).await
    }

    async fn boost_energy(&self, note_id: Uuid, amount: f64) -> anyhow::Result<()> {
        self.boost_energy(note_id, amount).await
    }

    async fn track_reactivation(&self, note_ids: &[Uuid]) -> anyhow::Result<usize> {
        self.track_reactivation(note_ids).await
    }

    async fn reinforce_synapses(&self, note_ids: &[Uuid], boost: f64) -> anyhow::Result<usize> {
        self.reinforce_synapses(note_ids, boost).await
    }

    async fn decay_synapses(
        &self,
        policy: &crate::neurons::forgetting::DecayPolicy,
    ) -> anyhow::Result<crate::neurons::forgetting::PassReport> {
        self.decay_synapses(policy).await
    }

    async fn shadow_synapse_edges(
        &self,
        project_id: Uuid,
        from: &[Uuid],
    ) -> anyhow::Result<Vec<crate::neurons::synaptic_shadow::ShadowEdgeRow>> {
        self.shadow_synapse_edges(project_id, from).await
    }

    async fn reward_shadow_synapses(
        &self,
        project_id: Uuid,
        pairs: &[(Uuid, Uuid)],
        delta: f64,
        now: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<usize> {
        self.reward_shadow_synapses(project_id, pairs, delta, now)
            .await
    }

    async fn decay_shadow_synapses(
        &self,
        scope: &crate::neurons::synaptic_shadow::ShadowDecayScope,
        half_life_days: f64,
        now: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<usize> {
        self.decay_shadow_synapses(scope, half_life_days, now).await
    }

    async fn record_synapse_shadow_trace(
        &self,
        trace: &crate::neurons::synaptic_shadow::SynapseShadowTrace,
        keep: usize,
    ) -> anyhow::Result<()> {
        self.record_synapse_shadow_trace(trace, keep).await
    }

    async fn list_synapse_shadow_traces(
        &self,
        filter: &crate::neurons::synaptic_shadow::ShadowTraceFilter,
    ) -> anyhow::Result<Vec<crate::neurons::synaptic_shadow::SynapseShadowTrace>> {
        self.list_synapse_shadow_traces(filter).await
    }

    async fn get_synapse_shadow_trace(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::neurons::synaptic_shadow::SynapseShadowTrace>> {
        self.get_synapse_shadow_trace(id).await
    }

    async fn claim_shadow_trace_reward(&self, trace_id: Uuid, key: &str) -> anyhow::Result<bool> {
        self.claim_shadow_trace_reward(trace_id, key).await
    }

    async fn shadow_trace_closures(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
        limit: usize,
    ) -> anyhow::Result<Vec<(Uuid, crate::neurons::synaptic_shadow::TaskClosure)>> {
        self.shadow_trace_closures(cutoff, limit).await
    }

    async fn apply_scars(&self, node_ids: &[Uuid], increment: f64) -> anyhow::Result<usize> {
        self.apply_scars(node_ids, increment).await
    }

    async fn heal_scars(&self, node_id: Uuid) -> anyhow::Result<bool> {
        self.heal_scars(node_id).await
    }

    async fn consolidate_memory(&self) -> anyhow::Result<(usize, usize)> {
        self.consolidate_memory().await
    }

    async fn auto_observed_report(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        self.auto_observed_report(project_id).await
    }

    async fn archive_unconfirmed_auto_observed(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<usize> {
        self.archive_unconfirmed_auto_observed(project_id).await
    }

    async fn compute_homeostasis(
        &self,
        project_id: Uuid,
        custom_ranges: Option<&[(String, f64, f64)]>,
    ) -> anyhow::Result<crate::neo4j::models::HomeostasisReport> {
        self.compute_homeostasis(project_id, custom_ranges).await
    }

    async fn compute_structural_drift(
        &self,
        project_id: Uuid,
        warning_threshold: Option<f64>,
        critical_threshold: Option<f64>,
    ) -> anyhow::Result<crate::neo4j::models::StructuralDriftReport> {
        self.compute_structural_drift(project_id, warning_threshold, critical_threshold)
            .await
    }

    async fn increment_frustration(&self, task_id: Uuid, delta: f64) -> anyhow::Result<f64> {
        self.increment_frustration(task_id, delta).await
    }

    async fn decrement_frustration(&self, task_id: Uuid, delta: f64) -> anyhow::Result<f64> {
        self.decrement_frustration(task_id, delta).await
    }

    async fn get_frustration(&self, task_id: Uuid) -> anyhow::Result<f64> {
        self.get_frustration(task_id).await
    }

    async fn get_step_parent_task_id(&self, step_id: Uuid) -> anyhow::Result<Option<Uuid>> {
        self.get_step_parent_task_id(step_id).await
    }

    async fn init_note_energy(&self, project_id: Option<Uuid>) -> anyhow::Result<usize> {
        self.init_note_energy(project_id).await
    }

    async fn list_notes_needing_synapses(
        &self,
        limit: usize,
        offset: usize,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<(Vec<crate::notes::Note>, usize)> {
        self.list_notes_needing_synapses(limit, offset, project_id)
            .await
    }

    async fn create_cross_entity_synapses(
        &self,
        source_id: Uuid,
        neighbors: &[(Uuid, f64)],
    ) -> anyhow::Result<usize> {
        self.create_cross_entity_synapses(source_id, neighbors)
            .await
    }

    async fn get_cross_entity_synapses(
        &self,
        node_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, f64, String)>> {
        self.get_cross_entity_synapses(node_id).await
    }

    async fn list_decisions_needing_synapses(
        &self,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<DecisionNode>, usize)> {
        self.list_decisions_needing_synapses(limit, offset).await
    }

    async fn get_all_synapse_weights(&self, project_id: Option<Uuid>) -> anyhow::Result<Vec<f64>> {
        self.get_all_synapse_weights(project_id).await
    }

    // ========================================================================
    // Graph visualization queries (PM + Chat layers)
    // ========================================================================

    async fn count_project(&self, project_id: Uuid) -> anyhow::Result<ProjectCounts> {
        self.count_project(project_id).await
    }

    async fn get_pm_graph_data(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<(Vec<PmGraphNode>, Vec<PmGraphEdge>)> {
        self.get_pm_graph_data(project_id, limit).await
    }

    async fn get_chat_graph_data(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<(Vec<ChatGraphSession>, Vec<ChatGraphDiscussed>)> {
        self.get_chat_graph_data(project_id, limit).await
    }

    // Feature Graphs

    async fn get_project_import_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_project_import_edges(project_id).await
    }

    async fn get_project_call_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_project_call_edges(project_id).await
    }

    async fn get_project_extends_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_project_extends_edges(project_id).await
    }

    async fn get_project_implements_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_project_implements_edges(project_id).await
    }

    async fn batch_update_file_analytics(
        &self,
        updates: &[crate::graph::models::FileAnalyticsUpdate],
    ) -> anyhow::Result<()> {
        self.batch_update_file_analytics(updates).await
    }

    async fn batch_update_function_analytics(
        &self,
        updates: &[crate::graph::models::FunctionAnalyticsUpdate],
    ) -> anyhow::Result<()> {
        self.batch_update_function_analytics(updates).await
    }

    async fn batch_update_fabric_file_analytics(
        &self,
        updates: &[crate::graph::models::FabricFileAnalyticsUpdate],
    ) -> anyhow::Result<()> {
        self.batch_update_fabric_file_analytics(updates).await
    }

    async fn batch_update_structural_dna(
        &self,
        updates: &[crate::graph::models::StructuralDnaUpdate],
    ) -> anyhow::Result<()> {
        self.batch_update_structural_dna(updates).await
    }

    async fn write_predicted_links(
        &self,
        project_id: &str,
        links: &[crate::graph::models::LinkPrediction],
    ) -> anyhow::Result<()> {
        self.write_predicted_links(project_id, links).await
    }

    async fn get_project_structural_dna(
        &self,
        project_id: &str,
    ) -> anyhow::Result<Vec<(String, Vec<f64>)>> {
        self.get_project_structural_dna(project_id).await
    }

    async fn get_file_structural_dna(
        &self,
        project_id: &str,
        path: &str,
    ) -> anyhow::Result<Option<Vec<f64>>> {
        self.get_file_structural_dna(project_id, path).await
    }

    async fn get_import_edges_among(
        &self,
        project_id: uuid::Uuid,
        paths: &[String],
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_import_edges_among(project_id, paths).await
    }

    async fn get_call_edges_among(
        &self,
        project_id: uuid::Uuid,
        ids: &[String],
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.get_call_edges_among(project_id, ids).await
    }

    async fn batch_update_structural_fingerprints(
        &self,
        updates: &[crate::graph::models::StructuralFingerprintUpdate],
    ) -> anyhow::Result<()> {
        self.batch_update_structural_fingerprints(updates).await
    }

    async fn get_project_structural_fingerprints(
        &self,
        project_id: &str,
    ) -> anyhow::Result<Vec<(String, Vec<f64>)>> {
        self.get_project_structural_fingerprints(project_id).await
    }

    async fn get_project_file_signals(
        &self,
        project_id: &str,
    ) -> anyhow::Result<Vec<crate::graph::models::FileSignalRecord>> {
        self.get_project_file_signals(project_id).await
    }

    async fn get_project_synapse_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String, f64)>> {
        self.get_project_synapse_edges(project_id).await
    }

    async fn get_neural_metrics(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::NeuralMetrics> {
        self.get_neural_metrics(project_id).await
    }

    // T5.5 — Churn score
    async fn compute_churn_scores(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::models::FileChurnScore>> {
        self.compute_churn_scores(project_id).await
    }

    async fn batch_update_churn_scores(
        &self,
        updates: &[crate::neo4j::models::FileChurnScore],
    ) -> anyhow::Result<()> {
        self.batch_update_churn_scores(updates).await
    }

    async fn get_top_hotspots(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::neo4j::models::FileChurnScore>> {
        self.get_top_hotspots(project_id, limit).await
    }

    // T5.6 — Knowledge density
    async fn compute_knowledge_density(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::models::FileKnowledgeDensity>> {
        self.compute_knowledge_density(project_id).await
    }

    async fn batch_update_knowledge_density(
        &self,
        updates: &[crate::neo4j::models::FileKnowledgeDensity],
    ) -> anyhow::Result<()> {
        self.batch_update_knowledge_density(updates).await
    }

    async fn get_top_knowledge_gaps(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::neo4j::models::FileKnowledgeDensity>> {
        self.get_top_knowledge_gaps(project_id, limit).await
    }

    // T5.7 — Risk score composite
    async fn compute_risk_scores(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::models::FileRiskScore>> {
        self.compute_risk_scores(project_id).await
    }

    async fn batch_update_risk_scores(
        &self,
        updates: &[crate::neo4j::models::FileRiskScore],
    ) -> anyhow::Result<()> {
        self.batch_update_risk_scores(updates).await
    }

    async fn get_risk_summary(&self, project_id: Uuid) -> anyhow::Result<serde_json::Value> {
        self.get_risk_summary(project_id).await
    }

    async fn batch_upsert_processes(&self, processes: &[ProcessNode]) -> anyhow::Result<()> {
        self.batch_upsert_processes(processes).await
    }

    async fn batch_create_step_relationships(
        &self,
        steps: &[(String, String, u32)],
    ) -> anyhow::Result<()> {
        self.batch_create_step_relationships(steps).await
    }

    async fn delete_project_processes(&self, project_id: Uuid) -> anyhow::Result<u64> {
        self.delete_project_processes(project_id).await
    }

    // ========================================================================
    // Persona operations (delegates to neo4j/persona.rs)
    // ========================================================================

    async fn auto_scope_to_feature_graphs(&self, project_id: Uuid) -> anyhow::Result<usize> {
        self.auto_scope_to_feature_graphs(project_id).await
    }

    async fn compute_adaptive_thresholds(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::persona::AdaptivePersonaThresholds> {
        self.compute_adaptive_thresholds(project_id).await
    }

    async fn auto_grow_file_knows(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.auto_grow_file_knows(persona_id, file_path, weight)
            .await
    }

    // ========================================================================
    // Persona learning methods
    // ========================================================================

    async fn propagate_knows_via_co_change(
        &self,
        persona_id: Uuid,
        file_path: &str,
        base_weight: f64,
    ) -> anyhow::Result<usize> {
        self.propagate_knows_via_co_change(persona_id, file_path, base_weight)
            .await
    }

    async fn rate_limited_energy_boost(
        &self,
        persona_id: Uuid,
        boost: f64,
        max_per_cycle: f64,
    ) -> anyhow::Result<bool> {
        self.rate_limited_energy_boost(persona_id, boost, max_per_cycle)
            .await
    }

    async fn get_learning_health(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::analytics::LearningHealthReport> {
        self.get_learning_health(project_id).await
    }

    // ========================================================================
    // Analysis Profile operations (delegates to neo4j/profile.rs)
    // ========================================================================

    async fn create_analysis_profile(
        &self,
        profile: &crate::graph::models::AnalysisProfile,
    ) -> anyhow::Result<()> {
        self.create_analysis_profile(profile).await
    }

    async fn list_analysis_profiles(
        &self,
        project_id: Option<&str>,
    ) -> anyhow::Result<Vec<crate::graph::models::AnalysisProfile>> {
        self.list_analysis_profiles(project_id).await
    }

    async fn get_analysis_profile(
        &self,
        id: &str,
    ) -> anyhow::Result<Option<crate::graph::models::AnalysisProfile>> {
        self.get_analysis_profile(id).await
    }

    async fn delete_analysis_profile(&self, id: &str) -> anyhow::Result<()> {
        self.delete_analysis_profile(id).await
    }

    async fn get_knowledge_density(
        &self,
        file_path: &str,
        project_id: &str,
    ) -> anyhow::Result<f64> {
        self.get_knowledge_density(file_path, project_id).await
    }

    async fn get_node_pagerank(&self, file_path: &str, project_id: &str) -> anyhow::Result<f64> {
        self.get_node_pagerank(file_path, project_id).await
    }

    async fn get_bridge_proximity(
        &self,
        file_path: &str,
        project_id: &str,
    ) -> anyhow::Result<Vec<(String, f64)>> {
        self.get_bridge_proximity(file_path, project_id).await
    }

    async fn find_bridge_subgraph(
        &self,
        source: &str,
        target: &str,
        max_hops: u32,
        relation_types: &[String],
        project_id: &str,
    ) -> anyhow::Result<(
        Vec<crate::graph::models::BridgeRawNode>,
        Vec<crate::graph::models::BridgeRawEdge>,
    )> {
        self.find_bridge_subgraph(source, target, max_hops, relation_types, project_id)
            .await
    }

    async fn get_avg_multi_signal_score(&self, project_id: Uuid) -> anyhow::Result<f64> {
        self.get_avg_multi_signal_score(project_id).await
    }

    // ========================================================================
    // Topology Firewall (delegates to neo4j/topology.rs)
    // ========================================================================

    async fn create_topology_rule(
        &self,
        rule: &crate::graph::models::TopologyRule,
    ) -> anyhow::Result<()> {
        self.create_topology_rule(rule).await
    }

    async fn list_topology_rules(
        &self,
        project_id: &str,
    ) -> anyhow::Result<Vec<crate::graph::models::TopologyRule>> {
        self.list_topology_rules(project_id).await
    }

    async fn delete_topology_rule(&self, rule_id: &str) -> anyhow::Result<Option<String>> {
        self.delete_topology_rule(rule_id).await
    }

    async fn check_topology_rules(
        &self,
        project_id: &str,
    ) -> anyhow::Result<Vec<crate::graph::models::TopologyViolation>> {
        self.check_topology_rules(project_id).await
    }

    async fn check_file_topology(
        &self,
        project_id: &str,
        file_path: &str,
        new_imports: &[String],
    ) -> anyhow::Result<Vec<crate::graph::models::TopologyViolation>> {
        self.check_file_topology(project_id, file_path, new_imports)
            .await
    }

    async fn health_check(&self) -> anyhow::Result<bool> {
        match self.execute("RETURN 1 AS ping").await {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }

    // ========================================================================
    // Skill operations (delegates to neo4j/skill.rs)
    // ========================================================================

    async fn rescope_protocol(
        &self,
        protocol_id: Uuid,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<()> {
        self.rescope_protocol(protocol_id, project_id).await
    }

    async fn weaken_node_synapses(
        &self,
        node_id: uuid::Uuid,
        amount: f64,
        prune_threshold: f64,
    ) -> anyhow::Result<usize> {
        self.weaken_node_synapses(node_id, amount, prune_threshold)
            .await
    }

    async fn get_deep_maintenance_times(
        &self,
    ) -> anyhow::Result<Vec<(uuid::Uuid, chrono::DateTime<chrono::Utc>)>> {
        self.get_deep_maintenance_times().await
    }

    async fn mark_deep_maintenance(&self, project_id: uuid::Uuid) -> anyhow::Result<()> {
        self.mark_deep_maintenance(project_id).await
    }

    async fn decay_project_synapses(
        &self,
        project_id: uuid::Uuid,
        policy: &crate::neurons::forgetting::DecayPolicy,
    ) -> anyhow::Result<crate::neurons::forgetting::PassReport> {
        self.decay_project_synapses(project_id, policy).await
    }

    async fn count_inactive_synapses(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<(usize, usize)> {
        self.count_inactive_synapses(project_id).await
    }

    async fn archive_inactive_synapses(&self, project_id: Option<Uuid>) -> anyhow::Result<usize> {
        self.archive_inactive_synapses(project_id).await
    }

    async fn run_data_migrations(&self) -> Vec<crate::neo4j::data_migrations::MigrationOutcome> {
        self.run_data_migrations().await
    }

    async fn ensure_project_canonical_paths(&self) -> anyhow::Result<(usize, usize)> {
        self.ensure_project_canonical_paths().await
    }

    async fn get_synapse_graph(
        &self,
        project_id: uuid::Uuid,
        min_weight: f64,
    ) -> anyhow::Result<Vec<(String, String, f64)>> {
        self.get_synapse_graph(project_id, min_weight).await
    }

    async fn batch_save_context_cards(
        &self,
        cards: &[crate::graph::models::ContextCard],
    ) -> anyhow::Result<()> {
        self.batch_save_context_cards(cards).await
    }

    async fn invalidate_context_cards(
        &self,
        paths: &[String],
        project_id: &str,
    ) -> anyhow::Result<()> {
        self.invalidate_context_cards(paths, project_id).await
    }

    async fn get_context_card(
        &self,
        path: &str,
        project_id: &str,
    ) -> anyhow::Result<Option<crate::graph::models::ContextCard>> {
        self.get_context_card(path, project_id).await
    }

    async fn get_context_cards_batch(
        &self,
        paths: &[String],
        project_id: &str,
    ) -> anyhow::Result<Vec<crate::graph::models::ContextCard>> {
        self.get_context_cards_batch(paths, project_id).await
    }

    async fn find_isomorphic_groups(
        &self,
        project_id: &str,
        min_group_size: usize,
    ) -> anyhow::Result<Vec<crate::graph::models::IsomorphicGroup>> {
        self.find_isomorphic_groups(project_id, min_group_size)
            .await
    }

    async fn has_context_cards(&self, project_id: &str) -> anyhow::Result<bool> {
        self.has_context_cards(project_id).await
    }

    async fn get_note_embeddings_for_project(
        &self,
        project_id: uuid::Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<super::models::NoteEmbeddingPoint>> {
        self.get_note_embeddings_for_project(project_id, limit)
            .await
    }

    // ========================================================================
    // ProtocolRun operations (FSM Runtime)
    // ========================================================================

    // ========================================================================
    // RuntimeState operations (Generator-produced dynamic states)
    // ========================================================================

    // SI — System Inference: audit knowledge gaps
    async fn audit_knowledge_gaps(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<crate::neo4j::models::AuditGapsReport> {
        self.audit_knowledge_gaps(project_id).await
    }

    async fn count_relationships(&self) -> anyhow::Result<Vec<RelTypeCount>> {
        self.count_relationships().await
    }

    // ========================================================================
    // Registry operations (Skill Registry)
    // ========================================================================

    // ========================================================================
    // Graph visualization helpers
    // ========================================================================

    async fn list_project_symbols(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, String, String, String, Option<String>, Option<i64>)>> {
        self.list_project_symbols(project_id, limit).await
    }

    async fn get_project_inheritance_edges(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(String, String, String)>> {
        self.get_project_inheritance_edges(project_id).await
    }

    async fn get_project_constraints(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(crate::neo4j::models::ConstraintNode, Uuid)>> {
        self.get_project_constraints(project_id).await
    }

    // ========================================================================
    // PlanRun operations (Runner)
    // ========================================================================

    // ── Triggers ──────────────────────────────────────────────────────────

    // ── Cognitive routing ───────────────────────────────────────────────────

    async fn get_routing_arm(
        &self,
        key: &crate::chat::provider::cognitive::store::ArmKey,
    ) -> anyhow::Result<Option<crate::chat::provider::cognitive::store::ArmStats>> {
        self.get_routing_arm_impl(key).await
    }

    async fn list_routing_arms(
        &self,
        class: &str,
    ) -> anyhow::Result<Vec<crate::chat::provider::cognitive::store::ArmStats>> {
        self.list_routing_arms_impl(class).await
    }

    async fn observe_routing_arm(
        &self,
        key: &crate::chat::provider::cognitive::store::ArmKey,
        observation: &crate::chat::provider::cognitive::store::ArmObservation,
    ) -> anyhow::Result<crate::chat::provider::cognitive::store::ArmStats> {
        self.observe_routing_arm_impl(key, observation).await
    }

    async fn put_routing_decision(
        &self,
        decision: &crate::chat::provider::cognitive::decision::CognitiveDecision,
    ) -> anyhow::Result<()> {
        self.put_routing_decision_impl(decision).await
    }

    async fn get_routing_decision(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::chat::provider::cognitive::decision::CognitiveDecision>> {
        self.get_routing_decision_impl(id).await
    }

    async fn list_routing_decisions(
        &self,
        filter: &crate::chat::provider::cognitive::store::DecisionFilter,
    ) -> anyhow::Result<Vec<crate::chat::provider::cognitive::decision::CognitiveDecision>> {
        self.list_routing_decisions_impl(filter).await
    }

    async fn set_routing_decision_outcome(
        &self,
        id: Uuid,
        outcome: crate::chat::provider::cognitive::decision::DecisionOutcome,
    ) -> anyhow::Result<bool> {
        self.set_routing_decision_outcome_impl(id, outcome).await
    }

    // ── Conversation segments ───────────────────────────────────────────────

    // ── AgentExecution ──────────────────────────────────────────────────────

    // ========================================================================
    // Sharing & Privacy operations
    // ========================================================================

    // ========================================================================
    // UserProfile operations
    // ========================================================================

    async fn create_or_get_user_profile(
        &self,
        user_id: &str,
    ) -> anyhow::Result<crate::profile::UserProfile> {
        self.create_or_get_user_profile(user_id).await
    }

    async fn update_user_profile(
        &self,
        profile: &crate::profile::UserProfile,
    ) -> anyhow::Result<()> {
        self.update_user_profile(profile).await
    }

    async fn get_user_profile(
        &self,
        user_id: &str,
    ) -> anyhow::Result<Option<crate::profile::UserProfile>> {
        self.get_user_profile(user_id).await
    }

    async fn upsert_works_on(&self, user_id: &str, project_id: uuid::Uuid) -> anyhow::Result<()> {
        self.upsert_works_on(user_id, project_id).await
    }

    async fn get_works_on(
        &self,
        user_id: &str,
    ) -> anyhow::Result<Vec<crate::profile::WorksOnRelation>> {
        self.get_works_on(user_id).await
    }

    // ========================================================================
    // Alert operations (Heartbeat Engine)
    // ========================================================================

    // ========================================================================
    // EventTrigger operations
    // ========================================================================

    // ========================================================================
    // LifecycleHook operations
    // ========================================================================
    async fn get_entity_neighborhood(
        &self,
        center_type: &str,
        center_id: &str,
        params: &crate::graph::neighborhood::NeighborhoodParams,
    ) -> anyhow::Result<Option<crate::graph::neighborhood::RawNeighborhood>> {
        self.get_entity_neighborhood(center_type, center_id, params)
            .await
    }
    async fn get_scoped_entity_neighborhood(
        &self,
        center_type: &str,
        center_id: &str,
        params: &crate::graph::neighborhood::NeighborhoodParams,
        filter: &crate::graph::neighborhood::ProjectFilter,
    ) -> anyhow::Result<Option<crate::graph::neighborhood::ScopedNeighborhood>> {
        self.get_scoped_entity_neighborhood(center_type, center_id, params, filter)
            .await
    }

    async fn ensure_agent(&self, agent_id: Uuid, model: Option<&str>) -> anyhow::Result<bool> {
        self.ensure_agent(agent_id, model).await
    }

    async fn backfill_agents(&self) -> anyhow::Result<crate::neo4j::models::AgentBackfill> {
        self.backfill_agents().await
    }

    async fn link_agent_authored(&self, agent_id: Uuid, note_id: Uuid) -> anyhow::Result<bool> {
        self.link_agent_authored(agent_id, note_id).await
    }

    async fn link_agent_lived(&self, agent_id: Uuid, episode_id: Uuid) -> anyhow::Result<bool> {
        self.link_agent_lived(agent_id, episode_id).await
    }

    async fn link_agent_knows(
        &self,
        agent_id: Uuid,
        note_id: Uuid,
        scope: crate::graph::rules::KnowledgeScope,
        project: Option<Uuid>,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> anyhow::Result<bool> {
        self.link_agent_knows(agent_id, note_id, scope, project, provenance)
            .await
    }

    async fn coactivate_session(
        &self,
        project: Uuid,
        notes: &[Uuid],
        session: Uuid,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> anyhow::Result<usize> {
        self.coactivate_session(project, notes, session, provenance)
            .await
    }

    async fn link_agent_uses(
        &self,
        agent_id: Uuid,
        label: &str,
        target_id: Uuid,
        provenance: &crate::graph::rules::AccountableProvenance,
    ) -> anyhow::Result<bool> {
        self.link_agent_uses(agent_id, label, target_id, provenance)
            .await
    }

    async fn release_agent_knows(
        &self,
        agent_id: Uuid,
        rule: &str,
        keep: &[Uuid],
    ) -> anyhow::Result<usize> {
        self.release_agent_knows(agent_id, rule, keep).await
    }

    async fn llm_settings_by_key(&self, key: &str) -> anyhow::Result<Vec<(String, String)>> {
        self.llm_settings_by_key(key).await
    }

    async fn entity_exists(
        &self,
        kind: &str,
        name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Option<bool>> {
        self.entity_exists(kind, name, project_id).await
    }

    async fn entities_linked(
        &self,
        from_kind: &str,
        from_name: &str,
        edge: &str,
        to_kind: &str,
        to_name: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Option<bool>> {
        self.entities_linked(from_kind, from_name, edge, to_kind, to_name, project_id)
            .await
    }

    async fn project_synced(&self, project_id: Uuid) -> anyhow::Result<Option<bool>> {
        self.project_synced(project_id).await
    }

    async fn list_assertion_notes(&self, limit: usize) -> anyhow::Result<Vec<crate::notes::Note>> {
        self.list_assertion_notes(limit).await
    }

    async fn record_assertion_check(
        &self,
        note_id: Uuid,
        result: &crate::notes::models::AssertionResult,
        status: Option<crate::notes::models::NoteStatus>,
        reason: Option<&str>,
    ) -> anyhow::Result<()> {
        self.record_assertion_check(note_id, result, status, reason)
            .await
    }

    async fn agent_knows(
        &self,
        agent_id: Uuid,
        project: Option<Uuid>,
        limit: usize,
    ) -> anyhow::Result<crate::graph::rules::AgentKnowledge> {
        self.agent_knows(agent_id, project, limit).await
    }

    async fn ranked_foundation(
        &self,
        project: Option<Uuid>,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::graph::rules::FoundationCandidate>> {
        self.ranked_foundation(project, limit).await
    }

    async fn schema_catalog(&self) -> anyhow::Result<crate::graph::schema::SchemaCatalog> {
        self.schema_catalog().await
    }

    async fn causal_walk(
        &self,
        label: &str,
        id: &str,
        max_depth: u32,
    ) -> anyhow::Result<crate::graph::schema::CausalWalk> {
        self.causal_walk(label, id, max_depth).await
    }

    async fn typed_path(
        &self,
        from_label: &str,
        from_id: &str,
        to_label: &str,
        to_id: &str,
        max_depth: u32,
    ) -> anyhow::Result<crate::graph::schema::TypedPath> {
        self.typed_path(from_label, from_id, to_label, to_id, max_depth)
            .await
    }
}

#[async_trait]
impl ChatStore for Neo4jClient {
    // ========================================================================
    // Chat session operations
    // ========================================================================

    async fn create_chat_session(&self, session: &ChatSessionNode) -> anyhow::Result<()> {
        self.create_chat_session(session).await
    }

    async fn get_chat_session(&self, id: Uuid) -> anyhow::Result<Option<ChatSessionNode>> {
        self.get_chat_session(id).await
    }

    async fn list_chat_sessions(
        &self,
        project_slug: Option<&str>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
        include_detached: bool,
    ) -> anyhow::Result<(Vec<ChatSessionNode>, usize)> {
        self.list_chat_sessions(
            project_slug,
            workspace_slug,
            limit,
            offset,
            include_detached,
        )
        .await
    }

    async fn get_session_children(&self, parent_id: Uuid) -> anyhow::Result<Vec<ChatSessionNode>> {
        self.get_session_children(parent_id).await
    }

    async fn count_session_children(
        &self,
        parents: &[Uuid],
    ) -> anyhow::Result<std::collections::HashMap<Uuid, usize>> {
        self.count_session_children(parents).await
    }

    async fn create_spawned_by_relation(
        &self,
        child_session_id: &str,
        parent_session_id: &str,
        spawn_type: &str,
        run_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> anyhow::Result<()> {
        self.create_spawned_by_relation(
            child_session_id,
            parent_session_id,
            spawn_type,
            run_id,
            task_id,
        )
        .await
    }

    async fn link_session_to_run(
        &self,
        session_id: &str,
        run_id: Uuid,
        plan_id: Option<Uuid>,
        task_id: Option<Uuid>,
    ) -> anyhow::Result<bool> {
        self.link_session_to_run(session_id, run_id, plan_id, task_id)
            .await
    }

    async fn get_session_link_rows(
        &self,
        session_ids: &[Uuid],
    ) -> anyhow::Result<Vec<SessionLinkRow>> {
        self.get_session_link_rows(session_ids).await
    }

    async fn get_plans_task_graph(&self, plan_ids: &[Uuid]) -> anyhow::Result<PlansTaskGraph> {
        self.get_plans_task_graph(plan_ids).await
    }

    async fn list_project_workspace_rows(&self) -> anyhow::Result<Vec<ProjectWorkspaceRow>> {
        self.list_project_workspace_rows().await
    }

    async fn get_session_tree(&self, session_id: &str) -> anyhow::Result<Vec<SessionTreeNode>> {
        self.get_session_tree(session_id).await
    }

    async fn get_session_root(&self, session_id: &str) -> anyhow::Result<Option<String>> {
        self.get_session_root(session_id).await
    }

    async fn get_run_sessions(&self, run_id: Uuid) -> anyhow::Result<Vec<SessionInfo>> {
        self.get_run_sessions(run_id).await
    }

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
    ) -> anyhow::Result<Option<ChatSessionNode>> {
        self.update_chat_session(
            id,
            cli_session_id,
            title,
            message_count,
            total_cost_usd,
            conversation_id,
            preview,
        )
        .await
    }

    async fn update_chat_session_permission_mode(
        &self,
        id: Uuid,
        mode: &str,
    ) -> anyhow::Result<()> {
        self.update_chat_session_permission_mode(id, mode).await
    }

    async fn bind_chat_session_project(
        &self,
        id: Uuid,
        project_slug: &str,
    ) -> anyhow::Result<bool> {
        Neo4jClient::bind_chat_session_project(self, id, project_slug).await
    }

    async fn add_chat_session_children_cost(
        &self,
        id: Uuid,
        delta_usd: f64,
    ) -> anyhow::Result<f64> {
        Neo4jClient::add_chat_session_children_cost(self, id, delta_usd).await
    }

    async fn get_chat_session_children_cost(&self, id: Uuid) -> anyhow::Result<f64> {
        Neo4jClient::get_chat_session_children_cost(self, id).await
    }

    async fn update_chat_session_file_scope_lifted(
        &self,
        id: Uuid,
        lifted: bool,
    ) -> anyhow::Result<()> {
        self.update_chat_session_file_scope_lifted(id, lifted).await
    }

    async fn update_chat_session_owner(&self, id: Uuid, owner: &str) -> anyhow::Result<bool> {
        self.update_chat_session_owner(id, owner).await
    }

    async fn update_chat_session_model(&self, id: Uuid, model: &str) -> anyhow::Result<()> {
        self.update_chat_session_model(id, model).await
    }

    async fn set_chat_session_fingerprint(
        &self,
        id: Uuid,
        fingerprint: &str,
    ) -> anyhow::Result<()> {
        self.set_chat_session_fingerprint(id, fingerprint).await
    }

    async fn get_chat_session_fingerprint(&self, id: Uuid) -> anyhow::Result<Option<String>> {
        self.get_chat_session_fingerprint(id).await
    }

    async fn update_chat_session_routing(
        &self,
        id: Uuid,
        routing_mode: Option<&str>,
        routing_pool: Option<&str>,
        routed_by: Option<&str>,
    ) -> anyhow::Result<bool> {
        self.update_chat_session_routing(id, routing_mode, routing_pool, routed_by)
            .await
    }

    async fn update_chat_session_effort(
        &self,
        id: Uuid,
        effort: Option<&str>,
    ) -> anyhow::Result<bool> {
        self.update_chat_session_effort(id, effort).await
    }

    async fn set_chat_session_effort_applied(
        &self,
        id: Uuid,
        applied: Option<&str>,
    ) -> anyhow::Result<()> {
        self.set_chat_session_effort_applied(id, applied).await
    }

    async fn record_turn_effort(
        &self,
        session_id: Uuid,
        seq: i64,
        turn: &crate::chat::effort::TurnEffort,
    ) -> anyhow::Result<()> {
        self.record_turn_effort(session_id, seq, turn).await
    }

    async fn turn_effort_stalls(&self) -> anyhow::Result<Vec<crate::chat::effort::EffortStallRow>> {
        self.turn_effort_stalls().await
    }

    async fn update_chat_session_provider(
        &self,
        id: Uuid,
        provider_id: &str,
        model: &str,
        routed_by: &str,
        engine: &str,
    ) -> anyhow::Result<bool> {
        self.update_chat_session_provider(id, provider_id, model, routed_by, engine)
            .await
    }

    async fn restore_chat_session_provider(
        &self,
        node: &ChatSessionNode,
        provider_id: &str,
    ) -> anyhow::Result<bool> {
        self.restore_chat_session_provider(node, provider_id).await
    }

    async fn get_llm_setting(&self, scope: &str, key: &str) -> anyhow::Result<Option<String>> {
        self.get_llm_setting(scope, key).await
    }
    async fn put_llm_setting(&self, scope: &str, key: &str, value: &str) -> anyhow::Result<()> {
        self.put_llm_setting(scope, key, value).await
    }
    async fn delete_llm_setting(&self, scope: &str, key: &str) -> anyhow::Result<bool> {
        self.delete_llm_setting(scope, key).await
    }
    async fn list_llm_settings(
        &self,
        scope: &str,
        prefix: &str,
    ) -> anyhow::Result<Vec<(String, String)>> {
        self.list_llm_settings(scope, prefix).await
    }

    async fn update_chat_session_harness(
        &self,
        id: Uuid,
        capabilities: Option<&str>,
        resume_token: Option<&str>,
    ) -> anyhow::Result<()> {
        self.update_chat_session_harness(id, capabilities, resume_token)
            .await
    }

    async fn set_chat_session_shell_moved(&self, id: Uuid) -> anyhow::Result<()> {
        self.set_chat_session_shell_moved(id).await
    }

    async fn get_chat_session_shell_moved(&self, id: Uuid) -> anyhow::Result<Option<bool>> {
        self.get_chat_session_shell_moved(id).await
    }

    async fn backfill_chat_session_previews(&self) -> anyhow::Result<usize> {
        self.backfill_chat_session_previews().await
    }

    async fn delete_chat_session(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_chat_session(id).await
    }

    async fn save_session_episode(
        &self,
        episode: &crate::episodes::models::Episode,
    ) -> anyhow::Result<bool> {
        self.save_session_episode(episode).await
    }

    async fn list_session_episodes(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::episodes::models::Episode>> {
        self.list_session_episodes(project_id, limit).await
    }

    async fn agent_identity_namespace(&self) -> anyhow::Result<Uuid> {
        self.agent_identity_namespace().await
    }

    async fn search_episodes_by_embedding(
        &self,
        project_id: Uuid,
        embedding: &[f32],
        limit: usize,
    ) -> anyhow::Result<Vec<(crate::episodes::models::Episode, f64)>> {
        self.search_episodes_by_embedding(project_id, embedding, limit)
            .await
    }

    async fn apply_anchor_op(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
    ) -> anyhow::Result<crate::chat::anchor::AnchorChange> {
        self.apply_anchor_op(session_id, op).await
    }

    async fn apply_anchor_op_if(
        &self,
        session_id: Uuid,
        op: crate::chat::anchor::AnchorOp,
        if_match: Option<u64>,
    ) -> anyhow::Result<crate::chat::anchor::AnchorSetChange> {
        self.apply_anchor_op_if(session_id, op, if_match).await
    }

    async fn get_anchor_set(
        &self,
        session_id: Uuid,
    ) -> anyhow::Result<Option<crate::chat::anchor::AnchorSet>> {
        self.get_anchor_set(session_id).await
    }

    async fn list_session_anchors(
        &self,
        session_id: Uuid,
    ) -> anyhow::Result<Vec<crate::chat::anchor::Anchor>> {
        self.list_session_anchors(session_id).await
    }

    async fn list_sessions_for_target(
        &self,
        target_type: crate::chat::anchor::AnchorTargetType,
        target_id: &str,
        state: Option<crate::chat::anchor::AnchorState>,
        limit: usize,
        cursor: Option<&str>,
    ) -> anyhow::Result<crate::chat::anchor::AnchorPage> {
        self.list_sessions_for_target(target_type, target_id, state, limit, cursor)
            .await
    }

    async fn list_anchor_events(
        &self,
        session_id: Uuid,
    ) -> anyhow::Result<Vec<crate::chat::anchor::AnchorEvent>> {
        self.list_anchor_events(session_id).await
    }

    async fn create_execution_place_event(
        &self,
        event: &crate::neo4j::models::ExecutionPlaceEvent,
    ) -> anyhow::Result<()> {
        self.create_execution_place_event(event).await
    }

    async fn list_execution_place_events(
        &self,
        task_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::models::ExecutionPlaceEvent>> {
        self.list_execution_place_events(task_id).await
    }

    async fn mark_anchors_dangling(
        &self,
        target_type: crate::chat::anchor::AnchorTargetType,
        target_id: &str,
    ) -> anyhow::Result<usize> {
        self.mark_anchors_dangling(target_type, target_id).await
    }

    async fn backfill_project_anchors(
        &self,
    ) -> anyhow::Result<crate::chat::anchor::BackfillReport> {
        self.backfill_project_anchors().await
    }

    async fn backfill_spawned_by_edges(&self) -> anyhow::Result<usize> {
        self.backfill_spawned_by_edges().await
    }

    async fn revert_inferred_anchors(&self) -> anyhow::Result<usize> {
        self.revert_inferred_anchors().await
    }

    // Chat event operations

    async fn store_chat_events(
        &self,
        session_id: Uuid,
        events: Vec<ChatEventRecord>,
    ) -> anyhow::Result<()> {
        self.store_chat_events(session_id, events).await
    }

    async fn store_attributed_chat_event(
        &self,
        session_id: Uuid,
        event: crate::chat::provenance::AttributedChatEvent,
    ) -> anyhow::Result<()> {
        self.store_attributed_chat_event(session_id, event).await
    }

    async fn get_chat_event_provenance(
        &self,
        session_id: Uuid,
        event_id: Uuid,
    ) -> anyhow::Result<Option<crate::chat::provenance::StoredProvenance>> {
        self.get_chat_event_provenance(session_id, event_id).await
    }

    async fn get_chat_events(
        &self,
        session_id: Uuid,
        after_seq: i64,
        limit: i64,
    ) -> anyhow::Result<Vec<ChatEventRecord>> {
        self.get_chat_events(session_id, after_seq, limit).await
    }

    async fn get_attention_events(
        &self,
        session_ids: &[Uuid],
    ) -> anyhow::Result<Vec<ChatEventRecord>> {
        self.get_attention_events(session_ids).await
    }

    async fn get_turn_results(&self, session_id: Uuid) -> anyhow::Result<Vec<ChatEventRecord>> {
        self.get_turn_results(session_id).await
    }

    async fn get_chat_events_paginated(
        &self,
        session_id: Uuid,
        offset: i64,
        limit: i64,
    ) -> anyhow::Result<Vec<ChatEventRecord>> {
        self.get_chat_events_paginated(session_id, offset, limit)
            .await
    }

    async fn count_chat_events(&self, session_id: Uuid) -> anyhow::Result<i64> {
        self.count_chat_events(session_id).await
    }

    async fn get_latest_chat_event_seq(&self, session_id: Uuid) -> anyhow::Result<i64> {
        self.get_latest_chat_event_seq(session_id).await
    }

    async fn delete_chat_events(&self, session_id: Uuid) -> anyhow::Result<()> {
        self.delete_chat_events(session_id).await
    }

    // ========================================================================
    // Chat DISCUSSED relations
    // ========================================================================

    async fn add_discussed(
        &self,
        session_id: Uuid,
        entities: &[(String, String)],
    ) -> anyhow::Result<usize> {
        self.add_discussed(session_id, entities).await
    }

    async fn get_session_entities(
        &self,
        session_id: Uuid,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<DiscussedEntity>> {
        self.get_session_entities(session_id, project_id).await
    }

    async fn get_discussed_co_changers(
        &self,
        project_id: Uuid,
        max_sessions: i64,
        max_results: i64,
    ) -> anyhow::Result<Vec<CoChanger>> {
        self.get_discussed_co_changers(project_id, max_sessions, max_results)
            .await
    }

    async fn backfill_discussed(&self) -> anyhow::Result<(usize, usize, usize)> {
        self.backfill_discussed().await
    }

    // ========================================================================
    // Chat ↔ Plan/Task/RFC linking (ASSOCIATED_WITH relation)
    // ========================================================================

    async fn create_associated_with(
        &self,
        session_id: Uuid,
        entity_type: &str,
        entity_id: Uuid,
        source: &str,
    ) -> anyhow::Result<bool> {
        self.create_associated_with(session_id, entity_type, entity_id, source)
            .await
    }

    async fn get_session_links(&self, session_id: Uuid) -> anyhow::Result<LinkedSessionInfo> {
        self.get_session_links(session_id).await
    }

    async fn get_sessions_for_plan(&self, plan_id: Uuid) -> anyhow::Result<Vec<SessionWithLinks>> {
        self.get_sessions_for_plan(plan_id).await
    }

    async fn get_sessions_for_task(&self, task_id: Uuid) -> anyhow::Result<Vec<SessionWithLinks>> {
        self.get_sessions_for_task(task_id).await
    }

    async fn get_session_links_batch(
        &self,
        session_ids: &[Uuid],
    ) -> anyhow::Result<std::collections::HashMap<Uuid, LinkedSessionInfo>> {
        self.get_session_links_batch(session_ids).await
    }

    async fn put_segments(
        &self,
        conversation: &str,
        segments: &[crate::chat::provider::cognitive::segment::Segment],
    ) -> anyhow::Result<()> {
        self.put_segments_impl(conversation, segments).await
    }
    async fn get_segments(
        &self,
        conversation: &str,
    ) -> anyhow::Result<Vec<crate::chat::provider::cognitive::segment::Segment>> {
        self.get_segments_impl(conversation).await
    }
    async fn put_boundaries(
        &self,
        conversation: &str,
        boundaries: &[crate::chat::provider::cognitive::segment::Boundary],
    ) -> anyhow::Result<()> {
        self.put_boundaries_impl(conversation, boundaries).await
    }
    async fn get_boundaries(
        &self,
        conversation: &str,
    ) -> anyhow::Result<Vec<crate::chat::provider::cognitive::segment::Boundary>> {
        self.get_boundaries_impl(conversation).await
    }
}

#[async_trait]
impl AuthStore for Neo4jClient {
    // ========================================================================
    // User / Auth operations
    // ========================================================================

    async fn upsert_user(&self, user: &UserNode) -> anyhow::Result<UserNode> {
        self.upsert_user(user).await
    }

    async fn get_user_by_id(&self, id: Uuid) -> anyhow::Result<Option<UserNode>> {
        self.get_user_by_id(id).await
    }

    async fn get_user_by_provider_id(
        &self,
        provider: &str,
        external_id: &str,
    ) -> anyhow::Result<Option<UserNode>> {
        self.get_user_by_provider_id(provider, external_id).await
    }

    async fn get_user_by_email_and_provider(
        &self,
        email: &str,
        provider: &str,
    ) -> anyhow::Result<Option<UserNode>> {
        self.get_user_by_email_and_provider(email, provider).await
    }

    async fn get_user_by_email(&self, email: &str) -> anyhow::Result<Option<UserNode>> {
        self.get_user_by_email(email).await
    }

    async fn create_password_user(
        &self,
        email: &str,
        name: &str,
        password_hash: &str,
    ) -> anyhow::Result<UserNode> {
        self.create_password_user(email, name, password_hash).await
    }

    async fn list_users(&self) -> anyhow::Result<Vec<UserNode>> {
        self.list_users().await
    }

    // Refresh Tokens
    async fn create_refresh_token(
        &self,
        user_id: Uuid,
        token_hash: &str,
        expires_at: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<()> {
        self.create_refresh_token(user_id, token_hash, expires_at)
            .await
    }

    async fn validate_refresh_token(
        &self,
        token_hash: &str,
    ) -> anyhow::Result<Option<crate::neo4j::models::RefreshTokenNode>> {
        self.validate_refresh_token(token_hash).await
    }

    async fn revoke_refresh_token(&self, token_hash: &str) -> anyhow::Result<bool> {
        self.revoke_refresh_token(token_hash).await
    }

    async fn consume_refresh_token(
        &self,
        token_hash: &str,
    ) -> anyhow::Result<
        Option<(
            crate::neo4j::models::RefreshTokenNode,
            Option<crate::neo4j::models::UserNode>,
        )>,
    > {
        self.consume_refresh_token(token_hash).await
    }

    async fn revoke_all_user_tokens(&self, user_id: Uuid) -> anyhow::Result<u64> {
        self.revoke_all_user_tokens(user_id).await
    }

    // MCP Tokens
    async fn create_mcp_token(
        &self,
        user_id: Uuid,
        jti: &str,
        label: &str,
        scope: &str,
        expires_at: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<()> {
        self.create_mcp_token(user_id, jti, label, scope, expires_at)
            .await
    }

    async fn is_mcp_token_active(&self, jti: &str) -> anyhow::Result<bool> {
        self.is_mcp_token_active(jti).await
    }

    async fn revoke_mcp_token(&self, user_id: Uuid, jti: &str) -> anyhow::Result<bool> {
        self.revoke_mcp_token(user_id, jti).await
    }

    async fn list_mcp_tokens(
        &self,
        user_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::models::McpTokenNode>> {
        self.list_mcp_tokens(user_id).await
    }

    async fn purge_mcp_tokens(&self, user_id: Uuid) -> anyhow::Result<u64> {
        self.purge_mcp_tokens(user_id).await
    }
}

#[async_trait]
impl PersonaStore for Neo4jClient {
    async fn create_persona(&self, persona: &PersonaNode) -> anyhow::Result<()> {
        self.create_persona(persona).await
    }
    async fn get_persona(&self, id: Uuid) -> anyhow::Result<Option<PersonaNode>> {
        self.get_persona(id).await
    }
    async fn update_persona(&self, persona: &PersonaNode) -> anyhow::Result<()> {
        self.update_persona(persona).await
    }
    async fn delete_persona(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_persona(id).await
    }
    async fn list_personas_among(
        &self,
        wanted: &PersonasWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<PersonaNode>, usize)> {
        self.list_personas_among(wanted, limit, offset).await
    }
    async fn what_personas_know(&self, personas: &[Uuid]) -> anyhow::Result<HashMap<Uuid, Knows>> {
        self.what_personas_know(personas).await
    }
    async fn get_community_files(
        &self,
        project_id: Uuid,
        community_id: i64,
    ) -> anyhow::Result<Vec<String>> {
        self.get_community_files(project_id, community_id).await
    }
    async fn add_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> anyhow::Result<()> {
        self.add_persona_skill(persona_id, skill_id).await
    }
    async fn remove_persona_skill(&self, persona_id: Uuid, skill_id: Uuid) -> anyhow::Result<()> {
        self.remove_persona_skill(persona_id, skill_id).await
    }
    async fn add_persona_protocol(
        &self,
        persona_id: Uuid,
        protocol_id: Uuid,
    ) -> anyhow::Result<()> {
        self.add_persona_protocol(persona_id, protocol_id).await
    }
    async fn remove_persona_protocol(
        &self,
        persona_id: Uuid,
        protocol_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_persona_protocol(persona_id, protocol_id).await
    }
    async fn increment_persona_activation(&self, persona_id: Uuid) -> anyhow::Result<()> {
        self.increment_persona_activation(persona_id).await
    }
    async fn set_persona_feature_graph(
        &self,
        persona_id: Uuid,
        feature_graph_id: Uuid,
    ) -> anyhow::Result<()> {
        self.set_persona_feature_graph(persona_id, feature_graph_id)
            .await
    }
    async fn remove_persona_feature_graph(&self, persona_id: Uuid) -> anyhow::Result<()> {
        self.remove_persona_feature_graph(persona_id).await
    }
    async fn add_persona_file(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.add_persona_file(persona_id, file_path, weight).await
    }
    async fn remove_persona_file(&self, persona_id: Uuid, file_path: &str) -> anyhow::Result<()> {
        self.remove_persona_file(persona_id, file_path).await
    }
    async fn add_persona_function(
        &self,
        persona_id: Uuid,
        function_id: &str,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.add_persona_function(persona_id, function_id, weight)
            .await
    }
    async fn remove_persona_function(
        &self,
        persona_id: Uuid,
        function_id: &str,
    ) -> anyhow::Result<()> {
        self.remove_persona_function(persona_id, function_id).await
    }
    async fn add_persona_note(
        &self,
        persona_id: Uuid,
        note_id: Uuid,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.add_persona_note(persona_id, note_id, weight).await
    }
    async fn remove_persona_note(&self, persona_id: Uuid, note_id: Uuid) -> anyhow::Result<()> {
        self.remove_persona_note(persona_id, note_id).await
    }
    async fn add_persona_decision(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.add_persona_decision(persona_id, decision_id, weight)
            .await
    }
    async fn remove_persona_decision(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
    ) -> anyhow::Result<()> {
        self.remove_persona_decision(persona_id, decision_id).await
    }
    async fn add_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> anyhow::Result<()> {
        self.add_persona_extends(child_id, parent_id).await
    }
    async fn remove_persona_extends(&self, child_id: Uuid, parent_id: Uuid) -> anyhow::Result<()> {
        self.remove_persona_extends(child_id, parent_id).await
    }
    async fn get_persona_subgraph(&self, persona_id: Uuid) -> anyhow::Result<PersonaSubgraph> {
        self.get_persona_subgraph(persona_id).await
    }
    async fn find_personas_for_file(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(PersonaNode, f64)>> {
        self.find_personas_for_file(file_path, project_id).await
    }
    async fn get_all_persona_knows(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(PersonaNode, String, f64)>> {
        self.get_all_persona_knows(project_id).await
    }
    async fn maintain_personas(&self, project_id: Uuid) -> anyhow::Result<(usize, usize, usize)> {
        self.maintain_personas(project_id).await
    }
    async fn detect_personas(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::persona::PersonaProposal>> {
        self.detect_personas(project_id).await
    }
    async fn find_adjacent_personas(
        &self,
        file_path: &str,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, String)>> {
        self.find_adjacent_personas(file_path, project_id).await
    }
    async fn find_relevant_personas_for_note(
        &self,
        file_paths: &[String],
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, f64)>> {
        self.find_relevant_personas_for_note(file_paths, project_id)
            .await
    }
    async fn find_relevant_personas_for_decision(
        &self,
        decision_id: Uuid,
        project_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, f64)>> {
        self.find_relevant_personas_for_decision(decision_id, project_id)
            .await
    }
    async fn auto_link_note_to_persona(
        &self,
        persona_id: Uuid,
        note_id: Uuid,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.auto_link_note_to_persona(persona_id, note_id, weight)
            .await
    }
    async fn auto_link_decision_to_persona(
        &self,
        persona_id: Uuid,
        decision_id: Uuid,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.auto_link_decision_to_persona(persona_id, decision_id, weight)
            .await
    }
    async fn auto_link_file_to_persona(
        &self,
        persona_id: Uuid,
        file_path: &str,
        weight: f64,
    ) -> anyhow::Result<()> {
        self.auto_link_file_to_persona(persona_id, file_path, weight)
            .await
    }
    async fn compute_persona_affinity(
        &self,
        persona_a: Uuid,
        persona_b: Uuid,
    ) -> anyhow::Result<crate::neo4j::persona::PersonaAffinityScore> {
        self.compute_persona_affinity(persona_a, persona_b).await
    }
    async fn merge_personas(&self, keep_id: Uuid, merge_id: Uuid) -> anyhow::Result<()> {
        self.merge_personas(keep_id, merge_id).await
    }
    async fn find_synapse_linked_personas(
        &self,
        persona_id: Uuid,
    ) -> anyhow::Result<Vec<(Uuid, String, f64)>> {
        self.find_synapse_linked_personas(persona_id).await
    }
}

#[async_trait]
impl SkillStore for Neo4jClient {
    async fn create_skill(&self, skill: &crate::skills::SkillNode) -> anyhow::Result<()> {
        self.create_skill(skill).await
    }
    async fn get_skill(&self, id: uuid::Uuid) -> anyhow::Result<Option<crate::skills::SkillNode>> {
        self.get_skill(id).await
    }
    async fn update_skill(&self, skill: &crate::skills::SkillNode) -> anyhow::Result<()> {
        self.update_skill(skill).await
    }
    async fn delete_skill(&self, id: uuid::Uuid) -> anyhow::Result<bool> {
        self.delete_skill(id).await
    }
    async fn rescope_skill(&self, skill_id: Uuid, project_id: Option<Uuid>) -> anyhow::Result<()> {
        self.rescope_skill(skill_id, project_id).await
    }
    async fn list_skills_among(
        &self,
        wanted: &crate::skills::SkillsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<crate::skills::SkillNode>, usize)> {
        self.list_skills_among(wanted, limit, offset).await
    }
    async fn get_skill_members(
        &self,
        skill_id: uuid::Uuid,
    ) -> anyhow::Result<(
        Vec<crate::notes::Note>,
        Vec<crate::neo4j::models::DecisionNode>,
    )> {
        self.get_skill_members(skill_id).await
    }
    async fn add_skill_member(
        &self,
        skill_id: uuid::Uuid,
        entity_type: &str,
        entity_id: uuid::Uuid,
    ) -> anyhow::Result<()> {
        self.add_skill_member(skill_id, entity_type, entity_id)
            .await
    }
    async fn remove_skill_member(
        &self,
        skill_id: uuid::Uuid,
        entity_type: &str,
        entity_id: uuid::Uuid,
    ) -> anyhow::Result<bool> {
        self.remove_skill_member(skill_id, entity_type, entity_id)
            .await
    }
    async fn remove_all_skill_members(&self, skill_id: uuid::Uuid) -> anyhow::Result<i64> {
        self.remove_all_skill_members(skill_id).await
    }
    async fn get_skills_for_note(
        &self,
        note_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::skills::SkillNode>> {
        self.get_skills_for_note(note_id).await
    }
    async fn get_skills_for_project(
        &self,
        project_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::skills::SkillNode>> {
        self.get_skills_for_project(project_id).await
    }
    async fn purge_archived_empty_skills(
        &self,
        project_id: uuid::Uuid,
        archived_before: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<i64> {
        self.purge_archived_empty_skills(project_id, archived_before)
            .await
    }
    async fn get_live_skills_for_project(
        &self,
        project_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::skills::SkillNode>> {
        self.get_live_skills_for_project(project_id).await
    }
    async fn activate_skill(
        &self,
        skill_id: uuid::Uuid,
        query: &str,
    ) -> anyhow::Result<crate::skills::ActivatedSkillContext> {
        self.activate_skill(skill_id, query).await
    }
    async fn increment_skill_activation(&self, skill_id: uuid::Uuid) -> anyhow::Result<()> {
        self.increment_skill_activation(skill_id).await
    }
    async fn match_skills_by_trigger(
        &self,
        project_id: Option<uuid::Uuid>,
        input: &str,
    ) -> anyhow::Result<Vec<(crate::skills::SkillNode, f64)>> {
        self.match_skills_by_trigger(project_id, input).await
    }
    async fn upsert_published_skill(
        &self,
        published: &crate::skills::registry::PublishedSkill,
    ) -> anyhow::Result<()> {
        self.upsert_published_skill(published).await
    }
    async fn get_published_skill(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::skills::registry::PublishedSkill>> {
        self.get_published_skill(id).await
    }
    async fn search_published_skills(
        &self,
        search_query: Option<&str>,
        min_trust: Option<f64>,
        tags: Option<&[String]>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<crate::skills::registry::PublishedSkill>, usize)> {
        self.search_published_skills(search_query, min_trust, tags, limit, offset)
            .await
    }
    async fn increment_published_skill_imports(&self, id: Uuid) -> anyhow::Result<()> {
        self.increment_published_skill_imports(id).await
    }
    async fn create_used_skill_relation(
        &self,
        agent_execution_id: Uuid,
        skill_id: Uuid,
        result: &str,
    ) -> anyhow::Result<()> {
        self.create_used_skill_relation_impl(agent_execution_id, skill_id, result)
            .await
    }
}

#[async_trait]
impl ProtocolStore for Neo4jClient {
    // ========================================================================
    // Protocol operations (Pattern Federation)
    // ========================================================================

    async fn upsert_protocol(&self, protocol: &crate::protocol::Protocol) -> anyhow::Result<()> {
        self.upsert_protocol(protocol).await
    }

    async fn get_protocol(
        &self,
        id: uuid::Uuid,
    ) -> anyhow::Result<Option<crate::protocol::Protocol>> {
        self.get_protocol(id).await
    }

    async fn list_protocols_among(
        &self,
        wanted: &crate::protocol::ProtocolsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<crate::protocol::Protocol>, usize)> {
        self.list_protocols_among(wanted, limit, offset).await
    }

    async fn what_protocols_hold(
        &self,
        protocols: &[Uuid],
    ) -> anyhow::Result<HashMap<Uuid, crate::protocol::Holds>> {
        self.what_protocols_hold(protocols).await
    }

    async fn protocol_names(&self, protocols: &[Uuid]) -> anyhow::Result<HashMap<Uuid, String>> {
        self.protocol_names(protocols).await
    }

    async fn delete_protocol(&self, id: uuid::Uuid) -> anyhow::Result<bool> {
        self.delete_protocol(id).await
    }

    async fn upsert_protocol_state(
        &self,
        state: &crate::protocol::ProtocolState,
    ) -> anyhow::Result<()> {
        self.upsert_protocol_state(state).await
    }

    async fn get_protocol_states(
        &self,
        protocol_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::protocol::ProtocolState>> {
        self.get_protocol_states(protocol_id).await
    }

    async fn get_protocol_by_name_and_project(
        &self,
        name: &str,
        project_id: uuid::Uuid,
    ) -> anyhow::Result<Option<uuid::Uuid>> {
        self.get_protocol_by_name_and_project(name, project_id)
            .await
    }

    async fn delete_protocol_state(&self, state_id: uuid::Uuid) -> anyhow::Result<bool> {
        self.delete_protocol_state(state_id).await
    }

    async fn upsert_protocol_transition(
        &self,
        transition: &crate::protocol::ProtocolTransition,
    ) -> anyhow::Result<()> {
        self.upsert_protocol_transition(transition).await
    }

    async fn get_protocol_transitions(
        &self,
        protocol_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::protocol::ProtocolTransition>> {
        self.get_protocol_transitions(protocol_id).await
    }

    async fn delete_protocol_transition(&self, transition_id: uuid::Uuid) -> anyhow::Result<bool> {
        self.delete_protocol_transition(transition_id).await
    }
}

#[async_trait]
impl FederationStore for Neo4jClient {
    // ========================================================================
    // MCP Federation operations
    // ========================================================================

    async fn create_mcp_server(&self, server: &McpServerNode) -> anyhow::Result<()> {
        self.create_mcp_server(server).await
    }

    async fn get_mcp_server(&self, id: Uuid) -> anyhow::Result<Option<McpServerNode>> {
        self.get_mcp_server(id).await
    }

    async fn list_mcp_servers(&self, project_id: Uuid) -> anyhow::Result<Vec<McpServerNode>> {
        self.list_mcp_servers(project_id).await
    }

    async fn list_all_mcp_servers(&self) -> anyhow::Result<Vec<McpServerNode>> {
        self.list_all_mcp_servers().await
    }

    async fn delete_mcp_server(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_mcp_server(id).await
    }

    async fn delete_mcp_server_by_server_id(&self, server_id: &str) -> anyhow::Result<()> {
        self.delete_mcp_server_by_server_id(server_id).await
    }

    async fn update_mcp_server_status(&self, id: Uuid, status: &str) -> anyhow::Result<()> {
        self.update_mcp_server_status(id, status).await
    }

    async fn create_mcp_tool(&self, tool: &McpToolNode) -> anyhow::Result<()> {
        self.create_mcp_tool(tool).await
    }

    async fn list_mcp_tools_for_server(&self, server_id: &str) -> anyhow::Result<Vec<McpToolNode>> {
        self.list_mcp_tools_for_server(server_id).await
    }

    async fn delete_mcp_tools_for_server(&self, server_id: &str) -> anyhow::Result<()> {
        self.delete_mcp_tools_for_server(server_id).await
    }
}

#[async_trait]
impl ProtocolRunStore for Neo4jClient {
    async fn create_protocol_run(&self, run: &crate::protocol::ProtocolRun) -> anyhow::Result<()> {
        self.create_protocol_run(run).await
    }
    async fn get_protocol_run(
        &self,
        run_id: uuid::Uuid,
    ) -> anyhow::Result<Option<crate::protocol::ProtocolRun>> {
        self.get_protocol_run(run_id).await
    }
    async fn update_protocol_run(
        &self,
        run: &mut crate::protocol::ProtocolRun,
    ) -> anyhow::Result<()> {
        self.update_protocol_run(run).await
    }
    async fn list_all_protocol_runs(
        &self,
        status: Option<crate::protocol::RunStatus>,
        project_id: Option<uuid::Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<crate::protocol::ProtocolRun>, usize)> {
        self.list_all_protocol_runs(status, project_id, workspace_slug, limit, offset)
            .await
    }
    async fn list_protocol_runs(
        &self,
        protocol_id: uuid::Uuid,
        status: Option<crate::protocol::RunStatus>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<crate::protocol::ProtocolRun>, usize)> {
        self.list_protocol_runs(protocol_id, status, limit, offset)
            .await
    }
    async fn list_child_runs(
        &self,
        parent_run_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::protocol::ProtocolRun>> {
        self.list_child_runs(parent_run_id).await
    }
    async fn count_child_runs(&self, parent_run_id: uuid::Uuid) -> anyhow::Result<usize> {
        self.count_child_runs(parent_run_id).await
    }
    async fn get_run_tree(
        &self,
        root_run_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::protocol::ProtocolRun>> {
        self.get_run_tree(root_run_id).await
    }
    async fn delete_protocol_run(&self, run_id: uuid::Uuid) -> anyhow::Result<bool> {
        self.delete_protocol_run(run_id).await
    }
    async fn create_produced_during(
        &self,
        entity_type: &str,
        entity_id: uuid::Uuid,
        run_id: uuid::Uuid,
    ) -> anyhow::Result<bool> {
        self.create_produced_during(entity_type, entity_id, run_id)
            .await
    }
    async fn get_run_outcomes(
        &self,
        run_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::protocol::ProducedArtefact>> {
        self.get_run_outcomes(run_id).await
    }
    async fn find_active_run_for_project(
        &self,
        project_id: uuid::Uuid,
    ) -> anyhow::Result<Option<uuid::Uuid>> {
        self.find_active_run_for_project(project_id).await
    }
    async fn persist_reasoning_tree(
        &self,
        tree: &crate::reasoning::ReasoningTree,
        linked_entity_type: Option<&str>,
        linked_entity_id: Option<uuid::Uuid>,
    ) -> anyhow::Result<uuid::Uuid> {
        self.persist_reasoning_tree(tree, linked_entity_type, linked_entity_id)
            .await
    }
    async fn get_run_reasoning_tree_id(
        &self,
        run_id: uuid::Uuid,
    ) -> anyhow::Result<Option<uuid::Uuid>> {
        self.get_run_reasoning_tree_id(run_id).await
    }
    async fn list_completed_runs_for_project(
        &self,
        project_id: uuid::Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<crate::protocol::models::ProtocolRun>> {
        self.list_completed_runs_for_project(project_id, limit)
            .await
    }
    async fn create_runtime_state(
        &self,
        state: &crate::protocol::RuntimeState,
    ) -> anyhow::Result<()> {
        self.create_runtime_state(state).await
    }
    async fn get_runtime_states(
        &self,
        run_id: uuid::Uuid,
    ) -> anyhow::Result<Vec<crate::protocol::RuntimeState>> {
        self.get_runtime_states(run_id).await
    }
    async fn delete_runtime_states(&self, run_id: uuid::Uuid) -> anyhow::Result<()> {
        self.delete_runtime_states(run_id).await
    }
}

#[async_trait]
impl PlanRunStore for Neo4jClient {
    async fn create_plan_run(&self, state: &crate::runner::RunnerState) -> anyhow::Result<()> {
        self.create_plan_run(state).await
    }
    async fn update_plan_run(&self, state: &crate::runner::RunnerState) -> anyhow::Result<()> {
        self.update_plan_run(state).await
    }
    async fn get_plan_run(
        &self,
        run_id: Uuid,
    ) -> anyhow::Result<Option<crate::runner::RunnerState>> {
        self.get_plan_run(run_id).await
    }
    async fn list_active_plan_runs(&self) -> anyhow::Result<Vec<crate::runner::RunnerState>> {
        self.list_active_plan_runs_impl().await
    }
    async fn list_all_plan_runs(
        &self,
        limit: i64,
        offset: i64,
        status: Option<&str>,
        workspace_slug: Option<&str>,
    ) -> anyhow::Result<Vec<crate::runner::RunnerState>> {
        self.list_all_plan_runs_impl(limit, offset, status, workspace_slug)
            .await
    }
    async fn list_plan_runs(
        &self,
        plan_id: Uuid,
        limit: i64,
    ) -> anyhow::Result<Vec<crate::runner::RunnerState>> {
        self.list_plan_runs_impl(plan_id, limit).await
    }
    async fn create_trigger(
        &self,
        trigger: &crate::runner::Trigger,
    ) -> anyhow::Result<crate::runner::Trigger> {
        self.create_trigger_impl(trigger).await
    }
    async fn get_trigger(
        &self,
        trigger_id: Uuid,
    ) -> anyhow::Result<Option<crate::runner::Trigger>> {
        self.get_trigger_impl(trigger_id).await
    }
    async fn list_triggers(&self, plan_id: Uuid) -> anyhow::Result<Vec<crate::runner::Trigger>> {
        self.list_triggers_impl(plan_id).await
    }
    async fn list_all_triggers(
        &self,
        trigger_type: Option<&str>,
    ) -> anyhow::Result<Vec<crate::runner::Trigger>> {
        self.list_all_triggers_impl(trigger_type).await
    }
    async fn disable_trigger(
        &self,
        trigger_id: Uuid,
        reason: Option<&str>,
    ) -> anyhow::Result<Option<crate::runner::Trigger>> {
        self.disable_trigger_impl(trigger_id, reason).await
    }
    async fn mark_third_party_write(
        &self,
        content: crate::runner::PlanContent,
    ) -> anyhow::Result<Option<Uuid>> {
        self.mark_third_party_write_impl(content).await
    }
    async fn plan_third_party_written_at(
        &self,
        plan_id: Uuid,
    ) -> anyhow::Result<Option<chrono::DateTime<chrono::Utc>>> {
        self.plan_third_party_written_at_impl(plan_id).await
    }
    async fn delete_trigger(&self, trigger_id: Uuid) -> anyhow::Result<()> {
        self.delete_trigger_impl(trigger_id).await
    }
    async fn record_trigger_firing(
        &self,
        firing: &crate::runner::TriggerFiring,
    ) -> anyhow::Result<()> {
        self.record_trigger_firing_impl(firing).await
    }
    async fn enable_trigger_as(
        &self,
        trigger_id: Uuid,
        author: &crate::runner::TriggerAuthor,
    ) -> anyhow::Result<Option<crate::runner::Trigger>> {
        self.enable_trigger_as_impl(trigger_id, author).await
    }
    async fn reserve_trigger_signal(
        &self,
        trigger_id: Uuid,
        key: &str,
        cooldown_secs: u64,
    ) -> anyhow::Result<crate::runner::SignalReservation> {
        self.reserve_trigger_signal_impl(trigger_id, key, cooldown_secs)
            .await
    }
    async fn list_trigger_firings(
        &self,
        trigger_id: Uuid,
        limit: i64,
    ) -> anyhow::Result<Vec<crate::runner::TriggerFiring>> {
        self.list_trigger_firings_impl(trigger_id, limit).await
    }
    async fn record_external_event(
        &self,
        event: &crate::ingress::ExternalEvent,
    ) -> anyhow::Result<()> {
        self.record_external_event_impl(event).await
    }
    async fn list_external_events(
        &self,
        trigger_id: Uuid,
        limit: i64,
    ) -> anyhow::Result<Vec<crate::ingress::ExternalEvent>> {
        self.list_external_events_impl(trigger_id, limit).await
    }
    async fn claim_external_delivery(
        &self,
        trigger_id: Uuid,
        delivery_key: &str,
    ) -> anyhow::Result<bool> {
        self.claim_external_delivery_impl(trigger_id, delivery_key)
            .await
    }
    async fn release_external_delivery(
        &self,
        trigger_id: Uuid,
        delivery_key: &str,
    ) -> anyhow::Result<bool> {
        self.release_external_delivery_impl(trigger_id, delivery_key)
            .await
    }
    async fn purge_external_events_before(
        &self,
        before: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<u64> {
        self.purge_external_events_before_impl(before).await
    }
    async fn create_agent_execution(
        &self,
        ae: &crate::neo4j::agent_execution::AgentExecutionNode,
    ) -> anyhow::Result<()> {
        self.create_agent_execution_impl(ae).await
    }
    async fn update_agent_execution(
        &self,
        ae: &crate::neo4j::agent_execution::AgentExecutionNode,
    ) -> anyhow::Result<()> {
        self.update_agent_execution_impl(ae).await
    }
    async fn get_agent_executions_for_run(
        &self,
        run_id: Uuid,
    ) -> anyhow::Result<Vec<crate::neo4j::agent_execution::AgentExecutionNode>> {
        self.get_agent_executions_for_run_impl(run_id).await
    }
    async fn list_running_agent_executions(
        &self,
    ) -> anyhow::Result<Vec<crate::neo4j::agent_execution::AgentExecutionNode>> {
        self.list_running_agent_executions_impl().await
    }
    async fn agent_execution_cost_breakdown(
        &self,
        group_by: crate::neo4j::agent_execution::CostGroupBy,
        from: chrono::DateTime<chrono::Utc>,
        to: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<Vec<crate::neo4j::agent_execution::CostBreakdownRow>> {
        self.agent_execution_cost_breakdown_impl(group_by, from, to)
            .await
    }
    async fn record_agent_execution_verification(
        &self,
        agent_execution_id: Uuid,
        verification_json: &str,
    ) -> anyhow::Result<()> {
        self.record_agent_execution_verification_impl(agent_execution_id, verification_json)
            .await
    }
    async fn get_all_pagerank_values(&self, project_id: Uuid) -> anyhow::Result<Vec<f64>> {
        self.get_all_pagerank_values(project_id).await
    }
    async fn get_community_risk_vectors(&self, project_id: Uuid) -> anyhow::Result<Vec<Vec<f64>>> {
        self.get_community_risk_vectors(project_id).await
    }
    async fn get_all_risk_score_values(&self, project_id: Uuid) -> anyhow::Result<Vec<f64>> {
        self.get_all_risk_score_values(project_id).await
    }
}

#[async_trait]
impl SharingStore for Neo4jClient {
    async fn get_sharing_policy(
        &self,
        project_id: Uuid,
    ) -> anyhow::Result<Option<crate::episodes::distill_models::SharingPolicy>> {
        self.get_sharing_policy(project_id).await
    }
    async fn update_sharing_policy(
        &self,
        project_id: Uuid,
        policy: &crate::episodes::distill_models::SharingPolicy,
    ) -> anyhow::Result<()> {
        self.update_sharing_policy(project_id, policy).await
    }
    async fn get_sharing_consent(
        &self,
        note_id: Uuid,
    ) -> anyhow::Result<crate::episodes::distill_models::SharingConsent> {
        self.get_sharing_consent(note_id).await
    }
    async fn update_sharing_consent(
        &self,
        note_id: Uuid,
        consent: &crate::episodes::distill_models::SharingConsent,
    ) -> anyhow::Result<()> {
        self.update_sharing_consent(note_id, consent).await
    }
    async fn update_decision_sharing_consent(
        &self,
        decision_id: Uuid,
        consent: &crate::episodes::distill_models::SharingConsent,
    ) -> anyhow::Result<()> {
        self.update_decision_sharing_consent(decision_id, consent)
            .await
    }
    async fn count_notes_by_consent(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<crate::episodes::distill_models::ConsentCounts> {
        self.count_notes_by_consent(project_id).await
    }
    async fn create_sharing_event(
        &self,
        event: &crate::episodes::distill_models::SharingEvent,
    ) -> anyhow::Result<()> {
        self.create_sharing_event(event).await
    }
    async fn list_sharing_events(
        &self,
        project_id: Uuid,
        limit: i64,
        offset: i64,
    ) -> anyhow::Result<Vec<crate::episodes::distill_models::SharingEvent>> {
        self.list_sharing_events(project_id, limit, offset).await
    }
    async fn persist_tombstone(
        &self,
        tombstone: &crate::reception::anchor::SignedTombstone,
    ) -> anyhow::Result<()> {
        self.persist_tombstone(tombstone).await
    }
    async fn list_tombstones(
        &self,
    ) -> anyhow::Result<Vec<crate::reception::anchor::SignedTombstone>> {
        self.list_tombstones().await
    }
    async fn is_tombstoned(&self, content_hash: &str) -> anyhow::Result<bool> {
        self.is_tombstoned(content_hash).await
    }
}

#[async_trait]
impl FeatureGraphStore for Neo4jClient {
    async fn create_feature_graph(&self, graph: &FeatureGraphNode) -> anyhow::Result<()> {
        self.create_feature_graph(graph).await
    }
    async fn get_feature_graph(&self, id: Uuid) -> anyhow::Result<Option<FeatureGraphNode>> {
        self.get_feature_graph(id).await
    }
    async fn get_feature_graph_detail(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<FeatureGraphDetail>> {
        self.get_feature_graph_detail(id).await
    }
    async fn list_feature_graphs(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<FeatureGraphNode>> {
        self.list_feature_graphs(project_id).await
    }
    async fn list_feature_graphs_among(
        &self,
        wanted: &FeatureGraphsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<FeatureGraphNode>, usize)> {
        self.list_feature_graphs_among(wanted, limit, offset).await
    }
    async fn delete_feature_graph(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_feature_graph(id).await
    }
    async fn add_entity_to_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        role: Option<&str>,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<bool> {
        self.add_entity_to_feature_graph(feature_graph_id, entity_type, entity_id, role, project_id)
            .await
    }
    async fn remove_entity_from_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> anyhow::Result<bool> {
        self.remove_entity_from_feature_graph(feature_graph_id, entity_type, entity_id)
            .await
    }
    async fn auto_build_feature_graph(
        &self,
        name: &str,
        description: Option<&str>,
        project_id: Uuid,
        entry_function: &str,
        depth: u32,
        include_relations: Option<&[String]>,
        filter_community: Option<bool>,
    ) -> anyhow::Result<Option<FeatureGraphDetail>> {
        self.auto_build_feature_graph(
            name,
            description,
            project_id,
            entry_function,
            depth,
            include_relations,
            filter_community,
        )
        .await
    }
    async fn refresh_feature_graph(&self, id: Uuid) -> anyhow::Result<Option<FeatureGraphDetail>> {
        self.refresh_feature_graph(id).await
    }
    async fn get_top_entry_functions(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> anyhow::Result<Vec<String>> {
        self.get_top_entry_functions(project_id, limit).await
    }
    async fn get_feature_graph_statistics(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<FeatureGraphStatistics>> {
        self.get_feature_graph_statistics(id).await
    }
    async fn compare_feature_graphs(
        &self,
        id_a: Uuid,
        id_b: Uuid,
    ) -> anyhow::Result<Option<FeatureGraphComparison>> {
        self.compare_feature_graphs(id_a, id_b).await
    }
    async fn find_overlapping_feature_graphs(
        &self,
        id: Uuid,
        min_overlap: f64,
    ) -> anyhow::Result<Vec<FeatureGraphOverlap>> {
        self.find_overlapping_feature_graphs(id, min_overlap).await
    }
}

#[async_trait]
impl TriggerStore for Neo4jClient {
    async fn create_alert(&self, alert: &AlertNode) -> anyhow::Result<AlertNode> {
        self.create_alert_node(alert).await
    }
    async fn list_pending_alerts(
        &self,
        project_id: Option<Uuid>,
        limit: usize,
    ) -> anyhow::Result<Vec<AlertNode>> {
        self.list_pending_alerts_impl(project_id, limit).await
    }
    async fn acknowledge_alert(&self, alert_id: Uuid, acknowledged_by: &str) -> anyhow::Result<()> {
        self.acknowledge_alert_impl(alert_id, acknowledged_by).await
    }
    async fn get_alert(&self, alert_id: Uuid) -> anyhow::Result<Option<AlertNode>> {
        self.get_alert_impl(alert_id).await
    }
    async fn list_alerts(
        &self,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> anyhow::Result<(Vec<AlertNode>, usize)> {
        self.list_alerts_impl(project_id, workspace_slug, limit, offset)
            .await
    }
    async fn list_event_triggers(
        &self,
        project_scope: Option<Uuid>,
        enabled_only: bool,
    ) -> anyhow::Result<Vec<crate::events::trigger::EventTrigger>> {
        self.list_event_triggers(project_scope, enabled_only).await
    }
    async fn create_event_trigger(
        &self,
        trigger: &crate::events::trigger::EventTrigger,
    ) -> anyhow::Result<Uuid> {
        self.create_event_trigger(trigger).await
    }
    async fn get_event_trigger(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::events::trigger::EventTrigger>> {
        self.get_event_trigger(id).await
    }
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
    ) -> anyhow::Result<bool> {
        self.update_event_trigger(
            id,
            enabled,
            name,
            entity_type_pattern,
            action_pattern,
            payload_conditions,
            cooldown_secs,
            project_scope,
        )
        .await
    }
    async fn delete_event_trigger(&self, id: Uuid) -> anyhow::Result<bool> {
        self.delete_event_trigger(id).await
    }
    async fn create_lifecycle_hook(&self, hook: &LifecycleHook) -> anyhow::Result<()> {
        self.create_lifecycle_hook(hook).await
    }
    async fn get_lifecycle_hook(&self, id: Uuid) -> anyhow::Result<Option<LifecycleHook>> {
        self.get_lifecycle_hook(id).await
    }
    async fn list_lifecycle_hooks(
        &self,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<LifecycleHook>> {
        self.list_lifecycle_hooks(project_id).await
    }
    async fn update_lifecycle_hook(
        &self,
        id: Uuid,
        updates: &UpdateLifecycleHookRequest,
    ) -> anyhow::Result<()> {
        self.update_lifecycle_hook(id, updates).await
    }
    async fn delete_lifecycle_hook(&self, id: Uuid) -> anyhow::Result<()> {
        self.delete_lifecycle_hook(id).await
    }
    async fn list_hooks_for_scope(
        &self,
        scope: &LifecycleScope,
        on_status: &str,
        project_id: Option<Uuid>,
    ) -> anyhow::Result<Vec<LifecycleHook>> {
        self.list_hooks_for_scope(scope, on_status, project_id)
            .await
    }
}
