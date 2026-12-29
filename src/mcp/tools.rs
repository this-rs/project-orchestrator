//! MCP Tool definitions — Mega-tools architecture
//!
//! Instead of 160 individual tools, we expose 30 mega-tools with an `action` parameter.
//! Each mega-tool groups all operations for a domain (e.g., project, plan, task).
//! The `action` parameter selects the specific operation; additional parameters vary by action.
//!
//! This reduces the tool count from 160 to 18, cutting LLM token overhead by ~60%.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::protocol::{InputSchema, ToolDefinition};
use serde_json::json;

/// Generate all tool definitions (mega-tools architecture)
pub fn all_tools() -> Vec<ToolDefinition> {
    vec![
        project_tool(),
        plan_tool(),
        task_tool(),
        day_plan_tool(),
        step_tool(),
        decision_tool(),
        constraint_tool(),
        release_tool(),
        environment_tool(),
        provider_tool(),
        vault_tool(),
        milestone_tool(),
        commit_tool(),
        note_tool(),
        workspace_tool(),
        workspace_milestone_tool(),
        resource_tool(),
        component_tool(),
        chat_tool(),
        feature_graph_tool(),
        code_tool(),
        reasoning_tool(),
        episode_tool(),
        analysis_profile_tool(),
        admin_tool(),
        skill_tool(),
        protocol_tool(),
        persona_tool(),
        sharing_tool(),
        neural_routing_tool(),
        trajectory_tool(),
        lifecycle_hook_tool(),
        mcp_federation_tool(),
        validate_tool(),
    ]
}

// ============================================================================
// Backward-compatible aliases → map old tool names to (mega_tool, action)
// ============================================================================

/// Map a legacy tool name to (mega_tool_name, action).
/// Returns None if the name is already a mega-tool or unknown.
pub fn resolve_legacy_alias(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        // Project
        "list_projects" => Some(("project", "list")),
        "create_project" => Some(("project", "create")),
        "get_project" => Some(("project", "get")),
        "update_project" => Some(("project", "update")),
        "delete_project" => Some(("project", "delete")),
        "sync_project" => Some(("project", "sync")),
        "get_project_roadmap" => Some(("project", "get_roadmap")),
        "list_project_plans" => Some(("project", "list_plans")),

        // Plan
        "list_plans" => Some(("plan", "list")),
        "create_plan" => Some(("plan", "create")),
        "get_plan" => Some(("plan", "get")),
        "update_plan_status" => Some(("plan", "update_status")),
        "delete_plan" => Some(("plan", "delete")),
        "link_plan_to_project" => Some(("plan", "link_to_project")),
        "unlink_plan_from_project" => Some(("plan", "unlink_from_project")),
        "get_dependency_graph" => Some(("plan", "get_dependency_graph")),
        "get_critical_path" => Some(("plan", "get_critical_path")),
        "get_waves" => Some(("plan", "get_waves")),
        "get_plan_sessions" => Some(("plan", "get_sessions")),

        // Task
        "list_tasks" => Some(("task", "list")),
        "create_task" => Some(("task", "create")),
        "get_task" => Some(("task", "get")),
        "update_task" => Some(("task", "update")),
        "delete_task" => Some(("task", "delete")),
        "get_next_task" => Some(("task", "get_next")),
        "add_task_dependencies" => Some(("task", "add_dependencies")),
        "remove_task_dependency" => Some(("task", "remove_dependency")),
        "get_task_blockers" => Some(("task", "get_blockers")),
        "get_tasks_blocked_by" => Some(("task", "get_blocked_by")),
        "get_task_context" => Some(("task", "get_context")),
        "get_task_prompt" => Some(("task", "get_prompt")),
        "get_task_sessions" => Some(("task", "get_sessions")),

        // Step
        "list_steps" => Some(("step", "list")),
        "create_step" => Some(("step", "create")),
        "update_step" => Some(("step", "update")),
        "get_step" => Some(("step", "get")),
        "delete_step" => Some(("step", "delete")),
        "get_step_progress" => Some(("step", "get_progress")),

        // Decision
        "add_decision" => Some(("decision", "add")),
        "get_decision" => Some(("decision", "get")),
        "update_decision" => Some(("decision", "update")),
        "delete_decision" => Some(("decision", "delete")),
        "search_decisions" => Some(("decision", "search")),
        "search_decisions_semantic" => Some(("decision", "search_semantic")),
        "add_decision_affects" => Some(("decision", "add_affects")),
        "remove_decision_affects" => Some(("decision", "remove_affects")),
        "list_decision_affects" => Some(("decision", "list_affects")),
        "get_decisions_affecting" => Some(("decision", "get_affecting")),
        "supersede_decision" => Some(("decision", "supersede")),
        "get_decision_timeline" => Some(("decision", "get_timeline")),

        // Constraint
        "list_constraints" => Some(("constraint", "list")),
        "add_constraint" => Some(("constraint", "add")),
        "get_constraint" => Some(("constraint", "get")),
        "update_constraint" => Some(("constraint", "update")),
        "delete_constraint" => Some(("constraint", "delete")),

        // Release
        "list_releases" => Some(("release", "list")),
        "create_release" => Some(("release", "create")),
        "get_release" => Some(("release", "get")),
        "update_release" => Some(("release", "update")),
        "delete_release" => Some(("release", "delete")),
        "add_task_to_release" => Some(("release", "add_task")),
        "remove_task_from_release" => Some(("release", "remove_task")),
        "add_commit_to_release" => Some(("release", "add_commit")),
        "remove_commit_from_release" => Some(("release", "remove_commit")),

        // Milestone
        "list_milestones" => Some(("milestone", "list")),
        "create_milestone" => Some(("milestone", "create")),
        "get_milestone" => Some(("milestone", "get")),
        "update_milestone" => Some(("milestone", "update")),
        "delete_milestone" => Some(("milestone", "delete")),
        "get_milestone_progress" => Some(("milestone", "get_progress")),
        "add_task_to_milestone" => Some(("milestone", "add_task")),
        "remove_task_from_milestone" => Some(("milestone", "remove_task")),
        "link_plan_to_milestone" => Some(("milestone", "link_plan")),
        "unlink_plan_from_milestone" => Some(("milestone", "unlink_plan")),

        // Commit
        "create_commit" => Some(("commit", "create")),
        "link_commit_to_task" => Some(("commit", "link_to_task")),
        "unlink_commit_from_task" => Some(("commit", "unlink_from_task")),
        "link_commit_to_plan" => Some(("commit", "link_to_plan")),
        "unlink_commit_from_plan" => Some(("commit", "unlink_from_plan")),
        "get_task_commits" => Some(("commit", "get_task_commits")),
        "get_plan_commits" => Some(("commit", "get_plan_commits")),

        // Note
        "list_notes" => Some(("note", "list")),
        "create_note" => Some(("note", "create")),
        "get_note" => Some(("note", "get")),
        "update_note" => Some(("note", "update")),
        "delete_note" => Some(("note", "delete")),
        "search_notes" => Some(("note", "search")),
        "search_notes_semantic" => Some(("note", "search_semantic")),
        "confirm_note" => Some(("note", "confirm")),
        "invalidate_note" => Some(("note", "invalidate")),
        "supersede_note" => Some(("note", "supersede")),
        "link_note_to_entity" => Some(("note", "link_to_entity")),
        "unlink_note_from_entity" => Some(("note", "unlink_from_entity")),
        "get_context_notes" => Some(("note", "get_context")),
        "get_notes_needing_review" => Some(("note", "get_needing_review")),
        "list_project_notes" => Some(("note", "list_project")),
        "get_propagated_notes" => Some(("note", "get_propagated")),
        "get_propagated_knowledge" => Some(("note", "get_propagated_knowledge")),
        "get_entity_notes" => Some(("note", "get_entity")),

        // Workspace
        "list_workspaces" => Some(("workspace", "list")),
        "create_workspace" => Some(("workspace", "create")),
        "get_workspace" => Some(("workspace", "get")),
        "update_workspace" => Some(("workspace", "update")),
        "delete_workspace" => Some(("workspace", "delete")),
        "get_workspace_overview" => Some(("workspace", "get_overview")),
        "list_workspace_projects" => Some(("workspace", "list_projects")),
        "add_project_to_workspace" => Some(("workspace", "add_project")),
        "remove_project_from_workspace" => Some(("workspace", "remove_project")),
        "get_workspace_topology" => Some(("workspace", "get_topology")),

        // Workspace Milestone
        "list_all_workspace_milestones" => Some(("workspace_milestone", "list_all")),
        "list_workspace_milestones" => Some(("workspace_milestone", "list")),
        "create_workspace_milestone" => Some(("workspace_milestone", "create")),
        "get_workspace_milestone" => Some(("workspace_milestone", "get")),
        "update_workspace_milestone" => Some(("workspace_milestone", "update")),
        "delete_workspace_milestone" => Some(("workspace_milestone", "delete")),
        "add_task_to_workspace_milestone" => Some(("workspace_milestone", "add_task")),
        "remove_task_from_workspace_milestone" => Some(("workspace_milestone", "remove_task")),
        "link_plan_to_workspace_milestone" => Some(("workspace_milestone", "link_plan")),
        "unlink_plan_from_workspace_milestone" => Some(("workspace_milestone", "unlink_plan")),
        "get_workspace_milestone_progress" => Some(("workspace_milestone", "get_progress")),

        // Resource
        "list_resources" => Some(("resource", "list")),
        "create_resource" => Some(("resource", "create")),
        "get_resource" => Some(("resource", "get")),
        "update_resource" => Some(("resource", "update")),
        "delete_resource" => Some(("resource", "delete")),
        "link_resource_to_project" => Some(("resource", "link_to_project")),
        "unlink_resource_from_project" => Some(("resource", "unlink_from_project")),

        // Component
        "list_components" => Some(("component", "list")),
        "create_component" => Some(("component", "create")),
        "get_component" => Some(("component", "get")),
        "update_component" => Some(("component", "update")),
        "delete_component" => Some(("component", "delete")),
        "add_component_dependency" => Some(("component", "add_dependency")),
        "remove_component_dependency" => Some(("component", "remove_dependency")),
        "map_component_to_project" => Some(("component", "map_to_project")),
        "unmap_component_from_project" => Some(("component", "unmap_from_project")),

        // Chat
        "list_chat_sessions" => Some(("chat", "list_sessions")),
        "get_chat_session" => Some(("chat", "get_session")),
        "get_session_children" => Some(("chat", "get_children")),
        "delete_chat_session" => Some(("chat", "delete_session")),
        "close_chat_session" => Some(("chat", "close_session")),
        "chat_send_message" => Some(("chat", "send_message")),
        "list_chat_messages" => Some(("chat", "list_messages")),
        "get_session_tree" => Some(("chat", "get_session_tree")),
        "get_run_sessions" => Some(("chat", "get_run_sessions")),
        "associate_session" => Some(("chat", "associate_with")),
        "dissociate_session" => Some(("chat", "dissociate_from")),
        "team_message" => Some(("chat", "team_message")),
        "team_status" => Some(("chat", "team_status")),

        // Feature Graph
        "create_feature_graph" => Some(("feature_graph", "create")),
        "get_feature_graph" => Some(("feature_graph", "get")),
        "list_feature_graphs" => Some(("feature_graph", "list")),
        "add_to_feature_graph" => Some(("feature_graph", "add_entity")),
        "remove_from_feature_graph" => Some(("feature_graph", "remove_entity")),
        "auto_build_feature_graph" => Some(("feature_graph", "auto_build")),
        "delete_feature_graph" => Some(("feature_graph", "delete")),
        "get_feature_graph_statistics" => Some(("feature_graph", "get_statistics")),
        "compare_feature_graphs" => Some(("feature_graph", "compare")),
        "find_overlapping_feature_graphs" => Some(("feature_graph", "find_overlapping")),

        // Code
        "search_code" => Some(("code", "search")),
        "search_project_code" => Some(("code", "search_project")),
        "search_workspace_code" => Some(("code", "search_workspace")),
        "get_file_symbols" => Some(("code", "get_file_symbols")),
        "find_references" => Some(("code", "find_references")),
        "get_file_dependencies" => Some(("code", "get_file_dependencies")),
        "get_call_graph" => Some(("code", "get_call_graph")),
        "analyze_impact" => Some(("code", "analyze_impact")),
        "get_architecture" => Some(("code", "get_architecture")),
        "find_similar_code" => Some(("code", "find_similar")),
        "find_trait_implementations" => Some(("code", "find_trait_implementations")),
        "find_type_traits" => Some(("code", "find_type_traits")),
        "get_impl_blocks" => Some(("code", "get_impl_blocks")),
        "get_code_communities" => Some(("code", "get_communities")),
        "get_code_health" => Some(("code", "get_health")),
        "get_node_importance" => Some(("code", "get_node_importance")),
        "plan_implementation" => Some(("code", "plan_implementation")),
        "detect_processes" => Some(("code", "detect_processes")),
        "get_class_hierarchy" => Some(("code", "get_class_hierarchy")),
        "find_subclasses" => Some(("code", "find_subclasses")),
        "find_interface_implementors" => Some(("code", "find_interface_implementors")),
        "list_processes" => Some(("code", "list_processes")),
        "get_process" => Some(("code", "get_process")),
        "get_entry_points" => Some(("code", "get_entry_points")),
        "enrich_communities" => Some(("code", "enrich_communities")),
        "get_hotspots" => Some(("code", "get_hotspots")),
        "get_knowledge_gaps" => Some(("code", "get_knowledge_gaps")),
        "get_risk_assessment" => Some(("code", "get_risk_assessment")),
        "get_homeostasis" => Some(("code", "get_homeostasis")),
        "get_structural_drift" => Some(("code", "get_structural_drift")),
        "get_structural_profile" => Some(("code", "get_structural_profile")),
        "find_structural_twins" => Some(("code", "find_structural_twins")),
        "cluster_dna" => Some(("code", "cluster_dna")),
        "find_cross_project_twins" => Some(("code", "find_cross_project_twins")),
        "predict_missing_links" => Some(("code", "predict_missing_links")),
        "check_link_plausibility" => Some(("code", "check_link_plausibility")),
        "stress_test_node" => Some(("code", "stress_test_node")),
        "stress_test_edge" => Some(("code", "stress_test_edge")),
        "stress_test_cascade" => Some(("code", "stress_test_cascade")),
        "find_bridges" => Some(("code", "find_bridges")),
        "get_context_card" => Some(("code", "get_context_card")),
        "refresh_context_cards" => Some(("code", "refresh_context_cards")),
        "get_fingerprint" => Some(("code", "get_fingerprint")),
        "find_isomorphic" => Some(("code", "find_isomorphic")),
        "suggest_structural_templates" => Some(("code", "suggest_structural_templates")),
        "get_bridge" => Some(("code", "get_bridge")),
        "check_topology" => Some(("code", "check_topology")),
        "list_topology_rules" => Some(("code", "list_topology_rules")),
        "create_topology_rule" => Some(("code", "create_topology_rule")),
        "delete_topology_rule" => Some(("code", "delete_topology_rule")),
        "check_file_topology" => Some(("code", "check_file_topology")),

        // Analysis Profile
        "list_analysis_profiles" => Some(("analysis_profile", "list")),
        "create_analysis_profile" => Some(("analysis_profile", "create")),
        "get_analysis_profile" => Some(("analysis_profile", "get")),
        "delete_analysis_profile" => Some(("analysis_profile", "delete")),

        // Skill
        "list_skills" => Some(("skill", "list")),
        "search_skills" => Some(("skill", "search")),
        "create_skill" => Some(("skill", "create")),
        "get_skill" => Some(("skill", "get")),
        "update_skill" => Some(("skill", "update")),
        "delete_skill" => Some(("skill", "delete")),
        "get_skill_members" => Some(("skill", "get_members")),
        "add_skill_member" => Some(("skill", "add_member")),
        "remove_skill_member" => Some(("skill", "remove_member")),
        "activate_skill" => Some(("skill", "activate")),
        "export_skill" => Some(("skill", "export")),
        "import_skill" => Some(("skill", "import")),
        "get_skill_health" => Some(("skill", "get_health")),

        // Protocol (Pattern Federation)
        "list_protocols" => Some(("protocol", "list")),
        "create_protocol" => Some(("protocol", "create")),
        "get_protocol" => Some(("protocol", "get")),
        "update_protocol" => Some(("protocol", "update")),
        "delete_protocol" => Some(("protocol", "delete")),
        "add_protocol_state" => Some(("protocol", "add_state")),
        "delete_protocol_state" => Some(("protocol", "delete_state")),
        "list_protocol_states" => Some(("protocol", "list_states")),
        "add_protocol_transition" => Some(("protocol", "add_transition")),
        "delete_protocol_transition" => Some(("protocol", "delete_transition")),
        "list_protocol_transitions" => Some(("protocol", "list_transitions")),
        "link_protocol_to_skill" => Some(("protocol", "link_to_skill")),
        "unlink_protocol_from_skill" => Some(("protocol", "unlink_from_skill")),

        // Admin
        "sync_directory" => Some(("admin", "sync_directory")),
        "start_watch" => Some(("admin", "start_watch")),
        "stop_watch" => Some(("admin", "stop_watch")),
        "watch_status" => Some(("admin", "watch_status")),
        "get_meilisearch_stats" => Some(("admin", "meilisearch_stats")),
        "delete_meilisearch_orphans" => Some(("admin", "delete_meilisearch_orphans")),
        "cleanup_cross_project_calls" => Some(("admin", "cleanup_cross_project_calls")),
        "cleanup_builtin_calls" => Some(("admin", "cleanup_builtin_calls")),
        "analyze_runner_feedback" => Some(("admin", "analyze_runner_feedback")),
        "migrate_calls_confidence" => Some(("admin", "migrate_calls_confidence")),
        "cleanup_sync_data" => Some(("admin", "cleanup_sync_data")),
        "update_staleness_scores" => Some(("admin", "update_staleness_scores")),
        "update_energy_scores" => Some(("admin", "update_energy_scores")),
        "search_neurons" => Some(("admin", "search_neurons")),
        "reinforce_neurons" => Some(("admin", "reinforce_neurons")),
        "decay_synapses" => Some(("admin", "decay_synapses")),
        "backfill_synapses" => Some(("admin", "backfill_synapses")),
        "reindex_decisions" => Some(("admin", "reindex_decisions")),
        "backfill_decision_embeddings" => Some(("admin", "backfill_decision_embeddings")),
        "backfill_note_embeddings" => Some(("admin", "backfill_note_embeddings")),
        "backfill_note_embeddings_status" => Some(("admin", "backfill_note_embeddings_status")),
        "detect_skills" => Some(("admin", "detect_skills")),
        "detect_skill_fission" => Some(("admin", "detect_skill_fission")),
        "detect_skill_fusion" => Some(("admin", "detect_skill_fusion")),
        "maintain_skills" => Some(("admin", "maintain_skills")),
        "heal_scars" => Some(("admin", "heal_scars")),
        "consolidate_memory" => Some(("admin", "consolidate_memory")),
        "learning_metrics" => Some(("admin", "learning_metrics")),

        _ => None,
    }
}

// ============================================================================
// Mega-tool Definitions
// ============================================================================

fn project_tool() -> ToolDefinition {
    ToolDefinition {
        name: "project".to_string(),
        description: "Manage projects.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "sync", "get_roadmap", "list_plans", "get_graph", "get_intelligence_summary", "get_embeddings_projection", "get_scaffolding_level", "set_scaffolding_override", "get_health_dashboard", "get_auto_roadmap"],
                    "description": "Operation to perform"
                },
                "slug": {"type": "string", "description": "Project slug (get/update/delete/sync/get_roadmap/list_plans/get_graph/get_intelligence_summary/get_embeddings_projection/get_scaffolding_level/set_scaffolding_override/get_health_dashboard/get_auto_roadmap)"},
                "name": {"type": "string", "description": "Project name (create/update)"},
                "root_path": {"type": "string", "description": "Absolute path to codebase root (create/update): its code is read, then watched. Optional: omit it for a `work` project (no code to index); on update an empty string clears it"},
                "profile": {"type": "string", "enum": ["software", "work"], "description": "Project kind (create/update). `software` (default) = a codebase that is synced and watched; `work` = documents, plans, tasks and notes with no source tree"},
                "description": {"type": "string", "description": "Project description (create/update)"},
                "search": {"type": "string", "description": "Words of the name, the slug or the description (list)"},
                "limit": {"type": "integer", "description": "Max items (list/get_graph)"},
                "offset": {"type": "integer", "description": "Skip items (list)"},
                "sort_by": {"type": "string", "description": "Sort field (list)"},
                "sort_order": {"type": "string", "description": "asc or desc (list)"},
                "layers": {"type": "string", "description": "Comma-separated layers: code,fabric,knowledge,neural,skills,behavioral,pm,chat (get_graph, default: code)"},
                "community": {"type": "integer", "description": "Filter by community_id (get_graph)"},
                "level": {"type": "integer", "description": "Scaffolding level 0-4 to override, or null to clear (set_scaffolding_override)"},
                "force": {"type": "boolean", "description": "Force a full re-sync, ignoring file hashes (sync)"},
                "status": {"type": "string", "description": "Plan status filter (list_plans)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn plan_tool() -> ToolDefinition {
    ToolDefinition {
        name: "plan".to_string(),
        description: "Manage plans.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "update_status", "delete", "link_to_project", "unlink_from_project", "get_dependency_graph", "get_critical_path", "get_waves", "run", "run_status", "cancel_run", "auto_pr", "add_trigger", "list_triggers", "remove_trigger", "enable_trigger", "disable_trigger", "list_runs", "get_run", "compare_runs", "predict_run", "enrich", "delegate_task", "get_sessions"],
                    "description": "Operation to perform"
                },
                "plan_id": {"type": "string", "description": "Plan UUID (get/update/update_status/delete/link_to_project/unlink_from_project/get_dependency_graph/get_critical_path/get_waves/run/run_status/cancel_run/enrich)"},
                "project_id": {"type": "string", "description": "Project UUID (create/link_to_project/unlink_from_project/list)"},
                "title": {"type": "string", "description": "Plan title (create/update)"},
                "description": {"type": "string", "description": "Plan description (create/update)"},
                "priority": {"type": "integer", "description": "Priority 1-100 (create/update)"},
                "constraints": {"type": "array", "items": {"type": "object"}, "description": "Constraints to create with the plan, each {constraint_type, description, enforced_by?} (create)"},
                "status": {"type": "string", "description": "New status (update/update_status): draft, approved, in_progress, completed, cancelled"},
                "search": {"type": "string", "description": "Search filter (list)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"},
                "sort_by": {"type": "string", "description": "Sort field (list)"},
                "sort_order": {"type": "string", "description": "asc or desc (list)"},
                "priority_min": {"type": "integer", "description": "Min priority filter (list)"},
                "priority_max": {"type": "integer", "description": "Max priority filter (list)"},
                "cwd": {"type": "string", "description": "Working directory for the runner (run/delegate_task)"},
                "project_slug": {"type": "string", "description": "Project slug for the runner (run/delegate_task)"},
                "trigger_id": {"type": "string", "description": "Trigger UUID (remove_trigger/enable_trigger/disable_trigger)"},
                "trigger_type": {"type": "string", "description": "Trigger type (add_trigger): schedule, webhook, event, chat"},
                "config": {"type": "object", "description": "Trigger config JSON (add_trigger): e.g. {\"cron\": \"0 2 * * *\"} for schedule"},
                "cooldown_secs": {"type": "integer", "description": "Cooldown between firings in seconds (add_trigger, default 0)"},
                "run_id": {"type": "string", "description": "Run UUID (get_run)"},
                "run_ids": {"type": "array", "items": {"type": "string"}, "description": "Run UUIDs to compare (compare_runs)"},
                "task_id": {"type": "string", "description": "Task UUID to delegate (delegate_task)"},
                "parent_session_id": {"type": "string", "description": "Parent session UUID for SPAWNED_BY relation (delegate_task)"},
                "custom_sections": {"type": "array", "items": {"type": "string"}, "description": "Custom prompt sections to append (delegate_task)"},
                "provider": {"type": "string", "description": "Provider instance id that should run the sub-agent (delegate_task). Optional: omit to let the server resolve it. The project's consent still applies."},
                "model": {"type": "string", "description": "Model id or alias (fast, default, deep, utility) for the sub-agent (delegate_task). Optional: omit for the instance's default."},
                "task_class": {"type": "string", "description": "Task class (simple, complex, creative...) recorded with the delegation and used by the model policy (delegate_task)"},
                "execution_place": {"type": "string", "enum": ["project", "ephemeral_worktree"], "description": "Where the delegated task writes (delegate_task). ephemeral_worktree: PO resolves a new git worktree X of the repository of cwd and waits for the PERSON in front of this conversation to confirm « exécute dans X »; nothing runs before. An agent cannot confirm. Refused when nobody is in front of the session."}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn task_tool() -> ToolDefinition {
    ToolDefinition {
        name: "task".to_string(),
        description: "Manage tasks.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "get_next", "add_dependencies", "remove_dependency", "get_blockers", "get_blocked_by", "get_context", "get_prompt", "build_prompt", "enrich", "get_sessions", "list_execution_places"],
                    "description": "Operation to perform"
                },
                "task_id": {"type": "string", "description": "Task UUID (get/update/delete/... ; list_execution_places: the task whose placement audit is read)"},
                "plan_id": {"type": "string", "description": "Plan UUID (list/create/get_next/get_context/get_prompt; enrich: optional, defaults to the task's plan, refused if it is another plan)"},
                "title": {"type": "string", "description": "Task title (create/update)"},
                "description": {"type": "string", "description": "Task description (create/update)"},
                "priority": {"type": "integer", "description": "Priority (create/update)"},
                "status": {"type": "string", "description": "Status (update, list filter): pending, in_progress, blocked, completed, failed, interrupted (work left without an owner; never run again on its own)"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags (create/update)"},
                "assigned_to": {"type": "string", "description": "Assignee (update)"},
                "acceptance_criteria": {"type": "array", "items": {"type": "string"}, "description": "Criteria (create/update: replaces the list; [] clears it)"},
                "affected_files": {"type": "array", "items": {"type": "string"}, "description": "Files that the task touches, from the directory of its project: its agent is told what is known of them (create/update: replaces the list; [] clears it)"},
                "dependency_ids": {"type": "array", "items": {"type": "string"}, "description": "Task UUIDs to depend on (add_dependencies)"},
                "dependency_id": {"type": "string", "description": "Dependency task UUID to remove (remove_dependency)"},
                "depends_on": {"type": "array", "items": {"type": "string"}, "description": "Task UUIDs this task depends on (create)"},
                "steps": {"type": "array", "items": {"type": "object"}, "description": "Steps to create with the task, each {description, verification?} (create)"},
                "estimated_complexity": {"type": "integer", "description": "Estimated complexity 1-10 (create/update)"},
                "actual_complexity": {"type": "integer", "description": "Actual complexity 1-10 (update)"},
                "project_id": {"type": "string", "description": "Project UUID filter (list)"},
                "workspace_slug": {"type": "string", "description": "Workspace slug filter (list)"},
                "priority_min": {"type": "integer", "description": "Min priority filter (list)"},
                "priority_max": {"type": "integer", "description": "Max priority filter (list)"},
                "sort_by": {"type": "string", "description": "Sort field (list)"},
                "sort_order": {"type": "string", "description": "asc or desc (list)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"},
                "custom_sections": {"type": "array", "items": {"type": "string"}, "description": "Custom prompt sections to append (build_prompt)"},
                "session_id": {"type": "string", "description": "Chat session UUID (update) — auto-links session to task+plan when status changes to in_progress"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn day_plan_tool() -> ToolDefinition {
    ToolDefinition {
        name: "day_plan".to_string(),
        description: "Manage the user's day plan (the ordered list of tasks to do today)."
            .to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["read", "add", "remove", "reorder", "move_to_tomorrow"],
                    "description": "Operation to perform"
                },
                "date": {"type": "string", "description": "YYYY-MM-DD day (read/reorder; default today)"},
                "task_id": {"type": "string", "description": "Task UUID (add/remove/move_to_tomorrow)"},
                "ids": {"type": "array", "items": {"type": "string"}, "description": "Ordered task ids (reorder)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn step_tool() -> ToolDefinition {
    ToolDefinition {
        name: "step".to_string(),
        description: "Manage steps within tasks.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "update", "get", "delete", "get_progress"],
                    "description": "Operation to perform"
                },
                "step_id": {"type": "string", "description": "Step UUID (update/get/delete)"},
                "task_id": {"type": "string", "description": "Task UUID (list/create/get_progress)"},
                "description": {"type": "string", "description": "Step description (create/update)"},
                "verification": {"type": "string", "description": "How to verify (create/update)"},
                "status": {"type": "string", "description": "New status (update): pending, in_progress, completed, skipped"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn decision_tool() -> ToolDefinition {
    ToolDefinition {
        name: "decision".to_string(),
        description: "Manage architectural decisions.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["add", "get", "update", "delete", "search", "search_semantic", "add_affects", "remove_affects", "list_affects", "get_affecting", "supersede", "get_timeline"],
                    "description": "Operation to perform"
                },
                "decision_id": {"type": "string", "description": "Decision UUID (get/update/delete/add_affects/remove_affects/list_affects; supersede: the OLD decision, the one that becomes superseded)"},
                "task_id": {"type": "string", "description": "Task UUID (add/get_timeline). Omit it on add to record a decision attached to no task"},
                "description": {"type": "string", "description": "Decision description (add/update)"},
                "rationale": {"type": "string", "description": "Rationale (add/update)"},
                "alternatives": {"type": "array", "items": {"type": "string"}, "description": "Alternatives considered (add)"},
                "chosen_option": {"type": "string", "description": "Chosen option (add/update)"},
                "status": {"type": "string", "description": "New status (update): proposed, accepted, deprecated, superseded"},
                "query": {"type": "string", "description": "Search query (search/search_semantic)"},
                "project_id": {"type": "string", "description": "Project UUID (add — scopes a decision attached to no task; search_semantic — post-query filtering)"},
                "project_slug": {"type": "string", "description": "Project slug filter (search)"},
                "limit": {"type": "integer", "description": "Max results (search/search_semantic)"},
                "run_id": {"type": "string", "description": "Protocol run UUID for PRODUCED_DURING (add)"},
                "entity_type": {"type": "string", "description": "Entity type (add_affects/remove_affects/get_affecting)"},
                "entity_id": {"type": "string", "description": "Entity identifier (add_affects/remove_affects)"},
                "impact_description": {"type": "string", "description": "Description of how the decision impacts the entity (add_affects)"},
                "superseded_by_id": {"type": "string", "description": "UUID of the NEW decision, the one that replaces decision_id (supersede)"},
                "from": {"type": "string", "description": "Start date ISO filter (get_timeline)"},
                "to": {"type": "string", "description": "End date ISO filter (get_timeline)"},
                "temperature": {"type": "number", "description": "Thermal noise 0.0-1.0 for stochastic exploration (search_semantic, default 0 = deterministic)"},
                "profile": {"type": "string", "description": "Optional profile name to override auto-detection for search_semantic (e.g., 'debug', 'explore', 'impact', 'plan', 'security', 'architect', 'onboarding', 'refactoring')"},
                "intent_mode": {"type": "string", "description": "Optional intent mode to force for search_semantic (debug/explore/impact/plan) — auto-detected from query if not provided"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn constraint_tool() -> ToolDefinition {
    ToolDefinition {
        name: "constraint".to_string(),
        description: "Manage plan constraints.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "add", "get", "update", "delete"],
                    "description": "Operation to perform"
                },
                "constraint_id": {"type": "string", "description": "Constraint UUID (get/update/delete)"},
                "plan_id": {"type": "string", "description": "Plan UUID (list/add)"},
                "constraint_type": {"type": "string", "description": "Type (add/update): performance, security, style, compatibility, other"},
                "description": {"type": "string", "description": "Description (add/update)"},
                "enforced_by": {"type": "string", "description": "How the constraint is enforced (add/update)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn release_tool() -> ToolDefinition {
    ToolDefinition {
        name: "release".to_string(),
        description: "Manage releases.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "add_task", "remove_task", "add_commit", "remove_commit"],
                    "description": "Operation to perform"
                },
                "release_id": {"type": "string", "description": "Release UUID"},
                "project_id": {"type": "string", "description": "Project UUID (list/create)"},
                "version": {"type": "string", "description": "Version (create)"},
                "title": {"type": "string", "description": "Title (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "status": {"type": "string", "description": "Status (update): planned, in_progress, released, cancelled"},
                "target_date": {"type": "string", "description": "Target date ISO (create/update), empty for none (update)"},
                "task_id": {"type": "string", "description": "Task UUID (add_task/remove_task)"},
                "commit_sha": {"type": "string", "description": "Commit SHA (add_commit/remove_commit)"},
                "released_at": {"type": "string", "description": "Release date ISO (update)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn environment_tool() -> ToolDefinition {
    ToolDefinition {
        name: "environment".to_string(),
        description: "Manage project environments (dev/staging/production) and their deployments."
            .to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "deploy", "update_deployment", "list_deployments", "get_matrix"],
                    "description": "Operation to perform"
                },
                "environment_id": {"type": "string", "description": "Environment UUID (get/update/delete/deploy/list_deployments)"},
                "project_id": {"type": "string", "description": "Project UUID (list/create/get_matrix)"},
                "name": {"type": "string", "description": "Environment name, unique per project (create/update)"},
                "kind": {"type": "string", "description": "Kind (create/update): dev, staging, production, other"},
                "url": {"type": "string", "description": "Environment URL (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "config": {"description": "Free-form JSON config: host, region, runtime... (create/update)"},
                "version": {"type": "string", "description": "Deployed version (deploy)"},
                "commit_sha": {"type": "string", "description": "Deployed commit SHA (deploy); linked to the Commit node when it exists"},
                "status": {"type": "string", "description": "Deployment status (deploy/update_deployment): pending, running, succeeded, failed, rolled_back"},
                "notes": {"type": "string", "description": "Deployment notes (deploy/update_deployment)"},
                "created_by": {"type": "string", "description": "Who triggered the deployment (deploy)"},
                "deployment_id": {"type": "string", "description": "Deployment UUID (update_deployment)"},
                "finished_at": {"type": "string", "description": "Finish time ISO (update_deployment); auto-set on terminal status"},
                "limit": {"type": "integer", "description": "Max results (list_deployments)"},
                "offset": {"type": "integer", "description": "Offset (list_deployments)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn provider_tool() -> ToolDefinition {
    ToolDefinition {
        name: "provider".to_string(),
        description: "Manage the provider instances (harnesses/engines) a chat session can run on: Claude Code locally or on a remote machine over ssh, an OpenAI-compatible endpoint, codex, acp. A credential is named by REFERENCE only (`vault:<name>` or `env:<VAR>`), never by value. `scan_host_key` reads the public key a machine presents and its fingerprint so a human can compare them before an instance pins it. `allow_trust` (a machine that runs without asking), a pinned `host_key`, `auto_consent` and a credential that would go to another place (`base_url` or `credential_ref` changed) need a person's agreement: on a session that does not run in trust they are refused with `provider_trust_needs_a_human` / `provider_host_key_needs_a_human` / `provider_consent_needs_a_human` / `provider_credential_needs_a_human` — ask the user to set it in Settings → Providers.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "get", "create", "update", "delete", "test", "status", "models", "scan_host_key"],
                    "description": "Operation to perform"
                },
                "id": {"type": "string", "description": "Instance id (get/update/delete/status/models). `claude-code` is the built-in local instance and is never written"},
                "kind": {"type": "string", "description": "Kind (create): openai_compatible (default), anthropic (native harness on the Anthropic Messages API; base_url optional, credential_ref must be vault:<name>), codex, acp, claude_code_remote"},
                "preset": {"type": "string", "description": "Informational preset (create/update): deepseek, vllm, ollama, llama_server, nim. For acp, names the agent declared on the server"},
                "label": {"type": "string", "description": "Display label (create/update). A claude_code_remote instance takes its id from it"},
                "base_url": {"type": "string", "description": "Endpoint base URL (create/update), https outside loopback. Not used by codex, acp and claude_code_remote"},
                "default_model": {"type": "string", "description": "Default model (create/update)"},
                "context_window": {"type": "integer", "description": "Declared context window in tokens (create/update): a FLOOR for every model of this instance. Absent or null = unknown. Without it, an endpoint that publishes no window is rejected by the router (reason context_too_small) and the sessions it opens lose automatic compaction"},
                "cost_source": {"type": "string", "description": "Where the cost comes from (create/update): reported, priced, free, subscription, unknown"},
                "credential_ref": {"type": "string", "description": "Credential REFERENCE (create/update): `vault:<name>`, `env:<VAR>` or `none`. Never a value"},
                "host": {"type": "string", "description": "claude_code_remote: host name or address (create/update)"},
                "ssh_user": {"type": "string", "description": "claude_code_remote: ssh user (create/update)"},
                "ssh_port": {"type": "integer", "description": "claude_code_remote: ssh port, 22 when absent (create/update)"},
                "host_key": {"type": "string", "description": "claude_code_remote: the PINNED public key, `<type> <base64>`, as `scan_host_key` returned it and a person confirmed its fingerprint (create/update)"},
                "remote_cwd": {"type": "string", "description": "claude_code_remote: working directory ON THE REMOTE machine (create/update)"},
                "allow_trust": {"type": "boolean", "description": "claude_code_remote: allow the no-confirmation mode on that machine (create/update). Needs a person's agreement"},
                "rate_limit": {"type": "array", "description": "Optional limits of the instance (create/update), each {kind, window, max, scope}. Empty = no limit"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn vault_tool() -> ToolDefinition {
    ToolDefinition {
        name: "vault".to_string(),
        description: "Use the user's secrets vault without ever seeing a value. list_available returns names and whether this session may read each, never values. request_secret asks the user for a secret through a secure input card in the chat: END YOUR TURN after calling it and wait, you are told when it is available. To USE a granted secret, run it in the shell so the value never enters your context: `orchestrator secret exec -e VAR=NAME -- cmd args` (preferred), or `orchestrator secret get NAME | cmd --password-stdin`. Never echo or print a secret.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list_available", "request_secret"],
                    "description": "Operation to perform"
                },
                "name": {"type": "string", "description": "Secret name, 1-64 chars of letters, digits, _ - . (request_secret)"},
                "reason": {"type": "string", "description": "Why you need it, shown to the user on the card (request_secret)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn milestone_tool() -> ToolDefinition {
    ToolDefinition {
        name: "milestone".to_string(),
        description: "Manage milestones.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "get_progress", "add_task", "remove_task", "link_plan", "unlink_plan"],
                    "description": "Operation to perform"
                },
                "milestone_id": {"type": "string", "description": "Milestone UUID"},
                "project_id": {"type": "string", "description": "Project UUID (list/create)"},
                "title": {"type": "string", "description": "Title (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "status": {"type": "string", "description": "Status (update)"},
                "target_date": {"type": "string", "description": "Target date ISO (create/update), empty for none (update)"},
                "task_id": {"type": "string", "description": "Task UUID (add_task/remove_task)"},
                "plan_id": {"type": "string", "description": "Plan UUID (link_plan/unlink_plan)"},
                "include_tasks": {"type": "boolean", "description": "Include flat top-level tasks list in get response (default false). Plans with their tasks/steps are always returned."},
                "closed_at": {"type": "string", "description": "Closing date ISO (update)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn commit_tool() -> ToolDefinition {
    ToolDefinition {
        name: "commit".to_string(),
        description: "Register and link git commits.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["create", "link_to_task", "unlink_from_task", "link_to_plan", "unlink_from_plan", "get_task_commits", "get_plan_commits", "get_commit_files", "get_file_history"],
                    "description": "Operation to perform"
                },
                "sha": {"type": "string", "description": "Commit SHA (create/link_to_task/unlink_from_task/link_to_plan/unlink_from_plan/get_commit_files)"},
                "message": {"type": "string", "description": "Commit message (create)"},
                "author": {"type": "string", "description": "Author name (create)"},
                "files_changed": {"type": "array", "items": {"type": "string"}, "description": "Files changed (create)"},
                "project_id": {"type": "string", "description": "Project UUID for incremental sync (create)"},
                "task_id": {"type": "string", "description": "Task UUID (link_to_task/unlink_from_task/get_task_commits)"},
                "plan_id": {"type": "string", "description": "Plan UUID (link_to_plan/unlink_from_plan/get_plan_commits)"},
                "commit_sha": {"type": "string", "description": "Alias for sha (link_to_task/unlink_from_task/link_to_plan/unlink_from_plan)"},
                "file_path": {"type": "string", "description": "File path (get_file_history)"},
                "limit": {"type": "integer", "description": "Max results (get_file_history)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn note_tool() -> ToolDefinition {
    ToolDefinition {
        name: "note".to_string(),
        description: "Manage knowledge notes.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "search", "search_semantic", "confirm", "invalidate", "supersede", "link_to_entity", "unlink_from_entity", "get_context", "get_needing_review", "list_project", "get_propagated", "get_entity", "get_context_knowledge", "get_propagated_knowledge", "list_rfcs", "advance_rfc", "get_rfc_status", "epistemic_standing", "epistemic_journal", "epistemic_retract", "epistemic_restore", "epistemic_contradict", "epistemic_resolve", "epistemic_deduce"],
                    "description": "Operation to perform"
                },
                "claim_id": {"type": "string", "description": "Observation or deduction UUID (epistemic_standing/journal/retract/restore/contradict/resolve)"},
                "other_id": {"type": "string", "description": "The claim it contradicts (epistemic_contradict/resolve)"},
                "cause": {"type": "string", "description": "Why the claim is retracted, restored, contested or settled (required)"},
                "statement": {"type": "string", "description": "The conclusion (epistemic_deduce)"},
                "rule": {"type": "string", "description": "Name of the rule that draws it (epistemic_deduce)"},
                "rule_version": {"type": "integer", "description": "Version of the rule (epistemic_deduce, default 1)"},
                "premises": {"type": "array", "items": {"type": "string"}, "description": "UUIDs of the observations or deductions it rests on (epistemic_deduce, at least one)"},
                "note_id": {"type": "string", "description": "Note UUID"},
                "project_id": {"type": "string", "description": "Project UUID"},
                "note_type": {"type": "string", "description": "Type: guideline, gotcha, pattern, context, tip, observation, assertion, rfc"},
                "content": {"type": "string", "description": "Note content (create/update)"},
                "importance": {"type": "string", "description": "Importance: critical, high, medium, low"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags"},
                "status": {"type": "string", "description": "Status filter (list); where an RFC stands (list_rfcs): draft, proposed, under_review, accepted, planning, in_progress, implemented, rejected, superseded"},
                "query": {"type": "string", "description": "Search query (search/search_semantic)"},
                "old_note_id": {"type": "string", "description": "UUID of the note being superseded (supersede). The new note is created from note_type/content/importance/tags/... in the same call"},
                "reason": {"type": "string", "description": "Why the note is invalid (invalidate, required)"},
                "scope": {"type": "object", "description": "Note scope (create/supersede), e.g. {\"type\": \"file\", \"path\": \"src/x.rs\"}"},
                "anchors": {"type": "array", "items": {"type": "object"}, "description": "Anchors to code entities, each {entity_type, entity_id} (create/supersede)"},
                "assertion_rule": {"type": "object", "description": "Assertion rule for note_type=assertion (create/supersede)"},
                "run_id": {"type": "string", "description": "Protocol run UUID for PRODUCED_DURING (create/supersede)"},
                "sharing_consent": {"type": "string", "enum": ["not_set", "explicit_allow", "explicit_deny", "policy_auto"], "description": "Sharing consent persisted at creation (create/supersede); default not_set"},
                "entity_type": {"type": "string", "description": "Entity type (link_to_entity/unlink_from_entity/get_context/get_entity)"},
                "entity_id": {"type": "string", "description": "Entity identifier (link_to_entity/unlink_from_entity/get_context/get_entity)"},
                "source_project_id": {"type": "string", "description": "Project scope of the propagation (get_propagated, get_propagated_knowledge): project + global notes only. Must match the entity owning project when resolvable; cannot widen."},
                "force_cross_project": {"type": "boolean", "description": "Deprecated, ignored: cross-project propagation is not available through the API"},
                "limit": {"type": "integer", "description": "Max items"},
                "offset": {"type": "integer", "description": "Skip items"},
                "temperature": {"type": "number", "description": "Thermal noise 0.0-1.0 for stochastic exploration (search_semantic, default 0 = deterministic)"},
                "profile": {"type": "string", "description": "Optional profile name to override auto-detection for search_semantic (e.g., 'debug', 'explore', 'impact', 'plan', 'security', 'architect', 'onboarding', 'refactoring')"},
                "intent_mode": {"type": "string", "description": "Optional intent mode to force for search_semantic (debug/explore/impact/plan) — auto-detected from query if not provided"},
                "trigger": {"type": "string", "description": "What makes the RFC go one state further (advance_rfc): propose, submit_review, accept, start_planning, start_work, complete; else revise, replan, reject, supersede"},
                "search": {"type": "string", "description": "Text filter (list)"},
                "global_only": {"type": "boolean", "description": "Only notes without a project (list)"},
                "min_staleness": {"type": "number", "description": "Min staleness 0-1 filter (list)"},
                "max_staleness": {"type": "number", "description": "Max staleness 0-1 filter (list)"},
                "min_similarity": {"type": "number", "description": "Minimum cosine similarity threshold (0.0-1.0) for search_semantic"},
                "project_slug": {"type": "string", "description": "Project slug filter (search/search_semantic)"},
                "workspace_slug": {"type": "string", "description": "Workspace slug filter (search_semantic)"},
                "max_depth": {"type": "integer", "description": "Max graph traversal depth (get_context/get_context_knowledge/get_propagated/get_propagated_knowledge)"},
                "min_score": {"type": "number", "description": "Min relevance score (get_context/get_context_knowledge/get_propagated/get_propagated_knowledge)"},
                "relation_types": {"type": "string", "description": "Comma-separated relation types to follow (get_propagated/get_propagated_knowledge)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn workspace_tool() -> ToolDefinition {
    ToolDefinition {
        name: "workspace".to_string(),
        description: "Manage workspaces. `derive_topology` rebuilds the architecture from the projects' source trees (manifests, compose files, dev-server proxies) — it is idempotent and also runs after every sync.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "get_overview", "list_projects", "add_project", "remove_project", "get_topology", "derive_topology", "get_coupling_matrix"],
                    "description": "Operation to perform"
                },
                "slug": {"type": "string", "description": "Workspace slug (identifier)"},
                "new_slug": {"type": "string", "description": "New slug value (update)"},
                "name": {"type": "string", "description": "Workspace name (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "project_id": {"type": "string", "description": "Project UUID (add_project/remove_project)"},
                "metadata": {"type": "object", "description": "Free-form metadata (create/update)"},
                "search": {"type": "string", "description": "Search filter (list)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn workspace_milestone_tool() -> ToolDefinition {
    ToolDefinition {
        name: "workspace_milestone".to_string(),
        description: "Manage workspace milestones.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list_all", "list", "create", "get", "update", "delete", "add_task", "remove_task", "link_plan", "unlink_plan", "get_progress"],
                    "description": "Operation to perform"
                },
                "milestone_id": {"type": "string", "description": "Workspace milestone UUID"},
                "slug": {"type": "string", "description": "Workspace slug (list/create)"},
                "workspace_id": {"type": "string", "description": "Workspace UUID (list_all)"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags (create)"},
                "title": {"type": "string", "description": "Title (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "status": {"type": "string", "description": "Status (update/list filter)"},
                "target_date": {"type": "string", "description": "Target date ISO (create/update), empty for none (update)"},
                "task_id": {"type": "string", "description": "Task UUID (add_task/remove_task)"},
                "plan_id": {"type": "string", "description": "Plan UUID (link_plan/unlink_plan)"},
                "limit": {"type": "integer", "description": "Max items"},
                "offset": {"type": "integer", "description": "Skip items"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn resource_tool() -> ToolDefinition {
    ToolDefinition {
        name: "resource".to_string(),
        description: "Manage workspace resources (API contracts, schemas).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "link_to_project", "unlink_from_project"],
                    "description": "Operation to perform"
                },
                "id": {"type": "string", "description": "Resource UUID (get/update/delete/link_to_project/unlink_from_project)"},
                "slug": {"type": "string", "description": "Workspace slug (list/create)"},
                "name": {"type": "string", "description": "Resource name (create/update)"},
                "resource_type": {"type": "string", "enum": ["api_contract", "protobuf", "graphql_schema", "json_schema", "database_schema", "shared_types", "config", "documentation", "other"], "description": "Type (create). Unknown values are stored as other"},
                "file_path": {"type": "string", "description": "File path (create/update)"},
                "url": {"type": "string", "description": "URL (create/update)"},
                "format": {"type": "string", "description": "Format, e.g. openapi, protobuf (create)"},
                "version": {"type": "string", "description": "Version (create/update)"},
                "description": {"type": "string", "description": "Description (create/update)"},
                "metadata": {"type": "object", "description": "Free-form metadata (create)"},
                "project_id": {"type": "string", "description": "Project UUID (link_to_project/unlink_from_project)"},
                "relation": {"type": "string", "enum": ["implements", "uses"], "description": "How the project relates to the resource (link_to_project/unlink_from_project, required)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn component_tool() -> ToolDefinition {
    ToolDefinition {
        name: "component".to_string(),
        description: "Manage workspace components (services, modules). Dependencies use `id` (source) + `depends_on_id`/`dep_id` (target).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "add_dependency", "remove_dependency", "map_to_project", "unmap_from_project"],
                    "description": "Operation to perform"
                },
                "id": {"type": "string", "description": "Component UUID (get/update/delete/add_dependency/remove_dependency/map_to_project/unmap_from_project). For add_dependency/remove_dependency this is the component that depends on another"},
                "slug": {"type": "string", "description": "Workspace slug (list/create)"},
                "name": {"type": "string", "description": "Component name (create/update)"},
                "component_type": {
                    "type": "string",
                    "enum": ["service", "frontend", "worker", "database", "message_queue", "cache", "gateway", "external", "library", "cli", "other"],
                    "description": "Type (create/update). Mirrors ComponentType in neo4j/models.rs; an unknown value is rejected."
                },
                "description": {"type": "string", "description": "Description (create/update)"},
                "runtime": {"type": "string", "description": "Runtime (create/update)"},
                "config": {"type": "object", "description": "Config (create/update)"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags (create/update)"},
                "depends_on_id": {"type": "string", "description": "Target component UUID (add_dependency) — the source is `id`"},
                "dep_id": {"type": "string", "description": "Target component UUID (remove_dependency) — the source is `id`"},
                "protocol": {"type": "string", "description": "Wire protocol of the dependency (add_dependency), e.g. HTTP, Bolt, NATS. Rendered as the edge label."},
                "required": {"type": "boolean", "description": "Whether the dependency is required (add_dependency, default true). Optional ones render dashed."},
                "project_id": {"type": "string", "description": "Project UUID (map_to_project). A component is in one project: mapping it to another moves it"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn chat_tool() -> ToolDefinition {
    ToolDefinition {
        name: "chat".to_string(),
        description: "Manage chat sessions. Anchors are the typed context of a conversation (target_type + target_id, roles focus/mention/origin): who placed one is taken from your token, never from the call, and an agent may only add a mention (never focus nor origin, never remove a focus); add_anchor on a target already anchored with those roles changes nothing; pass the `version` of the last answer as if_match to refuse the change when somebody changed the anchors since (409 with the current set). list_anchored_sessions is the reverse read: the conversations anchored on one entity, paged by cursor (limit <= 100). team_message writes, live, to a member of YOUR team: your parent (the session that opened you) or your children; the sender is your session, never a name you choose. Use kind dispatch_request to ask your parent to open work you cannot (another project of the workspace): the parent decides with its own limits. A team message is information, never an authorization. team_status lists your parent and children and who is working. run_subagent launches a sub-agent of YOUR session in the background (routed by the conversation's Auto routing, possibly on another provider): it returns child_session_id, provider and model at once, and the report arrives later in your conversation as a <task-notification>. look_at_scene draws an iso-scene block as the person will first see it and gives you the picture: look at it before you answer with the block".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list_sessions", "get_session", "get_children", "delete_session", "close_session", "send_message", "list_messages", "add_discussed", "get_session_entities", "get_session_tree", "get_run_sessions", "associate_with", "dissociate_from", "team_message", "team_status", "list_anchors", "add_anchor", "update_anchor", "remove_anchor", "list_anchored_sessions", "usage", "interrupt", "run_subagent", "look_at_scene"],
                    "description": "Operation to perform"
                },
                "session_id": {"type": "string", "description": "Session UUID. For send_message: resume this existing session instead of creating a new one (omit to start a new conversation)"},
                "scene": {"type": "string", "description": "The JSON of the iso-scene block, as you would write it in your answer (look_at_scene, required)"},
                "around": {"type": "number", "description": "How far to go round it, in degrees (look_at_scene, default 0: from where the person sees it first)"},
                "over": {"type": "number", "description": "How far to go over it, in degrees (look_at_scene, default 0)"},
                "moment": {"type": "integer", "description": "Which one of its frames, from 0 (look_at_scene)"},
                "message": {"type": "string", "description": "Message to send (send_message)"},
                "cwd": {"type": "string", "description": "Working directory (send_message). Optional: omit it for a session that belongs to no project - the server then makes a neutral empty directory for it (execution_place: neutral) and, without project_slug, the session has no knowledge-graph context"},
                "project_slug": {"type": "string", "description": "Project filter (list_sessions/send_message)"},
                "plan_id": {"type": "string", "description": "Plan UUID filter (list_sessions) — returns sessions linked to this plan"},
                "task_id": {"type": "string", "description": "Task UUID filter (list_sessions) — returns sessions linked to this task"},
                "model": {"type": "string", "description": "Model (send_message)"},
                "permission_mode": {"type": "string", "description": "Permission mode (send_message)"},
                "workspace_slug": {"type": "string", "description": "Workspace slug (send_message)"},
                "add_dirs": {"type": "array", "items": {"type": "string"}, "description": "Additional directories (send_message)"},
                "include_detached": {"type": "boolean", "description": "Include detached sessions spawned by the runner or sub-agents (list_sessions, default false)"},
                "entities": {"type": "array", "items": {"type": "object"}, "description": "Entities to mark as discussed (add_discussed): [{entity_type, entity_id}]"},
                "entity_type": {"type": "string", "description": "Entity type (associate_with/dissociate_from): 'Plan' or 'Task'"},
                "entity_id": {"type": "string", "description": "Entity UUID (associate_with/dissociate_from): plan or task UUID"},
                "source": {"type": "string", "description": "Link source (associate_with): 'manual', 'auto', etc. Default: 'manual'"},
                "run_id": {"type": "string", "description": "PlanRun UUID (get_run_sessions)"},
                "scope": {"type": "string", "description": "Interrupt scope (interrupt): 'turn' (ends the turn only, background subprocesses stay alive) or 'turn_and_tools' (default; also stops every descendant CLI tool)"},
                "cascade": {"type": "boolean", "description": "Also stop every descendant session (interrupt, delegation cascade)"},
                "prompt": {"type": "string", "description": "The sub-agent's task, in full: it sees nothing else (run_subagent)"},
                "description": {"type": "string", "description": "Short description of the sub-agent's task, 3-5 words (run_subagent)"},
                "subagent_type": {"type": "string", "description": "Kind of agent asked for, passed through (run_subagent)"},
                "project_id": {"type": "string", "description": "Project UUID (get_session_entities — scoping filter)"},
                "limit": {"type": "integer", "description": "Max items"},
                "text": {"type": "string", "description": "The message (team_message)"},
                "to": {"type": "string", "description": "team_message target: parent, children, all, or a member session id / title prefix. Absent: your children if you have some, else your parent"},
                "kind": {"type": "string", "enum": ["message", "dispatch_request"], "description": "team_message: message (default) or dispatch_request (always to your parent; with project_slug and task_id)"},
                "target_type": {"type": "string", "enum": ["file", "function", "component", "feature", "release", "plan", "task", "note", "decision", "project", "workspace"], "description": "Anchor target type (add_anchor, list_anchored_sessions)"},
                "target_id": {"type": "string", "description": "Anchor target id (add_anchor, list_anchored_sessions): a UUID, a file path, or `<file_path>::<name>` for a function (never a line number)"},
                "roles": {"type": "array", "items": {"type": "string", "enum": ["focus", "mention", "origin"]}, "description": "Roles of the new anchor (add_anchor). Default [\"mention\"]; an agent may only give mention"},
                "snapshot_name": {"type": "string", "description": "Display name of the target when anchored (add_anchor)"},
                "snapshot_path": {"type": "string", "description": "Path of the target when anchored (add_anchor)"},
                "snapshot_type": {"type": "string", "description": "Type label of the target when anchored (add_anchor)"},
                "rev": {"type": "string", "description": "Revision or sha of the target when anchored (add_anchor)"},
                "anchor_id": {"type": "string", "description": "Anchor UUID (update_anchor, remove_anchor)"},
                "operation": {"type": "string", "enum": ["promote", "demote"], "description": "update_anchor: give (promote) or take away (demote) one role"},
                "role": {"type": "string", "enum": ["focus", "mention"], "description": "The role (update_anchor)"},
                "version": {"type": "integer", "description": "Version of the anchor you read (update_anchor, remove_anchor). Default: its current version"},
                "if_match": {"type": "integer", "description": "Version of the anchor SET you read (the `version` of list_anchors or of the last change): the change is refused (409, current set returned) if the set changed since (add_anchor, update_anchor, remove_anchor)"},
                "state": {"type": "string", "enum": ["live", "moved", "archived", "dangling", "unknown"], "description": "Only anchors in this state (list_anchored_sessions)"},
                "cursor": {"type": "string", "description": "next_cursor of the previous page (list_anchored_sessions)"},
                "offset": {"type": "integer", "description": "Skip items"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn feature_graph_tool() -> ToolDefinition {
    ToolDefinition {
        name: "feature_graph".to_string(),
        description: "Manage feature graphs.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["create", "get", "list", "add_entity", "remove_entity", "auto_build", "delete", "get_statistics", "compare", "find_overlapping"],
                    "description": "Operation to perform"
                },
                "id": {"type": "string", "description": "Feature graph UUID (get/delete/get_statistics/find_overlapping)"},
                "feature_graph_id": {"type": "string", "description": "Feature graph UUID (add_entity/remove_entity)"},
                "project_id": {"type": "string", "description": "Project UUID (create/list/auto_build)"},
                "name": {"type": "string", "description": "Name (create/auto_build)"},
                "description": {"type": "string", "description": "Description (create/auto_build)"},
                "entity_type": {"type": "string", "description": "Entity type (add_entity/remove_entity)"},
                "entity_id": {"type": "string", "description": "Entity identifier (add_entity/remove_entity)"},
                "role": {"type": "string", "description": "Entity role (add_entity)"},
                "entry_function": {"type": "string", "description": "Entry function (auto_build)"},
                "depth": {"type": "integer", "description": "Traversal depth (auto_build)"},
                "include_relations": {"type": "array", "items": {"type": "string"}, "description": "Relation types to include (auto_build)"},
                "filter_community": {"type": "boolean", "description": "Filter by community (auto_build)"},
                "id_a": {"type": "string", "description": "First feature graph UUID (compare)"},
                "id_b": {"type": "string", "description": "Second feature graph UUID (compare)"},
                "min_overlap": {"type": "number", "description": "Minimum overlap ratio 0-1 (find_overlapping, default 0.1)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn code_tool() -> ToolDefinition {
    ToolDefinition {
        name: "code".to_string(),
        description: "Explore and analyze code.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["search", "search_project", "search_workspace", "get_file_symbols", "find_references", "get_file_dependencies", "get_call_graph", "analyze_impact", "get_architecture", "find_similar", "find_trait_implementations", "find_type_traits", "get_impl_blocks", "get_communities", "get_health", "get_node_importance", "plan_implementation", "get_co_change_graph", "get_file_co_changers", "detect_processes", "get_class_hierarchy", "find_subclasses", "find_interface_implementors", "list_processes", "get_process", "get_entry_points", "enrich_communities", "get_hotspots", "get_knowledge_gaps", "get_risk_assessment", "get_homeostasis", "get_structural_drift", "get_learning_health", "get_structural_profile", "find_structural_twins", "cluster_dna", "find_cross_project_twins", "predict_missing_links", "check_link_plausibility", "stress_test_node", "stress_test_edge", "stress_test_cascade", "find_bridges", "get_context_card", "refresh_context_cards", "get_fingerprint", "find_isomorphic", "suggest_structural_templates", "get_bridge", "check_topology", "list_topology_rules", "create_topology_rule", "delete_topology_rule", "check_file_topology"],
                    "description": "Operation to perform"
                },
                "query": {"type": "string", "description": "Search query (search/search_project/search_workspace)"},
                "workspace_slug": {"type": "string", "description": "Workspace slug (search_workspace/get_architecture/find_cross_project_twins)"},
                "project_slug": {"type": "string", "description": "Project slug: the answer is about this project alone, and a relative path is from its directory (search/search_project/get_file_symbols/get_file_dependencies/find_references/get_call_graph/find_similar/find_trait_implementations/find_type_traits/get_impl_blocks/get_class_hierarchy/find_subclasses/find_interface_implementors/analyze_impact/get_communities/get_health/get_node_importance/plan_implementation/get_architecture/get_context_card/get_fingerprint/find_isomorphic/get_structural_profile/find_structural_twins/cluster_dna/find_bridges/predict_missing_links/stress_test_node/stress_test_edge/stress_test_cascade/refresh_context_cards/get_bridge/check_topology/list_topology_rules/create_topology_rule/check_file_topology/check_link_plausibility/suggest_structural_templates)"},
                "file_path": {"type": "string", "description": "File path, from the root, or from the directory of project_slug (get_file_symbols/get_file_dependencies/get_context_card/get_fingerprint/get_structural_profile/find_structural_twins/find_cross_project_twins/check_file_topology)"},
                "symbol": {"type": "string", "description": "Symbol name (find_references)"},
                "function": {"type": "string", "description": "Function name (get_call_graph)"},
                "depth": {"type": "integer", "description": "How many calls away to go (get_call_graph, default 2, max 5)"},
                "direction": {"type": "string", "description": "callers, callees or both (get_call_graph, default both)"},
                "snippet": {"type": "string", "description": "Code snippet to find similar code for (find_similar, required)"},
                "trait_name": {"type": "string", "description": "Trait name (find_trait_implementations)"},
                "type_name": {"type": "string", "description": "Type name (find_type_traits/get_impl_blocks/get_class_hierarchy)"},
                "class_name": {"type": "string", "description": "Class name (find_subclasses)"},
                "interface_name": {"type": "string", "description": "Interface name (find_interface_implementors)"},
                "process_id": {"type": "string", "description": "Process ID (get_process)"},
                "max_depth": {"type": "integer", "description": "Max traversal depth (get_class_hierarchy, default 10)"},
                "node_path": {"type": "string", "description": "Path of a file, from the root or from the directory of project_slug, or name of a function (get_node_importance)"},
                "node_type": {"type": "string", "description": "file (default) or function (get_node_importance)"},
                "description": {"type": "string", "description": "What the change is, or what the rule is for (plan_implementation/create_topology_rule, required)"},
                "entry_points": {"type": "array", "items": {"type": "string"}, "description": "Entry points (plan_implementation)"},
                "scope": {"type": "string", "description": "Scope: file, module, project (plan_implementation)"},
                "auto_create_plan": {"type": "boolean", "description": "Auto-create plan (plan_implementation)"},
                "path_prefix": {"type": "string", "description": "Only files under this directory, from the root or from that of the project (search/search_project/search_workspace)"},
                "min_size": {"type": "integer", "description": "Min files in a community (get_communities, default 2)"},
                "top_n": {"type": "integer", "description": "Max twins to return (find_structural_twins/find_cross_project_twins, default 10), max links (predict_missing_links, default 20)"},
                "n_clusters": {"type": "integer", "description": "Number of clusters for K-means (cluster_dna, default 5)"},
                "source_project_slug": {"type": "string", "description": "Source project slug (find_cross_project_twins)"},
                "min_plausibility": {"type": "number", "description": "Minimum plausibility score (0-1) for predicted links"},
                "source": {"type": "string", "description": "Path of a file, from the root or from the directory of project_slug (check_link_plausibility/get_bridge)"},
                "target": {"type": "string", "description": "Target for impact analysis (analyze_impact: a file absent from the graph is a 404, not an empty result); target node path (check_link_plausibility/get_bridge)"},
                "target_id": {"type": "string", "description": "Path of the file that goes, from the root or from the directory of project_slug (stress_test_node/stress_test_cascade)"},
                "from_id": {"type": "string", "description": "Path of a file at one end of the import that goes (stress_test_edge)"},
                "to_id": {"type": "string", "description": "Path of the file at the other end (stress_test_edge)"},
                "max_iterations": {"type": "integer", "description": "Max cascade iterations (stress_test_cascade, default 10)"},
                "max_hops": {"type": "integer", "description": "Max hops for bridge subgraph (get_bridge, default 4)"},
                "top_bottlenecks": {"type": "integer", "description": "Number of top bottleneck nodes to return (get_bridge, default 5)"},
                "rule_id": {"type": "string", "description": "Topology rule UUID (delete_topology_rule)"},
                "rule_type": {"type": "string", "description": "Topology rule type (create_topology_rule): must_not_import, must_not_call, max_distance, max_fan_out, no_circular"},
                "source_pattern": {"type": "string", "description": "Files that the rule is about: a glob from the directory of the project, e.g. src/store/** (create_topology_rule, required)"},
                "target_pattern": {"type": "string", "description": "Files that they must not import or call, or must be far from: a glob, all files when absent (create_topology_rule)"},
                "threshold": {"type": "integer", "description": "Most imports of a file for max_fan_out (default 20), least distance for max_distance (default 2) (create_topology_rule)"},
                "severity": {"type": "string", "description": "Rule severity (create_topology_rule): error (default), warning"},
                "new_imports": {"type": "array", "items": {"type": "string"}, "description": "New import paths to check against topology rules (check_file_topology)"},
                "limit": {"type": "integer", "description": "Max results (search/search_project/search_workspace/find_references/find_similar; get_hotspots/get_knowledge_gaps/get_risk_assessment, default 20; get_entry_points, default 50)"},
                "language": {"type": "string", "description": "Language filter (search/search_project/search_workspace)"},
                "multi": {"type": "boolean", "description": "Multi-signal impact analysis (analyze_impact, default false)"},
                "profile": {"type": "string", "description": "Analysis profile name (analyze_impact)"},
                "target_type": {"type": "string", "description": "Target kind, e.g. file, function (analyze_impact)"},
                "path": {"type": "string", "description": "Node path (get_context_card/get_fingerprint); file_path or node_path are accepted as fallbacks"},
                "god_function_threshold": {"type": "integer", "description": "How many functions must call one to flag it as a god function (get_health, default 10)"},
                "min_count": {"type": "integer", "description": "Min co-change count (get_co_change_graph/get_file_co_changers)"},
                "min_group_size": {"type": "integer", "description": "Min files that have the same surroundings (find_isomorphic, default 2)"},
                "min_occurrences": {"type": "integer", "description": "Min files that have the same shape (suggest_structural_templates, default 3)"},
                "warning_threshold": {"type": "number", "description": "Drift warning threshold (get_structural_drift)"},
                "critical_threshold": {"type": "number", "description": "Drift critical threshold (get_structural_drift)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn episode_tool() -> ToolDefinition {
    ToolDefinition {
        name: "episode".to_string(),
        description: "Manage episodic memory.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["collect", "list", "anonymize", "export_artifact"],
                    "description": "Operation to perform"
                },
                "run_id": {"type": "string", "description": "ProtocolRun UUID to collect episode from (collect: one of run_id/session_id, needs project_id; anonymize)"},
                "session_id": {"type": "string", "description": "Chat session UUID to collect its episode from, as it stands now (collect: one of run_id/session_id; the session names its project)"},
                "project_id": {"type": "string", "description": "Project UUID (collect with run_id/list/anonymize/export_artifact)"},
                "limit": {"type": "integer", "description": "Max episodes to return (list, default 20)"},
                "source": {"type": "string", "enum": ["run", "session", "all"], "description": "Which episodes to list: from protocol runs (default), from closed chat sessions, or both (list)"},
                "max_episodes": {"type": "integer", "description": "Max episodes in artifact (export_artifact, default 50)"},
                "include_structure": {"type": "boolean", "description": "Include structural edges in artifact (export_artifact, default true)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn reasoning_tool() -> ToolDefinition {
    ToolDefinition {
        name: "reasoning".to_string(),
        description: "Build reasoning trees from the knowledge graph.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["reason", "reason_feedback"],
                    "description": "Operation to perform"
                },
                "request": {"type": "string", "description": "Natural language query to reason about (reason)"},
                "project_id": {"type": "string", "description": "Optional project UUID scope (reason)"},
                "depth": {"type": "integer", "description": "Max tree depth 1-6 (reason, default 4)"},
                "include_actions": {"type": "boolean", "description": "Generate MCP actions for leaf nodes (reason, default true)"},
                "max_nodes": {"type": "integer", "description": "Max activated nodes (reason, default 50)"},
                "tree_id": {"type": "string", "description": "ReasoningTree UUID (reason_feedback)"},
                "followed_nodes": {"type": "array", "items": {"type": "string"}, "description": "Node UUIDs that were followed/useful (reason_feedback)"},
                "outcome": {"type": "string", "enum": ["success", "partial", "failure"], "description": "Outcome of following the reasoning path (reason_feedback, default success)"},
                "run_id": {"type": "string", "description": "Optional ProtocolRun UUID to link the persisted tree to (reason_feedback, on success)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn analysis_profile_tool() -> ToolDefinition {
    ToolDefinition {
        name: "analysis_profile".to_string(),
        description: "Manage analysis profiles (edge/fusion weight presets).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "delete"],
                    "description": "Operation to perform"
                },
                "id": {"type": "string", "description": "Profile UUID (get/delete)"},
                "name": {"type": "string", "description": "Profile name (create)"},
                "description": {"type": "string", "description": "Profile description (create)"},
                "project_id": {"type": "string", "description": "Project UUID (list: filter; create: scopes the profile to a project, omit for a global profile)"},
                "edge_weights": {"type": "object", "description": "Edge type weights (create): {\"IMPORTS\": 0.7, \"CALLS\": 0.5, \"EXTENDS\": 0.9, ...}"},
                "fusion_weights": {"type": "object", "description": "Fusion signal weights (create): {\"structural\": 0.3, \"co_change\": 0.25, \"knowledge\": 0.15, \"pagerank\": 0.15, \"bridge\": 0.15}"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn admin_tool() -> ToolDefinition {
    ToolDefinition {
        name: "admin".to_string(),
        description: "Admin operations.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["sync_directory", "start_watch", "stop_watch", "watch_status", "meilisearch_stats", "delete_meilisearch_orphans", "cleanup_cross_project_calls", "cleanup_builtin_calls", "migrate_calls_confidence", "cleanup_sync_data", "update_staleness_scores", "update_energy_scores", "search_neurons", "reinforce_neurons", "decay_synapses", "backfill_synapses", "reindex_decisions", "backfill_decision_embeddings", "backfill_note_embeddings", "backfill_note_embeddings_status", "backfill_touches", "backfill_discussed", "update_fabric_scores", "bootstrap_knowledge_fabric", "reinforce_isomorphic", "detect_skills", "detect_skill_fission", "detect_skill_fusion", "maintain_skills", "auto_anchor_notes", "reconstruct_knowledge", "heal_scars", "consolidate_memory", "purge_auto_observed", "archive_inactive_synapses", "detect_stagnation", "deep_maintenance", "seed_prompt_fragments", "audit_gaps", "persist_health_report", "learning_metrics", "get_learning_stats", "analyze_runner_feedback", "install_hooks"],
                    "description": "Operation to perform"
                },
                "path": {"type": "string", "description": "Absolute directory path (sync_directory/start_watch). With project_id: the directory of the project or one inside it, and start_watch can do without"},
                "dry_run": {"type": "boolean", "description": "Report only, write nothing (purge_auto_observed/archive_inactive_synapses, default true)"},
                "project_id": {"type": "string", "description": "Project UUID (sync_directory/start_watch/update_staleness_scores/update_energy_scores/update_fabric_scores/bootstrap_knowledge_fabric/detect_skills/audit_gaps/persist_health_report/detect_stagnation/deep_maintenance/learning_metrics/seed_prompt_fragments/analyze_runner_feedback/purge_auto_observed/archive_inactive_synapses — archive_inactive_synapses requires it when dry_run=false)"},
                "query": {"type": "string", "description": "Search query (search_neurons)"},
                "note_ids": {"type": "array", "items": {"type": "string"}, "description": "Note UUIDs to co-activate (reinforce_neurons, min 2)"},
                "energy_boost": {"type": "number", "description": "Energy boost amount 0-1 (reinforce_neurons, default 0.2)"},
                "synapse_boost": {"type": "number", "description": "Synapse weight boost 0-1 (reinforce_neurons, default 0.05)"},
                "decay_amount": {"type": "number", "description": "Amount to subtract from each synapse weight (decay_synapses, default 0.01)"},
                "prune_threshold": {"type": "number", "description": "Prune synapses below this weight (decay_synapses, default 0.1)"},
                "max_results": {"type": "integer", "description": "Max neurons returned (search_neurons)"},
                "max_hops": {"type": "integer", "description": "Max spreading-activation hops (search_neurons)"},
                "min_score": {"type": "number", "description": "Min activation score (search_neurons)"},
                "project_slug": {"type": "string", "description": "Project slug (search_neurons; backfill_touches, required)"},
                "slug": {"type": "string", "description": "Alias of project_slug (backfill_touches)"},
                "batch_size": {"type": "integer", "description": "Batch size (backfill_note_embeddings/backfill_synapses)"},
                "min_similarity": {"type": "number", "description": "Min cosine similarity to create a synapse (backfill_synapses)"},
                "max_neighbors": {"type": "integer", "description": "Max synapses per note (backfill_synapses)"},
                "half_life": {"type": "number", "description": "Energy half-life in days (update_energy_scores, default 90)"},
                "level": {"type": "string", "enum": ["hourly", "daily", "weekly", "full"], "description": "Maintenance level (maintain_skills, default: daily)"},
                "force": {"type": "boolean", "description": "Force re-detection from scratch, deleting all existing skills first (detect_skills, default: false)"},
                "node_id": {"type": "string", "description": "Note or Decision UUID (heal_scars)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn skill_tool() -> ToolDefinition {
    ToolDefinition {
        name: "skill".to_string(),
        description: "Manage neural skills (emergent knowledge clusters).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "search", "create", "get", "update", "delete", "get_members", "add_member", "remove_member", "activate", "export", "import", "get_health", "split", "merge"],
                    "description": "Operation to perform"
                },
                "skill_id": {"type": "string", "description": "Skill UUID (get/update/delete/get_members/add_member/remove_member/activate/export)"},
                "project_id": {"type": "string", "description": "Project UUID (create/import; list: optional — omit it to list the transverse library, which is visible from every project)"},
                "name": {"type": "string", "description": "Skill name (create/update)"},
                "description": {"type": "string", "description": "Skill description (create/update)"},
                "status": {"type": "string", "description": "Status (update): emerging, active, dormant, archived, imported"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags (create/update)"},
                "trigger_patterns": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Trigger patterns (create/update): [{\"pattern_type\": \"regex\"|\"file_glob\"|\"semantic\", \"pattern_value\": \"...\", \"confidence_threshold\": 0.7}]"
                },
                "context_template": {"type": "string", "description": "Context template (create/update)"},
                "energy": {"type": "number", "description": "Energy 0-1 (update)"},
                "cohesion": {"type": "number", "description": "Cohesion 0-1 (update)"},
                "entity_type": {"type": "string", "description": "Member entity type: 'note' or 'decision' (add_member/remove_member)"},
                "entity_id": {"type": "string", "description": "Member entity UUID (add_member/remove_member)"},
                "query": {"type": "string", "description": "Activation query (activate)"},
                "package": {"type": "object", "description": "SkillPackage JSON to import (import)"},
                "conflict_strategy": {"type": "string", "description": "Conflict strategy (import): skip, merge, replace. Default: skip"},
                "skill_ids": {"type": "array", "items": {"type": "string"}, "description": "Skill UUIDs to merge, at least 2 (merge, required)"},
                "sub_clusters": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}, "description": "Note UUID groups, one per new skill (split). Omit to re-run detection"},
                "source_project_name": {"type": "string", "description": "Source project name for export metadata (export)"},
                "limit": {"type": "integer", "description": "Max items (list)"},
                "offset": {"type": "integer", "description": "Skip items (list)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn protocol_tool() -> ToolDefinition {
    ToolDefinition {
        name: "protocol".to_string(),
        description: "Manage protocols (Pattern Federation FSMs).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete", "add_state", "delete_state", "list_states", "add_transition", "delete_transition", "list_transitions", "link_to_skill", "unlink_from_skill", "start_run", "get_run", "list_runs", "transition", "cancel_run", "fail_run", "report_progress", "delete_run", "route", "compose", "simulate", "get_run_tree", "get_run_children", "validate_all"],
                    "description": "Operation to perform"
                },
                "protocol_id": {"type": "string", "description": "Protocol UUID (get/update/delete/add_state/delete_state/list_states/add_transition/delete_transition/list_transitions/link_to_skill/unlink_from_skill/start_run/list_runs)"},
                "project_id": {"type": "string", "description": "Project UUID (list/create)"},
                "name": {"type": "string", "description": "Protocol or state name (create/update/add_state)"},
                "description": {"type": "string", "description": "Description (create/update/add_state)"},
                "protocol_category": {"type": "string", "description": "Category (create/update): system, business. Default: business"},
                "trigger_mode": {"type": "string", "description": "How runs start (create/update): manual, event, scheduled, auto"},
                "trigger_config": {"type": "object", "description": "Trigger configuration: events, schedule, conditions (create/update)"},
                "skill_id": {"type": "string", "description": "Skill UUID (create/link_to_skill/unlink_from_skill)"},
                "category": {"type": "string", "description": "Category filter (list): system, business"},
                "state_id": {"type": "string", "description": "State UUID (delete_state)"},
                "state_type": {"type": "string", "description": "State type (add_state): start, intermediate, terminal. Default: intermediate"},
                "action_name": {"type": "string", "description": "Action to execute when entering state (add_state)"},
                "prompt_fragment": {"type": "string", "description": "Contextual prompt fragment injected when agent is in this state (add_state/compose states[])"},
                "available_tools": {"type": "array", "items": {"type": "string"}, "description": "Whitelist of MCP tools allowed in this state (add_state/compose states[])"},
                "forbidden_actions": {"type": "array", "items": {"type": "string"}, "description": "Actions explicitly forbidden in this state (add_state/compose states[])"},
                "transition_id": {"type": "string", "description": "Transition UUID (delete_transition)"},
                "from_state": {"type": "string", "description": "Source state UUID (add_transition)"},
                "to_state": {"type": "string", "description": "Target state UUID (add_transition)"},
                "trigger": {"type": "string", "description": "Transition trigger (add_transition/transition)"},
                "guard": {"type": "string", "description": "Descriptive LABEL of the condition (add_transition). Never evaluated; use guard_expr to guard a transition"},
                "guard_expr": {"type": "object", "description": "TYPED guard evaluated by the harness before the transition fires (add_transition; also accepted in compose transitions[]). {\"kind\": \"state_visited\"|\"visits_at_most\"|\"task_status_is\"|\"steps_all_done\"|\"children_all_completed\"|\"all\"|\"any\"|\"not\", ...}. state_visited {state}; visits_at_most {state, max}; task_status_is {status}; all/any {guards:[...]}; not {guard:{...}}. A false guard refuses the transition with the reason"},
                "run_id": {"type": "string", "description": "Protocol run UUID (get_run/transition/cancel_run/fail_run/report_progress/delete_run)"},
                "state_name": {"type": "string", "description": "Current state name (report_progress)"},
                "sub_action": {"type": "string", "description": "Current sub-action being executed (report_progress)"},
                "processed": {"type": "integer", "description": "Number of sub-actions completed (report_progress)"},
                "total": {"type": "integer", "description": "Total number of sub-actions (report_progress)"},
                "elapsed_ms": {"type": "integer", "description": "Milliseconds elapsed since state entry (report_progress)"},
                "plan_id": {"type": "string", "description": "Plan UUID (start_run — optional context)"},
                "task_id": {"type": "string", "description": "Task UUID (start_run — optional context)"},
                "parent_run_id": {"type": "string", "description": "Parent run UUID for hierarchical execution (start_run — creates CHILD_OF relation, depth = parent.depth + 1)"},
                "error": {"type": "string", "description": "Error message (fail_run)"},
                "status": {"type": "string", "description": "Status filter (list_runs): running, completed, failed, cancelled"},
                "states": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Inline states to create with the protocol (create/compose): [{\"name\": \"...\", \"state_type\": \"start|intermediate|terminal\", \"description\": \"...\", \"action\": \"...\"}]"
                },
                "transitions": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Inline transitions to create with the protocol (create/compose), between the states above, by their names: [{\"from_state\": \"begin\", \"to_state\": \"end\", \"trigger\": \"...\", \"guard\": \"...\"}]"
                },
                "limit": {"type": "integer", "description": "Max items (list/list_runs)"},
                "offset": {"type": "integer", "description": "Skip items (list/list_runs)"},
                "phase": {"type": "string", "description": "Workflow phase for routing (route): warmup, planning, execution, review, closure"},
                "domain": {"type": "number", "description": "Domain relevance 0.0-1.0 (route)"},
                "resource": {"type": "number", "description": "Resource availability 0.0-1.0 (route)"},
                "structure": {"type": "number", "description": "Structural complexity 0.0-1.0 (route)"},
                "lifecycle": {"type": "number", "description": "Project lifecycle position 0.0-1.0 (route)"},
                "notes": {"type": "array", "items": {"type": "object"}, "description": "Notes to bind to states (compose): [{\"note_id\": \"...\", \"state_name\": \"...\"}]"},
                "relevance_vector": {"type": "object", "description": "Relevance vector for context routing (compose): {\"phase\": 0.5, \"structure\": 0.5, \"domain\": 0.5, \"resource\": 0.5, \"lifecycle\": 0.5}"},
                "triggers": {"type": "array", "items": {"type": "object"}, "description": "Trigger patterns for auto-created skill (compose): [{\"pattern_type\": \"regex|file_glob|semantic\", \"pattern_value\": \"...\", \"confidence_threshold\": 0.7}]"},
                "context": {"type": "object", "description": "Context vector for simulation (simulate): {\"phase\": 0.5, \"structure\": 0.5, \"domain\": 0.5, \"resource\": 0.5, \"lifecycle\": 0.5}"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn persona_tool() -> ToolDefinition {
    ToolDefinition {
        name: "persona".to_string(),
        description: "Manage living personas (adaptive knowledge agents).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["create", "get", "list", "update", "delete", "add_skill", "remove_skill", "add_protocol", "remove_protocol", "add_file", "remove_file", "add_function", "remove_function", "add_note", "remove_note", "add_decision", "remove_decision", "scope_to_feature_graph", "unscope_feature_graph", "add_extends", "remove_extends", "get_subgraph", "find_for_file", "list_global", "export", "import", "activate", "auto_build", "maintain", "detect"],
                    "description": "Operation to perform"
                },
                "persona_id": {"type": "string", "description": "Persona UUID (get/update/delete/add_*/remove_*/get_subgraph/export/activate)"},
                "project_id": {"type": "string", "description": "Project UUID (create/list/import/auto_build)"},
                "name": {"type": "string", "description": "Persona name (create/update/auto_build)"},
                "description": {"type": "string", "description": "Persona description (create/update/auto_build)"},
                "status": {"type": "string", "description": "Status (update): active, dormant, emerging, archived"},
                "complexity_default": {"type": "string", "description": "Default complexity (create/update): simple, complex, creative"},
                "timeout_secs": {"type": "integer", "description": "Execution timeout in seconds (create/update)"},
                "max_cost_usd": {"type": "number", "description": "Max cost in USD (create/update)"},
                "model_preference": {"type": "string", "description": "Preferred model (create/update): opus, sonnet, haiku"},
                "system_prompt_override": {"type": "string", "description": "Custom system prompt override (create/update)"},
                "energy": {"type": "number", "description": "Energy 0-1 (update)"},
                "cohesion": {"type": "number", "description": "Cohesion 0-1 (update)"},
                "origin": {"type": "string", "description": "Origin (create): manual, auto_build, imported. Default: manual"},
                "skill_id": {"type": "string", "description": "Skill UUID (add_skill/remove_skill)"},
                "protocol_id": {"type": "string", "description": "Protocol UUID (add_protocol/remove_protocol)"},
                "feature_graph_id": {"type": "string", "description": "FeatureGraph UUID (scope_to_feature_graph/unscope_feature_graph)"},
                "file_path": {"type": "string", "description": "File path (add_file/remove_file/find_for_file)"},
                "function_name": {"type": "string", "description": "Function name (add_function/remove_function)"},
                "note_id": {"type": "string", "description": "Note UUID (add_note/remove_note)"},
                "decision_id": {"type": "string", "description": "Decision UUID (add_decision/remove_decision)"},
                "parent_persona_id": {"type": "string", "description": "Parent persona UUID (add_extends/remove_extends)"},
                "weight": {"type": "number", "description": "Relation weight 0-1 (add_file/add_function/add_note/add_decision). Default: 1.0"},
                "limit": {"type": "integer", "description": "Max items (list/list_global)"},
                "offset": {"type": "integer", "description": "Skip items (list/list_global)"},
                "source_project_name": {"type": "string", "description": "Source project name for export metadata (export)"},
                "package": {"type": "object", "description": "PersonaPackage JSON to import (import)"},
                "conflict_strategy": {"type": "string", "description": "Conflict strategy (import): skip, merge, replace. Default: skip"},
                "file_pattern": {"type": "string", "description": "Glob pattern to discover files (auto_build). E.g. 'src/neo4j/**'"},
                "entry_function": {"type": "string", "description": "Entry function to explore call graph from (auto_build)"},
                "depth": {"type": "integer", "description": "Exploration depth from entry point (auto_build). Default: 3"},
                "community_id": {"type": "integer", "description": "Files that the code analysis put together, by the community_id that detect proposes (auto_build)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

// ============================================================================
// Sharing (Privacy MVP)
// ============================================================================

fn sharing_tool() -> ToolDefinition {
    ToolDefinition {
        name: "sharing".to_string(),
        description: "Manage sharing policies and consent for P2P knowledge federation: what a project lets go, what is said of each note, what was taken back. A note that is denied leaves in no exported skill."
            .to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "description": "The operation to perform",
                    "enum": ["status", "enable", "disable", "set_policy", "get_policy", "set_consent", "history", "preview", "suggest", "retract", "list_tombstones", "last_report"]
                },
                "project_slug": {
                    "type": "string",
                    "description": "Project slug (required for status/enable/disable/set_policy/get_policy/history/preview/suggest/retract/list_tombstones/last_report)"
                },
                "note_id": {
                    "type": "string",
                    "description": "Note UUID (required for set_consent; retract: note to retract, or give content_hash)"
                },
                "consent": {
                    "type": "string",
                    "description": "Consent value for set_consent: explicit_allow, explicit_deny, not_set",
                    "enum": ["explicit_allow", "explicit_deny", "not_set"]
                },
                "mode": {
                    "type": "string",
                    "description": "Sharing mode for set_policy: manual, suggest, auto",
                    "enum": ["manual", "suggest", "auto"]
                },
                "type_overrides": {
                    "type": "object",
                    "description": "Per note-type overrides for set_policy, which replace those that were there. Keys are note types (guideline, gotcha, pattern, context, tip, observation, assertion, rfc), values are: auto, never, review"
                },
                "min_shareability_score": {
                    "type": "number",
                    "description": "Minimum shareability score (0.0-1.0) for auto mode"
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results for history (default 50, max 200), preview and suggest (default: all)"
                },
                "content_hash": {
                    "type": "string",
                    "description": "Content hash of the shared note to retract (retract, alternative to note_id)"
                },
                "reason": {
                    "type": "string",
                    "description": "Why the note is retracted, stored on the tombstone (retract)"
                },
                "offset": {
                    "type": "integer",
                    "description": "Offset for history, preview and suggest"
                }
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn neural_routing_tool() -> ToolDefinition {
    ToolDefinition {
        name: "neural_routing".to_string(),
        description: "Manage neural route learning (trajectory-based reasoning).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "description": "The operation to perform",
                    "enum": ["status", "get_config", "enable", "disable", "set_mode", "update_config"]
                },
                "mode": {
                    "type": "string",
                    "description": "Routing mode for set_mode: nn (Nearest Neighbor only) or full (Policy Net + NN fallback)",
                    "enum": ["nn", "full"]
                },
                "enabled": {
                    "type": "boolean",
                    "description": "Enable/disable neural routing (for update_config)"
                },
                "inference_timeout_ms": {
                    "type": "integer",
                    "description": "Inference timeout in milliseconds (for update_config)"
                },
                "nn_fallback": {
                    "type": "boolean",
                    "description": "Enable NN fallback when policy net times out (for update_config)"
                },
                "collection_enabled": {
                    "type": "boolean",
                    "description": "Enable trajectory collection (for update_config)"
                },
                "collection_buffer_size": {
                    "type": "integer",
                    "description": "Trajectory collection buffer size (for update_config)"
                },
                "nn_top_k": {
                    "type": "integer",
                    "description": "Number of nearest neighbors to consider (for update_config)"
                },
                "nn_min_similarity": {
                    "type": "number",
                    "description": "Minimum cosine similarity threshold (for update_config)"
                },
                "nn_max_route_age_days": {
                    "type": "integer",
                    "description": "Maximum age of trajectories to consider in days (for update_config)"
                }
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn trajectory_tool() -> ToolDefinition {
    ToolDefinition {
        name: "trajectory".to_string(),
        description: "Query and explore decision trajectories.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "description": "The operation to perform",
                    "enum": ["list", "get", "search_similar", "stats"]
                },
                "trajectory_id": {
                    "type": "string",
                    "description": "Trajectory UUID (required for get)"
                },
                "session_id": {
                    "type": "string",
                    "description": "Filter by session ID (list)"
                },
                "min_reward": {
                    "type": "number",
                    "description": "Minimum reward filter (list)"
                },
                "max_reward": {
                    "type": "number",
                    "description": "Maximum reward filter (list)"
                },
                "min_steps": {
                    "type": "integer",
                    "description": "Minimum step count filter (list)"
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum step count filter (list)"
                },
                "embedding": {
                    "type": "array",
                    "items": { "type": "number" },
                    "description": "Query embedding 256d for similarity search (search_similar)"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results for search_similar (default: 10)"
                },
                "min_similarity": {
                    "type": "number",
                    "description": "Minimum cosine similarity threshold for search_similar (default: 0.7)"
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results (list, default: 50)"
                },
                "offset": {
                    "type": "integer",
                    "description": "Pagination offset (list)"
                }
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn lifecycle_hook_tool() -> ToolDefinition {
    ToolDefinition {
        name: "lifecycle_hook".to_string(),
        description: "Manage lifecycle hooks (automatic actions on status changes).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "get", "update", "delete"],
                    "description": "Operation to perform"
                },
                "hook_id": {"type": "string", "description": "Hook UUID (get/update/delete)"},
                "project_id": {"type": "string", "description": "Project UUID (list/create, optional)"},
                "name": {"type": "string", "description": "Hook name (create)"},
                "description": {"type": "string", "description": "Hook description (create/update)"},
                "scope": {"type": "string", "description": "Entity scope (create): task, plan, step, milestone"},
                "on_status": {"type": "string", "description": "Status to trigger on (create): completed, failed, in_progress, etc."},
                "action_type": {"type": "string", "description": "Action type (create): cascade_children, mcp_call, create_note, emit_alert, start_protocol"},
                "action_config": {"type": "object", "description": "Action configuration JSON (create/update)"},
                "priority": {"type": "integer", "description": "Priority, lower = higher (create/update, default 100)"},
                "enabled": {"type": "boolean", "description": "Whether the hook is enabled (update)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn mcp_federation_tool() -> ToolDefinition {
    ToolDefinition {
        name: "mcp_federation".to_string(),
        description: "Manage external MCP server connections (federation).".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["connect", "disconnect", "list", "status", "tools", "probe", "reconnect"],
                    "description": "Operation to perform"
                },
                "server_id": {"type": "string", "description": "Server identifier (connect/disconnect/status/tools/probe/reconnect)"},
                "transport": {
                    "type": "string",
                    "enum": ["stdio", "sse", "streamable_http"],
                    "description": "Transport type (connect)"
                },
                "url": {"type": "string", "description": "Server URL (connect, for sse/streamable_http transports)"},
                "command": {"type": "string", "description": "Command to spawn (connect, for stdio transport)"},
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Command arguments (connect, for stdio transport)"
                },
                "env": {
                    "type": "object",
                    "description": "Environment variables (connect, for stdio transport)"
                },
                "headers": {
                    "type": "object",
                    "description": "HTTP headers (connect, for sse/streamable_http transports)"
                },
                "display_name": {"type": "string", "description": "Human-readable name (connect, optional)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

fn validate_tool() -> ToolDefinition {
    ToolDefinition {
        name: "validate".to_string(),
        description: "Run a bounded validation command and return a short deterministic digest instead of the raw output. The full output is preserved in an immutable artifact addressed by its sha256; the `read` action fetches an exact slice without re-running the command.".to_string(),
        input_schema: InputSchema {
            schema_type: "object".to_string(),
            properties: Some(json!({
                "action": {
                    "type": "string",
                    "enum": ["test", "check", "git_status", "read"],
                    "description": "Operation to perform"
                },
                "cwd": {"type": "string", "description": "Working directory (test/check/git_status). Refused unless authorized."},
                "command_args": {"type": "array", "items": {"type": "string"}, "description": "Extra arguments appended to the cargo command (test/check), e.g. a test filter"},
                "timeout_ms": {"type": "integer", "description": "Timeout in milliseconds (test/check/git_status, default 120000)"},
                "artefact": {"type": "string", "description": "Artifact sha256 ref to read (read)"},
                "from_line": {"type": "integer", "description": "First line, 0-based inclusive (read, default 0)"},
                "to_line": {"type": "integer", "description": "Last line, 0-based exclusive (read, default from_line+80)"}
            })),
            required: Some(vec!["action".to_string()]),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn test_all_tools_count() {
        let tools = all_tools();
        assert_eq!(
            tools.len(),
            34,
            "Expected 34 mega-tools, got {}",
            tools.len()
        );
    }

    #[test]
    fn test_tool_names_unique() {
        let tools = all_tools();
        let mut names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        let original_len = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), original_len, "Tool names must be unique");
    }

    #[test]
    fn test_tool_serialization() {
        let tools = all_tools();
        for tool in &tools {
            let json = serde_json::to_string(tool).unwrap();
            assert!(json.contains(&tool.name));
            assert!(json.contains("inputSchema"));
        }
    }

    #[test]
    fn test_all_tools_have_action_parameter() {
        let tools = all_tools();
        for tool in &tools {
            let props = tool.input_schema.properties.as_ref().unwrap();
            assert!(
                props.get("action").is_some(),
                "Tool {} must have an 'action' parameter",
                tool.name
            );
            let required = tool.input_schema.required.as_ref().unwrap();
            assert!(
                required.contains(&"action".to_string()),
                "Tool {} must require 'action'",
                tool.name
            );
        }
    }

    #[test]
    fn test_all_tools_have_valid_input_schema() {
        let tools = all_tools();
        for tool in &tools {
            assert_eq!(
                tool.input_schema.schema_type, "object",
                "Tool {} input_schema type is not 'object'",
                tool.name
            );
        }
    }

    #[test]
    fn test_legacy_alias_coverage() {
        // Verify all 160 old tool names are mapped
        let old_names = vec![
            "list_projects",
            "create_project",
            "get_project",
            "update_project",
            "delete_project",
            "sync_project",
            "get_project_roadmap",
            "list_project_plans",
            "list_plans",
            "create_plan",
            "get_plan",
            "update_plan_status",
            "delete_plan",
            "link_plan_to_project",
            "unlink_plan_from_project",
            "get_dependency_graph",
            "get_critical_path",
            "get_waves",
            "list_tasks",
            "create_task",
            "get_task",
            "update_task",
            "delete_task",
            "get_next_task",
            "add_task_dependencies",
            "remove_task_dependency",
            "get_task_blockers",
            "get_tasks_blocked_by",
            "get_task_context",
            "get_task_prompt",
            "add_decision",
            "list_steps",
            "create_step",
            "update_step",
            "get_step",
            "delete_step",
            "get_step_progress",
            "list_constraints",
            "add_constraint",
            "get_constraint",
            "update_constraint",
            "delete_constraint",
            "list_releases",
            "create_release",
            "get_release",
            "update_release",
            "delete_release",
            "add_task_to_release",
            "add_commit_to_release",
            "remove_commit_from_release",
            "list_milestones",
            "create_milestone",
            "get_milestone",
            "update_milestone",
            "delete_milestone",
            "get_milestone_progress",
            "add_task_to_milestone",
            "link_plan_to_milestone",
            "unlink_plan_from_milestone",
            "create_commit",
            "link_commit_to_task",
            "link_commit_to_plan",
            "get_task_commits",
            "get_plan_commits",
            "search_code",
            "search_project_code",
            "get_file_symbols",
            "find_references",
            "get_file_dependencies",
            "get_call_graph",
            "analyze_impact",
            "get_architecture",
            "find_similar_code",
            "find_trait_implementations",
            "find_type_traits",
            "get_impl_blocks",
            "get_decision",
            "update_decision",
            "delete_decision",
            "search_decisions",
            "search_decisions_semantic",
            "search_workspace_code",
            "sync_directory",
            "start_watch",
            "stop_watch",
            "watch_status",
            "get_meilisearch_stats",
            "delete_meilisearch_orphans",
            "cleanup_cross_project_calls",
            "cleanup_builtin_calls",
            "migrate_calls_confidence",
            "cleanup_sync_data",
            "list_notes",
            "create_note",
            "get_note",
            "update_note",
            "delete_note",
            "search_notes",
            "search_notes_semantic",
            "confirm_note",
            "invalidate_note",
            "supersede_note",
            "link_note_to_entity",
            "unlink_note_from_entity",
            "get_context_notes",
            "get_notes_needing_review",
            "update_staleness_scores",
            "update_energy_scores",
            "search_neurons",
            "reinforce_neurons",
            "decay_synapses",
            "backfill_synapses",
            "list_project_notes",
            "get_propagated_notes",
            "get_entity_notes",
            "list_workspaces",
            "create_workspace",
            "get_workspace",
            "update_workspace",
            "delete_workspace",
            "get_workspace_overview",
            "list_workspace_projects",
            "add_project_to_workspace",
            "remove_project_from_workspace",
            "list_all_workspace_milestones",
            "list_workspace_milestones",
            "create_workspace_milestone",
            "get_workspace_milestone",
            "update_workspace_milestone",
            "delete_workspace_milestone",
            "add_task_to_workspace_milestone",
            "link_plan_to_workspace_milestone",
            "unlink_plan_from_workspace_milestone",
            "get_workspace_milestone_progress",
            "list_resources",
            "create_resource",
            "get_resource",
            "update_resource",
            "delete_resource",
            "link_resource_to_project",
            "list_components",
            "create_component",
            "get_component",
            "update_component",
            "delete_component",
            "add_component_dependency",
            "remove_component_dependency",
            "map_component_to_project",
            "get_workspace_topology",
            "list_chat_messages",
            "list_chat_sessions",
            "get_chat_session",
            "get_session_children",
            "get_session_tree",
            "get_run_sessions",
            "delete_chat_session",
            "chat_send_message",
            "team_message",
            "team_status",
            "create_feature_graph",
            "get_feature_graph",
            "list_feature_graphs",
            "add_to_feature_graph",
            "auto_build_feature_graph",
            "delete_feature_graph",
            "get_code_communities",
            "get_code_health",
            "get_node_importance",
            "plan_implementation",
            "detect_processes",
            "get_class_hierarchy",
            "find_subclasses",
            "find_interface_implementors",
            "list_processes",
            "get_process",
            "get_entry_points",
            "enrich_communities",
            "get_hotspots",
            "get_knowledge_gaps",
            "get_risk_assessment",
            "get_homeostasis",
            "get_structural_drift",
            "get_structural_profile",
            "find_structural_twins",
            "cluster_dna",
            "find_cross_project_twins",
            "predict_missing_links",
            "check_link_plausibility",
            "stress_test_node",
            "stress_test_edge",
            "stress_test_cascade",
            "find_bridges",
        ];

        for name in &old_names {
            assert!(
                resolve_legacy_alias(name).is_some(),
                "Legacy tool '{}' has no alias mapping",
                name
            );
        }
    }

    #[test]
    fn test_legacy_alias_returns_none_for_mega_tools() {
        let mega_names = vec![
            "project",
            "plan",
            "task",
            "step",
            "decision",
            "constraint",
            "release",
            "milestone",
            "commit",
            "note",
            "workspace",
            "workspace_milestone",
            "resource",
            "component",
            "chat",
            "feature_graph",
            "code",
            "admin",
            "skill",
            "persona",
            "sharing",
            "neural_routing",
        ];
        for name in &mega_names {
            assert!(
                resolve_legacy_alias(name).is_none(),
                "Mega-tool '{}' should not be in legacy aliases",
                name
            );
        }
    }
}
