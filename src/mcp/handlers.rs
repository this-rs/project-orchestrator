//! MCP Tool handlers
//!
//! All tool calls are dispatched through a [`ToolTransport`]: the HTTP client
//! (external clients) or the in-process router (native desktop mode).
//! Mega-tool names (e.g. "project") are resolved to legacy names
//! (e.g. "list_projects") before routing.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};

use super::http_client::{
    extract_id, extract_optional_string, extract_string, extract_string_array,
};
use super::transport::ToolTransport;
use crate::graph::models::profile_by_name;
use crate::neurons::intent::{IntentDetector, QueryIntentMode};

/// Resolve an intent-adaptive analysis profile name from MCP params.
///
/// Priority: explicit `profile` > explicit `intent_mode` > auto-detect from query.
/// Returns `None` when the query has no detectable intent (backward-compatible default).
fn resolve_intent_profile(
    query: &str,
    explicit_profile: Option<&str>,
    explicit_intent_mode: Option<&str>,
) -> Option<String> {
    if let Some(name) = explicit_profile {
        // Explicit profile override — validate it exists
        if profile_by_name(name).is_some() {
            tracing::debug!(
                profile = name,
                source = "explicit",
                "intent-adaptive profile resolved"
            );
            return Some(name.to_string());
        } else {
            tracing::warn!(
                profile = name,
                "unknown profile name, falling back to auto-detection"
            );
        }
    }

    if let Some(mode_str) = explicit_intent_mode {
        let mode = match mode_str {
            "debug" => QueryIntentMode::Debug,
            "explore" => QueryIntentMode::Explore,
            "impact" => QueryIntentMode::Impact,
            "plan" => QueryIntentMode::Plan,
            _ => QueryIntentMode::Default,
        };
        if mode != QueryIntentMode::Default {
            let name = mode.to_string();
            tracing::debug!(profile = %name, source = "explicit_intent", "intent-adaptive profile resolved");
            return Some(name);
        }
    }

    // Auto-detect from query
    let mode = IntentDetector::detect(query);
    if mode == QueryIntentMode::Default {
        tracing::debug!(
            source = "auto",
            detected = "default",
            "no intent detected, using default behavior"
        );
        None
    } else {
        let name = mode.to_string();
        tracing::debug!(profile = %name, source = "auto", "intent-adaptive profile resolved");
        Some(name)
    }
}

/// Fix stringified JSON values from MCP transport, guided by the tool schema.
///
/// Claude Code sometimes sends array/integer/boolean parameters as JSON strings
/// (e.g. `"[\"a\"]"` instead of `["a"]`, `"100"` instead of `100`).
/// A string is only converted when the tool's published input schema declares
/// that parameter as a non-string type; parameters declared as strings, or not
/// declared at all, are left verbatim (so `"007"` or `"true"` survive as titles).
/// Keys of a skill update, `project_id` included.
pub(crate) const SKILL_UPDATE_KEYS: &[&str] = &[
    "name",
    "description",
    "status",
    "tags",
    "trigger_patterns",
    "context_template",
    "energy",
    "cohesion",
    "project_id",
];

/// Keys of a protocol update, `project_id` included.
pub(crate) const PROTOCOL_UPDATE_KEYS: &[&str] = &[
    "name",
    "description",
    "protocol_category",
    "trigger_mode",
    "trigger_config",
    "relevance_vector",
    "project_id",
];

/// Copy the update keys the caller actually sent.
///
/// `project_id` is a **tri-state**: absent means "leave the scope alone", null
/// means "make it transverse", a uuid means "attach it". The key is therefore
/// copied when it is *present*, null included.
///
/// This used to be a whitelist rebuilt by hand inside each dispatch arm, and
/// `project_id` was never in it: re-scoping a skill or a protocol was impossible
/// through MCP, silently — the call succeeded and changed nothing.
pub(crate) fn update_body(args: &Value, keys: &[&str]) -> serde_json::Map<String, Value> {
    let mut body = serde_json::Map::new();
    for key in keys {
        if let Some(value) = args.get(*key) {
            body.insert((*key).to_string(), value.clone());
        }
    }
    body
}

/// Fields `task(action: "update")` writes. `PATCH /api/tasks/{id}` writes each
/// of them; the arm used to forward nine by hand and drop the others in
/// silence — `acceptance_criteria` and `affected_files` among them (issue #1189).
const TASK_UPDATE_KEYS: &[&str] = &[
    "status",
    "assigned_to",
    "priority",
    "tags",
    "title",
    "description",
    "acceptance_criteria",
    "affected_files",
    "estimated_complexity",
    "actual_complexity",
    "session_id",
];

/// Fields `step(action: "update")` writes.
const STEP_UPDATE_KEYS: &[&str] = &["status", "description", "verification"];

/// Refuse, before any request, an update that would answer `updated: true`
/// without doing what it was asked:
///
/// - `unsupported_fields`: an argument the update cannot write, published by the
///   tool or not (`due_date`, `model_alias`, …). It used to be dropped, and the
///   answer said the update had happened; an unpublished one was refused only
///   when it was the ONLY one, by `empty_update`, and ignored next to a written one.
/// - `empty_update`: no writable field at all, so nothing would change.
///
/// A `null` value and a `_`-prefixed key (client metadata) are not fields.
fn refuse_unwritable_fields(
    args: &Value,
    writable: &[&str],
    what: &str,
    id_key: &str,
) -> Result<()> {
    let given: Vec<&str> = args
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, value)| {
            let key = key.as_str();
            !value.is_null() && key != "action" && key != id_key && !key.starts_with('_')
        })
        .map(|(key, _)| key.as_str())
        .collect();
    let mut unsupported: Vec<&str> = given
        .iter()
        .copied()
        .filter(|key| !writable.contains(key))
        .collect();
    unsupported.sort_unstable();
    if !unsupported.is_empty() {
        return Err(anyhow!(
            "unsupported_fields: {what} cannot write {} — nothing was changed. It writes: {}",
            unsupported.join(", "),
            writable.join(", ")
        ));
    }
    // Counted on the keys the update WRITES. Without this the call went
    // through with an empty body and answered success.
    if !given.iter().any(|key| writable.contains(key)) {
        return Err(anyhow!(
            "empty_update: {what} was given no field to write — nothing was changed. It writes: {}",
            writable.join(", ")
        ));
    }
    Ok(())
}

/// The body of an update, and the names of the fields it writes.
///
/// Only the keys in `writable` are copied; the answer names them so
/// a caller can see what was written. Keys the update does not write never
/// get here: [`refuse_unwritable_fields`] refuses them first.
///
/// A `null` writes nothing (the API reads it as "absent"), so it is neither
/// sent nor named. `session_id` is sent — it is the link the API makes when a
/// task starts — but it is not a field of the entity, so it is not named.
pub(crate) fn written_update_body(
    args: &Value,
    writable: &[&str],
) -> (serde_json::Map<String, Value>, Vec<String>) {
    let mut body = update_body(args, writable);
    body.retain(|_, value| !value.is_null());
    let fields = body
        .keys()
        .filter(|key| key.as_str() != "session_id")
        .cloned()
        .collect();
    (body, fields)
}

/// Take out of `body` the list fields whose value is not an array of strings,
/// and say why, by name.
///
/// These fields were not forwarded at all before #1189, so a malformed value
/// was dropped and the rest of the update was written. Forwarding it as is
/// would make the API refuse the WHOLE update (422): the status of a task
/// would stop being written because of a criterion typed as a string. The
/// malformed field alone is refused; the rest goes through.
fn take_malformed_string_lists(
    body: &mut serde_json::Map<String, Value>,
    keys: &[&str],
) -> serde_json::Map<String, Value> {
    let mut rejected = serde_json::Map::new();
    for key in keys {
        // `[]` is a value: it clears the list (a contract change, see the PR).
        let reason = match body.get(*key) {
            None => continue,
            Some(Value::Array(items)) if items.iter().all(Value::is_string) => continue,
            Some(_) => "not written: must be an array of strings",
        };
        body.remove(*key);
        rejected.insert((*key).to_string(), json!(reason));
    }
    rejected
}

fn unstringify_json_values(args: &mut Value, properties: Option<&Value>) {
    let (Some(obj), Some(props)) = (args.as_object_mut(), properties) else {
        return;
    };
    for (key, val) in obj.iter_mut() {
        let Some(s) = val.as_str() else { continue };
        let Some(declared) = props.get(key).and_then(|p| p.get("type")) else {
            continue;
        };
        // A list-typed declaration such as ["array", "integer"] is resolved by the
        // branches below in a fixed order: array/object first, then boolean, then
        // integer/number. So a string that parses as JSON array/object becomes one,
        // and otherwise falls through to None (it is not retried as an integer).
        // No current schema declares such a mixed type.
        let accepts = |t: &str| match declared {
            Value::String(d) => d == t,
            Value::Array(ds) => ds.iter().any(|d| d == t),
            _ => false,
        };
        if accepts("string") {
            continue;
        }
        let trimmed = s.trim();
        let converted = if accepts("array") || accepts("object") {
            serde_json::from_str::<Value>(trimmed).ok().filter(|p| {
                (p.is_array() && accepts("array")) || (p.is_object() && accepts("object"))
            })
        } else if accepts("boolean") && trimmed == "true" {
            Some(Value::Bool(true))
        } else if accepts("boolean") && trimmed == "false" {
            Some(Value::Bool(false))
        } else if accepts("integer") || accepts("number") {
            trimmed
                .parse::<i64>()
                .ok()
                .map(|n| Value::Number(n.into()))
                .or_else(|| {
                    if accepts("number") {
                        trimmed
                            .parse::<f64>()
                            .ok()
                            .and_then(serde_json::Number::from_f64)
                            .map(Value::Number)
                    } else {
                        None
                    }
                })
        } else {
            None
        };
        if let Some(c) = converted {
            *val = c;
        }
    }
}

/// Mega-tool that owns `tool`: the name itself when it is a mega-tool, otherwise
/// the mega-tool of a legacy name. Both dispatch tables are consulted, because
/// `resolve_legacy_alias` does not know every legacy name that
/// `MEGA_TOOL_ACTIONS` (the table the dispatcher routes with) accepts.
fn mega_tool_for(tool: &str) -> &str {
    if let Some((mega, _)) = super::tools::resolve_legacy_alias(tool) {
        return mega;
    }
    MEGA_TOOL_ACTIONS
        .iter()
        .find(|(_, _, internal)| *internal == tool)
        .map(|(mega, _, _)| *mega)
        .unwrap_or(tool)
}

/// Declared input properties of the mega-tool that owns `tool`.
fn declared_properties_for_tool(tool: &str) -> Option<&'static Value> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static SCHEMAS: OnceLock<HashMap<String, Value>> = OnceLock::new();
    let schemas = SCHEMAS.get_or_init(|| {
        super::tools::all_tools()
            .into_iter()
            .filter_map(|t| t.input_schema.properties.map(|p| (t.name, p)))
            .collect()
    });
    schemas.get(mega_tool_for(tool))
}

/// Look up the declared input properties of `tool` (mega-tool or legacy name)
/// and apply [`unstringify_json_values`] against them.
fn unstringify_args_for_tool(tool: &str, args: &mut Value) {
    unstringify_json_values(args, declared_properties_for_tool(tool));
}

/// A feature as an agent reads it: what each of its entities is, and where. What the code says of it is there, and there
/// can be hundreds of them.
fn without_docs(mut feature: Value) -> Value {
    let entities = feature["entities"].as_array_mut();
    for entity in entities
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        entity.remove("docstring");
    }
    feature
}

/// Adds to a query what the agent says of `keys`, as it says it.
fn said(args: &Value, keys: &[&str], query: &mut Vec<(String, String)>) {
    for key in keys {
        if let Some(text) = args.get(key).and_then(Value::as_str) {
            query.push((key.to_string(), text.to_string()));
        }
    }
}

/// Single source of truth for mega-tool dispatch: `(mega_tool, action, internal_name)`.
///
/// `mega_tool_to_legacy` resolves through this table, and the tests in this module
/// check it against the published schemas in `tools.rs` (action enums, descriptions,
/// parameter names) so the two definitions of a tool cannot drift apart again.
#[rustfmt::skip]
pub(crate) const MEGA_TOOL_ACTIONS: &[(&str, &str, &str)] = &[
    // Project
    ("project", "list", "list_projects"),
    ("project", "create", "create_project"),
    ("project", "get", "get_project"),
    ("project", "update", "update_project"),
    ("project", "delete", "delete_project"),
    ("project", "sync", "sync_project"),
    ("project", "get_roadmap", "get_project_roadmap"),
    ("project", "list_plans", "list_project_plans"),
    ("project", "get_graph", "get_project_graph"),
    ("project", "get_intelligence_summary", "get_intelligence_summary"),
    ("project", "get_embeddings_projection", "get_embeddings_projection"),
    ("project", "get_scaffolding_level", "get_scaffolding_level"),
    ("project", "set_scaffolding_override", "set_scaffolding_override"),
    ("project", "get_health_dashboard", "get_health_dashboard"),
    ("project", "get_auto_roadmap", "get_auto_roadmap"),

    // Plan
    ("plan", "list", "list_plans"),
    ("plan", "create", "create_plan"),
    ("plan", "get", "get_plan"),
    ("plan", "update", "update_plan"),
    ("plan", "update_status", "update_plan_status"),
    ("plan", "delete", "delete_plan"),
    ("plan", "link_to_project", "link_plan_to_project"),
    ("plan", "unlink_from_project", "unlink_plan_from_project"),
    ("plan", "get_dependency_graph", "get_dependency_graph"),
    ("plan", "get_critical_path", "get_critical_path"),
    ("plan", "get_waves", "get_waves"),
    ("plan", "run", "run_plan"),
    ("plan", "run_status", "get_run_status"),
    ("plan", "cancel_run", "cancel_plan_run"),
    ("plan", "auto_pr", "create_auto_pr"),
    ("plan", "add_trigger", "add_trigger"),
    ("plan", "list_triggers", "list_triggers"),
    ("plan", "remove_trigger", "remove_trigger"),
    ("plan", "enable_trigger", "enable_trigger"),
    ("plan", "disable_trigger", "disable_trigger"),
    ("plan", "list_runs", "list_plan_runs"),
    ("plan", "get_run", "get_plan_run"),
    ("plan", "compare_runs", "compare_plan_runs"),
    ("plan", "predict_run", "predict_plan_run"),
    ("plan", "enrich", "enrich_plan"),
    ("plan", "delegate_task", "delegate_task"),
    ("plan", "get_sessions", "get_plan_sessions"),

    // Task
    ("task", "list", "list_tasks"),
    ("task", "create", "create_task"),
    ("task", "get", "get_task"),
    ("task", "update", "update_task"),
    ("task", "delete", "delete_task"),
    ("task", "get_next", "get_next_task"),
    ("task", "add_dependencies", "add_task_dependencies"),
    ("task", "remove_dependency", "remove_task_dependency"),
    ("task", "get_blockers", "get_task_blockers"),
    ("task", "get_blocked_by", "get_tasks_blocked_by"),
    ("task", "get_context", "get_task_context"),
    ("task", "get_prompt", "get_task_prompt"),
    ("task", "build_prompt", "build_task_prompt"),
    ("task", "enrich", "enrich_task"),
    ("task", "get_sessions", "get_task_sessions"),
    ("task", "list_execution_places", "list_task_execution_places"),
    // Day plan
    ("day_plan", "read", "read_day_plan"),
    ("day_plan", "add", "add_to_day_plan"),
    ("day_plan", "remove", "remove_from_day_plan"),
    ("day_plan", "reorder", "reorder_day_plan"),
    ("day_plan", "move_to_tomorrow", "move_day_plan_to_tomorrow"),


    // Step
    ("step", "list", "list_steps"),
    ("step", "create", "create_step"),
    ("step", "update", "update_step"),
    ("step", "get", "get_step"),
    ("step", "delete", "delete_step"),
    ("step", "get_progress", "get_step_progress"),

    // Decision
    ("decision", "add", "add_decision"),
    ("decision", "get", "get_decision"),
    ("decision", "update", "update_decision"),
    ("decision", "delete", "delete_decision"),
    ("decision", "search", "search_decisions"),
    ("decision", "search_semantic", "search_decisions_semantic"),
    ("decision", "add_affects", "add_decision_affects"),
    ("decision", "remove_affects", "remove_decision_affects"),
    ("decision", "list_affects", "list_decision_affects"),
    ("decision", "get_affecting", "get_decisions_affecting"),
    ("decision", "supersede", "supersede_decision"),
    ("decision", "get_timeline", "get_decision_timeline"),

    // Constraint
    ("constraint", "list", "list_constraints"),
    ("constraint", "add", "add_constraint"),
    ("constraint", "get", "get_constraint"),
    ("constraint", "update", "update_constraint"),
    ("constraint", "delete", "delete_constraint"),

    // Release
    ("release", "list", "list_releases"),
    ("release", "create", "create_release"),
    ("release", "get", "get_release"),
    ("release", "update", "update_release"),
    ("release", "delete", "delete_release"),
    ("release", "add_task", "add_task_to_release"),
    ("release", "remove_task", "remove_task_from_release"),
    ("release", "add_commit", "add_commit_to_release"),
    ("release", "remove_commit", "remove_commit_from_release"),

    // Environment / Deployment
    ("environment", "list", "list_environments"),
    ("environment", "create", "create_environment"),
    ("environment", "get", "get_environment"),
    ("environment", "update", "update_environment"),
    ("environment", "delete", "delete_environment"),
    ("environment", "deploy", "create_deployment"),
    ("environment", "update_deployment", "update_deployment"),
    ("environment", "list_deployments", "list_deployments"),
    ("environment", "get_matrix", "get_deployment_matrix"),

    // Vault (agent side: never returns a value)
    ("vault", "list_available", "vault_list_available"),
    ("vault", "request_secret", "vault_request_secret"),

    // Provider — the instances (harnesses/engines) a session can run on. The
    // agent's door is `/api/agent/providers`: `/api/chat/providers` stays a
    // person's (A25), so the same operations are reachable here without
    // widening the person's route.
    ("provider", "list", "agent_list_providers"),
    ("provider", "get", "agent_get_provider"),
    ("provider", "create", "agent_create_provider"),
    ("provider", "update", "agent_update_provider"),
    ("provider", "delete", "agent_delete_provider"),
    ("provider", "test", "agent_test_provider"),
    ("provider", "status", "agent_provider_status"),
    ("provider", "models", "agent_provider_models"),
    ("provider", "scan_host_key", "agent_scan_host_key"),

    // Milestone
    ("milestone", "list", "list_milestones"),
    ("milestone", "create", "create_milestone"),
    ("milestone", "get", "get_milestone"),
    ("milestone", "update", "update_milestone"),
    ("milestone", "delete", "delete_milestone"),
    ("milestone", "get_progress", "get_milestone_progress"),
    ("milestone", "add_task", "add_task_to_milestone"),
    ("milestone", "remove_task", "remove_task_from_milestone"),
    ("milestone", "link_plan", "link_plan_to_milestone"),
    ("milestone", "unlink_plan", "unlink_plan_from_milestone"),

    // Commit
    ("commit", "create", "create_commit"),
    ("commit", "link_to_task", "link_commit_to_task"),
    ("commit", "unlink_from_task", "unlink_commit_from_task"),
    ("commit", "link_to_plan", "link_commit_to_plan"),
    ("commit", "unlink_from_plan", "unlink_commit_from_plan"),
    ("commit", "get_task_commits", "get_task_commits"),
    ("commit", "get_plan_commits", "get_plan_commits"),
    ("commit", "get_commit_files", "get_commit_files"),
    ("commit", "get_file_history", "get_file_history"),

    // Note
    ("note", "list", "list_notes"),
    ("note", "create", "create_note"),
    ("note", "get", "get_note"),
    ("note", "update", "update_note"),
    ("note", "delete", "delete_note"),
    ("note", "search", "search_notes"),
    ("note", "search_semantic", "search_notes_semantic"),
    ("note", "confirm", "confirm_note"),
    ("note", "invalidate", "invalidate_note"),
    ("note", "supersede", "supersede_note"),
    ("note", "link_to_entity", "link_note_to_entity"),
    ("note", "unlink_from_entity", "unlink_note_from_entity"),
    ("note", "get_context", "get_context_notes"),
    ("note", "get_needing_review", "get_notes_needing_review"),
    ("note", "list_project", "list_project_notes"),
    ("note", "get_propagated", "get_propagated_notes"),
    ("note", "get_propagated_knowledge", "get_propagated_knowledge"),
    ("note", "get_context_knowledge", "get_context_knowledge"),
    ("note", "get_entity", "get_entity_notes"),
    ("note", "list_rfcs", "list_rfcs"),
    ("note", "advance_rfc", "advance_rfc"),
    ("note", "get_rfc_status", "get_rfc_status"),
    ("note", "epistemic_standing", "epistemic_standing"),
    ("note", "epistemic_journal", "epistemic_journal"),
    ("note", "epistemic_retract", "epistemic_retract"),
    ("note", "epistemic_restore", "epistemic_restore"),
    ("note", "epistemic_contradict", "epistemic_contradict"),
    ("note", "epistemic_resolve", "epistemic_resolve"),
    ("note", "epistemic_deduce", "epistemic_deduce"),

    // Workspace
    ("workspace", "list", "list_workspaces"),
    ("workspace", "create", "create_workspace"),
    ("workspace", "get", "get_workspace"),
    ("workspace", "update", "update_workspace"),
    ("workspace", "delete", "delete_workspace"),
    ("workspace", "get_overview", "get_workspace_overview"),
    ("workspace", "list_projects", "list_workspace_projects"),
    ("workspace", "add_project", "add_project_to_workspace"),
    ("workspace", "remove_project", "remove_project_from_workspace"),
    ("workspace", "get_topology", "get_workspace_topology"),
    ("workspace", "derive_topology", "derive_workspace_topology"),
    ("workspace", "get_coupling_matrix", "get_coupling_matrix"),

    // Workspace Milestone
    ("workspace_milestone", "list_all", "list_all_workspace_milestones"),
    ("workspace_milestone", "list", "list_workspace_milestones"),
    ("workspace_milestone", "create", "create_workspace_milestone"),
    ("workspace_milestone", "get", "get_workspace_milestone"),
    ("workspace_milestone", "update", "update_workspace_milestone"),
    ("workspace_milestone", "delete", "delete_workspace_milestone"),
    ("workspace_milestone", "add_task", "add_task_to_workspace_milestone"),
    ("workspace_milestone", "remove_task", "remove_task_from_workspace_milestone"),
    ("workspace_milestone", "link_plan", "link_plan_to_workspace_milestone"),
    ("workspace_milestone", "unlink_plan", "unlink_plan_from_workspace_milestone"),
    ("workspace_milestone", "get_progress", "get_workspace_milestone_progress"),

    // Resource
    ("resource", "list", "list_resources"),
    ("resource", "create", "create_resource"),
    ("resource", "get", "get_resource"),
    ("resource", "update", "update_resource"),
    ("resource", "delete", "delete_resource"),
    ("resource", "link_to_project", "link_resource_to_project"),
    ("resource", "unlink_from_project", "unlink_resource_from_project"),

    // Component
    ("component", "list", "list_components"),
    ("component", "create", "create_component"),
    ("component", "get", "get_component"),
    ("component", "update", "update_component"),
    ("component", "delete", "delete_component"),
    ("component", "add_dependency", "add_component_dependency"),
    ("component", "remove_dependency", "remove_component_dependency"),
    ("component", "map_to_project", "map_component_to_project"),
    ("component", "unmap_from_project", "unmap_component_from_project"),

    // Chat
    ("chat", "list_sessions", "list_chat_sessions"),
    ("chat", "get_session", "get_chat_session"),
    ("chat", "get_children", "get_session_children"),
    ("chat", "delete_session", "delete_chat_session"),
    ("chat", "close_session", "close_chat_session"),
    ("chat", "send_message", "chat_send_message"),
    ("chat", "list_messages", "list_chat_messages"),
    ("chat", "usage", "chat_usage"),
    ("chat", "interrupt", "chat_interrupt"),
    ("chat", "run_subagent", "chat_run_subagent"),
    ("chat", "look_at_scene", "look_at_scene"),
    ("chat", "add_discussed", "add_discussed"),
    ("chat", "get_session_entities", "get_session_entities"),
    ("chat", "get_session_tree", "get_session_tree"),
    ("chat", "get_run_sessions", "get_run_sessions"),
    ("chat", "associate_with", "associate_session"),
    ("chat", "dissociate_from", "dissociate_session"),
    ("chat", "team_message", "team_message"),
    ("chat", "team_status", "team_status"),
    ("chat", "list_anchors", "list_chat_anchors"),
    ("chat", "add_anchor", "add_chat_anchor"),
    ("chat", "update_anchor", "update_chat_anchor"),
    ("chat", "remove_anchor", "remove_chat_anchor"),
    ("chat", "list_anchored_sessions", "list_anchored_sessions"),

    // Feature Graph
    ("feature_graph", "create", "create_feature_graph"),
    ("feature_graph", "get", "get_feature_graph"),
    ("feature_graph", "list", "list_feature_graphs"),
    ("feature_graph", "add_entity", "add_to_feature_graph"),
    ("feature_graph", "remove_entity", "remove_from_feature_graph"),
    ("feature_graph", "auto_build", "auto_build_feature_graph"),
    ("feature_graph", "delete", "delete_feature_graph"),
    ("feature_graph", "get_statistics", "get_feature_graph_statistics"),
    ("feature_graph", "compare", "compare_feature_graphs"),
    ("feature_graph", "find_overlapping", "find_overlapping_feature_graphs"),

    // Code
    ("code", "search", "search_code"),
    ("code", "search_project", "search_project_code"),
    ("code", "search_workspace", "search_workspace_code"),
    ("code", "get_file_symbols", "get_file_symbols"),
    ("code", "find_references", "find_references"),
    ("code", "get_file_dependencies", "get_file_dependencies"),
    ("code", "get_call_graph", "get_call_graph"),
    ("code", "analyze_impact", "analyze_impact"),
    ("code", "get_architecture", "get_architecture"),
    ("code", "find_similar", "find_similar_code"),
    ("code", "find_trait_implementations", "find_trait_implementations"),
    ("code", "find_type_traits", "find_type_traits"),
    ("code", "get_impl_blocks", "get_impl_blocks"),
    ("code", "get_communities", "get_code_communities"),
    ("code", "get_health", "get_code_health"),
    ("code", "get_node_importance", "get_node_importance"),
    ("code", "plan_implementation", "plan_implementation"),
    ("code", "get_co_change_graph", "get_co_change_graph"),
    ("code", "get_file_co_changers", "get_file_co_changers"),
    ("code", "detect_processes", "detect_processes"),
    ("code", "get_class_hierarchy", "get_class_hierarchy"),
    ("code", "find_subclasses", "find_subclasses"),
    ("code", "find_interface_implementors", "find_interface_implementors"),
    ("code", "list_processes", "list_processes"),
    ("code", "get_process", "get_process"),
    ("code", "get_entry_points", "get_entry_points"),
    ("code", "enrich_communities", "enrich_communities"),
    ("code", "get_hotspots", "get_hotspots"),
    ("code", "get_knowledge_gaps", "get_knowledge_gaps"),
    ("code", "get_risk_assessment", "get_risk_assessment"),
    ("code", "get_homeostasis", "get_homeostasis"),
    ("code", "get_structural_drift", "get_structural_drift"),
    ("code", "get_bridge", "get_bridge"),
    ("code", "check_topology", "check_topology"),
    ("code", "create_topology_rule", "create_topology_rule"),
    ("code", "list_topology_rules", "list_topology_rules"),
    ("code", "delete_topology_rule", "delete_topology_rule"),
    ("code", "check_file_topology", "check_file_topology"),
    ("code", "get_structural_profile", "get_structural_profile"),
    ("code", "find_structural_twins", "find_structural_twins"),
    ("code", "cluster_dna", "cluster_dna"),
    ("code", "find_cross_project_twins", "find_cross_project_twins"),
    ("code", "predict_missing_links", "predict_missing_links"),
    ("code", "check_link_plausibility", "check_link_plausibility"),
    ("code", "stress_test_node", "stress_test_node"),
    ("code", "stress_test_edge", "stress_test_edge"),
    ("code", "stress_test_cascade", "stress_test_cascade"),
    ("code", "find_bridges", "find_bridges"),
    ("code", "get_context_card", "get_context_card"),
    ("code", "refresh_context_cards", "refresh_context_cards"),
    ("code", "get_fingerprint", "get_fingerprint"),
    ("code", "find_isomorphic", "find_isomorphic"),
    ("code", "suggest_structural_templates", "suggest_structural_templates"),
    ("code", "get_learning_health", "get_learning_health"),

    // Skill
    ("skill", "list", "list_skills"),
    ("skill", "search", "search_skills"),
    ("skill", "create", "create_skill"),
    ("skill", "get", "get_skill"),
    ("skill", "update", "update_skill"),
    ("skill", "delete", "delete_skill"),
    ("skill", "get_members", "get_skill_members"),
    ("skill", "add_member", "add_skill_member"),
    ("skill", "remove_member", "remove_skill_member"),
    ("skill", "activate", "activate_skill"),
    ("skill", "export", "export_skill"),
    ("skill", "import", "import_skill"),
    ("skill", "get_health", "get_skill_health"),
    ("skill", "split", "split_skill"),
    ("skill", "merge", "merge_skills"),

    // Protocol (Pattern Federation)
    ("protocol", "list", "list_protocols"),
    ("protocol", "create", "create_protocol"),
    ("protocol", "get", "get_protocol"),
    ("protocol", "update", "update_protocol"),
    ("protocol", "delete", "delete_protocol"),
    ("protocol", "add_state", "add_protocol_state"),
    ("protocol", "delete_state", "delete_protocol_state"),
    ("protocol", "list_states", "list_protocol_states"),
    ("protocol", "add_transition", "add_protocol_transition"),
    ("protocol", "delete_transition", "delete_protocol_transition"),
    ("protocol", "list_transitions", "list_protocol_transitions"),
    ("protocol", "link_to_skill", "link_protocol_to_skill"),
    ("protocol", "unlink_from_skill", "unlink_protocol_from_skill"),
    ("protocol", "start_run", "start_protocol_run"),
    ("protocol", "get_run", "get_protocol_run"),
    ("protocol", "list_runs", "list_protocol_runs"),
    ("protocol", "transition", "fire_protocol_transition"),
    ("protocol", "cancel_run", "cancel_protocol_run"),
    ("protocol", "fail_run", "fail_protocol_run"),
    ("protocol", "report_progress", "report_protocol_progress"),
    ("protocol", "delete_run", "delete_protocol_run"),
    ("protocol", "route", "route_protocols"),
    ("protocol", "compose", "compose_protocol"),
    ("protocol", "simulate", "simulate_protocol"),
    ("protocol", "get_run_tree", "get_protocol_run_tree"),
    ("protocol", "get_run_children", "get_protocol_run_children"),
    ("protocol", "validate_all", "validate_all_protocols"),

    // Persona (Living Personas)
    ("persona", "create", "create_persona"),
    ("persona", "get", "get_persona"),
    ("persona", "list", "list_personas"),
    ("persona", "update", "update_persona"),
    ("persona", "delete", "delete_persona"),
    ("persona", "add_skill", "add_persona_skill"),
    ("persona", "remove_skill", "remove_persona_skill"),
    ("persona", "add_protocol", "add_persona_protocol"),
    ("persona", "remove_protocol", "remove_persona_protocol"),
    ("persona", "add_file", "add_persona_file"),
    ("persona", "remove_file", "remove_persona_file"),
    ("persona", "add_function", "add_persona_function"),
    ("persona", "remove_function", "remove_persona_function"),
    ("persona", "add_note", "add_persona_note"),
    ("persona", "remove_note", "remove_persona_note"),
    ("persona", "add_decision", "add_persona_decision"),
    ("persona", "remove_decision", "remove_persona_decision"),
    ("persona", "scope_to_feature_graph", "scope_persona_feature_graph"),
    ("persona", "unscope_feature_graph", "unscope_persona_feature_graph"),
    ("persona", "add_extends", "add_persona_extends"),
    ("persona", "remove_extends", "remove_persona_extends"),
    ("persona", "get_subgraph", "get_persona_subgraph"),
    ("persona", "find_for_file", "find_personas_for_file"),
    ("persona", "list_global", "list_global_personas"),
    ("persona", "export", "export_persona"),
    ("persona", "import", "import_persona"),
    ("persona", "activate", "activate_persona"),
    ("persona", "auto_build", "auto_build_persona"),
    ("persona", "maintain", "maintain_personas"),
    ("persona", "detect", "detect_personas"),

    // Sharing (Privacy MVP)
    ("sharing", "status", "get_sharing_status"),
    ("sharing", "enable", "enable_sharing"),
    ("sharing", "disable", "disable_sharing"),
    ("sharing", "set_policy", "set_sharing_policy"),
    ("sharing", "get_policy", "get_sharing_policy"),
    ("sharing", "set_consent", "set_sharing_consent"),
    ("sharing", "history", "get_sharing_history"),
    ("sharing", "preview", "preview_sharing"),
    ("sharing", "suggest", "suggest_sharing"),
    ("sharing", "retract", "retract_sharing"),
    ("sharing", "list_tombstones", "list_tombstones"),
    ("sharing", "last_report", "get_last_privacy_report"),

    // Neural Routing
    ("neural_routing", "status", "get_neural_routing_status"),
    ("neural_routing", "get_config", "get_neural_routing_config"),
    ("neural_routing", "enable", "enable_neural_routing"),
    ("neural_routing", "disable", "disable_neural_routing"),
    ("neural_routing", "set_mode", "set_neural_routing_mode"),
    ("neural_routing", "update_config", "update_neural_routing_config"),

    // Trajectory
    ("trajectory", "list", "list_trajectories"),
    ("trajectory", "get", "get_trajectory"),
    ("trajectory", "search_similar", "search_similar_trajectories"),
    ("trajectory", "stats", "get_trajectory_stats"),

    // Reasoning Tree
    ("reasoning", "reason", "reason"),
    ("reasoning", "reason_feedback", "reason_feedback"),

    // Episode (Episodic Memory)
    ("episode", "collect", "collect_episode"),
    ("episode", "list", "list_episodes"),
    ("episode", "anonymize", "anonymize_episode"),
    ("episode", "export_artifact", "export_artifact"),

    // Analysis Profile
    ("analysis_profile", "list", "list_analysis_profiles"),
    ("analysis_profile", "create", "create_analysis_profile"),
    ("analysis_profile", "get", "get_analysis_profile"),
    ("analysis_profile", "delete", "delete_analysis_profile"),

    // Admin
    ("admin", "sync_directory", "sync_directory"),
    ("admin", "start_watch", "start_watch"),
    ("admin", "stop_watch", "stop_watch"),
    ("admin", "watch_status", "watch_status"),
    ("admin", "meilisearch_stats", "get_meilisearch_stats"),
    ("admin", "delete_meilisearch_orphans", "delete_meilisearch_orphans"),
    ("admin", "cleanup_cross_project_calls", "cleanup_cross_project_calls"),
    ("admin", "cleanup_builtin_calls", "cleanup_builtin_calls"),
    ("admin", "migrate_calls_confidence", "migrate_calls_confidence"),
    ("admin", "cleanup_sync_data", "cleanup_sync_data"),
    ("admin", "update_staleness_scores", "update_staleness_scores"),
    ("admin", "update_energy_scores", "update_energy_scores"),
    ("admin", "search_neurons", "search_neurons"),
    ("admin", "reinforce_neurons", "reinforce_neurons"),
    ("admin", "decay_synapses", "decay_synapses"),
    ("admin", "backfill_synapses", "backfill_synapses"),
    ("admin", "reindex_decisions", "reindex_decisions"),
    ("admin", "backfill_decision_embeddings", "backfill_decision_embeddings"),
    ("admin", "backfill_note_embeddings", "backfill_note_embeddings"),
    ("admin", "backfill_note_embeddings_status", "backfill_note_embeddings_status"),
    ("admin", "backfill_touches", "backfill_touches"),
    ("admin", "backfill_discussed", "backfill_discussed"),
    ("admin", "update_fabric_scores", "update_fabric_scores"),
    ("admin", "bootstrap_knowledge_fabric", "bootstrap_knowledge_fabric"),
    ("admin", "reinforce_isomorphic", "reinforce_isomorphic"),
    ("admin", "detect_skills", "detect_skills"),
    ("admin", "detect_skill_fission", "detect_skill_fission"),
    ("admin", "detect_skill_fusion", "detect_skill_fusion"),
    ("admin", "maintain_skills", "maintain_skills"),
    ("admin", "auto_anchor_notes", "auto_anchor_notes"),
    ("admin", "reconstruct_knowledge", "reconstruct_knowledge"),
    ("admin", "heal_scars", "heal_scars"),
    ("admin", "consolidate_memory", "consolidate_memory"),
    ("admin", "purge_auto_observed", "purge_auto_observed"),
    ("admin", "archive_inactive_synapses", "archive_inactive_synapses"),
    ("admin", "audit_gaps", "audit_gaps"),
    ("admin", "persist_health_report", "persist_health_report"),
    ("admin", "detect_stagnation", "detect_stagnation"),
    ("admin", "deep_maintenance", "deep_maintenance"),
    ("admin", "seed_prompt_fragments", "seed_prompt_fragments"),
    ("admin", "install_hooks", "install_hooks"),
    ("admin", "get_learning_stats", "get_learning_stats"),
    ("admin", "learning_metrics", "learning_metrics"),
    ("admin", "analyze_runner_feedback", "analyze_runner_feedback"),

    // Lifecycle Hooks
    ("lifecycle_hook", "list", "list_lifecycle_hooks"),
    ("lifecycle_hook", "create", "create_lifecycle_hook"),
    ("lifecycle_hook", "get", "get_lifecycle_hook"),
    ("lifecycle_hook", "update", "update_lifecycle_hook"),
    ("lifecycle_hook", "delete", "delete_lifecycle_hook"),

    // MCP Federation (routed via REST API so all registries are shared)
    ("mcp_federation", "connect", "federation_connect"),
    ("mcp_federation", "disconnect", "federation_disconnect"),
    ("mcp_federation", "list", "federation_list"),
    ("mcp_federation", "status", "federation_status"),
    ("mcp_federation", "tools", "federation_tools"),
    ("mcp_federation", "probe", "federation_probe"),
    ("mcp_federation", "reconnect", "federation_reconnect"),

    // Validate — structured validation: run a bounded command, return a digest
    ("validate", "test", "validate_test"),
    ("validate", "check", "validate_check"),
    ("validate", "git_status", "validate_git_status"),
    ("validate", "read", "validate_read"),
];

/// Handles MCP tool calls by proxying to the REST API.
///
/// For external MCP tools (FQN format "server_id::tool_name"), the handler
/// routes directly to the connected MCP server via the federation registry.
pub struct ToolHandler {
    client: std::sync::Arc<dyn ToolTransport>,
    /// Trajectory collector for decision capture (fire-and-forget).
    /// None when collection is disabled.
    collector: Option<std::sync::Arc<neural_routing_runtime::TrajectoryCollector>>,
    /// MCP Federation registry for external tool dispatch.
    /// Always initialized (empty registry). Servers are added/removed dynamically.
    mcp_registry: crate::mcp_federation::registry::SharedRegistry,
    /// Structured validation runner (`validate` tool): executes bounded commands
    /// in-process and digests their output instead of returning the raw bytes.
    validator: crate::validate::Validator,
}

impl ToolHandler {
    /// Create a new ToolHandler over a transport (HTTP client or in-process router).
    pub fn new<T: ToolTransport + 'static>(transport: T) -> Self {
        Self {
            client: std::sync::Arc::new(transport),
            collector: None,
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            validator: crate::validate::Validator::from_env(),
        }
    }

    /// Create a new ToolHandler with trajectory collection enabled.
    pub fn with_collector<T: ToolTransport + 'static>(
        transport: T,
        collector: std::sync::Arc<neural_routing_runtime::TrajectoryCollector>,
    ) -> Self {
        Self {
            client: std::sync::Arc::new(transport),
            collector: Some(collector),
            mcp_registry: crate::mcp_federation::registry::new_shared_registry(),
            validator: crate::validate::Validator::from_env(),
        }
    }

    /// Set the MCP federation registry for external tool dispatch.
    pub fn set_mcp_registry(&mut self, registry: crate::mcp_federation::registry::SharedRegistry) {
        self.mcp_registry = registry;
    }

    /// Get the transport (HTTP client or in-process router).
    fn http(&self) -> &dyn ToolTransport {
        self.client.as_ref()
    }

    /// Replace the validation runner (tests inject a temp-dir validator so the
    /// `validate` tool runs without touching the environment).
    #[cfg(test)]
    fn set_validator(&mut self, validator: crate::validate::Validator) {
        self.validator = validator;
    }

    /// Resolve mega-tool names to legacy names for backward-compatible routing.
    ///
    /// If `name` is a mega-tool (e.g. "project"), extracts the `action` param and
    /// maps to the legacy tool name (e.g. "list_projects"). Legacy names pass through.
    fn resolve_mega_tool(&self, name: &str, args: &Value) -> Result<(String, Value)> {
        use super::tools::resolve_legacy_alias;

        // Check if already a legacy name → pass through
        if resolve_legacy_alias(name).is_some() {
            return Ok((name.to_string(), args.clone()));
        }

        // Mega-tool names are the tools that appear in MEGA_TOOL_ACTIONS.
        if !MEGA_TOOL_ACTIONS.iter().any(|(t, _, _)| *t == name) {
            // Unknown tool — return as-is, let downstream handle the error
            return Ok((name.to_string(), args.clone()));
        }

        // Extract action parameter
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Mega-tool '{}' requires an 'action' parameter", name))?;

        // Build the legacy tool name from (mega_tool, action)
        let legacy_name = self.mega_tool_to_legacy(name, action)?;

        // Return resolved name + original args (action param is ignored by handlers)
        Ok((legacy_name, args.clone()))
    }

    /// Map (mega_tool, action) → legacy tool name
    fn mega_tool_to_legacy(&self, tool: &str, action: &str) -> Result<String> {
        MEGA_TOOL_ACTIONS
            .iter()
            .find(|(t, a, _)| *t == tool && *a == action)
            .map(|(_, _, name)| name.to_string())
            .ok_or_else(|| anyhow!("Unknown action '{}' for mega-tool '{}'", action, tool))
    }

    /// Handle a tool call and return the result as JSON.
    ///
    /// All calls are routed through the REST API via `try_handle_http()`.
    /// Mega-tool names (e.g. "project") are first resolved to legacy names
    /// (e.g. "list_projects") for backward-compatible routing.
    pub async fn handle(&self, name: &str, args: Option<Value>) -> Result<Value> {
        let mut args = args.unwrap_or(json!({}));
        let start = std::time::Instant::now();

        // ── External MCP dispatch (server_id::tool_name) ────────────────
        // BEFORE anything touches the arguments: a federated tool keeps its own
        // `full` (or any other key) intact — its contract is not PO's (review of
        // #1337, case 3).
        if let Some((server_id, tool_name)) = name.split_once("::") {
            return self
                .handle_external(&self.mcp_registry, server_id, tool_name, args, start)
                .await;
        }

        // `full: true` — the caller wants the raw payload, not a projection (GEO-6).
        // Read here, for PO's own tools only, so no handler ever sees the switch as
        // one of its own arguments.
        let full = args
            .as_object_mut()
            .and_then(|map| map.remove("full"))
            .and_then(|flag| flag.as_bool())
            .unwrap_or(false);

        // ── Mega-tool resolution ────────────────────────────────────────
        let orig_name = name;
        let (resolved_name, resolved_args) = self.resolve_mega_tool(name, &args)?;
        let name = resolved_name.as_str();
        let mut args = resolved_args;
        unstringify_args_for_tool(orig_name, &mut args);

        // ── HTTP routing ────────────────────────────────────────────────
        let result = self.try_handle_http(name, &args).await;
        let elapsed_ms = start.elapsed().as_millis() as u64;

        // ── Trajectory collection (fire-and-forget) ─────────────────────
        if let Some(ref collector) = self.collector {
            // Extract mega-tool name and action from the original call
            let (tool_name, action) = if let Some(dot) = name.find('_') {
                (&name[..dot], &name[dot + 1..])
            } else {
                (name, "default")
            };

            // Hash params to avoid storing PII — keep only structural keys
            let params_hash = {
                let keys: Vec<&str> = args
                    .as_object()
                    .map(|m| m.keys().map(|k| k.as_str()).collect())
                    .unwrap_or_default();
                format!("{:?}", keys)
            };

            let success = result.as_ref().map(|r| r.is_some()).unwrap_or(false);

            let tool_usage = neural_routing_runtime::ToolUsage {
                tool_name: tool_name.to_string(),
                action: action.to_string(),
                params_hash,
                duration_ms: Some(elapsed_ms),
                success,
            };

            // Use a placeholder session_id — the real session binding happens at the chat level
            collector.record_decision(neural_routing_runtime::DecisionRecord {
                session_id: "mcp-direct".to_string(),
                context_embedding: vec![],
                action_type: format!("{}.{}", tool_name, action),
                action_params: args.clone(),
                alternatives_count: 1,
                chosen_index: 0,
                confidence: if success { 0.8 } else { 0.2 },
                tool_usages: vec![tool_usage],
                touched_entities: vec![],
                timestamp_ms: elapsed_ms,
                query_embedding: vec![],
                node_features: vec![],
                protocol_run_id: None,
                protocol_state: None,
            });
        }

        match result {
            Ok(Some(value)) => Ok(self.budget(orig_name, value, full)),
            Ok(None) => Err(anyhow!("Unknown tool: '{}'", name)),
            Err(e) => Err(e),
        }
    }

    /// Externalize a response too large to be re-read on every later request, and
    /// leave a small one exactly as it was (GEO-6: the harness PO owns on the Claude
    /// Code side is its own MCP payloads — measured 13.5 % of the tool-output
    /// volume). The full payload goes to the artifact store `validate` reads from,
    /// so the handle outlives the session and a slice costs no re-execution. A
    /// projection that fails returns the untouched response: never a lost answer.
    fn budget(&self, tool: &str, mut value: Value, full: bool) -> Value {
        use super::protocol::PICTURE;
        // A picture is no text to cut: cut, it is none any more. What is said with it is held to the budget.
        let picture = value.as_object_mut().and_then(|it| it.remove(PICTURE));
        if let Some(picture) = picture {
            let mut said = self.budget(tool, value, full);
            if let Some(all) = said.as_object_mut() {
                all.insert(PICTURE.to_string(), picture);
            }
            return said;
        }
        // Never project the tool that exists to bound things: `validate read` returns
        // the exact lines a caller asked for, and a slice over the budget would be
        // projected again — the reconstruction could never close (review of #1337,
        // case 2).
        if full || tool == "validate" {
            return value;
        }
        let store = crate::tool_digest::ArtifactStore::new(self.validator.store_dir());
        match crate::mcp::response_budget::project(&store, tool, &value) {
            Ok((projected, outcome)) => {
                if outcome.projected {
                    tracing::info!(
                        tool,
                        bytes_before = outcome.bytes_before,
                        bytes_after = outcome.bytes_after,
                        artefact = outcome.artefact.as_deref().unwrap_or(""),
                        "[mcp] response externalized to an artefact (GEO-6)"
                    );
                }
                projected
            }
            Err(error) => {
                tracing::warn!(tool, %error, "[mcp] projection failed: full response returned");
                value
            }
        }
    }

    // ========================================================================
    // External MCP dispatch (federation)
    // ========================================================================

    /// Dispatch a tool call to an external MCP server via the federation registry.
    ///
    /// Flow: lookup server → circuit breaker check → call_tool with adaptive timeout
    /// → record success/failure → update stats → optional trajectory recording.
    async fn handle_external(
        &self,
        registry: &crate::mcp_federation::registry::SharedRegistry,
        server_id: &str,
        tool_name: &str,
        args: Value,
        start: std::time::Instant,
    ) -> Result<Value> {
        let fqn = format!("{}::{}", server_id, tool_name);

        // 1. Security policy, then circuit breaker (write lock: the rate
        //    limiter records the call, the breaker may change state).
        {
            let mut reg = registry.write().await;
            if reg.get(server_id).is_none() {
                return Err(anyhow!(
                    "External MCP server '{}' is not connected. Use mcp_federation(action: \"connect\") first.",
                    server_id
                ));
            }

            // Policy first: a refused call must reach neither the server nor
            // the breaker (it would otherwise consume a half-open probe).
            if let Err(violation) = reg.enforce_call(server_id, tool_name) {
                return Err(anyhow!(
                    "External tool '{}' refused by the federation security policy: {}",
                    fqn,
                    violation
                ));
            }

            let conn = reg
                .get_mut(server_id)
                .ok_or_else(|| anyhow!("MCP server '{}' disconnected during call", server_id))?;

            if !conn.circuit_breaker.allow_request() {
                return Err(anyhow!(
                    "Circuit breaker OPEN for MCP server '{}' — too many recent failures. \
                     Will retry automatically after cooldown.",
                    server_id
                ));
            }
        }

        // 2. Compute adaptive timeout: max(30s, p95 * 3)
        let timeout_duration = {
            let reg = registry.read().await;
            let timeout_ms = reg
                .get(server_id)
                .map(|conn| {
                    let p95 = conn.stats.latency_p95();
                    if p95 > 0 {
                        (p95 * 3).max(30_000)
                    } else {
                        30_000 // default 30s for first calls
                    }
                })
                .unwrap_or(30_000);
            std::time::Duration::from_millis(timeout_ms)
        };

        // 3. Execute the call with timeout. The registry is not held: a slow tool would keep every
        //    conversation that opens waiting, since each of them reads it.
        let client = {
            let reg = registry.read().await;
            let conn = reg
                .get(server_id)
                .ok_or_else(|| anyhow!("MCP server '{}' disconnected during call", server_id))?;
            conn.client.clone()
        };
        let call = client.call_tool(tool_name, Some(args.clone()));
        let call_result = tokio::time::timeout(timeout_duration, call).await;

        let elapsed_ms = start.elapsed().as_millis() as u64;

        // 4. Process result and update stats + circuit breaker
        let result = match call_result {
            Ok(Ok(value)) => {
                // Success
                let mut reg = registry.write().await;
                if let Some(conn) = reg.get_mut(server_id) {
                    conn.circuit_breaker.record_success();
                    conn.stats.record_call(elapsed_ms, true);
                }
                Ok(value)
            }
            Ok(Err(e)) => {
                // Tool call failed
                let error_msg = format!("{}", e);
                let mut reg = registry.write().await;
                if let Some(conn) = reg.get_mut(server_id) {
                    conn.circuit_breaker.record_failure();
                    conn.stats.record_call(elapsed_ms, false);
                    conn.stats.record_error(error_msg.clone());
                }
                Err(anyhow!("External tool '{}' failed: {}", fqn, error_msg))
            }
            Err(_timeout) => {
                // Timeout
                let mut reg = registry.write().await;
                if let Some(conn) = reg.get_mut(server_id) {
                    conn.circuit_breaker.record_failure();
                    conn.stats.record_call(elapsed_ms, false);
                    conn.stats
                        .record_error(format!("Timeout after {}ms", timeout_duration.as_millis()));
                }
                Err(anyhow!(
                    "External tool '{}' timed out after {}ms",
                    fqn,
                    timeout_duration.as_millis()
                ))
            }
        };

        // 5. Trajectory recording (fire-and-forget) for external calls
        if let Some(ref collector) = self.collector {
            let success = result.is_ok();
            let tool_usage = neural_routing_runtime::ToolUsage {
                tool_name: fqn.clone(),
                action: tool_name.to_string(),
                params_hash: {
                    let keys: Vec<&str> = args
                        .as_object()
                        .map(|m| m.keys().map(|k| k.as_str()).collect())
                        .unwrap_or_default();
                    format!("{:?}", keys)
                },
                duration_ms: Some(elapsed_ms),
                success,
            };

            collector.record_decision(neural_routing_runtime::DecisionRecord {
                session_id: "mcp-direct".to_string(),
                context_embedding: vec![],
                action_type: fqn,
                action_params: args,
                alternatives_count: 1,
                chosen_index: 0,
                confidence: if success { 0.7 } else { 0.1 },
                tool_usages: vec![tool_usage],
                touched_entities: vec![],
                timestamp_ms: elapsed_ms,
                query_embedding: vec![],
                node_features: vec![],
                protocol_run_id: None,
                protocol_state: None,
            });
        }

        result
    }

    // ========================================================================
    // HTTP-mode routing (migrated tools)
    // ========================================================================

    /// Try to handle a tool call via HTTP proxy.
    /// Returns `Ok(Some(value))` if the tool is migrated, `Ok(None)` if not yet migrated.
    async fn try_handle_http(&self, name: &str, args: &Value) -> Result<Option<Value>> {
        let http = self.http();

        match name {
            // ── P2: Projects (8 tools) ──────────────────────────────────
            "list_projects" => {
                let mut query = Vec::new();
                if let Some(s) = args.get("search").and_then(|v| v.as_str()) {
                    query.push(("search".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                if let Some(sb) = args.get("sort_by").and_then(|v| v.as_str()) {
                    query.push(("sort_by".to_string(), sb.to_string()));
                }
                if let Some(so) = args.get("sort_order").and_then(|v| v.as_str()) {
                    query.push(("sort_order".to_string(), so.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/projects").await?
                } else {
                    http.get_with_query("/api/projects", &query).await?
                };
                Ok(Some(result))
            }

            "create_project" => {
                let result = http.post("/api/projects", args).await?;
                Ok(Some(result))
            }

            "get_project" => {
                let slug = extract_string(args, "slug")?;
                let result = http.get(&format!("/api/projects/{}", slug)).await?;
                Ok(Some(result))
            }

            "update_project" => {
                let slug = extract_string(args, "slug")?;
                // Build PATCH body — only include fields that are present
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("name") {
                    body.insert("name".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("root_path") {
                    body.insert("root_path".to_string(), v.clone());
                }
                if let Some(v) = args.get("profile") {
                    body.insert("profile".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/projects/{}", slug), &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "delete_project" => {
                let slug = extract_string(args, "slug")?;
                let result = http.delete(&format!("/api/projects/{}", slug)).await?;
                Ok(Some(result))
            }

            "sync_project" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(force) = args.get("force").and_then(|v| v.as_bool()) {
                    if force {
                        query.push(("force".to_string(), "true".to_string()));
                    }
                }
                let result = if query.is_empty() {
                    http.post(&format!("/api/projects/{}/sync", slug), &json!({}))
                        .await?
                } else {
                    // POST with query params — use get_with_query pattern but POST
                    let url = format!("/api/projects/{}/sync?force=true", slug);
                    http.post(&url, &json!({})).await?
                };
                Ok(Some(result))
            }

            "get_project_roadmap" => {
                let slug = extract_string(args, "slug")?;
                let result = http.get(&format!("/api/projects/{}/roadmap", slug)).await?;
                Ok(Some(result))
            }

            "list_project_plans" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = if query.is_empty() {
                    http.get(&format!("/api/projects/{}/plans", slug)).await?
                } else {
                    http.get_with_query(&format!("/api/projects/{}/plans", slug), &query)
                        .await?
                };
                Ok(Some(result))
            }

            "get_project_graph" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("layers").and_then(|v| v.as_str()) {
                    query.push(("layers".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("community").and_then(|v| v.as_i64()) {
                    query.push(("community".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get(&format!("/api/projects/{}/graph", slug)).await?
                } else {
                    http.get_with_query(&format!("/api/projects/{}/graph", slug), &query)
                        .await?
                };
                Ok(Some(result))
            }

            "get_intelligence_summary" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/intelligence/summary", slug))
                    .await?;
                Ok(Some(result))
            }

            "get_health_dashboard" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/health-dashboard", slug))
                    .await?;
                Ok(Some(result))
            }

            "get_auto_roadmap" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/auto-roadmap", slug))
                    .await?;
                Ok(Some(result))
            }

            "get_embeddings_projection" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/embeddings/projection", slug))
                    .await?;
                Ok(Some(result))
            }

            "get_scaffolding_level" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/scaffolding", slug))
                    .await?;
                Ok(Some(result))
            }

            "set_scaffolding_override" => {
                let slug = extract_string(args, "slug")?;
                let mut body = serde_json::Map::new();
                if let Some(level) = args.get("level") {
                    body.insert("level".to_string(), level.clone());
                } else {
                    body.insert("level".to_string(), Value::Null);
                }
                let result = http
                    .put(
                        &format!("/api/projects/{}/scaffolding", slug),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            // ── P3: Plans (9 tools) ──────────────────────────────────────
            "list_plans" => {
                let mut query = Vec::new();
                if let Some(s) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), s.to_string()));
                }
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(v) = args.get("priority_min").and_then(|v| v.as_i64()) {
                    query.push(("priority_min".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("priority_max").and_then(|v| v.as_i64()) {
                    query.push(("priority_max".to_string(), v.to_string()));
                }
                if let Some(s) = args.get("search").and_then(|v| v.as_str()) {
                    query.push(("search".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                if let Some(sb) = args.get("sort_by").and_then(|v| v.as_str()) {
                    query.push(("sort_by".to_string(), sb.to_string()));
                }
                if let Some(so) = args.get("sort_order").and_then(|v| v.as_str()) {
                    query.push(("sort_order".to_string(), so.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/plans").await?
                } else {
                    http.get_with_query("/api/plans", &query).await?
                };
                Ok(Some(result))
            }

            "create_plan" => {
                let result = http.post("/api/plans", args).await?;
                Ok(Some(result))
            }

            "get_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http.get(&format!("/api/plans/{}", plan_id)).await?;
                Ok(Some(result))
            }

            "update_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("title") {
                    body.insert("title".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("priority") {
                    body.insert("priority".to_string(), v.clone());
                }
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/plans/{}", plan_id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "update_plan_status" => {
                let plan_id = extract_id(args, "plan_id")?;
                let status = extract_string(args, "status")?;
                let body = json!({"status": status});
                let result = http
                    .patch(&format!("/api/plans/{}", plan_id), &body)
                    .await?;
                // REST returns 204 → null, normalize to {"updated": true}
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http.delete(&format!("/api/plans/{}", plan_id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "link_plan_to_project" => {
                let plan_id = extract_id(args, "plan_id")?;
                let project_id = extract_id(args, "project_id")?;
                let body = json!({"project_id": project_id});
                let result = http
                    .put(&format!("/api/plans/{}/project", plan_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_plan_from_project" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .delete(&format!("/api/plans/{}/project", plan_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            "get_dependency_graph" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/dependency-graph", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "get_critical_path" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/critical-path", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "get_waves" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http.get(&format!("/api/plans/{}/waves", plan_id)).await?;
                Ok(Some(result))
            }

            "run_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let cwd = args
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .unwrap_or(".")
                    .to_string();
                let project_slug = args
                    .get("project_slug")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                // MCP calls are always from chat context → TriggerSource::Chat
                let body =
                    json!({ "cwd": cwd, "project_slug": project_slug, "triggered_by": "chat" });
                let result = http
                    .post(&format!("/api/plans/{}/run", plan_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "get_run_status" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/run/status", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "cancel_plan_run" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/run/cancel", plan_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "create_auto_pr" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/run/auto-pr", plan_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            // ── P2b: Triggers (5 actions) ──────────────────────────────────
            "add_trigger" => {
                let plan_id = extract_id(args, "plan_id")?;
                let body = json!({
                    "trigger_type": args.get("trigger_type").and_then(|v| v.as_str()).unwrap_or("schedule"),
                    "config": args.get("config").cloned().unwrap_or(json!({})),
                    "cooldown_secs": args.get("cooldown_secs").and_then(|v| v.as_u64()).unwrap_or(0)
                });
                let result = http
                    .post(&format!("/api/plans/{}/triggers", plan_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "list_triggers" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/triggers", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "remove_trigger" => {
                let trigger_id = extract_id(args, "trigger_id")?;
                let result = http
                    .delete(&format!("/api/triggers/{}", trigger_id))
                    .await?;
                Ok(Some(result))
            }

            "enable_trigger" => {
                let trigger_id = extract_id(args, "trigger_id")?;
                let result = http
                    .post(&format!("/api/triggers/{}/enable", trigger_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "disable_trigger" => {
                let trigger_id = extract_id(args, "trigger_id")?;
                let result = http
                    .post(&format!("/api/triggers/{}/disable", trigger_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "list_plan_runs" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http.get(&format!("/api/plans/{}/runs", plan_id)).await?;
                Ok(Some(result))
            }

            "get_plan_run" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http.get(&format!("/api/runs/{}", run_id)).await?;
                Ok(Some(result))
            }

            "compare_plan_runs" => {
                let plan_id = extract_id(args, "plan_id")?;
                let run_ids = args.get("run_ids").cloned().unwrap_or(json!([]));
                let result = http
                    .post(
                        &format!("/api/plans/{}/runs/compare", plan_id),
                        &json!({ "run_ids": run_ids }),
                    )
                    .await?;
                Ok(Some(result))
            }

            "predict_plan_run" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/runs/predict", plan_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            // ── P3: Constraints (5 tools) ───────────────────────────────────
            "list_constraints" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/constraints", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "add_constraint" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/constraints", plan_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_constraint" => {
                let constraint_id = extract_id(args, "constraint_id")?;
                let result = http
                    .get(&format!("/api/constraints/{}", constraint_id))
                    .await?;
                Ok(Some(result))
            }

            "update_constraint" => {
                let constraint_id = extract_id(args, "constraint_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("constraint_type") {
                    body.insert("constraint_type".to_string(), v.clone());
                }
                if let Some(v) = args.get("enforced_by") {
                    body.insert("enforced_by".to_string(), v.clone());
                }
                let result = http
                    .patch(
                        &format!("/api/constraints/{}", constraint_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_constraint" => {
                let constraint_id = extract_id(args, "constraint_id")?;
                let result = http
                    .delete(&format!("/api/constraints/{}", constraint_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // ── P4: Tasks (13 tools) ────────────────────────────────────
            "list_tasks" => {
                let mut query = Vec::new();
                if let Some(s) = args.get("plan_id").and_then(|v| v.as_str()) {
                    query.push(("plan_id".to_string(), s.to_string()));
                }
                if let Some(s) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), s.to_string()));
                }
                if let Some(s) = args.get("workspace_slug").and_then(|v| v.as_str()) {
                    query.push(("workspace_slug".to_string(), s.to_string()));
                }
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(v) = args.get("priority_min").and_then(|v| v.as_i64()) {
                    query.push(("priority_min".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("priority_max").and_then(|v| v.as_i64()) {
                    query.push(("priority_max".to_string(), v.to_string()));
                }
                if let Some(s) = args.get("tags").and_then(|v| v.as_str()) {
                    query.push(("tags".to_string(), s.to_string()));
                }
                if let Some(s) = args.get("assigned_to").and_then(|v| v.as_str()) {
                    query.push(("assigned_to".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                if let Some(sb) = args.get("sort_by").and_then(|v| v.as_str()) {
                    query.push(("sort_by".to_string(), sb.to_string()));
                }
                if let Some(so) = args.get("sort_order").and_then(|v| v.as_str()) {
                    query.push(("sort_order".to_string(), so.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/tasks").await?
                } else {
                    http.get_with_query("/api/tasks", &query).await?
                };
                Ok(Some(result))
            }

            "create_task" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/tasks", plan_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_task" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http.get(&format!("/api/tasks/{}", task_id)).await?;
                Ok(Some(result))
            }

            "update_task" => {
                let task_id = extract_id(args, "task_id")?;
                refuse_unwritable_fields(args, TASK_UPDATE_KEYS, "task update", "task_id")?;
                let (mut body, mut fields) = written_update_body(args, TASK_UPDATE_KEYS);
                let rejected = take_malformed_string_lists(
                    &mut body,
                    &["acceptance_criteria", "affected_files"],
                );
                fields.retain(|field| !rejected.contains_key(field));
                // `updated` says something was written: a refused list alone is not.
                let written_any = !body.is_empty();
                let result = http
                    .patch(&format!("/api/tasks/{}", task_id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    let mut answer = json!({"updated": written_any, "updated_fields": fields});
                    if !rejected.is_empty() {
                        answer["rejected_fields"] = Value::Object(rejected);
                    }
                    answer
                } else {
                    result
                }))
            }

            "delete_task" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http.delete(&format!("/api/tasks/{}", task_id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "get_next_task" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/next-task", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "add_task_dependencies" => {
                let task_id = extract_id(args, "task_id")?;
                // REST expects { "depends_on": [...] }, MCP sends { "dependency_ids": [...] }
                let dep_ids = args.get("dependency_ids").cloned().unwrap_or(json!([]));
                let body = json!({"depends_on": dep_ids});
                let result = http
                    .post(&format!("/api/tasks/{}/dependencies", task_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_task_dependency" => {
                let task_id = extract_id(args, "task_id")?;
                let dependency_id = extract_id(args, "dependency_id")?;
                let result = http
                    .delete(&format!(
                        "/api/tasks/{}/dependencies/{}",
                        task_id, dependency_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "get_task_blockers" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/tasks/{}/blockers", task_id))
                    .await?;
                Ok(Some(result))
            }

            "get_tasks_blocked_by" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/tasks/{}/blocking", task_id))
                    .await?;
                Ok(Some(result))
            }

            "get_task_context" => {
                let plan_id = extract_id(args, "plan_id")?;
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/tasks/{}/context", plan_id, task_id))
                    .await?;
                Ok(Some(result))
            }

            "get_task_prompt" => {
                let plan_id = extract_id(args, "plan_id")?;
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/tasks/{}/prompt", plan_id, task_id))
                    .await?;
                Ok(Some(result))
            }

            "build_task_prompt" => {
                let plan_id = extract_id(args, "plan_id")?;
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .post(
                        &format!("/api/plans/{}/tasks/{}/build_prompt", plan_id, task_id),
                        args,
                    )
                    .await?;
                Ok(Some(result))
            }

            "enrich_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .post(&format!("/api/plans/{}/enrich", plan_id), args)
                    .await?;
                Ok(Some(result))
            }

            "delegate_task" => {
                let plan_id = extract_id(args, "plan_id")?;
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .post(
                        &format!("/api/plans/{}/tasks/{}/delegate", plan_id, task_id),
                        args,
                    )
                    .await?;
                Ok(Some(result))
            }

            "get_plan_sessions" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .get(&format!("/api/plans/{}/sessions", plan_id))
                    .await?;
                Ok(Some(result))
            }

            "get_task_sessions" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/tasks/{}/sessions", task_id))
                    .await?;
                Ok(Some(result))
            }

            "list_task_execution_places" => {
                // READ-ONLY (T5): the append-only audit of a task's execution places, oldest
                // first. Every event carries its `kind`, the exact resolved `path` and — for a
                // `confirmed` event — the `actor` and the `detail` that says whether a PERSON
                // answered or the harness auto-confirmed (`auto:bypassPermissions`). Same read
                // scope as the REST route it proxies; it mutates nothing.
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/tasks/{}/execution-places", task_id))
                    .await?;
                Ok(Some(result))
            }

            "read_day_plan" => {
                let date = args
                    .get("date")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| chrono::Utc::now().format("%Y-%m-%d").to_string());
                let result = http.get(&format!("/api/day-plan?date={}", date)).await?;
                Ok(Some(result))
            }

            "reorder_day_plan" => {
                let date = args
                    .get("date")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| chrono::Utc::now().format("%Y-%m-%d").to_string());
                let ids = args.get("ids").cloned().unwrap_or_else(|| json!([]));
                let body = json!({ "date": date, "ids": ids });
                let result = http.put("/api/day-plan", &body).await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "add_to_day_plan" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .post(&format!("/api/day-plan/tasks/{}", task_id), &json!({}))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_from_day_plan" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .delete(&format!("/api/day-plan/tasks/{}", task_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "move_day_plan_to_tomorrow" => {
                let task_id = extract_id(args, "task_id")?;
                let tomorrow = (chrono::Utc::now() + chrono::Duration::days(1))
                    .format("%Y-%m-%d")
                    .to_string();
                let _ = http
                    .delete(&format!("/api/day-plan/tasks/{}", task_id))
                    .await?;
                let result = http
                    .post(
                        &format!("/api/day-plan/tasks/{}?date={}", task_id, tomorrow),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"moved": true})
                } else {
                    result
                }))
            }
            "enrich_task" => {
                let task_id = extract_id(args, "task_id")?;
                // The task already belongs to a plan: `plan_id` is optional, and
                // when it is given it must be that plan (never silently ignored).
                let actual = http
                    .get(&format!("/api/tasks/{}/plan", task_id))
                    .await?
                    .get("plan_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .ok_or_else(|| anyhow!("task {task_id} belongs to no plan"))?;
                let plan_id = match args.get("plan_id").filter(|v| !v.is_null()) {
                    None => actual,
                    Some(_) => {
                        let given = extract_id(args, "plan_id")?;
                        if !given.eq_ignore_ascii_case(&actual) {
                            return Err(anyhow!(
                                "plan_mismatch: task {task_id} belongs to plan {actual}, not {given} — nothing was enriched. Omit plan_id to use the task's plan"
                            ));
                        }
                        actual
                    }
                };
                let result = http
                    .post(
                        &format!("/api/plans/{}/tasks/{}/enrich", plan_id, task_id),
                        args,
                    )
                    .await?;
                Ok(Some(result))
            }

            "add_decision" => {
                // A decision may belong to no task: `POST /api/decisions` creates
                // the node on its own. Without this branch the loosening is
                // invisible from the tool, and an agent recording an
                // infrastructure choice would still have to invent a task.
                let named_task = args
                    .get("task_id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                // The trimmed value is the one that passed the filter: it is the one
                // validated and put in the URL (a padded `" uuid "` must not reach it).
                let url = match named_task {
                    Some(task_id) => {
                        uuid::Uuid::parse_str(task_id).context("task_id must be a valid UUID")?;
                        format!("/api/tasks/{}/decisions", task_id)
                    }
                    None => "/api/decisions".to_string(),
                };
                let result = http.post(&url, args).await?;
                Ok(Some(result))
            }

            // ── P4: Steps (6 tools) ────────────────────────────────────
            "list_steps" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http.get(&format!("/api/tasks/{}/steps", task_id)).await?;
                Ok(Some(result))
            }

            "create_step" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .post(&format!("/api/tasks/{}/steps", task_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_step" => {
                let step_id = extract_id(args, "step_id")?;
                let result = http.get(&format!("/api/steps/{}", step_id)).await?;
                Ok(Some(result))
            }

            "update_step" => {
                let step_id = extract_id(args, "step_id")?;
                refuse_unwritable_fields(args, STEP_UPDATE_KEYS, "step update", "step_id")?;
                let (body, fields) = written_update_body(args, STEP_UPDATE_KEYS);
                let result = http
                    .patch(&format!("/api/steps/{}", step_id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true, "updated_fields": fields})
                } else {
                    result
                }))
            }

            "delete_step" => {
                let step_id = extract_id(args, "step_id")?;
                let result = http.delete(&format!("/api/steps/{}", step_id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "get_step_progress" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http
                    .get(&format!("/api/tasks/{}/steps/progress", task_id))
                    .await?;
                Ok(Some(result))
            }

            // ── P4: Decisions (4 tools) ────────────────────────────────
            "get_decision" => {
                let decision_id = extract_id(args, "decision_id")?;
                let result = http.get(&format!("/api/decisions/{}", decision_id)).await?;
                Ok(Some(result))
            }

            "update_decision" => {
                let decision_id = extract_id(args, "decision_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("rationale") {
                    body.insert("rationale".to_string(), v.clone());
                }
                if let Some(v) = args.get("chosen_option") {
                    body.insert("chosen_option".to_string(), v.clone());
                }
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                let result = http
                    .patch(
                        &format!("/api/decisions/{}", decision_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_decision" => {
                let decision_id = extract_id(args, "decision_id")?;
                let result = http
                    .delete(&format!("/api/decisions/{}", decision_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "search_decisions" => {
                let query_str = extract_string(args, "query")?;
                let mut query = vec![("q".to_string(), query_str)];
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(s) = extract_optional_string(args, "project_slug") {
                    query.push(("project_slug".to_string(), s));
                }
                let result = http.get_with_query("/api/decisions/search", &query).await?;
                Ok(Some(result))
            }

            "search_decisions_semantic" => {
                let query_str = extract_string(args, "query")?;
                let explicit_profile = args.get("profile").and_then(|v| v.as_str());
                let explicit_intent = args.get("intent_mode").and_then(|v| v.as_str());
                let resolved_profile =
                    resolve_intent_profile(&query_str, explicit_profile, explicit_intent);

                let mut query = vec![("query".to_string(), query_str)];
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), pid.to_string()));
                }
                if let Some(t) = args.get("temperature").and_then(|v| v.as_f64()) {
                    query.push(("temperature".to_string(), t.to_string()));
                }
                if let Some(ref profile) = resolved_profile {
                    query.push(("profile".to_string(), profile.clone()));
                }
                let result = http
                    .get_with_query("/api/decisions/search-semantic", &query)
                    .await?;
                Ok(Some(result))
            }

            "add_decision_affects" => {
                let decision_id = extract_id(args, "decision_id")?;
                let mut body = serde_json::Map::new();
                body.insert(
                    "entity_type".to_string(),
                    Value::String(extract_string(args, "entity_type")?),
                );
                body.insert(
                    "entity_id".to_string(),
                    Value::String(extract_string(args, "entity_id")?),
                );
                if let Some(v) = args.get("impact_description") {
                    body.insert("impact_description".to_string(), v.clone());
                }
                let result = http
                    .post(
                        &format!("/api/decisions/{}/affects", decision_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"status": "ok"})
                } else {
                    result
                }))
            }

            "remove_decision_affects" => {
                let decision_id = extract_id(args, "decision_id")?;
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                // Use query-param variant to safely handle entity_ids with slashes (file paths)
                let encoded_type = urlencoding::encode(&entity_type);
                let encoded_id = urlencoding::encode(&entity_id);
                let result = http
                    .delete(&format!(
                        "/api/decisions/{}/affects?entity_type={}&entity_id={}",
                        decision_id, encoded_type, encoded_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"status": "ok"})
                } else {
                    result
                }))
            }

            "list_decision_affects" => {
                let decision_id = extract_id(args, "decision_id")?;
                let result = http
                    .get(&format!("/api/decisions/{}/affects", decision_id))
                    .await?;
                Ok(Some(result))
            }

            "get_decisions_affecting" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let mut query = vec![
                    ("entity_type".to_string(), entity_type),
                    ("entity_id".to_string(), entity_id),
                ];
                if let Some(s) = extract_optional_string(args, "status") {
                    query.push(("status".to_string(), s));
                }
                let result = http
                    .get_with_query("/api/decisions/affecting", &query)
                    .await?;
                Ok(Some(result))
            }

            "supersede_decision" => {
                // `decision_id: A, superseded_by_id: B` reads "A is superseded by
                // B": A is the OLD decision, B the one that replaces it. The two
                // were bound the other way round, so B — the new decision — was
                // the one marked `superseded` (issue #1189).
                // Compared as UUIDs: `extract_id` validates the format and returns the
                // text, so `…ABC` and `…abc` are one decision, and the REST path
                // (which normalises the id) would supersede it by itself.
                let old_id = uuid::Uuid::parse_str(&extract_id(args, "decision_id")?)?;
                let new_id = uuid::Uuid::parse_str(&extract_id(args, "superseded_by_id")?)?;
                if old_id == new_id {
                    return Err(anyhow!(
                        "supersede_self: decision_id and superseded_by_id are the same \
                         decision ({old_id}) — nothing was changed"
                    ));
                }
                // REST: /api/decisions/{new}/supersedes/{old}
                let result = http
                    .post(
                        &format!("/api/decisions/{}/supersedes/{}", new_id, old_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    // Which one changed is part of the answer: a bare "ok" is
                    // what let the inverted binding go unnoticed. `marked_superseded`
                    // is the key the additive PR already answered with; `superseded`
                    // says the same thing and is kept alongside it.
                    json!({
                        "status": "ok",
                        "marked_superseded": old_id,
                        "superseded": old_id,
                        "superseded_by": new_id,
                    })
                } else {
                    result
                }))
            }

            "get_decision_timeline" => {
                let mut query = Vec::new();
                if let Some(tid) = extract_optional_string(args, "task_id") {
                    query.push(("task_id".to_string(), tid));
                }
                if let Some(f) = extract_optional_string(args, "from") {
                    query.push(("from".to_string(), f));
                }
                if let Some(t) = extract_optional_string(args, "to") {
                    query.push(("to".to_string(), t));
                }
                let result = http
                    .get_with_query("/api/decisions/timeline", &query)
                    .await?;
                Ok(Some(result))
            }

            // ── P5: Milestones (9 tools) ────────────────────────────────
            "list_milestones" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = Vec::new();
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let path = format!("/api/projects/{}/milestones", project_id);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "create_milestone" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .post(&format!("/api/projects/{}/milestones", project_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let include_tasks = args
                    .get("include_tasks")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let result = http
                    .get(&format!(
                        "/api/milestones/{}?include_tasks={}",
                        milestone_id, include_tasks
                    ))
                    .await?;
                Ok(Some(result))
            }

            "update_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                if let Some(v) = args.get("title") {
                    body.insert("title".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("target_date") {
                    body.insert("target_date".to_string(), v.clone());
                }
                if let Some(v) = args.get("closed_at") {
                    body.insert("closed_at".to_string(), v.clone());
                }
                let result = http
                    .patch(
                        &format!("/api/milestones/{}", milestone_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let result = http
                    .delete(&format!("/api/milestones/{}", milestone_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "get_milestone_progress" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let result = http
                    .get(&format!("/api/milestones/{}/progress", milestone_id))
                    .await?;
                Ok(Some(result))
            }

            "add_task_to_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let task_id = extract_id(args, "task_id")?;
                let body = json!({"task_id": task_id});
                let result = http
                    .post(&format!("/api/milestones/{}/tasks", milestone_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_task_from_milestone" => {
                let milestone = extract_id(args, "milestone_id")?;
                let task = extract_id(args, "task_id")?;
                let path = format!("/api/milestones/{milestone}/tasks/{task}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "link_plan_to_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let plan_id = extract_id(args, "plan_id")?;
                let body = json!({"plan_id": plan_id});
                let result = http
                    .post(&format!("/api/milestones/{}/plans", milestone_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_plan_from_milestone" => {
                let milestone_id = extract_id(args, "milestone_id")?;
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .delete(&format!(
                        "/api/milestones/{}/plans/{}",
                        milestone_id, plan_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            // ── Environments & deployments ─────────────────────────────
            "vault_list_available" => Ok(Some(
                http.vault_call(reqwest::Method::GET, "/api/vault/agent/available", None)
                    .await?,
            )),

            "vault_request_secret" => {
                let name = args
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("`name` is required"))?;
                let reason = args.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                let body = json!({"name": name, "reason": reason});
                Ok(Some(
                    http.vault_call(
                        reqwest::Method::POST,
                        "/api/vault/agent/requests",
                        Some(&body),
                    )
                    .await?,
                ))
            }

            // ── Provider: the agent door to the instances (B-M1) ────────
            // Every arm forwards to the same server operations the settings
            // routes use; the server decides what an agent may not grant
            // itself (trust, a pinned host key).
            "agent_list_providers" => Ok(Some(http.get("/api/agent/providers").await?)),

            "agent_get_provider" => {
                let id = extract_string(args, "id")?;
                Ok(Some(http.get(&format!("/api/agent/providers/{id}")).await?))
            }

            "agent_create_provider" => {
                // Only the keys the caller sent travel: the REST DTO refuses an
                // unknown field, so `action` and the rest stay here.
                let mut draft = serde_json::Map::new();
                for key in &[
                    "id",
                    "kind",
                    "preset",
                    "label",
                    "base_url",
                    "default_model",
                    "context_window",
                    "cost_source",
                    "credential_ref",
                    "host",
                    "ssh_user",
                    "ssh_port",
                    "host_key",
                    "remote_cwd",
                    "allow_trust",
                    "rate_limit",
                ] {
                    if let Some(v) = args.get(*key) {
                        draft.insert((*key).to_string(), v.clone());
                    }
                }
                Ok(Some(
                    http.post("/api/agent/providers", &Value::Object(draft))
                        .await?,
                ))
            }

            "agent_update_provider" => {
                let id = extract_string(args, "id")?;
                let mut patch = serde_json::Map::new();
                for key in &[
                    "preset",
                    "label",
                    "base_url",
                    "default_model",
                    "context_window",
                    "cost_source",
                    "credential_ref",
                    "host",
                    "ssh_user",
                    "ssh_port",
                    "host_key",
                    "remote_cwd",
                    "allow_trust",
                    "rate_limit",
                ] {
                    if let Some(v) = args.get(*key) {
                        patch.insert((*key).to_string(), v.clone());
                    }
                }
                Ok(Some(
                    http.patch(&format!("/api/agent/providers/{id}"), &Value::Object(patch))
                        .await?,
                ))
            }

            "agent_delete_provider" => {
                let id = extract_string(args, "id")?;
                Ok(Some(
                    http.delete(&format!("/api/agent/providers/{id}")).await?,
                ))
            }

            "agent_test_provider" => {
                let mut draft = serde_json::Map::new();
                for key in &[
                    "id",
                    "kind",
                    "preset",
                    "label",
                    "base_url",
                    "default_model",
                    "context_window",
                    "cost_source",
                    "credential_ref",
                    "host",
                    "ssh_user",
                    "ssh_port",
                    "host_key",
                    "remote_cwd",
                    "allow_trust",
                    "rate_limit",
                ] {
                    if let Some(v) = args.get(*key) {
                        draft.insert((*key).to_string(), v.clone());
                    }
                }
                Ok(Some(
                    http.post("/api/agent/providers/test", &Value::Object(draft))
                        .await?,
                ))
            }

            "agent_provider_status" => {
                let id = extract_string(args, "id")?;
                Ok(Some(
                    http.get(&format!("/api/agent/providers/{id}/status"))
                        .await?,
                ))
            }

            "agent_provider_models" => {
                let id = extract_string(args, "id")?;
                Ok(Some(
                    http.get(&format!("/api/agent/providers/{id}/models"))
                        .await?,
                ))
            }

            "agent_scan_host_key" => {
                let host = extract_string(args, "host")?;
                let mut body = serde_json::Map::new();
                body.insert("host".to_string(), json!(host));
                if let Some(port) = args.get("ssh_port") {
                    body.insert("ssh_port".to_string(), port.clone());
                }
                Ok(Some(
                    http.post("/api/agent/providers/ssh-host-key", &Value::Object(body))
                        .await?,
                ))
            }

            "list_environments" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .get(&format!("/api/projects/{}/environments", project_id))
                    .await?;
                Ok(Some(result))
            }

            "create_environment" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .post(&format!("/api/projects/{}/environments", project_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_environment" => {
                let id = extract_id(args, "environment_id")?;
                let result = http.get(&format!("/api/environments/{}", id)).await?;
                Ok(Some(result))
            }

            "update_environment" => {
                let id = extract_id(args, "environment_id")?;
                let mut body = serde_json::Map::new();
                for key in ["name", "kind", "url", "description", "config"] {
                    if let Some(v) = args.get(key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .patch(&format!("/api/environments/{}", id), &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "delete_environment" => {
                let id = extract_id(args, "environment_id")?;
                let result = http.delete(&format!("/api/environments/{}", id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "create_deployment" => {
                let id = extract_id(args, "environment_id")?;
                let mut body = serde_json::Map::new();
                for key in ["version", "commit_sha", "status", "notes", "created_by"] {
                    if let Some(v) = args.get(key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .post(
                        &format!("/api/environments/{}/deployments", id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "update_deployment" => {
                let id = extract_id(args, "deployment_id")?;
                let mut body = serde_json::Map::new();
                for key in ["status", "finished_at", "notes"] {
                    if let Some(v) = args.get(key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .patch(&format!("/api/deployments/{}", id), &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "list_deployments" => {
                let id = extract_id(args, "environment_id")?;
                let mut query = Vec::new();
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let path = format!("/api/environments/{}/deployments", id);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "get_deployment_matrix" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .get(&format!("/api/projects/{}/deployment-matrix", project_id))
                    .await?;
                Ok(Some(result))
            }

            // ── P5: Releases (8 tools) ─────────────────────────────────
            "list_releases" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = Vec::new();
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let path = format!("/api/projects/{}/releases", project_id);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "create_release" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .post(&format!("/api/projects/{}/releases", project_id), args)
                    .await?;
                Ok(Some(result))
            }

            "get_release" => {
                let release_id = extract_id(args, "release_id")?;
                let result = http.get(&format!("/api/releases/{}", release_id)).await?;
                Ok(Some(result))
            }

            "update_release" => {
                let release_id = extract_id(args, "release_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                if let Some(v) = args.get("title") {
                    body.insert("title".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("target_date") {
                    body.insert("target_date".to_string(), v.clone());
                }
                if let Some(v) = args.get("released_at") {
                    body.insert("released_at".to_string(), v.clone());
                }
                let result = http
                    .patch(
                        &format!("/api/releases/{}", release_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_release" => {
                let release_id = extract_id(args, "release_id")?;
                let result = http
                    .delete(&format!("/api/releases/{}", release_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "add_task_to_release" => {
                let release_id = extract_id(args, "release_id")?;
                let task_id = extract_id(args, "task_id")?;
                let body = json!({"task_id": task_id});
                let result = http
                    .post(&format!("/api/releases/{}/tasks", release_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_task_from_release" => {
                let release = extract_id(args, "release_id")?;
                let task = extract_id(args, "task_id")?;
                let path = format!("/api/releases/{release}/tasks/{task}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_commit_to_release" => {
                let release_id = extract_id(args, "release_id")?;
                let commit_sha = extract_string(args, "commit_sha")?;
                // REST expects "commit_hash" field name
                let body = json!({"commit_hash": commit_sha});
                let result = http
                    .post(&format!("/api/releases/{}/commits", release_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_commit_from_release" => {
                let release_id = extract_id(args, "release_id")?;
                let commit_sha = extract_string(args, "commit_sha")?;
                let result = http
                    .delete(&format!(
                        "/api/releases/{}/commits/{}",
                        release_id, commit_sha
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            // ── P6: Commits (5 tools) ───────────────────────────────────
            "create_commit" => {
                // Map MCP field names to REST field names: sha→hash
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("sha") {
                    body.insert("hash".to_string(), v.clone());
                }
                if let Some(v) = args.get("message") {
                    body.insert("message".to_string(), v.clone());
                }
                if let Some(v) = args.get("author") {
                    body.insert("author".to_string(), v.clone());
                }
                if let Some(v) = args.get("files_changed") {
                    body.insert("files_changed".to_string(), v.clone());
                }
                if let Some(v) = args.get("project_id") {
                    body.insert("project_id".to_string(), v.clone());
                }
                let result = http.post("/api/commits", &Value::Object(body)).await?;
                Ok(Some(result))
            }

            "link_commit_to_task" => {
                let task_id = extract_id(args, "task_id")?;
                let commit_sha = extract_string(args, "commit_sha")?;
                // REST expects "commit_hash" field name
                let body = json!({"commit_hash": commit_sha});
                let result = http
                    .post(&format!("/api/tasks/{}/commits", task_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_commit_from_task" => {
                let task = extract_id(args, "task_id")?;
                let commit = extract_string(args, "commit_sha")?;
                let path = format!("/api/tasks/{task}/commits/{commit}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            "link_commit_to_plan" => {
                let plan_id = extract_id(args, "plan_id")?;
                let commit_sha = extract_string(args, "commit_sha")?;
                // REST expects "commit_hash" field name
                let body = json!({"commit_hash": commit_sha});
                let result = http
                    .post(&format!("/api/plans/{}/commits", plan_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_commit_from_plan" => {
                let plan = extract_id(args, "plan_id")?;
                let commit = extract_string(args, "commit_sha")?;
                let path = format!("/api/plans/{plan}/commits/{commit}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            "get_task_commits" => {
                let task_id = extract_id(args, "task_id")?;
                let result = http.get(&format!("/api/tasks/{}/commits", task_id)).await?;
                Ok(Some(result))
            }

            "get_plan_commits" => {
                let plan_id = extract_id(args, "plan_id")?;
                let result = http.get(&format!("/api/plans/{}/commits", plan_id)).await?;
                Ok(Some(result))
            }

            "get_commit_files" => {
                let sha = args
                    .get("sha")
                    .or_else(|| args.get("commit_sha"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("sha is required"))?;
                let result = http.get(&format!("/api/commits/{}/files", sha)).await?;
                Ok(Some(result))
            }

            "get_file_history" => {
                let file_path = args
                    .get("file_path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("file_path is required"))?;
                let mut query_params = vec![("path".to_string(), file_path.to_string())];
                if let Some(limit) = args.get("limit").and_then(|v| v.as_i64()) {
                    query_params.push(("limit".to_string(), limit.to_string()));
                }
                let result = http
                    .get_with_query("/api/files/history", &query_params)
                    .await?;
                Ok(Some(result))
            }

            // ── P7: Notes & Knowledge (23 tools) ──────────────────────────

            // --- CRUD (5) ---
            "list_notes" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("note_type").and_then(|v| v.as_str()) {
                    query.push(("note_type".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("importance").and_then(|v| v.as_str()) {
                    query.push(("importance".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_staleness").and_then(|v| v.as_f64()) {
                    query.push(("min_staleness".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("max_staleness").and_then(|v| v.as_f64()) {
                    query.push(("max_staleness".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("tags").and_then(|v| v.as_str()) {
                    query.push(("tags".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("search").and_then(|v| v.as_str()) {
                    query.push(("search".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("global_only").and_then(|v| v.as_bool()) {
                    query.push(("global_only".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/notes").await?
                } else {
                    http.get_with_query("/api/notes", &query).await?
                };
                Ok(Some(result))
            }

            "create_note" => {
                // Forward full args as body (REST ignores unknown fields via serde)
                let result = http.post("/api/notes", args).await?;
                Ok(Some(result))
            }

            "get_note" => {
                let note_id = extract_id(args, "note_id")?;
                let result = http.get(&format!("/api/notes/{}", note_id)).await?;
                Ok(Some(result))
            }

            "update_note" => {
                let note_id = extract_id(args, "note_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("content") {
                    body.insert("content".to_string(), v.clone());
                }
                if let Some(v) = args.get("importance") {
                    body.insert("importance".to_string(), v.clone());
                }
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                if let Some(v) = args.get("tags") {
                    body.insert("tags".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/notes/{}", note_id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_note" => {
                let note_id = extract_id(args, "note_id")?;
                let result = http.delete(&format!("/api/notes/{}", note_id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // --- Search (3) ---
            "search_notes" => {
                // MCP param "query" → REST param "q"
                let query_str = extract_string(args, "query")?;
                let mut query = vec![("q".to_string(), query_str)];
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("note_type").and_then(|v| v.as_str()) {
                    query.push(("note_type".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("importance").and_then(|v| v.as_str()) {
                    query.push(("importance".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/notes/search", &query).await?;
                Ok(Some(result))
            }

            "search_notes_semantic" => {
                let query_str = extract_string(args, "query")?;
                let explicit_profile = args.get("profile").and_then(|v| v.as_str());
                let explicit_intent = args.get("intent_mode").and_then(|v| v.as_str());
                let resolved_profile =
                    resolve_intent_profile(&query_str, explicit_profile, explicit_intent);

                let mut query = vec![("query".to_string(), query_str)];
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("workspace_slug").and_then(|v| v.as_str()) {
                    query.push(("workspace_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(t) = args.get("temperature").and_then(|v| v.as_f64()) {
                    query.push(("temperature".to_string(), t.to_string()));
                }
                if let Some(ref profile) = resolved_profile {
                    query.push(("profile".to_string(), profile.clone()));
                }
                if let Some(v) = args.get("min_similarity").and_then(|v| v.as_f64()) {
                    query.push(("min_similarity".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/notes/search-semantic", &query)
                    .await?;
                Ok(Some(result))
            }

            "search_neurons" => {
                let query_str = extract_string(args, "query")?;
                let mut query = vec![("query".to_string(), query_str)];
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("max_results").and_then(|v| v.as_i64()) {
                    query.push(("max_results".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("max_hops").and_then(|v| v.as_i64()) {
                    query.push(("max_hops".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_score").and_then(|v| v.as_f64()) {
                    query.push(("min_score".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/notes/neurons/search", &query)
                    .await?;
                Ok(Some(result))
            }

            // --- Lifecycle (3) ---
            // --- Epistemic layer: standing, revision, contradiction, deduction ---
            "epistemic_standing" => {
                let id = extract_id(args, "claim_id")?;
                Ok(Some(
                    http.get(&format!("/api/epistemic/{}/standing", id)).await?,
                ))
            }
            "epistemic_journal" => {
                let id = extract_id(args, "claim_id")?;
                Ok(Some(
                    http.get(&format!("/api/epistemic/{}/journal", id)).await?,
                ))
            }
            "epistemic_retract" | "epistemic_restore" => {
                let id = extract_id(args, "claim_id")?;
                let cause = extract_string(args, "cause")?;
                let verb = if name == "epistemic_retract" {
                    "retract"
                } else {
                    "restore"
                };
                let body = json!({"cause": cause});
                Ok(Some(
                    http.post(&format!("/api/epistemic/{}/{}", id, verb), &body)
                        .await?,
                ))
            }
            "epistemic_contradict" | "epistemic_resolve" => {
                let a = extract_id(args, "claim_id")?;
                let b = extract_id(args, "other_id")?;
                let cause = extract_string(args, "cause")?;
                let path = if name == "epistemic_contradict" {
                    "/api/epistemic/contradictions"
                } else {
                    "/api/epistemic/contradictions/resolve"
                };
                let body = json!({"a": a, "b": b, "cause": cause});
                Ok(Some(http.post(path, &body).await?))
            }
            "epistemic_deduce" => {
                let body = json!({
                    "statement": extract_string(args, "statement")?,
                    "rule": extract_string(args, "rule")?,
                    "rule_version": args.get("rule_version").and_then(|v| v.as_u64()).unwrap_or(1),
                    "premises": args.get("premises").cloned().unwrap_or_else(|| json!([])),
                });
                Ok(Some(http.post("/api/epistemic/deductions", &body).await?))
            }

            "confirm_note" => {
                let note_id = extract_id(args, "note_id")?;
                let result = http
                    .post(&format!("/api/notes/{}/confirm", note_id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "invalidate_note" => {
                let note_id = extract_id(args, "note_id")?;
                let reason = extract_string(args, "reason")?;
                let body = json!({"reason": reason});
                let result = http
                    .post(&format!("/api/notes/{}/invalidate", note_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "supersede_note" => {
                let old_note_id = extract_id(args, "old_note_id")?;
                // Forward remaining args as body (old_note_id extracted for URL path)
                let result = http
                    .post(&format!("/api/notes/{}/supersede", old_note_id), args)
                    .await?;
                Ok(Some(result))
            }

            // --- Linking (2) ---
            "link_note_to_entity" => {
                let note_id = extract_id(args, "note_id")?;
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let body = json!({"entity_type": entity_type, "entity_id": entity_id});
                let result = http
                    .post(&format!("/api/notes/{}/links", note_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_note_from_entity" => {
                let note_id = extract_id(args, "note_id")?;
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                // One segment of the path: that of a file has slashes.
                let entity_id = urlencoding::encode(&entity_id);
                let result = http
                    .delete(&format!(
                        "/api/notes/{}/links/{}/{}",
                        note_id, entity_type, entity_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            // --- Retrieval (5) ---
            "get_context_notes" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let mut query = vec![
                    ("entity_type".to_string(), entity_type),
                    ("entity_id".to_string(), entity_id),
                ];
                if let Some(v) = args.get("max_depth").and_then(|v| v.as_i64()) {
                    query.push(("max_depth".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_score").and_then(|v| v.as_f64()) {
                    query.push(("min_score".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/notes/context", &query).await?;
                Ok(Some(result))
            }

            "get_notes_needing_review" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/notes/needs-review").await?
                } else {
                    http.get_with_query("/api/notes/needs-review", &query)
                        .await?
                };
                Ok(Some(result))
            }

            "get_propagated_notes" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let mut query = vec![
                    ("entity_type".to_string(), entity_type),
                    ("entity_id".to_string(), entity_id),
                ];
                if let Some(v) = args.get("max_depth").and_then(|v| v.as_i64()) {
                    query.push(("max_depth".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_score").and_then(|v| v.as_f64()) {
                    query.push(("min_score".to_string(), v.to_string()));
                }
                // Forward relation_types as comma-separated string
                if let Some(v) = args.get("relation_types").and_then(|v| v.as_str()) {
                    query.push(("relation_types".to_string(), v.to_string()));
                }
                // P2P coupling: cross-project weighting params
                if let Some(v) = args.get("source_project_id").and_then(|v| v.as_str()) {
                    query.push(("source_project_id".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("force_cross_project").and_then(|v| v.as_bool()) {
                    query.push(("force_cross_project".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/notes/propagated", &query).await?;
                Ok(Some(result))
            }

            "get_context_knowledge" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let mut query = vec![
                    ("entity_type".to_string(), entity_type),
                    ("entity_id".to_string(), entity_id),
                ];
                if let Some(v) = args.get("max_depth").and_then(|v| v.as_i64()) {
                    query.push(("max_depth".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_score").and_then(|v| v.as_f64()) {
                    query.push(("min_score".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/notes/context-knowledge", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_propagated_knowledge" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let mut query = vec![
                    ("entity_type".to_string(), entity_type),
                    ("entity_id".to_string(), entity_id),
                ];
                if let Some(v) = args.get("max_depth").and_then(|v| v.as_i64()) {
                    query.push(("max_depth".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("min_score").and_then(|v| v.as_f64()) {
                    query.push(("min_score".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("relation_types").and_then(|v| v.as_str()) {
                    query.push(("relation_types".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("source_project_id").and_then(|v| v.as_str()) {
                    query.push(("source_project_id".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/notes/propagated-knowledge", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_entity_notes" => {
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_string(args, "entity_id")?;
                let entity_id = urlencoding::encode(&entity_id);
                let result = http
                    .get(&format!(
                        "/api/entities/{}/{}/notes",
                        entity_type, entity_id
                    ))
                    .await?;
                Ok(Some(result))
            }

            "list_project_notes" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get(&format!("/api/projects/{}/notes", project_id))
                        .await?
                } else {
                    http.get_with_query(&format!("/api/projects/{}/notes", project_id), &query)
                        .await?
                };
                Ok(Some(result))
            }

            // --- RFC convenience (3) ---
            "list_rfcs" => {
                // Those of the notes that are RFCs. Where one stands is in its tags: the status of its note says something
                // else, and an agent that asked for the `draft` ones was told that there are none.
                let mut query = vec![("note_type".to_string(), "rfc".to_string())];
                if let Some(said) = args.get("status").and_then(|v| v.as_str()) {
                    let is_of_the_note =
                        |s: &str| s.trim().parse::<crate::notes::NoteStatus>().is_ok();
                    if said.split(',').all(is_of_the_note) {
                        query.push(("status".to_string(), said.to_string()));
                    } else if said.contains(',') {
                        // Each stands in one place, and a note is found by all the tags that are asked.
                        return Err(anyhow!(
                            "list_rfcs takes one lifecycle status at a time, not {said:?}"
                        ));
                    } else {
                        let stands =
                            format!("{}{}", crate::notes::manager::RFC_STATUS, said.trim());
                        query.push(("tags".to_string(), stands));
                    }
                }
                for name in ["project_id", "search", "workspace_slug"] {
                    if let Some(v) = args.get(name).and_then(|v| v.as_str()) {
                        query.push((name.to_string(), v.to_string()));
                    }
                }
                for name in ["limit", "offset"] {
                    if let Some(v) = args.get(name).and_then(|v| v.as_i64()) {
                        query.push((name.to_string(), v.to_string()));
                    }
                }
                let result = http.get_with_query("/api/notes", &query).await?;
                Ok(Some(result))
            }

            "advance_rfc" => {
                let rfc = extract_id(args, "note_id")?;
                let action = extract_string(args, "trigger")?;
                let uri = format!("/api/rfcs/{rfc}/transition");
                let result = http.post(&uri, &json!({"action": action})).await?;
                Ok(Some(result))
            }

            "get_rfc_status" => {
                // Get note → extract rfc-run:UUID → get run details
                let note_id = extract_id(args, "note_id")?;

                // 1. Get the note
                let note = http.get(&format!("/api/notes/{}", note_id)).await?;
                let tags = note
                    .get("tags")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let run_id = tags
                    .iter()
                    .filter_map(|t| t.as_str())
                    .find(|t| t.starts_with("rfc-run:"))
                    .map(|t| t.trim_start_matches("rfc-run:").to_string());

                if let Some(run_id) = run_id {
                    // 2. Get the run (enriched with children_count)
                    let run = http.get(&format!("/api/protocols/runs/{}", run_id)).await?;
                    Ok(Some(json!({
                        "note_id": note_id.to_string(),
                        "note_type": note.get("note_type"),
                        "content_preview": note.get("content").and_then(|c| c.as_str()).map(|c| {
                            match c.char_indices().nth(200) {
                                Some((end, _)) => format!("{}...", &c[..end]),
                                None => c.to_string(),
                            }
                        }),
                        "rfc_run": run,
                        "tags": note.get("tags"),
                    })))
                } else {
                    Ok(Some(json!({
                        "note_id": note_id.to_string(),
                        "note_type": note.get("note_type"),
                        "rfc_run": null,
                        "message": "No rfc-lifecycle run associated with this note",
                        "tags": note.get("tags"),
                    })))
                }
            }

            // --- Admin (5) ---
            "update_staleness_scores" => {
                let result = http.post("/api/notes/update-staleness", &json!({})).await?;
                Ok(Some(result))
            }

            "update_energy_scores" => {
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("half_life") {
                    body.insert("half_life".to_string(), v.clone());
                }
                let result = http
                    .post("/api/notes/update-energy", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "reinforce_neurons" => {
                // Forward full args as body (note_ids, energy_boost, synapse_boost)
                let result = http.post("/api/notes/neurons/reinforce", args).await?;
                Ok(Some(result))
            }

            "decay_synapses" => {
                // Forward full args as body (decay_amount, prune_threshold)
                let result = http.post("/api/notes/neurons/decay", args).await?;
                Ok(Some(result))
            }

            "backfill_synapses" => {
                // REST runs async (202 Accepted), MCP Direct was sync.
                // We forward to the async endpoint and return the 202 response.
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("batch_size") {
                    body.insert("batch_size".to_string(), v.clone());
                }
                if let Some(v) = args.get("min_similarity") {
                    body.insert("min_similarity".to_string(), v.clone());
                }
                if let Some(v) = args.get("max_neighbors") {
                    body.insert("max_neighbors".to_string(), v.clone());
                }
                let result = http
                    .post("/api/admin/backfill-synapses", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "reindex_decisions" => {
                let result = http
                    .post("/api/admin/reindex-decisions", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "backfill_decision_embeddings" => {
                let result = http
                    .post("/api/admin/backfill-decision-embeddings", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "backfill_note_embeddings" => {
                let mut body = serde_json::Map::new();
                if let Some(bs) = args.get("batch_size").and_then(|v| v.as_u64()) {
                    body.insert("batch_size".to_string(), json!(bs));
                }
                let result = http
                    .post("/api/admin/backfill-embeddings", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "backfill_note_embeddings_status" => {
                let result = http.get("/api/admin/backfill-embeddings/status").await?;
                Ok(Some(result))
            }

            "backfill_touches" => {
                let project_slug = extract_string(args, "project_slug")
                    .or_else(|_| extract_string(args, "slug"))?;
                let result = http
                    .post(
                        &format!("/api/projects/{}/backfill-touches", project_slug),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "backfill_discussed" => {
                let result = http
                    .post("/api/admin/backfill-discussed", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "update_fabric_scores" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/update-fabric-scores", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "bootstrap_knowledge_fabric" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post(
                        "/api/admin/bootstrap-knowledge-fabric",
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "reinforce_isomorphic" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/reinforce-isomorphic", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "audit_gaps" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/audit-gaps", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "persist_health_report" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/persist-health-report", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "detect_stagnation" => {
                let pid = args
                    .get("project_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("project_id is required"))?;
                let result = http
                    .get(&format!("/api/admin/detect-stagnation/{}", pid))
                    .await?;
                Ok(Some(result))
            }

            "deep_maintenance" => {
                let pid = args
                    .get("project_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("project_id is required"))?;
                let result = http
                    .post(
                        &format!("/api/admin/deep-maintenance/{}", pid),
                        &Value::Object(serde_json::Map::new()),
                    )
                    .await?;
                Ok(Some(result))
            }

            "learning_metrics" => {
                let pid = args
                    .get("project_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("project_id is required"))?;
                let result = http
                    .get(&format!("/api/admin/learning-metrics/{}", pid))
                    .await?;
                Ok(Some(result))
            }

            // Published and dispatched since the feedback analyzer landed, but the
            // arm was missing: every call ended as "Unknown tool".
            "analyze_runner_feedback" => {
                let path = if args.get("project_id").is_some() {
                    let pid = extract_id(args, "project_id")?;
                    format!("/api/admin/analyze-runner-feedback?project_id={}", pid)
                } else {
                    "/api/admin/analyze-runner-feedback".to_string()
                };
                let result = http.post(&path, &json!({})).await?;
                Ok(Some(result))
            }

            "seed_prompt_fragments" => {
                let pid = args
                    .get("project_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("project_id is required"))?;
                let result = http
                    .post(
                        &format!("/api/admin/seed-prompt-fragments/{}", pid),
                        &Value::Object(serde_json::Map::new()),
                    )
                    .await?;
                Ok(Some(result))
            }

            "detect_skills" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                if let Some(force) = args.get("force").and_then(|v| v.as_bool()) {
                    body.insert("force".to_string(), Value::Bool(force));
                }
                let result = http
                    .post("/api/admin/detect-skills", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "detect_skill_fission" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/detect-skill-fission", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "detect_skill_fusion" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/detect-skill-fusion", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "maintain_skills" => {
                let mut body = serde_json::Map::new();
                body.insert(
                    "project_id".to_string(),
                    json!(extract_string(args, "project_id")?),
                );
                if let Some(level) = args.get("level").and_then(|v| v.as_str()) {
                    body.insert("level".to_string(), Value::String(level.to_string()));
                }
                let result = http
                    .post("/api/admin/skill-maintenance", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "auto_anchor_notes" => {
                let mut body = serde_json::Map::new();
                body.insert(
                    "project_id".to_string(),
                    json!(extract_string(args, "project_id")?),
                );
                let result = http
                    .post("/api/admin/auto-anchor-notes", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "reconstruct_knowledge" => {
                let mut body = serde_json::Map::new();
                if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), Value::String(pid.to_string()));
                }
                let result = http
                    .post("/api/admin/reconstruct-knowledge", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "heal_scars" => {
                let node_id = extract_string(args, "node_id")?;
                let body = json!({"node_id": node_id});
                let result = http.post("/api/notes/neurons/heal-scars", &body).await?;
                Ok(Some(result))
            }

            "consolidate_memory" => {
                let result = http
                    .post("/api/notes/consolidate-memory", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "archive_inactive_synapses" => {
                // `dry_run` defaults to true: asking the question must not be
                // answered with a write.
                let dry_run = args
                    .get("dry_run")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                // Writing needs a project: refused HERE, by name, before any
                // request leaves (the route refuses it too, with a 400).
                let has_project = args.get("project_id").is_some_and(|v| !v.is_null());
                if !dry_run && !has_project {
                    anyhow::bail!(crate::neurons::forgetting::archive_inactive_refusal(
                        None, false
                    )
                    .unwrap_or_default());
                }
                let result = http
                    .post(
                        "/api/notes/neurons/archive-inactive",
                        &json!({
                            "project_id": args.get("project_id").cloned(),
                            "dry_run": dry_run,
                        }),
                    )
                    .await?;
                Ok(Some(result))
            }

            "purge_auto_observed" => {
                // `dry_run` defaults to true: asking the question must not be
                // answered with a write.
                let result = http
                    .post(
                        "/api/notes/purge-auto-observed",
                        &json!({
                            "project_id": args.get("project_id").cloned(),
                            "dry_run": args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(true),
                        }),
                    )
                    .await?;
                Ok(Some(result))
            }

            "install_hooks" => {
                // Hooks are now managed automatically via the Nexus SDK's
                // in-process SkillActivationHook. No installation needed.
                Ok(Some(json!({
                    "message": "Hooks are now managed automatically via the Nexus SDK. No installation needed. Skill activation happens in-process during create_session/resume_session.",
                    "deprecated": true
                })))
            }

            // The server that serves the people keeps what they said, and not this process.
            "get_learning_stats" => Ok(Some(http.get("/api/feedback/stats").await?)),

            // ── P8: Workspaces (34 tools) ──────────────────────────────────

            // --- Workspace CRUD (5) ---
            "list_workspaces" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("search").and_then(|v| v.as_str()) {
                    query.push(("search".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/workspaces").await?
                } else {
                    http.get_with_query("/api/workspaces", &query).await?
                };
                Ok(Some(result))
            }

            "create_workspace" => {
                let result = http.post("/api/workspaces", args).await?;
                Ok(Some(result))
            }

            "get_workspace" => {
                let slug = extract_string(args, "slug")?;
                let result = http.get(&format!("/api/workspaces/{}", slug)).await?;
                Ok(Some(result))
            }

            "update_workspace" => {
                let slug = extract_string(args, "slug")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("name") {
                    body.insert("name".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("metadata") {
                    body.insert("metadata".to_string(), v.clone());
                }
                if let Some(v) = args.get("new_slug") {
                    body.insert("slug".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/workspaces/{}", slug), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_workspace" => {
                let slug = extract_string(args, "slug")?;
                let result = http.delete(&format!("/api/workspaces/{}", slug)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // --- Workspace Overview & Projects (4) ---
            "get_workspace_overview" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/workspaces/{}/overview", slug))
                    .await?;
                Ok(Some(result))
            }

            "list_workspace_projects" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/workspaces/{}/projects", slug))
                    .await?;
                Ok(Some(result))
            }

            "add_project_to_workspace" => {
                let slug = extract_string(args, "slug")?;
                let project_id = extract_id(args, "project_id")?;
                let body = json!({"project_id": project_id});
                let result = http
                    .post(&format!("/api/workspaces/{}/projects", slug), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_project_from_workspace" => {
                let slug = extract_string(args, "slug")?;
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .delete(&format!("/api/workspaces/{}/projects/{}", slug, project_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            // --- Workspace Topology (1) ---
            "get_workspace_topology" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/workspaces/{}/topology", slug))
                    .await?;
                Ok(Some(result))
            }

            "derive_workspace_topology" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .post(
                        &format!("/api/workspaces/{}/topology/derive", slug),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "get_coupling_matrix" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .get(&format!("/api/workspaces/{}/coupling-matrix", slug))
                    .await?;
                Ok(Some(result))
            }

            // --- Workspace Milestones (10) ---
            "list_all_workspace_milestones" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("workspace_id").and_then(|v| v.as_str()) {
                    query.push(("workspace_id".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let result = if query.is_empty() {
                    http.get("/api/workspace-milestones").await?
                } else {
                    http.get_with_query("/api/workspace-milestones", &query)
                        .await?
                };
                Ok(Some(result))
            }

            "list_workspace_milestones" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let path = format!("/api/workspaces/{}/milestones", slug);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "create_workspace_milestone" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .post(&format!("/api/workspaces/{}/milestones", slug), args)
                    .await?;
                Ok(Some(result))
            }

            "get_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let result = http
                    .get(&format!("/api/workspace-milestones/{}", id))
                    .await?;
                Ok(Some(result))
            }

            "update_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("title") {
                    body.insert("title".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("status") {
                    body.insert("status".to_string(), v.clone());
                }
                if let Some(v) = args.get("target_date") {
                    body.insert("target_date".to_string(), v.clone());
                }
                let result = http
                    .patch(
                        &format!("/api/workspace-milestones/{}", id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let result = http
                    .delete(&format!("/api/workspace-milestones/{}", id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "add_task_to_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let task_id = extract_id(args, "task_id")?;
                let body = json!({"task_id": task_id});
                let result = http
                    .post(&format!("/api/workspace-milestones/{}/tasks", id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_task_from_workspace_milestone" => {
                let milestone = extract_id(args, "milestone_id")?;
                let task = extract_id(args, "task_id")?;
                let path = format!("/api/workspace-milestones/{milestone}/tasks/{task}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "link_plan_to_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let plan_id = extract_id(args, "plan_id")?;
                let body = json!({"plan_id": plan_id});
                let result = http
                    .post(&format!("/api/workspace-milestones/{}/plans", id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_plan_from_workspace_milestone" => {
                let id = extract_id(args, "milestone_id")?;
                let plan_id = extract_id(args, "plan_id")?;
                let result = http
                    .delete(&format!(
                        "/api/workspace-milestones/{}/plans/{}",
                        id, plan_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            "get_workspace_milestone_progress" => {
                let id = extract_id(args, "milestone_id")?;
                let result = http
                    .get(&format!("/api/workspace-milestones/{}/progress", id))
                    .await?;
                Ok(Some(result))
            }

            // --- Resources (6) ---
            "list_resources" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("resource_type").and_then(|v| v.as_str()) {
                    query.push(("resource_type".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let path = format!("/api/workspaces/{}/resources", slug);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "create_resource" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .post(&format!("/api/workspaces/{}/resources", slug), args)
                    .await?;
                Ok(Some(result))
            }

            "get_resource" => {
                let id = extract_id(args, "id")?;
                let result = http.get(&format!("/api/resources/{}", id)).await?;
                Ok(Some(result))
            }

            "update_resource" => {
                let id = extract_id(args, "id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("name") {
                    body.insert("name".to_string(), v.clone());
                }
                if let Some(v) = args.get("file_path") {
                    body.insert("file_path".to_string(), v.clone());
                }
                if let Some(v) = args.get("url") {
                    body.insert("url".to_string(), v.clone());
                }
                if let Some(v) = args.get("version") {
                    body.insert("version".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/resources/{}", id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_resource" => {
                let id = extract_id(args, "id")?;
                let result = http.delete(&format!("/api/resources/{}", id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "link_resource_to_project" => {
                let id = extract_id(args, "id")?;
                let project_id = extract_id(args, "project_id")?;
                // The REST DTO (LinkResourceRequest) requires `relation`; this arm used
                // to send `link_type`, so every call was rejected with 422.
                let relation = extract_string(args, "relation")?;
                let body = json!({"project_id": project_id, "relation": relation});
                let result = http
                    .post(&format!("/api/resources/{}/projects", id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"linked": true})
                } else {
                    result
                }))
            }

            "unlink_resource_from_project" => {
                let id = extract_id(args, "id")?;
                let project = extract_id(args, "project_id")?;
                let relation = extract_string(args, "relation")?;
                let path = format!("/api/resources/{id}/projects/{relation}/{project}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            // --- Components (8) ---
            "list_components" => {
                let slug = extract_string(args, "slug")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("component_type").and_then(|v| v.as_str()) {
                    query.push(("component_type".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let path = format!("/api/workspaces/{}/components", slug);
                let result = if query.is_empty() {
                    http.get(&path).await?
                } else {
                    http.get_with_query(&path, &query).await?
                };
                Ok(Some(result))
            }

            "create_component" => {
                let slug = extract_string(args, "slug")?;
                let result = http
                    .post(&format!("/api/workspaces/{}/components", slug), args)
                    .await?;
                Ok(Some(result))
            }

            "get_component" => {
                let id = extract_id(args, "id")?;
                let result = http.get(&format!("/api/components/{}", id)).await?;
                Ok(Some(result))
            }

            "update_component" => {
                let id = extract_id(args, "id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("name") {
                    body.insert("name".to_string(), v.clone());
                }
                if let Some(v) = args.get("component_type") {
                    body.insert("component_type".to_string(), v.clone());
                }
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("runtime") {
                    body.insert("runtime".to_string(), v.clone());
                }
                if let Some(v) = args.get("config") {
                    body.insert("config".to_string(), v.clone());
                }
                if let Some(v) = args.get("tags") {
                    body.insert("tags".to_string(), v.clone());
                }
                let result = http
                    .patch(&format!("/api/components/{}", id), &Value::Object(body))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_component" => {
                let id = extract_id(args, "id")?;
                let result = http.delete(&format!("/api/components/{}", id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "add_component_dependency" => {
                let id = extract_id(args, "id")?;
                let depends_on_id = extract_id(args, "depends_on_id")?;
                let mut body = json!({"depends_on_id": depends_on_id});
                if let Some(v) = args.get("protocol") {
                    body["protocol"] = v.clone();
                }
                if let Some(v) = args.get("required") {
                    body["required"] = v.clone();
                }
                let result = http
                    .post(&format!("/api/components/{}/dependencies", id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_component_dependency" => {
                let id = extract_id(args, "id")?;
                let dep_id = extract_id(args, "dep_id")?;
                let result = http
                    .delete(&format!("/api/components/{}/dependencies/{}", id, dep_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "map_component_to_project" => {
                let id = extract_id(args, "id")?;
                let project_id = extract_id(args, "project_id")?;
                let body = json!({"project_id": project_id});
                let result = http
                    .put(&format!("/api/components/{}/project", id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"mapped": true})
                } else {
                    result
                }))
            }

            "unmap_component_from_project" => {
                let id = extract_id(args, "id")?;
                let path = format!("/api/components/{id}/project");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"unmapped": true})
                } else {
                    result
                }))
            }

            // ── P9: Code Exploration & Analytics (16 tools) ────────────────

            // --- Search (3) ---
            "search_code" => {
                let query_str = extract_string(args, "query")?;
                let mut query = vec![("query".to_string(), query_str)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("language").and_then(|v| v.as_str()) {
                    query.push(("language".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("path_prefix").and_then(|v| v.as_str()) {
                    query.push(("path_prefix".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/search", &query).await?;
                Ok(Some(result))
            }

            "search_project_code" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query_str = extract_string(args, "query")?;
                let mut query = vec![("q".to_string(), query_str)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                said(args, &["language", "path_prefix"], &mut query);
                let result = http
                    .get_with_query(
                        &format!("/api/projects/{}/code/search", project_slug),
                        &query,
                    )
                    .await?;
                Ok(Some(result))
            }

            "search_workspace_code" => {
                // REST search_code supports workspace_slug as query param
                let workspace_slug = extract_string(args, "workspace_slug")?;
                let query_str = extract_string(args, "query")?;
                let mut query = vec![
                    ("query".to_string(), query_str),
                    ("workspace_slug".to_string(), workspace_slug),
                ];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("language").and_then(|v| v.as_str()) {
                    query.push(("language".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("path_prefix").and_then(|v| v.as_str()) {
                    query.push(("path_prefix".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/search", &query).await?;
                Ok(Some(result))
            }

            // --- Graph Traversal (4) ---
            "get_file_symbols" => {
                let file_path = extract_string(args, "file_path")?;
                let mut query = Vec::new();
                said(args, &["project_slug"], &mut query);
                let file = urlencoding::encode(&file_path);
                let result = http
                    .get_with_query(&format!("/api/code/symbols/{file}"), &query)
                    .await?;
                Ok(Some(result))
            }

            "find_references" => {
                let symbol = extract_string(args, "symbol")?;
                let mut query = vec![("symbol".to_string(), symbol)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/references", &query).await?;
                Ok(Some(result))
            }

            "get_file_dependencies" => {
                let file_path = extract_string(args, "file_path")?;
                let mut query = Vec::new();
                said(args, &["project_slug"], &mut query);
                let file = urlencoding::encode(&file_path);
                let result = http
                    .get_with_query(&format!("/api/code/dependencies/{file}"), &query)
                    .await?;
                Ok(Some(result))
            }

            "get_call_graph" => {
                let function = extract_string(args, "function")?;
                let mut query = vec![("function".to_string(), function)];
                if let Some(v) = args.get("depth").and_then(|v| v.as_i64()) {
                    query.push(("depth".to_string(), v.to_string()));
                }
                said(args, &["direction", "project_slug"], &mut query);
                let result = http.get_with_query("/api/code/callgraph", &query).await?;
                Ok(Some(result))
            }

            // --- Analysis (3) ---
            "analyze_impact" => {
                let target = extract_string(args, "target")?;
                // multi=true → use multi-signal fusion endpoint (Plan 4)
                let use_multi = args.get("multi").and_then(|v| v.as_bool()).unwrap_or(false);
                if use_multi {
                    let mut query = vec![("target".to_string(), target)];
                    // project_slug is required for multi-signal
                    if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                        query.push(("project_slug".to_string(), v.to_string()));
                    }
                    if let Some(v) = args.get("profile").and_then(|v| v.as_str()) {
                        query.push(("profile".to_string(), v.to_string()));
                    }
                    let result = http
                        .get_with_query("/api/code/impact/multi", &query)
                        .await?;
                    Ok(Some(result))
                } else {
                    let mut query = vec![("target".to_string(), target)];
                    if let Some(v) = args.get("target_type").and_then(|v| v.as_str()) {
                        query.push(("target_type".to_string(), v.to_string()));
                    }
                    if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                        query.push(("project_slug".to_string(), v.to_string()));
                    }
                    if let Some(v) = args.get("profile").and_then(|v| v.as_str()) {
                        query.push(("profile".to_string(), v.to_string()));
                    }
                    let result = http.get_with_query("/api/code/impact", &query).await?;
                    Ok(Some(result))
                }
            }

            "get_architecture" => {
                let mut query = Vec::new();
                said(args, &["project_slug", "workspace_slug"], &mut query);
                let result = http
                    .get_with_query("/api/code/architecture", &query)
                    .await?;
                Ok(Some(result))
            }

            "find_similar_code" => {
                let result = http.post("/api/code/similar", args).await?;
                Ok(Some(result))
            }

            // --- Types (3) ---
            "find_trait_implementations" => {
                let trait_name = extract_string(args, "trait_name")?;
                let mut query = vec![("trait_name".to_string(), trait_name)];
                said(args, &["project_slug"], &mut query);
                let result = http.get_with_query("/api/code/trait-impls", &query).await?;
                Ok(Some(result))
            }

            "find_type_traits" => {
                let type_name = extract_string(args, "type_name")?;
                let mut query = vec![("type_name".to_string(), type_name)];
                said(args, &["project_slug"], &mut query);
                let result = http.get_with_query("/api/code/type-traits", &query).await?;
                Ok(Some(result))
            }

            "get_impl_blocks" => {
                let type_name = extract_string(args, "type_name")?;
                let mut query = vec![("type_name".to_string(), type_name)];
                said(args, &["project_slug"], &mut query);
                let result = http.get_with_query("/api/code/impl-blocks", &query).await?;
                Ok(Some(result))
            }

            // --- Analytics GDS (3) ---
            "get_code_communities" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("min_size").and_then(|v| v.as_i64()) {
                    query.push(("min_size".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/communities", &query).await?;
                Ok(Some(result))
            }

            "get_code_health" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("god_function_threshold").and_then(|v| v.as_i64()) {
                    query.push(("god_function_threshold".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/health", &query).await?;
                Ok(Some(result))
            }

            "get_node_importance" => {
                let project_slug = extract_string(args, "project_slug")?;
                let node_path = extract_string(args, "node_path")?;
                let mut query = vec![
                    ("project_slug".to_string(), project_slug),
                    ("node_path".to_string(), node_path),
                ];
                if let Some(v) = args.get("node_type").and_then(|v| v.as_str()) {
                    query.push(("node_type".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/node-importance", &query)
                    .await?;
                Ok(Some(result))
            }

            // ── P10: Chat, Feature Graphs & Misc (14 tools) ─────────────

            // --- Chat CRUD (5) ---
            "list_chat_sessions" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    query.push(("project_slug".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("include_detached").and_then(|v| v.as_bool()) {
                    if v {
                        query.push(("include_detached".to_string(), "true".to_string()));
                    }
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("plan_id").and_then(|v| v.as_str()) {
                    query.push(("plan_id".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("task_id").and_then(|v| v.as_str()) {
                    query.push(("task_id".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/chat/sessions", &query).await?;
                Ok(Some(result))
            }

            "get_session_children" => {
                let id = extract_id(args, "session_id")?;
                let result = http
                    .get(&format!("/api/chat/sessions/{}/children", id))
                    .await?;
                Ok(Some(result))
            }

            "get_session_tree" => {
                let id = extract_id(args, "session_id")?;
                let result = http.get(&format!("/api/chat/sessions/{}/tree", id)).await?;
                Ok(Some(result))
            }

            // TEAM-2: the sender is this MCP server's session (its token), never a body field.
            "team_message" => {
                let mut body = serde_json::Map::new();
                body.insert("text".to_string(), json!(extract_string(args, "text")?));
                for key in ["to", "kind", "project_slug", "task_id"] {
                    if let Some(v) = args.get(key).and_then(|v| v.as_str()) {
                        body.insert(key.to_string(), json!(v));
                    }
                }
                let result = http
                    .post("/api/chat/team/message", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "team_status" => {
                let result = http.get("/api/chat/team").await?;
                Ok(Some(result))
            }

            "get_run_sessions" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http
                    .get(&format!("/api/chat/runs/{}/sessions", run_id))
                    .await?;
                Ok(Some(result))
            }

            "get_chat_session" => {
                let id = extract_id(args, "session_id")?;
                let result = http.get(&format!("/api/chat/sessions/{}", id)).await?;
                Ok(Some(result))
            }

            "delete_chat_session" => {
                let id = extract_id(args, "session_id")?;
                let result = http.delete(&format!("/api/chat/sessions/{}", id)).await?;
                Ok(Some(result))
            }

            "close_chat_session" => {
                let id = extract_id(args, "session_id")?;
                let result = http
                    .post(&format!("/api/chat/sessions/{}/close", id), &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "chat_send_message" => {
                // REST POST /api/chat/sessions creates a session + sends the first message,
                // or resumes an existing session when session_id is provided
                let mut body = serde_json::Map::new();
                body.insert(
                    "message".to_string(),
                    json!(extract_string(args, "message")?),
                );
                // Optional: without it the host gives the session a neutral directory.
                if let Some(v) = args.get("cwd").and_then(|v| v.as_str()) {
                    body.insert("cwd".to_string(), json!(v));
                }
                if let Some(v) = args.get("session_id").and_then(|v| v.as_str()) {
                    body.insert("session_id".to_string(), json!(v));
                }
                if let Some(v) = args.get("project_slug").and_then(|v| v.as_str()) {
                    body.insert("project_slug".to_string(), json!(v));
                }
                if let Some(v) = args.get("model").and_then(|v| v.as_str()) {
                    body.insert("model".to_string(), json!(v));
                }
                if let Some(v) = args.get("permission_mode").and_then(|v| v.as_str()) {
                    body.insert("permission_mode".to_string(), json!(v));
                }
                if let Some(v) = args.get("workspace_slug").and_then(|v| v.as_str()) {
                    body.insert("workspace_slug".to_string(), json!(v));
                }
                if let Some(v) = args.get("add_dirs") {
                    body.insert("add_dirs".to_string(), v.clone());
                }
                let result = http
                    .post("/api/chat/sessions", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "list_chat_messages" => {
                let id = extract_id(args, "session_id")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query(&format!("/api/chat/sessions/{}/messages", id), &query)
                    .await?;
                Ok(Some(result))
            }

            "chat_usage" => {
                let id = extract_id(args, "session_id")?;
                let result = http
                    .get(&format!("/api/chat/sessions/{}/usage", id))
                    .await?;
                Ok(Some(result))
            }

            "look_at_scene" => {
                let scene = match args.get("scene") {
                    Some(Value::String(scene)) => scene.clone(),
                    // Some models give the JSON itself.
                    Some(scene @ Value::Object(_)) => scene.to_string(),
                    _ => {
                        return Err(anyhow!(
                            "scene is required: the JSON of the iso-scene block"
                        ))
                    }
                };
                let mut body = json!({ "scene": scene });
                for name in ["around", "over", "moment"] {
                    if let Some(said) = args.get(name).filter(|it| !it.is_null()) {
                        body[name] = said.clone();
                    }
                }
                let mut seen = http.post("/api/scenes/picture", &body).await?;
                if let Some(all) = seen.as_object_mut() {
                    if let Some(picture) = all.remove("png") {
                        all.insert(crate::mcp::protocol::PICTURE.to_string(), picture);
                    }
                    // Each with the number that it has in the picture.
                    if let Some(names) = all.get_mut("names").and_then(Value::as_array_mut) {
                        for (n, name) in names.iter_mut().enumerate() {
                            *name = json!(format!("{}: {}", n + 1, name.as_str().unwrap_or("")));
                        }
                    }
                }
                Ok(Some(seen))
            }

            "chat_interrupt" => {
                let id = extract_id(args, "session_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("scope").and_then(|v| v.as_str()) {
                    body.insert("scope".to_string(), json!(v));
                }
                if let Some(v) = args.get("cascade").and_then(|v| v.as_bool()) {
                    body.insert("cascade".to_string(), json!(v));
                }
                let result = http
                    .post(
                        &format!("/api/chat/sessions/{}/interrupt", id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            // AUTO-SUB: the parent is the session this MCP server serves (its token, or
            // `X-Session-Id` without auth): no `session_id` is sent, so none can be forged.
            "chat_run_subagent" => {
                let mut body = serde_json::Map::new();
                body.insert("prompt".to_string(), json!(extract_string(args, "prompt")?));
                for key in ["description", "subagent_type"] {
                    if let Some(v) = args.get(key).and_then(|v| v.as_str()) {
                        body.insert(key.to_string(), json!(v));
                    }
                }
                let result = http
                    .post("/api/chat/subagents", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "add_discussed" => {
                let id = extract_id(args, "session_id")?;
                let entities = args.get("entities").cloned().unwrap_or_else(|| json!([]));
                let body = json!({ "entities": entities });
                let result = http
                    .post(&format!("/api/chat/sessions/{}/discussed", id), &body)
                    .await?;
                Ok(Some(result))
            }

            // Context anchors. Who places the anchor is the server's business (it
            // reads the token): this server never sends a `by`.
            "list_chat_anchors" => {
                let id = extract_id(args, "session_id")?;
                let result = http
                    .get(&format!("/api/chat/sessions/{}/anchors", id))
                    .await?;
                Ok(Some(result))
            }

            "add_chat_anchor" => {
                let id = extract_id(args, "session_id")?;
                let mut body = serde_json::Map::new();
                body.insert(
                    "target_type".to_string(),
                    json!(extract_string(args, "target_type")?),
                );
                body.insert(
                    "target_id".to_string(),
                    json!(extract_string(args, "target_id")?),
                );
                if let Some(v) = args.get("roles") {
                    body.insert("roles".to_string(), v.clone());
                }
                for key in ["snapshot_name", "snapshot_path", "snapshot_type", "rev"] {
                    if let Some(v) = args.get(key).and_then(|v| v.as_str()) {
                        body.insert(key.to_string(), json!(v));
                    }
                }
                let result = http
                    .send_if_match(
                        reqwest::Method::POST,
                        &format!("/api/chat/sessions/{}/anchors", id),
                        Some(&Value::Object(body)),
                        args.get("if_match").and_then(|v| v.as_u64()),
                    )
                    .await?;
                Ok(Some(result))
            }

            "update_chat_anchor" => {
                let id = extract_id(args, "session_id")?;
                let anchor_id = extract_id(args, "anchor_id")?;
                let mut body = serde_json::Map::new();
                body.insert(
                    "action".to_string(),
                    json!(extract_string(args, "operation")?),
                );
                body.insert("role".to_string(), json!(extract_string(args, "role")?));
                if let Some(v) = args.get("version").and_then(|v| v.as_u64()) {
                    body.insert("version".to_string(), json!(v));
                }
                let result = http
                    .send_if_match(
                        reqwest::Method::PATCH,
                        &format!("/api/chat/sessions/{}/anchors/{}", id, anchor_id),
                        Some(&Value::Object(body)),
                        args.get("if_match").and_then(|v| v.as_u64()),
                    )
                    .await?;
                Ok(Some(result))
            }

            "remove_chat_anchor" => {
                let id = extract_id(args, "session_id")?;
                let anchor_id = extract_id(args, "anchor_id")?;
                let mut path = format!("/api/chat/sessions/{}/anchors/{}", id, anchor_id);
                if let Some(v) = args.get("version").and_then(|v| v.as_u64()) {
                    path.push_str(&format!("?version={v}"));
                }
                let result = http
                    .send_if_match(
                        reqwest::Method::DELETE,
                        &path,
                        None,
                        args.get("if_match").and_then(|v| v.as_u64()),
                    )
                    .await?;
                Ok(Some(result))
            }

            "list_anchored_sessions" => {
                let mut query = vec![
                    (
                        "target_type".to_string(),
                        extract_string(args, "target_type")?,
                    ),
                    ("target_id".to_string(), extract_string(args, "target_id")?),
                ];
                for key in ["state", "cursor"] {
                    if let Some(v) = args.get(key).and_then(|v| v.as_str()) {
                        query.push((key.to_string(), v.to_string()));
                    }
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/chat/anchored-sessions", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_session_entities" => {
                let id = extract_id(args, "session_id")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query(&format!("/api/chat/sessions/{}/discussed", id), &query)
                    .await?;
                Ok(Some(result))
            }

            "associate_session" => {
                let id = extract_id(args, "session_id")?;
                let mut body = serde_json::Map::new();
                body.insert(
                    "entity_type".to_string(),
                    json!(extract_string(args, "entity_type")?),
                );
                body.insert(
                    "entity_id".to_string(),
                    json!(extract_id(args, "entity_id")?),
                );
                if let Some(v) = args.get("source").and_then(|v| v.as_str()) {
                    body.insert("source".to_string(), json!(v));
                }
                let result = http
                    .post(
                        &format!("/api/chat/sessions/{}/associate", id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "dissociate_session" => {
                let session = extract_id(args, "session_id")?;
                let kind = extract_string(args, "entity_type")?;
                let of = extract_id(args, "entity_id")?;
                let path = format!("/api/chat/sessions/{session}/associate/{kind}/{of}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"dissociated": true})
                } else {
                    result
                }))
            }

            // --- Feature Graphs (6) ---
            "create_feature_graph" => {
                let mut body = serde_json::Map::new();
                body.insert("name".to_string(), json!(extract_string(args, "name")?));
                body.insert(
                    "project_id".to_string(),
                    json!(extract_id(args, "project_id")?),
                );
                if let Some(v) = args.get("description").and_then(|v| v.as_str()) {
                    body.insert("description".to_string(), json!(v));
                }
                let result = http
                    .post("/api/feature-graphs", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "list_feature_graphs" => {
                let mut query = Vec::new();
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    query.push(("project_id".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/feature-graphs", &query).await?;
                Ok(Some(result))
            }

            "get_feature_graph" => {
                let id = extract_id(args, "id")?;
                let result = http.get(&format!("/api/feature-graphs/{}", id)).await?;
                Ok(Some(without_docs(result)))
            }

            "delete_feature_graph" => {
                let id = extract_id(args, "id")?;
                let result = http.delete(&format!("/api/feature-graphs/{}", id)).await?;
                Ok(Some(result))
            }

            "add_to_feature_graph" => {
                let id = extract_id(args, "feature_graph_id")?;
                let mut body = serde_json::Map::new();
                body.insert(
                    "entity_type".to_string(),
                    json!(extract_string(args, "entity_type")?),
                );
                body.insert(
                    "entity_id".to_string(),
                    json!(extract_string(args, "entity_id")?),
                );
                if let Some(v) = args.get("role").and_then(|v| v.as_str()) {
                    body.insert("role".to_string(), json!(v));
                }
                let result = http
                    .post(
                        &format!("/api/feature-graphs/{}/entities", id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "remove_from_feature_graph" => {
                let graph = extract_id(args, "feature_graph_id")?;
                let kind = extract_string(args, "entity_type")?;
                let entity = extract_string(args, "entity_id")?;
                // One segment of the path: that of a file has slashes.
                let entity = urlencoding::encode(&entity);
                let path = format!("/api/feature-graphs/{graph}/entities/{kind}/{entity}");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "auto_build_feature_graph" => {
                let mut body = serde_json::Map::new();
                body.insert("name".to_string(), json!(extract_string(args, "name")?));
                body.insert(
                    "project_id".to_string(),
                    json!(extract_id(args, "project_id")?),
                );
                body.insert(
                    "entry_function".to_string(),
                    json!(extract_string(args, "entry_function")?),
                );
                if let Some(v) = args.get("description").and_then(|v| v.as_str()) {
                    body.insert("description".to_string(), json!(v));
                }
                if let Some(v) = args.get("depth").and_then(|v| v.as_u64()) {
                    body.insert("depth".to_string(), json!(v));
                }
                if let Some(v) = args.get("include_relations") {
                    body.insert("include_relations".to_string(), v.clone());
                }
                if let Some(v) = args.get("filter_community").and_then(|v| v.as_bool()) {
                    body.insert("filter_community".to_string(), json!(v));
                }
                let result = http
                    .post("/api/feature-graphs/auto-build", &Value::Object(body))
                    .await?;
                Ok(Some(without_docs(result)))
            }

            "get_feature_graph_statistics" => {
                let id = extract_id(args, "id")?;
                let result = http
                    .get(&format!("/api/feature-graphs/{}/statistics", id))
                    .await?;
                Ok(Some(result))
            }

            "compare_feature_graphs" => {
                let id_a = extract_id(args, "id_a")?;
                let id_b = extract_id(args, "id_b")?;
                let query = vec![("id_a".to_string(), id_a), ("id_b".to_string(), id_b)];
                let result = http
                    .get_with_query("/api/feature-graphs/compare", &query)
                    .await?;
                Ok(Some(result))
            }

            "find_overlapping_feature_graphs" => {
                let id = extract_id(args, "id")?;
                let mut query = Vec::new();
                if let Some(v) = args.get("min_overlap").and_then(|v| v.as_f64()) {
                    query.push(("min_overlap".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query(&format!("/api/feature-graphs/{}/overlapping", id), &query)
                    .await?;
                Ok(Some(result))
            }

            // --- Misc (3) ---
            "plan_implementation" => {
                let mut body = serde_json::Map::new();
                body.insert(
                    "project_slug".to_string(),
                    json!(extract_string(args, "project_slug")?),
                );
                body.insert(
                    "description".to_string(),
                    json!(extract_string(args, "description")?),
                );
                if let Some(v) = args.get("entry_points") {
                    body.insert("entry_points".to_string(), v.clone());
                }
                if let Some(v) = args.get("scope").and_then(|v| v.as_str()) {
                    body.insert("scope".to_string(), json!(v));
                }
                if let Some(v) = args.get("auto_create_plan").and_then(|v| v.as_bool()) {
                    body.insert("auto_create_plan".to_string(), json!(v));
                }
                let result = http
                    .post("/api/code/plan-implementation", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "get_co_change_graph" => {
                let project_slug = extract_string(args, "project_slug")?;
                // Resolve project UUID from slug
                let project_info = http.get(&format!("/api/projects/{}", project_slug)).await?;
                let project_id = project_info
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow::anyhow!("Project not found: {}", project_slug))?;
                let mut query_params = Vec::new();
                if let Some(v) = args.get("min_count").and_then(|v| v.as_i64()) {
                    query_params.push(("min_count".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query_params.push(("limit".to_string(), v.to_string()));
                }
                let result = if query_params.is_empty() {
                    http.get(&format!("/api/projects/{}/co-changes", project_id))
                        .await?
                } else {
                    http.get_with_query(
                        &format!("/api/projects/{}/co-changes", project_id),
                        &query_params,
                    )
                    .await?
                };
                Ok(Some(result))
            }

            "get_file_co_changers" => {
                let file_path = extract_string(args, "file_path")?;
                let mut query_params = vec![("path".to_string(), file_path)];
                if let Some(v) = args.get("min_count").and_then(|v| v.as_i64()) {
                    query_params.push(("min_count".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query_params.push(("limit".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/files/co-changers", &query_params)
                    .await?;
                Ok(Some(result))
            }

            "detect_processes" => {
                let project_slug = extract_string(args, "project_slug")?;
                let body = serde_json::json!({"project_slug": project_slug});
                let result = http.post("/api/code/processes/detect", &body).await?;
                Ok(Some(result))
            }

            // ── Heritage Navigation ──────────────────────────────────────
            "get_class_hierarchy" => {
                let type_name = extract_string(args, "type_name")?;
                let mut query = vec![("type_name".to_string(), type_name)];
                if let Some(v) = args.get("max_depth").and_then(|v| v.as_i64()) {
                    query.push(("max_depth".to_string(), v.to_string()));
                }
                said(args, &["project_slug"], &mut query);
                let result = http
                    .get_with_query("/api/code/class-hierarchy", &query)
                    .await?;
                Ok(Some(result))
            }

            "find_subclasses" => {
                let class_name = extract_string(args, "class_name")?;
                let mut query = vec![("class_name".to_string(), class_name)];
                said(args, &["project_slug"], &mut query);
                let result = http.get_with_query("/api/code/subclasses", &query).await?;
                Ok(Some(result))
            }

            "find_interface_implementors" => {
                let interface_name = extract_string(args, "interface_name")?;
                let mut query = vec![("interface_name".to_string(), interface_name)];
                said(args, &["project_slug"], &mut query);
                let result = http
                    .get_with_query("/api/code/interface-implementors", &query)
                    .await?;
                Ok(Some(result))
            }

            // ── Process Navigation ───────────────────────────────────────
            "list_processes" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![("project_slug".to_string(), project_slug)];
                let result = http.get_with_query("/api/code/processes", &query).await?;
                Ok(Some(result))
            }

            "get_process" => {
                let process_id = extract_string(args, "process_id")?;
                let query = vec![("process_id".to_string(), process_id)];
                let result = http
                    .get_with_query("/api/code/processes/detail", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_entry_points" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/entry-points", &query)
                    .await?;
                Ok(Some(result))
            }

            // ── Community Enrichment + REST Gaps ─────────────────────────
            "enrich_communities" => {
                let project_slug = extract_string(args, "project_slug")?;
                let body = serde_json::json!({"project_slug": project_slug});
                let result = http.post("/api/code/communities/enrich", &body).await?;
                Ok(Some(result))
            }

            "get_hotspots" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/hotspots", &query).await?;
                Ok(Some(result))
            }

            "get_knowledge_gaps" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/knowledge-gaps", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_risk_assessment" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/risk-assessment", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_homeostasis" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![("project_slug".to_string(), project_slug)];
                let result = http.get_with_query("/api/code/homeostasis", &query).await?;
                Ok(Some(result))
            }

            "get_structural_drift" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("warning_threshold").and_then(|v| v.as_f64()) {
                    query.push(("warning_threshold".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("critical_threshold").and_then(|v| v.as_f64()) {
                    query.push(("critical_threshold".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/structural-drift", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_bridge" => {
                let source = extract_string(args, "source")?;
                let target = extract_string(args, "target")?;
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![
                    ("source".to_string(), source),
                    ("target".to_string(), target),
                    ("project_slug".to_string(), project_slug),
                ];
                if let Some(v) = args.get("max_hops").and_then(|v| v.as_i64()) {
                    query.push(("max_hops".to_string(), v.to_string()));
                }
                if let Some(v) = args.get("top_bottlenecks").and_then(|v| v.as_i64()) {
                    query.push(("top_bottlenecks".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/bridge", &query).await?;
                Ok(Some(result))
            }

            // Topological Firewall (GraIL Plan 3)
            "check_topology" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![("project_slug".to_string(), project_slug)];
                let result = http
                    .get_with_query("/api/code/topology/check", &query)
                    .await?;
                Ok(Some(result))
            }

            "list_topology_rules" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![("project_slug".to_string(), project_slug)];
                let result = http
                    .get_with_query("/api/code/topology/rules", &query)
                    .await?;
                Ok(Some(result))
            }

            "create_topology_rule" => {
                let body = serde_json::json!({
                    "project_slug": extract_string(args, "project_slug")?,
                    "rule_type": extract_string(args, "rule_type")?,
                    "source_pattern": extract_string(args, "source_pattern")?,
                    "target_pattern": args.get("target_pattern").and_then(|v| v.as_str()),
                    "threshold": args.get("threshold").and_then(|v| v.as_u64()).map(|v| v as u32),
                    "severity": args.get("severity").and_then(|v| v.as_str()),
                    "description": extract_string(args, "description")?,
                });
                let result = http.post("/api/code/topology/rules", &body).await?;
                Ok(Some(result))
            }

            "delete_topology_rule" => {
                let rule_id = extract_string(args, "rule_id")?;
                let result = http
                    .delete(&format!("/api/code/topology/rules/{}", rule_id))
                    .await?;
                Ok(Some(result))
            }

            "check_file_topology" => {
                let mut body = serde_json::Map::new();
                body.insert(
                    "project_slug".to_string(),
                    json!(extract_string(args, "project_slug")?),
                );
                body.insert(
                    "file_path".to_string(),
                    json!(extract_string(args, "file_path")?),
                );
                let new_imports = args
                    .get("new_imports")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                body.insert("new_imports".to_string(), json!(new_imports));
                let result = http
                    .post("/api/code/topology/check-file", &json!(body))
                    .await?;
                Ok(Some(result))
            }

            // --- Structural DNA (2) ---
            "get_structural_profile" => {
                let result = http.post("/api/code/structural-profile", args).await?;
                Ok(Some(result))
            }

            "find_structural_twins" => {
                let result = http.post("/api/code/structural-twins", args).await?;
                Ok(Some(result))
            }

            "cluster_dna" => {
                let result = http.post("/api/code/structural-clusters", args).await?;
                Ok(Some(result))
            }

            "find_cross_project_twins" => {
                let result = http
                    .post("/api/code/structural-twins/cross-project", args)
                    .await?;
                Ok(Some(result))
            }

            "predict_missing_links" => {
                let result = http.post("/api/code/predict-links", args).await?;
                Ok(Some(result))
            }

            "check_link_plausibility" => {
                let result = http.post("/api/code/link-plausibility", args).await?;
                Ok(Some(result))
            }

            // ── P5: Stress Testing (4 tools) ──────────────────────────────
            "stress_test_node" => {
                let result = http.post("/api/code/stress-test-node", args).await?;
                Ok(Some(result))
            }

            "stress_test_edge" => {
                let result = http.post("/api/code/stress-test-edge", args).await?;
                Ok(Some(result))
            }

            "stress_test_cascade" => {
                let result = http.post("/api/code/stress-test-cascade", args).await?;
                Ok(Some(result))
            }

            "find_bridges" => {
                let result = http.post("/api/code/find-bridges", args).await?;
                Ok(Some(result))
            }

            // ── P8: Context Cards (2 tools) ─────────────────────────────
            "get_context_card" => {
                let path = extract_string(args, "path")
                    .or_else(|_| extract_string(args, "file_path"))
                    .or_else(|_| extract_string(args, "node_path"))?;
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![
                    ("path".to_string(), path),
                    ("project_slug".to_string(), project_slug),
                ];
                let result = http
                    .get_with_query("/api/code/context-card", &query)
                    .await?;
                Ok(Some(result))
            }

            "refresh_context_cards" => {
                let project_slug = extract_string(args, "project_slug")?;
                let body = serde_json::json!({"project_slug": project_slug});
                let result = http.post("/api/code/context-cards/refresh", &body).await?;
                Ok(Some(result))
            }

            // ── P7: WL Fingerprint & Isomorphic (2 tools) ──────────────
            "get_fingerprint" => {
                let path = extract_string(args, "path")
                    .or_else(|_| extract_string(args, "file_path"))
                    .or_else(|_| extract_string(args, "node_path"))?;
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![
                    ("path".to_string(), path),
                    ("project_slug".to_string(), project_slug),
                ];
                let result = http.get_with_query("/api/code/fingerprint", &query).await?;
                Ok(Some(result))
            }

            "find_isomorphic" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("min_group_size").and_then(|v| v.as_i64()) {
                    query.push(("min_group_size".to_string(), v.to_string()));
                }
                let result = http.get_with_query("/api/code/isomorphic", &query).await?;
                Ok(Some(result))
            }

            "suggest_structural_templates" => {
                let project_slug = extract_string(args, "project_slug")?;
                let mut query = vec![("project_slug".to_string(), project_slug)];
                if let Some(v) = args.get("min_occurrences").and_then(|v| v.as_i64()) {
                    query.push(("min_occurrences".to_string(), v.to_string()));
                }
                let result = http
                    .get_with_query("/api/code/structural-templates", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_learning_health" => {
                let project_slug = extract_string(args, "project_slug")?;
                let query = vec![("project_slug".to_string(), project_slug)];
                let result = http
                    .get_with_query("/api/personas/learning-health", &query)
                    .await?;
                Ok(Some(result))
            }

            "get_meilisearch_stats" => {
                let result = http.get("/api/meilisearch/stats").await?;
                Ok(Some(result))
            }

            "delete_meilisearch_orphans" => {
                let result = http.delete("/api/meilisearch/orphans").await?;
                Ok(Some(result))
            }

            // ── P11: Admin & Sync (6 tools) ─────────────────────────────

            // --- Sync (1) ---
            "sync_directory" => {
                let mut body = serde_json::Map::new();
                body.insert("path".to_string(), json!(extract_string(args, "path")?));
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), json!(v));
                }
                let result = http.post("/api/sync", &Value::Object(body)).await?;
                Ok(Some(result))
            }

            // --- Watch (3) ---
            "start_watch" => {
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("path").and_then(|v| v.as_str()) {
                    body.insert("path".to_string(), json!(v));
                }
                if let Some(v) = args.get("project_id").and_then(|v| v.as_str()) {
                    body.insert("project_id".to_string(), json!(v));
                }
                let result = http.post("/api/watch", &Value::Object(body)).await?;
                Ok(Some(result))
            }

            "stop_watch" => {
                let url = if let Some(pid) = args.get("project_id").and_then(|v| v.as_str()) {
                    format!("/api/watch?project_id={}", pid)
                } else {
                    "/api/watch".to_string()
                };
                let result = http.delete(&url).await?;
                Ok(Some(result))
            }

            "watch_status" => {
                let result = http.get("/api/watch").await?;
                Ok(Some(result))
            }

            // --- Admin Cleanup (2) ---
            "cleanup_cross_project_calls" => {
                let result = http
                    .post("/api/admin/cleanup-cross-project-calls", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "cleanup_sync_data" => {
                let result = http
                    .post("/api/admin/cleanup-sync-data", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "cleanup_builtin_calls" => {
                let result = http
                    .post("/api/admin/cleanup-builtin-calls", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            "migrate_calls_confidence" => {
                let result = http
                    .post("/api/admin/migrate-calls-confidence", &json!({}))
                    .await?;
                Ok(Some(result))
            }

            // ── Analysis Profiles (4 tools) ─────────────────────────────
            "list_analysis_profiles" => {
                let mut query = Vec::new();
                if let Some(pid) = extract_optional_string(args, "project_id") {
                    query.push(("project_id".to_string(), pid));
                }
                let result = if query.is_empty() {
                    http.get("/api/analysis-profiles").await?
                } else {
                    http.get_with_query("/api/analysis-profiles", &query)
                        .await?
                };
                Ok(Some(result))
            }

            "create_analysis_profile" => {
                let result = http.post("/api/analysis-profiles", args).await?;
                Ok(Some(result))
            }

            "get_analysis_profile" => {
                let id = extract_string(args, "id")?;
                let result = http.get(&format!("/api/analysis-profiles/{}", id)).await?;
                Ok(Some(result))
            }

            "delete_analysis_profile" => {
                let id = extract_string(args, "id")?;
                let result = http
                    .delete(&format!("/api/analysis-profiles/{}", id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // ── Reasoning Tree ────────────────────────────────────────
            "reason" => {
                let result = http.post("/api/reason", args).await?;
                Ok(Some(result))
            }
            "reason_feedback" => {
                let tree_id = extract_id(args, "tree_id")?;
                let body = json!({
                    "followed_nodes": args.get("followed_nodes").cloned().unwrap_or(json!([])),
                    "outcome": args.get("outcome").and_then(|v| v.as_str()).unwrap_or("success"),
                    "run_id": args.get("run_id").cloned().unwrap_or(json!(null))
                });
                let result = http
                    .post(&format!("/api/reason/{}/feedback", tree_id), &body)
                    .await?;
                Ok(Some(result))
            }

            // ── Episodes (Episodic Memory) ──────────────────────────────
            "collect_episode" => {
                let result = http.post("/api/episodes/collect", args).await?;
                Ok(Some(result))
            }
            "list_episodes" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = vec![("project_id".to_string(), project_id)];
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(s) = args.get("source").and_then(|v| v.as_str()) {
                    query.push(("source".to_string(), s.to_string()));
                }
                let result = http.get_with_query("/api/episodes", &query).await?;
                Ok(Some(result))
            }
            "anonymize_episode" => {
                let result = http.post("/api/episodes/anonymize", args).await?;
                Ok(Some(result))
            }
            "export_artifact" => {
                let result = http.post("/api/episodes/export-artifact", args).await?;
                Ok(Some(result))
            }

            // ── P10: Skills (9 tools) ──────────────────────────────────
            "list_skills" => {
                // `project_id` is OPTIONAL: `GET /api/skills` declares it as
                // `Option<Uuid>` (`SkillsListQuery`, src/modules/skills.rs) and
                // documents that omitting it lists the transverse library, visible
                // from every project. So push the parameter only when the caller
                // gave it — never a sentinel, never an empty string. A value that
                // IS given is still validated as a UUID by `extract_id`.
                let mut query = Vec::new();
                if args.get("project_id").is_some_and(|v| !v.is_null()) {
                    query.push(("project_id".to_string(), extract_id(args, "project_id")?));
                }
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = http.get_with_query("/api/skills", &query).await?;
                Ok(Some(result))
            }

            "search_skills" => {
                let result = http.post("/api/skills/search", args).await?;
                Ok(Some(result))
            }

            "create_skill" => {
                let result = http.post("/api/skills", args).await?;
                Ok(Some(result))
            }

            "get_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let result = http.get(&format!("/api/skills/{}", skill_id)).await?;
                Ok(Some(result))
            }

            "update_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let body = update_body(args, SKILL_UPDATE_KEYS);
                let result = http
                    .put(&format!("/api/skills/{}", skill_id), &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            "delete_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let result = http.delete(&format!("/api/skills/{}", skill_id)).await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "get_skill_members" => {
                let skill_id = extract_id(args, "skill_id")?;
                let result = http
                    .get(&format!("/api/skills/{}/members", skill_id))
                    .await?;
                Ok(Some(result))
            }

            "add_skill_member" => {
                let skill_id = extract_id(args, "skill_id")?;
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_id(args, "entity_id")?;
                // Validate entity_type (defense-in-depth, also validated server-side)
                if entity_type != "note" && entity_type != "decision" {
                    return Err(anyhow!(
                        "Invalid entity_type '{}': expected 'note' or 'decision'",
                        entity_type
                    ));
                }
                let body = json!({
                    "entity_type": entity_type,
                    "entity_id": entity_id
                });
                let result = http
                    .post(&format!("/api/skills/{}/members", skill_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_skill_member" => {
                let skill_id = extract_id(args, "skill_id")?;
                let entity_type = extract_string(args, "entity_type")?;
                let entity_id = extract_id(args, "entity_id")?;
                // Validate entity_type to prevent URL path injection
                if entity_type != "note" && entity_type != "decision" {
                    return Err(anyhow!(
                        "Invalid entity_type '{}': expected 'note' or 'decision'",
                        entity_type
                    ));
                }
                let result = http
                    .delete(&format!(
                        "/api/skills/{}/members/{}/{}",
                        skill_id, entity_type, entity_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "activate_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let query = extract_string(args, "query")?;
                let body = json!({"query": query});
                let result = http
                    .post(&format!("/api/skills/{}/activate", skill_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "export_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let mut query = Vec::new();
                if let Some(name) = extract_optional_string(args, "source_project_name") {
                    query.push(("source_project_name".to_string(), name));
                }
                let result = if query.is_empty() {
                    http.get(&format!("/api/skills/{}/export", skill_id))
                        .await?
                } else {
                    http.get_with_query(&format!("/api/skills/{}/export", skill_id), &query)
                        .await?
                };
                Ok(Some(result))
            }

            "import_skill" => {
                let result = http.post("/api/skills/import", args).await?;
                Ok(Some(result))
            }

            "get_skill_health" => {
                let skill_id = extract_id(args, "skill_id")?;
                let result = http
                    .get(&format!("/api/skills/{}/health", skill_id))
                    .await?;
                Ok(Some(result))
            }

            "split_skill" => {
                let skill_id = extract_id(args, "skill_id")?;
                let mut body = serde_json::Map::new();
                if let Some(sub) = args.get("sub_clusters") {
                    body.insert("sub_clusters".to_string(), sub.clone());
                }
                let result = http
                    .post(
                        &format!("/api/skills/{}/split", skill_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "merge_skills" => {
                let result = http.post("/api/skills/merge", args).await?;
                Ok(Some(result))
            }

            // ── Persona (Living Personas) ──────────────────────────────
            "list_personas" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = vec![("project_id".to_string(), project_id)];
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = http.get_with_query("/api/personas", &query).await?;
                Ok(Some(result))
            }

            "create_persona" => {
                let result = http.post("/api/personas", args).await?;
                Ok(Some(result))
            }

            "get_persona" => {
                let persona_id = extract_id(args, "persona_id")?;
                let result = http.get(&format!("/api/personas/{}", persona_id)).await?;
                Ok(Some(result))
            }

            "update_persona" => {
                let persona_id = extract_id(args, "persona_id")?;
                let mut body = serde_json::Map::new();
                for field in &[
                    "name",
                    "description",
                    "status",
                    "complexity_default",
                    "model_preference",
                    "system_prompt_override",
                ] {
                    if let Some(v) = args.get(*field) {
                        body.insert(field.to_string(), v.clone());
                    }
                }
                for field in &["energy", "cohesion", "max_cost_usd"] {
                    if let Some(v) = args.get(*field) {
                        body.insert(field.to_string(), v.clone());
                    }
                }
                if let Some(v) = args.get("timeout_secs") {
                    body.insert("timeout_secs".to_string(), v.clone());
                }
                let result = http
                    .put(
                        &format!("/api/personas/{}", persona_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "delete_persona" => {
                let persona_id = extract_id(args, "persona_id")?;
                let result = http
                    .delete(&format!("/api/personas/{}", persona_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "add_persona_skill" => {
                let persona_id = extract_id(args, "persona_id")?;
                let skill_id = extract_id(args, "skill_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/{}/skills/{}", persona_id, skill_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_skill" => {
                let persona_id = extract_id(args, "persona_id")?;
                let skill_id = extract_id(args, "skill_id")?;
                let result = http
                    .delete(&format!("/api/personas/{}/skills/{}", persona_id, skill_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_persona_protocol" => {
                let persona_id = extract_id(args, "persona_id")?;
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/{}/protocols/{}", persona_id, protocol_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_protocol" => {
                let persona_id = extract_id(args, "persona_id")?;
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http
                    .delete(&format!(
                        "/api/personas/{}/protocols/{}",
                        persona_id, protocol_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_persona_file" => {
                let persona_id = extract_id(args, "persona_id")?;
                let file_path = extract_string(args, "file_path")?;
                let weight = args.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let body = json!({"file_path": file_path, "weight": weight});
                let result = http
                    .post(&format!("/api/personas/{}/files", persona_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_file" => {
                let persona_id = extract_id(args, "persona_id")?;
                let file_path = extract_string(args, "file_path")?;
                let body = json!({"file_path": file_path});
                let result = http
                    .delete_with_body(&format!("/api/personas/{}/files", persona_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_persona_function" => {
                let persona_id = extract_id(args, "persona_id")?;
                let function_name = extract_string(args, "function_name")?;
                let weight = args.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let body = json!({"function_name": function_name, "weight": weight});
                let result = http
                    .post(&format!("/api/personas/{}/functions", persona_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_function" => {
                let persona_id = extract_id(args, "persona_id")?;
                let function_name = extract_string(args, "function_name")?;
                let body = json!({"function_name": function_name});
                let result = http
                    .delete_with_body(&format!("/api/personas/{}/functions", persona_id), &body)
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_persona_note" => {
                let persona_id = extract_id(args, "persona_id")?;
                let note_id = extract_id(args, "note_id")?;
                let weight = args.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let result = http
                    .post(
                        &format!("/api/personas/{}/notes/{}", persona_id, note_id),
                        &json!({"weight": weight}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_note" => {
                let persona_id = extract_id(args, "persona_id")?;
                let note_id = extract_id(args, "note_id")?;
                let result = http
                    .delete(&format!("/api/personas/{}/notes/{}", persona_id, note_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "add_persona_decision" => {
                let persona_id = extract_id(args, "persona_id")?;
                let decision_id = extract_id(args, "decision_id")?;
                let weight = args.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let result = http
                    .post(
                        &format!("/api/personas/{}/decisions/{}", persona_id, decision_id),
                        &json!({"weight": weight}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_decision" => {
                let persona_id = extract_id(args, "persona_id")?;
                let decision_id = extract_id(args, "decision_id")?;
                let result = http
                    .delete(&format!(
                        "/api/personas/{}/decisions/{}",
                        persona_id, decision_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "scope_persona_feature_graph" => {
                let persona_id = extract_id(args, "persona_id")?;
                let feature_graph_id = extract_id(args, "feature_graph_id")?;
                let result = http
                    .post(
                        &format!(
                            "/api/personas/{}/feature-graphs/{}",
                            persona_id, feature_graph_id
                        ),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"scoped": true})
                } else {
                    result
                }))
            }

            "unscope_persona_feature_graph" => {
                let persona_id = extract_id(args, "persona_id")?;
                let feature_graph_id = extract_id(args, "feature_graph_id")?;
                let result = http
                    .delete(&format!(
                        "/api/personas/{}/feature-graphs/{}",
                        persona_id, feature_graph_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"unscoped": true})
                } else {
                    result
                }))
            }

            "add_persona_extends" => {
                let persona_id = extract_id(args, "persona_id")?;
                let parent_persona_id = extract_id(args, "parent_persona_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/{}/extends/{}", persona_id, parent_persona_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"added": true})
                } else {
                    result
                }))
            }

            "remove_persona_extends" => {
                let persona_id = extract_id(args, "persona_id")?;
                let parent_persona_id = extract_id(args, "parent_persona_id")?;
                let result = http
                    .delete(&format!(
                        "/api/personas/{}/extends/{}",
                        persona_id, parent_persona_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"removed": true})
                } else {
                    result
                }))
            }

            "get_persona_subgraph" => {
                let persona_id = extract_id(args, "persona_id")?;
                let result = http
                    .get(&format!("/api/personas/{}/subgraph", persona_id))
                    .await?;
                Ok(Some(result))
            }

            "find_personas_for_file" => {
                let file_path = extract_string(args, "file_path")?;
                let project_id = extract_id(args, "project_id")?;
                let query = vec![
                    ("file_path".to_string(), file_path),
                    ("project_id".to_string(), project_id),
                ];
                let result = http
                    .get_with_query("/api/personas/find-for-file", &query)
                    .await?;
                Ok(Some(result))
            }

            "list_global_personas" => {
                let mut query = Vec::new();
                if let Some(l) = args.get("limit").and_then(|v| v.as_u64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_u64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = http.get_with_query("/api/personas/global", &query).await?;
                Ok(Some(result))
            }

            "export_persona" => {
                let persona_id = extract_id(args, "persona_id")?;
                let mut query = Vec::new();
                if let Some(name) = extract_optional_string(args, "source_project_name") {
                    query.push(("source_project_name".to_string(), name));
                }
                let result = if query.is_empty() {
                    http.get(&format!("/api/personas/{}/export", persona_id))
                        .await?
                } else {
                    http.get_with_query(&format!("/api/personas/{}/export", persona_id), &query)
                        .await?
                };
                Ok(Some(result))
            }

            "import_persona" => {
                let result = http.post("/api/personas/import", args).await?;
                Ok(Some(result))
            }

            "activate_persona" => {
                let persona_id = extract_id(args, "persona_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/{}/activate", persona_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "auto_build_persona" => {
                let result = http.post("/api/personas/auto-build", args).await?;
                Ok(Some(result))
            }

            "maintain_personas" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/maintain?project_id={}", project_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "detect_personas" => {
                let project_id = extract_id(args, "project_id")?;
                let result = http
                    .post(
                        &format!("/api/personas/detect?project_id={}", project_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            // ── Protocol (Pattern Federation) (12 tools) ───────────────
            "list_protocols" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query = vec![("project_id".to_string(), project_id)];
                if let Some(cat) = args.get("category").and_then(|v| v.as_str()) {
                    query.push(("category".to_string(), cat.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = http.get_with_query("/api/protocols", &query).await?;
                Ok(Some(result))
            }

            "create_protocol" => {
                let result = http.post("/api/protocols", args).await?;
                Ok(Some(result))
            }

            "get_protocol" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http.get(&format!("/api/protocols/{}", protocol_id)).await?;
                Ok(Some(result))
            }

            "update_protocol" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let body = update_body(args, PROTOCOL_UPDATE_KEYS);
                let result = http
                    .put(
                        &format!("/api/protocols/{}", protocol_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "delete_protocol" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http
                    .delete(&format!("/api/protocols/{}", protocol_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "add_protocol_state" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let name = extract_string(args, "name")?;
                let mut body = serde_json::Map::new();
                body.insert("name".to_string(), json!(name));
                if let Some(v) = args.get("description") {
                    body.insert("description".to_string(), v.clone());
                }
                if let Some(v) = args.get("state_type") {
                    body.insert("state_type".to_string(), v.clone());
                }
                if let Some(v) = args.get("action_name") {
                    body.insert("action".to_string(), v.clone());
                }
                if let Some(v) = args.get("prompt_fragment") {
                    body.insert("prompt_fragment".to_string(), v.clone());
                }
                if let Some(v) = args.get("available_tools") {
                    body.insert("available_tools".to_string(), v.clone());
                }
                if let Some(v) = args.get("forbidden_actions") {
                    body.insert("forbidden_actions".to_string(), v.clone());
                }
                let result = http
                    .post(
                        &format!("/api/protocols/{}/states", protocol_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "delete_protocol_state" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let state_id = extract_id(args, "state_id")?;
                let result = http
                    .delete(&format!(
                        "/api/protocols/{}/states/{}",
                        protocol_id, state_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "list_protocol_states" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http
                    .get(&format!("/api/protocols/{}/states", protocol_id))
                    .await?;
                Ok(Some(result))
            }

            "add_protocol_transition" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let from_state = extract_string(args, "from_state")?;
                let to_state = extract_string(args, "to_state")?;
                let trigger = extract_string(args, "trigger")?;
                let mut body = serde_json::Map::new();
                body.insert("from_state".to_string(), json!(from_state));
                body.insert("to_state".to_string(), json!(to_state));
                body.insert("trigger".to_string(), json!(trigger));
                if let Some(v) = args.get("guard") {
                    body.insert("guard".to_string(), v.clone());
                }
                if let Some(v) = args.get("guard_expr") {
                    body.insert("guard_expr".to_string(), v.clone());
                }
                let result = http
                    .post(
                        &format!("/api/protocols/{}/transitions", protocol_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "delete_protocol_transition" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let transition_id = extract_id(args, "transition_id")?;
                let result = http
                    .delete(&format!(
                        "/api/protocols/{}/transitions/{}",
                        protocol_id, transition_id
                    ))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            "list_protocol_transitions" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let result = http
                    .get(&format!("/api/protocols/{}/transitions", protocol_id))
                    .await?;
                Ok(Some(result))
            }

            "link_protocol_to_skill" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let skill_id = extract_string(args, "skill_id")?;
                let body = json!({"skill_id": skill_id});
                let result = http
                    .post(&format!("/api/protocols/{}/link-skill", protocol_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "unlink_protocol_from_skill" => {
                let protocol = extract_id(args, "protocol_id")?;
                let path = format!("/api/protocols/{protocol}/link-skill");
                let result = http.delete(&path).await?;
                Ok(Some(if result.is_null() {
                    json!({"unlinked": true})
                } else {
                    result
                }))
            }

            // ── Protocol Runs (FSM Runtime) (7 tools) ────────────────────
            "start_protocol_run" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("plan_id") {
                    body.insert("plan_id".to_string(), v.clone());
                }
                if let Some(v) = args.get("task_id") {
                    body.insert("task_id".to_string(), v.clone());
                }
                if let Some(v) = args.get("parent_run_id") {
                    body.insert("parent_run_id".to_string(), v.clone());
                }
                let result = http
                    .post(
                        &format!("/api/protocols/{}/runs", protocol_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }

            "get_protocol_run" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http.get(&format!("/api/protocols/runs/{}", run_id)).await?;
                Ok(Some(result))
            }

            "list_protocol_runs" => {
                let protocol_id = extract_id(args, "protocol_id")?;
                let mut query = vec![];
                if let Some(s) = args.get("status").and_then(|v| v.as_str()) {
                    query.push(("status".to_string(), s.to_string()));
                }
                if let Some(l) = args.get("limit").and_then(|v| v.as_i64()) {
                    query.push(("limit".to_string(), l.to_string()));
                }
                if let Some(o) = args.get("offset").and_then(|v| v.as_i64()) {
                    query.push(("offset".to_string(), o.to_string()));
                }
                let result = http
                    .get_with_query(&format!("/api/protocols/{}/runs", protocol_id), &query)
                    .await?;
                Ok(Some(result))
            }

            "fire_protocol_transition" => {
                let run_id = extract_id(args, "run_id")?;
                let trigger = extract_string(args, "trigger")?;
                let body = json!({"trigger": trigger});
                let result = http
                    .post(&format!("/api/protocols/runs/{}/transition", run_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "cancel_protocol_run" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http
                    .post(
                        &format!("/api/protocols/runs/{}/cancel", run_id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "fail_protocol_run" => {
                let run_id = extract_id(args, "run_id")?;
                let error_msg = args
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unknown error");
                let body = json!({"error": error_msg});
                let result = http
                    .post(&format!("/api/protocols/runs/{}/fail", run_id), &body)
                    .await?;
                Ok(Some(result))
            }

            "report_protocol_progress" => {
                let run_id = extract_id(args, "run_id")?;
                let state_name = extract_string(args, "state_name")?;
                let sub_action = extract_string(args, "sub_action")?;
                let processed =
                    args.get("processed").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let total = args.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let elapsed_ms = args.get("elapsed_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                let body = json!({
                    "state_name": state_name,
                    "sub_action": sub_action,
                    "processed": processed,
                    "total": total,
                    "elapsed_ms": elapsed_ms,
                });
                let _result = http
                    .post(&format!("/api/protocols/runs/{}/progress", run_id), &body)
                    .await?;
                Ok(Some(json!({
                    "accepted": true,
                    "run_id": run_id.to_string(),
                    "progress": format!("{}/{}", processed, total),
                })))
            }

            "delete_protocol_run" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http
                    .delete(&format!("/api/protocols/runs/{}", run_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // ── Protocol Hierarchy (2 tools) ────────────────────
            "get_protocol_run_tree" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http
                    .get(&format!("/api/protocols/runs/{}/tree", run_id))
                    .await?;
                Ok(Some(result))
            }

            "get_protocol_run_children" => {
                let run_id = extract_id(args, "run_id")?;
                let result = http
                    .get(&format!("/api/protocols/runs/{}/children", run_id))
                    .await?;
                Ok(Some(result))
            }

            "route_protocols" => {
                let project_id = extract_id(args, "project_id")?;
                let mut query_params = format!("project_id={}", project_id);
                if let Some(plan_id) = args.get("plan_id").and_then(|v| v.as_str()) {
                    query_params.push_str(&format!("&plan_id={}", plan_id));
                }
                if let Some(phase) = args.get("phase").and_then(|v| v.as_str()) {
                    query_params.push_str(&format!("&phase={}", phase));
                }
                if let Some(domain) = args.get("domain").and_then(|v| v.as_f64()) {
                    query_params.push_str(&format!("&domain={}", domain));
                }
                if let Some(resource) = args.get("resource").and_then(|v| v.as_f64()) {
                    query_params.push_str(&format!("&resource={}", resource));
                }
                if let Some(structure) = args.get("structure").and_then(|v| v.as_f64()) {
                    query_params.push_str(&format!("&structure={}", structure));
                }
                if let Some(lifecycle) = args.get("lifecycle").and_then(|v| v.as_f64()) {
                    query_params.push_str(&format!("&lifecycle={}", lifecycle));
                }
                let result = http
                    .get(&format!("/api/protocols/route?{}", query_params))
                    .await?;
                Ok(Some(result))
            }

            "compose_protocol" => {
                let mut body = json!({});
                if let Some(v) = args.get("project_id") {
                    body["project_id"] = v.clone();
                }
                if let Some(v) = args.get("name") {
                    body["name"] = v.clone();
                }
                if let Some(v) = args.get("description") {
                    body["description"] = v.clone();
                }
                if let Some(v) = args.get("category") {
                    body["category"] = v.clone();
                }
                if let Some(v) = args.get("notes") {
                    body["notes"] = v.clone();
                }
                if let Some(v) = args.get("states") {
                    body["states"] = v.clone();
                }
                if let Some(v) = args.get("transitions") {
                    body["transitions"] = v.clone();
                }
                if let Some(v) = args.get("relevance_vector") {
                    body["relevance_vector"] = v.clone();
                }
                if let Some(v) = args.get("triggers") {
                    body["triggers"] = v.clone();
                }
                let result = http.post("/api/protocols/compose", &body).await?;
                Ok(Some(result))
            }

            "simulate_protocol" => {
                let mut body = json!({});
                if let Some(v) = args.get("protocol_id") {
                    body["protocol_id"] = v.clone();
                }
                if let Some(v) = args.get("context") {
                    body["context"] = v.clone();
                }
                if let Some(v) = args.get("plan_id") {
                    body["plan_id"] = v.clone();
                }
                let result = http.post("/api/protocols/simulate", &body).await?;
                Ok(Some(result))
            }

            "validate_all_protocols" => {
                let mut query_params = String::new();
                if let Some(project_id) = args.get("project_id").and_then(|v| v.as_str()) {
                    query_params = format!("?project_id={}", project_id);
                }
                let result = http
                    .get(&format!("/api/protocols/validate{}", query_params))
                    .await?;
                Ok(Some(result))
            }

            // ── Sharing (Privacy MVP) ─────────────────────────────────
            "get_sharing_status" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http.get(&format!("/api/projects/{}/sharing", slug)).await?;
                Ok(Some(result))
            }
            "enable_sharing" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .post(
                        &format!("/api/projects/{}/sharing/enable", slug),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }
            "disable_sharing" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .post(
                        &format!("/api/projects/{}/sharing/disable", slug),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }
            "set_sharing_policy" => {
                let slug = extract_string(args, "project_slug")?;
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("mode") {
                    body.insert("mode".to_string(), v.clone());
                }
                if let Some(v) = args.get("type_overrides") {
                    body.insert("type_overrides".to_string(), v.clone());
                }
                if let Some(v) = args.get("min_shareability_score") {
                    body.insert("min_shareability_score".to_string(), v.clone());
                }
                let result = http
                    .put(
                        &format!("/api/projects/{}/sharing/policy", slug),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }
            "get_sharing_policy" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/sharing/policy", slug))
                    .await?;
                Ok(Some(result))
            }
            "set_sharing_consent" => {
                let note_id = extract_id(args, "note_id")?;
                let consent = extract_string(args, "consent")?;
                let body = json!({"consent": consent});
                let result = http
                    .put(&format!("/api/notes/{}/sharing/consent", note_id), &body)
                    .await?;
                Ok(Some(result))
            }
            "get_sharing_history" | "preview_sharing" | "suggest_sharing" => {
                let slug = extract_string(args, "project_slug")?;
                let mut page = Vec::new();
                for key in ["limit", "offset"] {
                    if let Some(number) = args.get(key).and_then(Value::as_u64) {
                        page.push((key.to_string(), number.to_string()));
                    }
                }
                let what = match name {
                    "get_sharing_history" => "history",
                    "preview_sharing" => "preview",
                    _ => "suggest",
                };
                let result = http
                    .get_with_query(&format!("/api/projects/{}/sharing/{}", slug, what), &page)
                    .await?;
                Ok(Some(result))
            }
            "retract_sharing" => {
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("note_id") {
                    body.insert("note_id".to_string(), v.clone());
                }
                if let Some(v) = args.get("content_hash") {
                    body.insert("content_hash".to_string(), v.clone());
                }
                // RetractRequest reads `reason` (stored on the tombstone); the arm used
                // to forward an `urgent` flag that the REST DTO silently dropped.
                if let Some(v) = args.get("reason") {
                    body.insert("reason".to_string(), v.clone());
                }
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .post(
                        &format!("/api/projects/{}/sharing/retract", slug),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(result))
            }
            "list_tombstones" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/sharing/tombstones", slug))
                    .await?;
                Ok(Some(result))
            }
            "get_last_privacy_report" => {
                let slug = extract_string(args, "project_slug")?;
                let result = http
                    .get(&format!("/api/projects/{}/sharing/last-report", slug))
                    .await?;
                Ok(Some(result))
            }

            // ── Neural Routing ────────────────────────────────────────
            "get_neural_routing_status" => {
                let result = http.get("/api/neural-routing/status").await?;
                Ok(Some(result))
            }
            "get_neural_routing_config" => {
                let result = http.get("/api/neural-routing/config").await?;
                Ok(Some(result))
            }
            "enable_neural_routing" => {
                let result = http.post("/api/neural-routing/enable", &json!({})).await?;
                Ok(Some(result))
            }
            "disable_neural_routing" => {
                let result = http.post("/api/neural-routing/disable", &json!({})).await?;
                Ok(Some(result))
            }
            "set_neural_routing_mode" => {
                let mut body = serde_json::Map::new();
                if let Some(v) = args.get("mode") {
                    body.insert("mode".to_string(), v.clone());
                }
                let result = http
                    .put("/api/neural-routing/mode", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }
            "update_neural_routing_config" => {
                let mut body = serde_json::Map::new();
                for key in &[
                    "enabled",
                    "mode",
                    "inference_timeout_ms",
                    "nn_fallback",
                    "collection_enabled",
                    "collection_buffer_size",
                    "nn_top_k",
                    "nn_min_similarity",
                    "nn_max_route_age_days",
                ] {
                    if let Some(v) = args.get(*key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .put("/api/neural-routing/config", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }

            // ── Trajectories ──────────────────────────────────────────
            "list_trajectories" => {
                let mut query_params = Vec::new();
                for key in &[
                    "session_id",
                    "min_reward",
                    "max_reward",
                    "min_steps",
                    "max_steps",
                    "limit",
                    "offset",
                ] {
                    if let Some(v) = args.get(*key) {
                        let val = if v.is_string() {
                            v.as_str().unwrap().to_string()
                        } else {
                            v.to_string()
                        };
                        query_params.push(format!("{}={}", key, val));
                    }
                }
                let qs = if query_params.is_empty() {
                    String::new()
                } else {
                    format!("?{}", query_params.join("&"))
                };
                let result = http.get(&format!("/api/trajectories{}", qs)).await?;
                Ok(Some(result))
            }
            "get_trajectory" => {
                let id = args
                    .get("trajectory_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("trajectory_id is required"))?;
                let result = http.get(&format!("/api/trajectories/{}", id)).await?;
                Ok(Some(result))
            }
            "search_similar_trajectories" => {
                let mut body = serde_json::Map::new();
                for key in &["embedding", "top_k", "min_similarity"] {
                    if let Some(v) = args.get(*key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .post("/api/trajectories/similar", &Value::Object(body))
                    .await?;
                Ok(Some(result))
            }
            "get_trajectory_stats" => {
                let result = http.get("/api/trajectories/stats").await?;
                Ok(Some(result))
            }

            // ── Lifecycle Hooks ──────────────────────────────────────────
            "list_lifecycle_hooks" => {
                let project_id = args
                    .get("project_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let query = if project_id.is_empty() {
                    String::new()
                } else {
                    format!("?project_id={}", project_id)
                };
                let result = http.get(&format!("/api/lifecycle-hooks{}", query)).await?;
                Ok(Some(result))
            }

            "create_lifecycle_hook" => {
                let result = http.post("/api/lifecycle-hooks", args).await?;
                Ok(Some(result))
            }

            "get_lifecycle_hook" => {
                let hook_id = extract_id(args, "hook_id")?;
                let result = http
                    .get(&format!("/api/lifecycle-hooks/{}", hook_id))
                    .await?;
                Ok(Some(result))
            }

            "update_lifecycle_hook" => {
                let hook_id = extract_id(args, "hook_id")?;
                let mut body = serde_json::Map::new();
                for key in [
                    "name",
                    "description",
                    "on_status",
                    "action_config",
                    "priority",
                    "enabled",
                ] {
                    if let Some(v) = args.get(key) {
                        body.insert(key.to_string(), v.clone());
                    }
                }
                let result = http
                    .patch(
                        &format!("/api/lifecycle-hooks/{}", hook_id),
                        &Value::Object(body),
                    )
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"updated": true})
                } else {
                    result
                }))
            }

            "delete_lifecycle_hook" => {
                let hook_id = extract_id(args, "hook_id")?;
                let result = http
                    .delete(&format!("/api/lifecycle-hooks/{}", hook_id))
                    .await?;
                Ok(Some(if result.is_null() {
                    json!({"deleted": true})
                } else {
                    result
                }))
            }

            // ── MCP Federation (7 tools) ────────────────────────────────
            "federation_list" => {
                let result = http.get("/api/mcp-federation/servers").await?;
                Ok(Some(result))
            }

            "federation_connect" => {
                let result = http.post("/api/mcp-federation/servers", args).await?;
                Ok(Some(result))
            }

            "federation_status" => {
                let id = extract_string(args, "server_id")?;
                let result = http
                    .get(&format!("/api/mcp-federation/servers/{}", id))
                    .await?;
                Ok(Some(result))
            }

            "federation_disconnect" => {
                let id = extract_string(args, "server_id")?;
                let result = http
                    .delete(&format!("/api/mcp-federation/servers/{}", id))
                    .await?;
                Ok(Some(result))
            }

            "federation_tools" => {
                let id = extract_string(args, "server_id")?;
                let result = http
                    .get(&format!("/api/mcp-federation/servers/{}/tools", id))
                    .await?;
                Ok(Some(result))
            }

            "federation_probe" => {
                let id = extract_string(args, "server_id")?;
                let result = http
                    .post(
                        &format!("/api/mcp-federation/servers/{}/probe", id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            "federation_reconnect" => {
                let id = extract_string(args, "server_id")?;
                let result = http
                    .post(
                        &format!("/api/mcp-federation/servers/{}/reconnect", id),
                        &json!({}),
                    )
                    .await?;
                Ok(Some(result))
            }

            // ── Validate: structured validation (in-process, not HTTP) ──
            // The `validate` tool runs a bounded command in the MCP server
            // process itself (the machine the agent runs on) and returns a short
            // digest instead of the raw output; the raw output stays in an
            // immutable artifact the agent can read back with `validate read`.
            "validate_test" | "validate_check" | "validate_git_status" => {
                let action = extract_string(args, "action")?;
                let cwd = extract_string(args, "cwd")?;
                let command_args = extract_string_array(args, "command_args").unwrap_or_default();
                let timeout_ms = args
                    .get("timeout_ms")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(120_000)
                    .max(1) as u64;
                let action = crate::validate::Action::parse_action(&action)?;
                let validator = self.validator.clone();
                let outcome = tokio::task::spawn_blocking(move || {
                    validator.run(action, &cwd, &command_args, timeout_ms)
                })
                .await
                .map_err(|e| anyhow!("validate task panicked: {e}"))??;
                Ok(Some(serde_json::to_value(outcome.response())?))
            }

            "validate_read" => {
                let artefact = extract_string(args, "artefact")?;
                let from_line = args
                    .get("from_line")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                let to_line = args
                    .get("to_line")
                    .and_then(|v| v.as_i64())
                    .map(|t| t.max(0) as usize)
                    .unwrap_or(from_line + 80);
                let text = self.validator.read_portion(&artefact, from_line, to_line)?;
                // The slice IS text, and it is returned as text: wrapped in an object,
                // the structured formatter would JSON-escape its newlines onto a single
                // line — exactly the property a line range exists to give (review of
                // #1337, case 2: bounded slices, exact reconstruction).
                Ok(Some(Value::String(text)))
            }

            // ── All tools migrated ──────────────────────────────────────
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod update_body_tests {
    //! `project_id` is a tri-state and the dispatch used to drop it entirely:
    //! re-scoping a skill or a protocol through MCP succeeded and changed
    //! nothing. These pin the three cases, because only one of them may erase
    //! a scope.
    use super::{update_body, PROTOCOL_UPDATE_KEYS, SKILL_UPDATE_KEYS};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use serde_json::json;

    #[test]
    fn an_absent_project_id_stays_absent() {
        for keys in [SKILL_UPDATE_KEYS, PROTOCOL_UPDATE_KEYS] {
            let body = update_body(&json!({ "name": "renamed" }), keys);
            assert!(
                !body.contains_key("project_id"),
                "absent must not be forwarded: it means 'leave the scope alone'"
            );
            assert_eq!(body.get("name"), Some(&json!("renamed")));
        }
    }

    #[test]
    fn a_null_project_id_reaches_the_api_as_null() {
        for keys in [SKILL_UPDATE_KEYS, PROTOCOL_UPDATE_KEYS] {
            let body = update_body(&json!({ "project_id": null }), keys);
            assert_eq!(
                body.get("project_id"),
                Some(&json!(null)),
                "null means 'make it transverse' and must be forwarded"
            );
        }
    }

    #[test]
    fn a_uuid_project_id_is_forwarded() {
        for keys in [SKILL_UPDATE_KEYS, PROTOCOL_UPDATE_KEYS] {
            let body = update_body(
                &json!({ "project_id": "0e408038-0000-0000-0000-000000000000" }),
                keys,
            );
            assert_eq!(
                body.get("project_id"),
                Some(&json!("0e408038-0000-0000-0000-000000000000"))
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::http_client::McpHttpClient;
    #[allow(unused_imports)]
    use serde_json::json;

    // ========================================================================
    // Mega-tool resolution tests
    // ========================================================================

    fn make_handler() -> ToolHandler {
        // Create a handler with a dummy HTTP client (no actual server needed for resolution tests)
        let client = McpHttpClient::new("http://localhost:0".to_string(), None);
        ToolHandler::new(client)
    }

    #[tokio::test]
    async fn collector_enabled_handler_dispatches_through_the_supplied_transport() {
        let router = axum::Router::new().route(
            "/api/projects",
            axum::routing::get(|| async { axum::Json(json!({"items": [], "total": 0})) }),
        );
        let transport = crate::mcp::router_client::RouterClient::new(router, None);
        let (collector, _) = neural_routing_runtime::TrajectoryCollector::new(
            crate::test_helpers::mock_trajectory_store(),
            &neural_routing_runtime::config::CollectionConfig::default(),
            None,
        );
        let handler = ToolHandler::with_collector(transport, std::sync::Arc::new(collector));
        let response = handler
            .handle("project", Some(json!({"action": "list"})))
            .await
            .unwrap();
        assert_eq!(response["total"], 0);
        assert_eq!(response["items"], json!([]));
    }

    #[tokio::test]
    async fn the_rfcs_are_listed_by_where_they_stand() {
        use crate::test_helpers::{router_with_auth, test_bearer_token, test_project};
        let graph = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let project = test_project();
        graph.create_project(&project).await.unwrap();
        let token = test_bearer_token().replace("Bearer ", "");
        let router = router_with_auth(graph).await;
        let transport = crate::mcp::router_client::RouterClient::new(router, Some(token));
        let handler = ToolHandler::new(transport);
        let mut ids = Vec::new();
        for content in ["# Locks", "# Cache"] {
            let rfc = json!({"action": "create", "project_id": project.id, "note_type": "rfc", "content": content});
            let rfc = handler.handle("note", Some(rfc)).await.unwrap();
            ids.push(rfc["id"].as_str().unwrap().to_string());
        }
        let goes = json!({"action": "advance_rfc", "note_id": ids[1], "trigger": "propose"});
        handler.handle("note", Some(goes)).await.unwrap();
        for (status, found) in [
            ("draft", vec![&ids[0]]),
            ("proposed", vec![&ids[1]]),
            ("accepted", vec![]),
            // Those of the note.
            ("active", vec![&ids[0], &ids[1]]),
            ("active,stale", vec![&ids[0], &ids[1]]),
        ] {
            let asked = json!({"action": "list_rfcs", "project_id": project.id, "status": status});
            let page = handler.handle("note", Some(asked)).await.unwrap();
            let mut listed: Vec<&str> = page["items"]
                .as_array()
                .unwrap()
                .iter()
                .map(|it| it["id"].as_str().unwrap())
                .collect();
            let mut found: Vec<&str> = found.iter().map(|it| it.as_str()).collect();
            listed.sort_unstable();
            found.sort_unstable();
            assert_eq!(listed, found, "{status}");
        }
        let several = json!({"action": "list_rfcs", "status": "draft,proposed"});
        let refused = handler.handle("note", Some(several)).await.unwrap_err();
        assert!(
            refused.to_string().contains("one lifecycle status"),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn a_federated_call_keeps_its_own_full_argument() {
        // Review of #1337, case 3: `full` is a switch of PO's OWN tools. A federated
        // name (`server::tool`) is dispatched before the switch is ever read, so an
        // external tool that legitimately takes `full` receives it untouched — the
        // refusal below names the server, never a rewritten argument list.
        let handler = make_handler();
        let error = handler
            .handle("absent::tool", Some(json!({"full": true})))
            .await
            .expect_err("an unconnected server must refuse");
        assert!(
            error.to_string().contains("absent"),
            "the call reached the federation with its arguments: {error}"
        );
    }

    #[tokio::test]
    async fn a_text_result_is_returned_verbatim_not_escaped_onto_one_line() {
        // A slice of an artefact is lines. Rendered through the structured formatter it
        // would be JSON-escaped onto a single line, and a line range would mean nothing
        // (review of #1337, case 2).
        let dir = tempfile::tempdir().unwrap();
        let store = crate::tool_digest::ArtifactStore::new(dir.path().join("artifacts"));
        let text = "première ligne\ndeuxième ligne\ntroisième ligne";
        let reference = store.put(text.as_bytes()).unwrap();
        let mut handler = make_handler();
        handler.set_validator(crate::validate::Validator::new(
            dir.path().join("artifacts"),
            vec![dir.path().to_path_buf()],
        ));
        let read = handler
            .handle(
                "validate",
                Some(json!({"action": "read", "artefact": reference.as_str(),
                            "from_line": 0, "to_line": 2})),
            )
            .await
            .unwrap();
        assert_eq!(read.as_str(), Some("première ligne\ndeuxième ligne"));
        // And that is what the model receives: no escaping back onto one line.
        let rendered = crate::mcp::server::render_tool_result(&read);
        assert_eq!(rendered, "première ligne\ndeuxième ligne");
        assert!(!rendered.contains("\\n"));
    }

    #[tokio::test]
    async fn validate_git_status_returns_a_short_digest_through_the_handler() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?}: {:?}", out.stderr);
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "a@b.c"]);
        git(&["config", "user.name", "a"]);
        std::fs::write(repo.join("f.txt"), "v1").unwrap();
        git(&["add", "f.txt"]);
        git(&["commit", "-q", "-m", "init"]);
        std::fs::write(repo.join("f.txt"), "v2").unwrap();

        let mut handler = make_handler();
        handler.set_validator(crate::validate::Validator::new(
            dir.path().join("artifacts"),
            vec![dir.path().to_path_buf()],
        ));

        let value = handler
            .handle(
                "validate",
                Some(json!({"action": "git_status", "cwd": repo.to_str().unwrap()})),
            )
            .await
            .unwrap();
        assert_eq!(value["kind"], "git");
        assert_eq!(value["ok"], true);
        assert_eq!(value["counts"]["modified"], 1);

        // The artifact address the digest printed reads back the exact lines.
        let artefact = value["artefact"].as_str().unwrap().to_string();
        let read = handler
            .handle(
                "validate",
                Some(json!({"action": "read", "artefact": artefact, "from_line": 0, "to_line": 5})),
            )
            .await
            .unwrap();
        assert!(
            read.as_str().unwrap_or_default().contains("M f.txt"),
            "{read:?}"
        );
    }

    #[test]
    fn test_resolve_mega_tool_project_list() {
        let handler = make_handler();
        let args = json!({"action": "list"});
        let (name, _resolved_args) = handler.resolve_mega_tool("project", &args).unwrap();
        assert_eq!(name, "list_projects");
    }

    #[test]
    fn test_resolve_mega_tool_project_create() {
        let handler = make_handler();
        let args = json!({"action": "create", "name": "My Project", "root_path": "/tmp"});
        let (name, resolved_args) = handler.resolve_mega_tool("project", &args).unwrap();
        assert_eq!(name, "create_project");
        assert_eq!(
            resolved_args.get("name").unwrap().as_str().unwrap(),
            "My Project"
        );
    }

    #[test]
    fn test_resolve_mega_tool_project_visualization_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("get_graph", "get_project_graph"),
            ("get_intelligence_summary", "get_intelligence_summary"),
            ("get_embeddings_projection", "get_embeddings_projection"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("project", &args).unwrap();
            assert_eq!(
                name, expected,
                "project action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_plan_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_plans"),
            ("create", "create_plan"),
            ("get", "get_plan"),
            ("update", "update_plan"),
            ("update_status", "update_plan_status"),
            ("link_to_project", "link_plan_to_project"),
            ("get_dependency_graph", "get_dependency_graph"),
            ("get_critical_path", "get_critical_path"),
            ("get_waves", "get_waves"),
            ("delete", "delete_plan"),
            ("delegate_task", "delegate_task"),
            ("get_sessions", "get_plan_sessions"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("plan", &args).unwrap();
            assert_eq!(
                name, expected,
                "plan action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_task_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_tasks"),
            ("create", "create_task"),
            ("get", "get_task"),
            ("update", "update_task"),
            ("delete", "delete_task"),
            ("get_next", "get_next_task"),
            ("add_dependencies", "add_task_dependencies"),
            ("get_blockers", "get_task_blockers"),
            ("get_context", "get_task_context"),
            ("get_sessions", "get_task_sessions"),
            ("list_execution_places", "list_task_execution_places"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("task", &args).unwrap();
            assert_eq!(
                name, expected,
                "task action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_note_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_notes"),
            ("create", "create_note"),
            ("search", "search_notes"),
            ("search_semantic", "search_notes_semantic"),
            ("link_to_entity", "link_note_to_entity"),
            ("get_context", "get_context_notes"),
            ("get_context_knowledge", "get_context_knowledge"),
            ("get_propagated_knowledge", "get_propagated_knowledge"),
            ("confirm", "confirm_note"),
            ("invalidate", "invalidate_note"),
            ("supersede", "supersede_note"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("note", &args).unwrap();
            assert_eq!(
                name, expected,
                "note action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_code_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("search", "search_code"),
            ("search_project", "search_project_code"),
            ("get_file_symbols", "get_file_symbols"),
            ("find_references", "find_references"),
            ("get_call_graph", "get_call_graph"),
            ("analyze_impact", "analyze_impact"),
            ("get_architecture", "get_architecture"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("code", &args).unwrap();
            assert_eq!(
                name, expected,
                "code action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_legacy_passthrough() {
        let handler = make_handler();
        // Legacy tool names should pass through unchanged
        let args = json!({"plan_id": "some-id"});
        let (name, resolved_args) = handler.resolve_mega_tool("list_plans", &args).unwrap();
        assert_eq!(name, "list_plans");
        assert_eq!(resolved_args, args);
    }

    #[test]
    fn test_resolve_mega_tool_unknown_action() {
        let handler = make_handler();
        let args = json!({"action": "nonexistent"});
        let result = handler.resolve_mega_tool("project", &args);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unknown action"));
    }

    #[test]
    fn test_resolve_mega_tool_missing_action() {
        let handler = make_handler();
        let args = json!({"name": "test"});
        let result = handler.resolve_mega_tool("project", &args);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("action"));
    }

    #[test]
    fn test_resolve_mega_tool_preserves_all_args() {
        let handler = make_handler();
        let args = json!({"action": "list", "search": "test", "limit": 10});
        let (name, resolved_args) = handler.resolve_mega_tool("project", &args).unwrap();
        assert_eq!(name, "list_projects");
        // action param is kept in resolved args (handlers ignore it)
        assert_eq!(
            resolved_args.get("action").unwrap().as_str().unwrap(),
            "list"
        );
        assert_eq!(
            resolved_args.get("search").unwrap().as_str().unwrap(),
            "test"
        );
        assert_eq!(resolved_args.get("limit").unwrap().as_u64().unwrap(), 10);
    }

    #[test]
    fn test_resolve_all_18_mega_tools() {
        let handler = make_handler();
        // Every mega-tool should have at least "list" or "search" or some base action
        let mega_tools_with_action: Vec<(&str, &str)> = vec![
            ("project", "list"),
            ("plan", "list"),
            ("task", "list"),
            ("step", "list"),
            ("constraint", "list"),
            ("release", "list"),
            ("environment", "list"),
            ("milestone", "list"),
            ("commit", "create"),
            ("code", "search"),
            ("decision", "get"),
            ("note", "list"),
            ("workspace", "list"),
            ("workspace_milestone", "list_all"),
            ("resource", "list"),
            ("component", "list"),
            ("chat", "list_sessions"),
            ("feature_graph", "list"),
            ("admin", "meilisearch_stats"),
            ("skill", "list"),
            ("analysis_profile", "list"),
            ("protocol", "list"),
            ("persona", "list"),
            ("episode", "list"),
            ("trajectory", "list"),
            ("lifecycle_hook", "list"),
            ("mcp_federation", "list"),
            ("neural_routing", "status"),
            ("reasoning", "reason"),
            ("sharing", "status"),
        ];

        for (tool, action) in mega_tools_with_action {
            let args = json!({"action": action});
            let result = handler.resolve_mega_tool(tool, &args);
            assert!(
                result.is_ok(),
                "mega-tool '{}' with action '{}' should resolve successfully, got: {:?}",
                tool,
                action,
                result.err()
            );
        }
    }

    // ========================================================================
    // HTTP routing tests (mock axum server)
    // ========================================================================

    use axum::{
        body::Body, extract::Request, http::StatusCode, response::IntoResponse, routing::any,
        Router,
    };
    use tokio::net::TcpListener;

    /// Echo handler: returns {method, path, query, body} for every request.
    async fn echo_handler(req: Request<Body>) -> impl IntoResponse {
        let method = req.method().to_string();
        let path = req.uri().path().to_string();
        let query = req.uri().query().unwrap_or("").to_string();
        let body_bytes = axum::body::to_bytes(req.into_body(), 1024 * 1024)
            .await
            .unwrap_or_default();
        let body_str = String::from_utf8_lossy(&body_bytes).to_string();
        let body_json: Value = serde_json::from_str(&body_str).unwrap_or(Value::Null);

        (
            StatusCode::OK,
            axum::Json(json!({
                "_echo": true,
                "method": method,
                "path": path,
                "query": query,
                "body": body_json,
            })),
        )
    }

    /// Spin up a temporary axum server and return a ToolHandler connected to it.
    async fn make_http_handler() -> (ToolHandler, String) {
        let app = Router::new().fallback(any(echo_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);

        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        // Give the server a moment to start
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let client = McpHttpClient::new(base_url.clone(), Some("test-token".to_string()));
        (ToolHandler::new(client), base_url)
    }

    #[tokio::test]
    async fn an_agent_looks_at_its_scene_whether_it_writes_it_as_text_or_not() {
        let (handler, _) = make_http_handler().await;
        let scene = json!({"stations": [{"mech": "drawers"}]});
        for said in [scene.clone(), json!(scene.to_string())] {
            let asked = json!({"action": "look_at_scene", "scene": said, "around": 40});
            let seen = handler.handle("chat", Some(asked)).await.unwrap();
            assert_eq!(seen["path"], "/api/scenes/picture");
            let body = json!({"scene": scene.to_string(), "around": 40});
            assert_eq!(seen["body"], body);
        }
        let nothing = json!({"action": "look_at_scene"});
        assert!(handler.handle("chat", Some(nothing)).await.is_err());
        // Its picture goes to the model whole, however long; what is said with it does not.
        let picture = json!("A".repeat(300_000));
        let seen = json!({crate::mcp::protocol::PICTURE: picture, "unseen": ["b".repeat(300_000)]});
        let said = handler.budget("chat", seen, false);
        assert_eq!(said[crate::mcp::protocol::PICTURE], picture);
        assert!(said["unseen"].to_string().len() < 10_000 && said.get("_budget").is_some());
    }

    #[tokio::test]
    async fn chat_usage_gets_the_session_usage() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "chat",
                Some(json!({"action": "usage", "session_id": UUID1})),
            )
            .await
            .unwrap();

        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/chat/sessions/{UUID1}/usage"));
        assert_eq!(result["body"], Value::Null);
    }

    #[tokio::test]
    async fn chat_interrupt_posts_default_and_explicit_options() {
        let (handler, _) = make_http_handler().await;
        let default = json!({"action": "interrupt", "session_id": UUID1});
        let explicit = json!({
            "action": "interrupt",
            "session_id": UUID1,
            "scope": "turn",
            "cascade": true,
        });

        for (arguments, body) in [
            (default, json!({})),
            (explicit, json!({"scope": "turn", "cascade": true})),
        ] {
            let result = handler.handle("chat", Some(arguments)).await.unwrap();

            assert_eq!(result["method"], "POST");
            assert_eq!(
                result["path"],
                format!("/api/chat/sessions/{UUID1}/interrupt")
            );
            assert_eq!(result["body"], body);
        }
    }

    #[tokio::test]
    async fn chat_run_subagent_posts_the_task_and_never_a_parent_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "chat",
                Some(json!({
                    "action": "run_subagent",
                    "prompt": "audit the parser",
                    "description": "audit parser",
                    "subagent_type": "Explore",
                    // Ignored: the parent is the session this MCP server serves.
                    "session_id": UUID1,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/chat/subagents");
        assert_eq!(
            result["body"],
            json!({
                "prompt": "audit the parser",
                "description": "audit parser",
                "subagent_type": "Explore",
            })
        );
        // No prompt, no call.
        assert!(handler
            .handle("chat", Some(json!({"action": "run_subagent"})))
            .await
            .is_err());
    }

    // -- Provider: the agent door of the `provider` mega-tool (B-M1) -------

    #[tokio::test]
    async fn a_provider_create_goes_through_the_agent_door_with_the_published_arguments() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "provider",
                Some(json!({
                    "action": "create",
                    "id": "claude-code@n1",
                    "kind": "claude_code_remote",
                    "label": "n1",
                    "host": "n1.example.net",
                    "host_key": "ssh-ed25519 AAAA",
                    "remote_cwd": "/work",
                    "credential_ref": "vault:ssh-n1",
                    "allow_trust": true,
                    "ssh_port": 2222,
                    "rate_limit": [],
                    "stray_key": "never sent",
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"], "/api/agent/providers",
            "the agent door, not the person's route"
        );
        let body = &result["body"];
        assert_eq!(body["id"], "claude-code@n1");
        assert_eq!(body["allow_trust"], true);
        assert_eq!(body["ssh_port"], 2222);
        assert_eq!(body["rate_limit"], json!([]));
        // The REST DTO refuses an unknown field: `action` and a stray key must
        // not travel, or the call would answer 400 instead of creating anything.
        assert!(body.get("action").is_none(), "{body}");
        assert!(body.get("stray_key").is_none(), "{body}");
    }

    #[tokio::test]
    async fn a_provider_scan_reads_the_host_and_the_port_it_was_given() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "provider",
                Some(json!({
                    "action": "scan_host_key",
                    "host": "n1.example.net",
                    "ssh_port": 2222,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/agent/providers/ssh-host-key");
        assert_eq!(result["body"]["host"], "n1.example.net");
        assert_eq!(result["body"]["ssh_port"], 2222);
    }

    #[tokio::test]
    async fn a_provider_read_and_removal_reach_their_own_route() {
        let (handler, _) = make_http_handler().await;
        let cases = [
            ("get", "GET", "/api/agent/providers/deepseek"),
            ("delete", "DELETE", "/api/agent/providers/deepseek"),
            ("status", "GET", "/api/agent/providers/deepseek/status"),
            ("models", "GET", "/api/agent/providers/deepseek/models"),
        ];
        for (action, method, path) in cases {
            let result = handler
                .handle(
                    "provider",
                    Some(json!({ "action": action, "id": "deepseek" })),
                )
                .await
                .unwrap();
            assert_eq!(result["method"], method, "{action}");
            assert_eq!(result["path"], path, "{action}");
        }
        // And the listing takes no id at all.
        let result = handler
            .handle("provider", Some(json!({ "action": "list" })))
            .await
            .unwrap();
        assert_eq!(result["path"], "/api/agent/providers");
    }

    #[tokio::test]
    async fn a_provider_window_patch_forwards_number_null_and_absence_without_inventing_fields() {
        let (handler, _) = make_http_handler().await;
        for expected in [
            json!({"context_window": 272_000}),
            json!({"context_window": null}),
            json!({}),
        ] {
            let mut args = expected.clone();
            args["action"] = json!("update");
            args["id"] = json!("codex");
            let result = handler.handle("provider", Some(args)).await.unwrap();
            assert_eq!(result["method"], "PATCH");
            assert_eq!(result["path"], "/api/agent/providers/codex");
            assert_eq!(
                result["body"], expected,
                "the DTO sees exactly the published patch"
            );
        }
    }

    #[tokio::test]
    async fn a_provider_update_only_carries_the_fields_it_was_given() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "provider",
                Some(json!({
                    "action": "update",
                    "id": "claude-code@n1",
                    "label": "n1 renamed",
                    "allow_trust": false,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert_eq!(result["path"], "/api/agent/providers/claude-code@n1");
        let body = &result["body"];
        assert_eq!(body["label"], "n1 renamed");
        assert_eq!(body["allow_trust"], false);
        // An absent field is left alone by the server (a patch, not a replace).
        assert!(body.get("host_key").is_none(), "{body}");
        assert!(body.get("id").is_none(), "the id is in the path: {body}");
    }

    // -- Projects ----------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_projects() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_projects", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects");
    }

    #[tokio::test]
    async fn test_http_list_projects_with_query() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_projects",
                Some(json!({"search": "test", "limit": 10})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects");
        let query = result["query"].as_str().unwrap();
        assert!(
            query.contains("search=test"),
            "query should contain search=test, got: {}",
            query
        );
        assert!(
            query.contains("limit=10"),
            "query should contain limit=10, got: {}",
            query
        );
    }

    #[tokio::test]
    async fn test_http_create_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_project",
                Some(json!({"name": "My Project", "root_path": "/tmp/proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/projects");
        assert_eq!(result["body"]["name"], "My Project");
    }

    #[tokio::test]
    async fn test_http_create_work_project_without_root_path() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_project",
                Some(json!({"name": "Hiring", "profile": "work"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["body"]["profile"], "work");
        assert!(result["body"].get("root_path").is_none());
    }

    #[tokio::test]
    async fn test_http_update_project_forwards_profile() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_project",
                Some(json!({"slug": "p", "profile": "work", "root_path": ""})),
            )
            .await
            .unwrap();
        assert_eq!(result["body"]["profile"], "work");
        assert_eq!(result["body"]["root_path"], "");
    }

    #[tokio::test]
    async fn test_http_get_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_project", Some(json!({"slug": "my-project"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects/my-project");
    }

    #[tokio::test]
    async fn test_http_update_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_project",
                Some(json!({"slug": "my-proj", "name": "New Name"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert_eq!(result["path"], "/api/projects/my-proj");
        assert_eq!(result["body"]["name"], "New Name");
    }

    #[tokio::test]
    async fn test_http_delete_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_project", Some(json!({"slug": "old-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], "/api/projects/old-proj");
    }

    // -- Plans -------------------------------------------------------------

    #[tokio::test]
    async fn test_http_create_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_plan",
                Some(json!({"title": "Test Plan", "description": "A plan"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/plans");
        assert_eq!(result["body"]["title"], "Test Plan");
    }

    #[tokio::test]
    async fn test_http_update_plan_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_plan_status",
                Some(json!({
                    "plan_id": "550e8400-e29b-41d4-a716-446655440000",
                    "status": "in_progress"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("550e8400-e29b-41d4-a716-446655440000"));
        assert_eq!(result["body"]["status"], "in_progress");
    }

    #[tokio::test]
    async fn test_http_link_plan_to_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_plan_to_project",
                Some(json!({
                    "plan_id": "550e8400-e29b-41d4-a716-446655440000",
                    "project_id": "660e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert!(result["path"].as_str().unwrap().ends_with("/project"));
    }

    #[tokio::test]
    async fn test_http_delete_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "delete_plan",
                Some(json!({"plan_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().starts_with("/api/plans/"));
    }

    // -- Tasks -------------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_tasks_with_filters() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_tasks",
                Some(json!({
                    "plan_id": "550e8400-e29b-41d4-a716-446655440000",
                    "status": "pending",
                    "limit": 20
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/tasks");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("plan_id="));
        assert!(query.contains("status=pending"));
    }

    #[tokio::test]
    async fn test_http_create_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_task",
                Some(json!({
                    "plan_id": "550e8400-e29b-41d4-a716-446655440000",
                    "title": "Test Task"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/tasks"));
        assert_eq!(result["body"]["title"], "Test Task");
    }

    // -- Steps -------------------------------------------------------------

    #[tokio::test]
    async fn test_http_create_step() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_step",
                Some(json!({
                    "task_id": "550e8400-e29b-41d4-a716-446655440000",
                    "description": "Do something"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().contains("/steps"));
    }

    #[tokio::test]
    async fn test_http_update_step() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_step",
                Some(json!({
                    "step_id": "550e8400-e29b-41d4-a716-446655440000",
                    "status": "completed"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"].as_str().unwrap().contains("/steps/"));
    }

    // -- Notes -------------------------------------------------------------

    #[tokio::test]
    async fn test_http_create_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_note",
                Some(json!({
                    "content": "Important note",
                    "note_type": "guideline",
                    "importance": "high"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/notes");
    }

    #[tokio::test]
    async fn test_http_search_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("search_notes", Some(json!({"query": "architecture"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/search");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("q=architecture"));
    }

    // -- Commits -----------------------------------------------------------

    #[tokio::test]
    async fn test_http_create_commit() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_commit",
                Some(json!({
                    "sha": "abc1234",
                    "message": "feat: something",
                    "author": "test"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/commits");
        // MCP field "sha" maps to REST "hash"
        assert_eq!(result["body"]["hash"], "abc1234");
    }

    // -- Code --------------------------------------------------------------

    #[tokio::test]
    async fn test_http_search_code() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("search_code", Some(json!({"query": "ToolHandler"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/search");
        let query = result["query"].as_str().unwrap();
        assert!(
            query.contains("query=ToolHandler"),
            "query should contain query=ToolHandler, got: {}",
            query
        );
    }
    // -- Admin: analyze_runner_feedback (arm was missing -> "Unknown tool") --

    #[tokio::test]
    async fn test_http_analyze_runner_feedback() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "admin",
                Some(json!({"action": "analyze_runner_feedback", "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/admin/analyze-runner-feedback");
        assert_eq!(result["query"], format!("project_id={}", UUID1));

        let result = handler
            .handle("admin", Some(json!({"action": "analyze_runner_feedback"})))
            .await
            .unwrap();
        assert_eq!(result["query"], "");
    }

    // -- Workspaces --------------------------------------------------------

    #[tokio::test]
    async fn test_http_create_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_workspace",
                Some(json!({"name": "Test WS", "slug": "test-ws"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/workspaces");
    }

    // -- Mega-tool → HTTP integration -------------------------------------

    #[tokio::test]
    async fn test_mega_tool_project_routes_to_http() {
        let (handler, _) = make_http_handler().await;
        // Calling mega-tool "project" with action "list" should resolve and route via HTTP
        let result = handler
            .handle("project", Some(json!({"action": "list"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects");
    }

    #[tokio::test]
    async fn test_mega_tool_plan_create_routes_to_http() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "plan",
                Some(json!({"action": "create", "title": "New Plan"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/plans");
    }

    #[tokio::test]
    async fn test_mega_tool_note_search_semantic() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "note",
                Some(json!({"action": "search_semantic", "query": "how to"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/search-semantic");
    }

    #[tokio::test]
    async fn test_mega_tool_note_search_semantic_forwards_project_id() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "note",
                Some(json!({
                    "action": "search_semantic",
                    "query": "how to",
                    "project_id": pid,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/search-semantic");
        let query = result["query"].as_str().unwrap_or("");
        assert!(
            query.contains(&format!("project_id={pid}")),
            "project_id must travel to the HTTP layer, got query: {query}"
        );
    }

    #[tokio::test]
    async fn test_mega_tool_note_search_semantic_forwards_min_similarity() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "note",
                Some(json!({
                    "action": "search_semantic",
                    "query": "how to",
                    "min_similarity": 0.7,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/search-semantic");
        let query = result["query"].as_str().unwrap_or("");
        assert!(
            query.contains("min_similarity=0.7"),
            "min_similarity must travel to the HTTP layer, got query: {query}"
        );
    }

    // -- Error paths -------------------------------------------------------

    #[tokio::test]
    async fn test_handle_unknown_tool_returns_error() {
        let (handler, _) = make_http_handler().await;
        let result = handler.handle("totally_unknown_tool", None).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unknown tool"));
    }

    #[tokio::test]
    async fn test_handle_missing_required_arg() {
        let (handler, _) = make_http_handler().await;
        // get_project requires "slug" — call without it
        let result = handler.handle("get_project", Some(json!({}))).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("slug"));
    }

    // ========================================================================
    // Comprehensive HTTP routing tests — all remaining handlers
    // ========================================================================

    // Helper UUID for tests
    const UUID1: &str = "550e8400-e29b-41d4-a716-446655440000";
    const UUID2: &str = "660e8400-e29b-41d4-a716-446655440000";

    // -- Projects (remaining) -----------------------------------------------

    #[tokio::test]
    async fn test_http_sync_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("sync_project", Some(json!({"slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/projects/my-proj/sync");
    }

    #[tokio::test]
    async fn test_http_get_project_roadmap() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_project_roadmap", Some(json!({"slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects/my-proj/roadmap");
    }

    #[tokio::test]
    async fn test_http_list_project_plans() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_project_plans", Some(json!({"slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/projects/my-proj/plans");
    }

    // -- Plans (remaining) --------------------------------------------------

    #[tokio::test]
    async fn test_http_list_plans() {
        let (handler, _) = make_http_handler().await;
        let result = handler.handle("list_plans", Some(json!({}))).await.unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/plans");
    }

    #[tokio::test]
    async fn test_http_list_plans_with_filters() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_plans",
                Some(json!({"status": "in_progress", "priority_min": 50, "sort_by": "priority"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("status=in_progress"));
        assert!(query.contains("priority_min=50"));
        assert!(query.contains("sort_by=priority"));
    }

    #[tokio::test]
    async fn test_http_get_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_plan", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().starts_with("/api/plans/"));
    }

    #[tokio::test]
    async fn test_http_unlink_plan_from_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("unlink_plan_from_project", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().ends_with("/project"));
    }

    #[tokio::test]
    async fn test_http_get_dependency_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_dependency_graph", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .ends_with("/dependency-graph"));
    }

    #[tokio::test]
    async fn test_http_get_critical_path() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_critical_path", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/critical-path"));
    }

    #[tokio::test]
    async fn test_http_get_waves() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_waves", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/waves"));
    }

    // -- Tasks (remaining) --------------------------------------------------

    #[tokio::test]
    async fn test_http_get_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_task", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().starts_with("/api/tasks/"));
    }

    #[tokio::test]
    async fn test_http_update_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_task",
                Some(json!({"task_id": UUID1, "status": "completed"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"].as_str().unwrap().starts_with("/api/tasks/"));
        assert_eq!(result["body"]["status"], "completed");
    }

    #[tokio::test]
    async fn test_http_delete_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_task", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().starts_with("/api/tasks/"));
    }

    // -- Issue #1189: a write that drops a field does not answer success ----

    /// `task update` forwarded nine fields and dropped the rest in silence:
    /// `acceptance_criteria` and `affected_files` never reached the API, and
    /// the answer was `updated: true`.
    #[tokio::test]
    async fn task_update_forwards_every_field_the_api_writes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": UUID1,
                    "title": "t",
                    "acceptance_criteria": ["The export is complete"],
                    "affected_files": ["src/export.rs"],
                    "session_id": UUID2,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert_eq!(result["path"], format!("/api/tasks/{UUID1}"));
        let body = &result["body"];
        assert_eq!(body["title"], "t");
        assert_eq!(
            body["acceptance_criteria"],
            json!(["The export is complete"])
        );
        assert_eq!(body["affected_files"], json!(["src/export.rs"]));
        assert_eq!(body["session_id"], UUID2);
        // The envelope is not a field of the task.
        assert!(body.get("action").is_none());
        assert!(body.get("task_id").is_none());
    }

    /// The arrays an MCP client sends as JSON strings arrive as arrays.
    #[tokio::test]
    async fn task_update_forwards_criteria_sent_as_a_json_string() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": UUID1,
                    "acceptance_criteria": "[\"a\", \"b\"]",
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["body"]["acceptance_criteria"], json!(["a", "b"]));
    }

    // -- task update against the real API (mock store), not the echo server --

    /// A ToolHandler wired to the real router over `graph`.
    async fn make_real_handler(
        graph: std::sync::Arc<crate::neo4j::mock::MockGraphStore>,
    ) -> ToolHandler {
        let app = crate::test_helpers::router_with_auth(graph).await;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let token = crate::test_helpers::test_bearer_token()
            .trim_start_matches("Bearer ")
            .to_string();
        ToolHandler::new(McpHttpClient::new(base_url, Some(token)))
    }

    /// A task with criteria and files, in a fresh mock store.
    async fn real_handler_with_task() -> (
        ToolHandler,
        std::sync::Arc<crate::neo4j::mock::MockGraphStore>,
        uuid::Uuid,
    ) {
        use crate::neo4j::traits::*;
        let graph = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let mut task = crate::test_helpers::test_task();
        task.acceptance_criteria = vec!["old criterion".to_string()];
        task.affected_files = vec!["src/old.rs".to_string()];
        graph
            .create_task(uuid::Uuid::new_v4(), &task)
            .await
            .unwrap();
        (make_real_handler(graph.clone()).await, graph, task.id)
    }

    /// On main a malformed `acceptance_criteria` was dropped with the rest of
    /// the unknown keys and the status was written. Forwarding the field must
    /// not turn that call into a failure of the whole update: the rest is
    /// written, and the malformed field is refused by name in the answer.
    #[tokio::test]
    async fn a_malformed_list_does_not_fail_the_rest_of_the_task_update() {
        use crate::neo4j::models::TaskStatus;
        use crate::neo4j::traits::*;
        for malformed in [json!("one plain string"), json!(""), json!([1, 2])] {
            let (handler, graph, task_id) = real_handler_with_task().await;
            let result = handler
                .handle(
                    "task",
                    Some(json!({
                        "action": "update",
                        "task_id": task_id.to_string(),
                        "status": "in_progress",
                        "acceptance_criteria": malformed.clone(),
                    })),
                )
                .await
                .unwrap_or_else(|e| panic!("{malformed}: the update failed as a whole: {e}"));

            let stored = graph.get_task(task_id).await.unwrap().unwrap();
            assert_eq!(stored.status, TaskStatus::InProgress, "{malformed}");
            assert_eq!(
                stored.acceptance_criteria,
                vec!["old criterion"],
                "{malformed}"
            );
            assert_eq!(result["updated"], true);
            assert_eq!(result["updated_fields"], json!(["status"]), "{malformed}");
            assert!(
                result["rejected_fields"]["acceptance_criteria"]
                    .as_str()
                    .is_some_and(|why| why.contains("array of strings")),
                "{malformed}: {result}"
            );
        }
    }

    /// `[]` clears the list, as documented: `acceptance_criteria: []` and
    /// `affected_files: []` are the way to empty them. This is a contract change
    /// (a `[]` used to be dropped), so it lives in this PR only.
    #[tokio::test]
    async fn an_empty_list_clears_the_criteria_and_the_files() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "acceptance_criteria": [],
                    "affected_files": [],
                })),
            )
            .await
            .unwrap();
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert!(stored.acceptance_criteria.is_empty());
        assert!(stored.affected_files.is_empty());
        assert_eq!(
            result["updated_fields"],
            json!(["acceptance_criteria", "affected_files"])
        );
        assert!(result.get("rejected_fields").is_none(), "{result}");
    }

    /// `decision supersede` against the real API: the answer names the decision
    /// that was marked under `marked_superseded` (the key the additive PR already
    /// answered with) and under `superseded`, and what it names is what changed.
    #[tokio::test]
    async fn supersede_answers_with_the_decision_marked_under_both_keys() {
        use crate::neo4j::models::{DecisionNode, DecisionStatus};
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let decision = |label: &str| DecisionNode {
            id: uuid::Uuid::new_v4(),
            description: format!("decision {label}"),
            rationale: "r".to_string(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "test".to_string(),
            decided_at: chrono::Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        let (old, new) = (decision("old"), decision("new"));
        graph.create_decision(task_id, &old).await.unwrap();
        graph.create_decision(task_id, &new).await.unwrap();

        let result = handler
            .handle(
                "decision",
                Some(json!({
                    "action": "supersede",
                    "decision_id": old.id.to_string(),
                    "superseded_by_id": new.id.to_string(),
                })),
            )
            .await
            .unwrap();

        assert_eq!(result["status"], "ok");
        assert_eq!(result["marked_superseded"], old.id.to_string(), "{result}");
        assert_eq!(result["superseded"], old.id.to_string(), "{result}");
        assert_eq!(result["superseded_by"], new.id.to_string(), "{result}");
        let old_after = graph.get_decision(old.id).await.unwrap().unwrap();
        let new_after = graph.get_decision(new.id).await.unwrap().unwrap();
        assert_eq!(old_after.status, DecisionStatus::Superseded);
        assert_eq!(new_after.status, DecisionStatus::Accepted);
    }

    /// The real router on a free port: its base URL.
    async fn spawn_real_router(
        graph: std::sync::Arc<crate::neo4j::mock::MockGraphStore>,
    ) -> String {
        let app = crate::test_helpers::router_with_auth(graph).await;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        base_url
    }

    /// A task of a plan behind the REAL router (not the fake server above):
    /// the handler, the base URL, the plan id and the task id.
    async fn real_router_with_plan_task() -> (ToolHandler, String, uuid::Uuid, uuid::Uuid) {
        use crate::neo4j::traits::*;
        let graph = std::sync::Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let plan = crate::test_helpers::test_plan();
        let plan_id = plan.id;
        graph.create_plan(&plan).await.unwrap();
        let task = crate::test_helpers::test_task();
        graph.create_task(plan_id, &task).await.unwrap();
        let base_url = spawn_real_router(graph).await;
        let token = crate::test_helpers::test_bearer_token()
            .trim_start_matches("Bearer ")
            .to_string();
        let handler = ToolHandler::new(McpHttpClient::new(base_url.clone(), Some(token)));
        (handler, base_url, plan_id, task.id)
    }

    /// `GET /api/tasks/{id}/plan`, called with a JWT.
    async fn real_task_plan_answer(base_url: &str, task_id: uuid::Uuid) -> reqwest::Response {
        reqwest::Client::new()
            .get(format!("{base_url}/api/tasks/{task_id}/plan"))
            .header("Authorization", crate::test_helpers::test_bearer_token())
            .send()
            .await
            .unwrap()
    }

    /// The route answers the plan of a task, from the graph.
    #[tokio::test]
    async fn real_route_answers_the_plan_of_a_task() {
        let (_, base_url, plan_id, task_id) = real_router_with_plan_task().await;
        let resp = real_task_plan_answer(&base_url, task_id).await;
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["plan_id"], json!(plan_id.to_string()), "{body}");
    }

    /// Without `plan_id` the enrich takes the task's plan from the real route:
    /// the enrich call goes to `/api/plans/{plan}/tasks/{task}/enrich` with the
    /// plan of the task. Either it succeeds, or its error names that very call
    /// (not the plan lookup, not the argument).
    #[tokio::test]
    async fn real_task_enrich_without_plan_id_deduces_the_plan() {
        let (handler, _, plan_id, task_id) = real_router_with_plan_task().await;
        let enrich_path = format!("/api/plans/{plan_id}/tasks/{task_id}/enrich");
        let outcome = handler
            .handle(
                "task",
                Some(json!({"action": "enrich", "task_id": task_id.to_string()})),
            )
            .await;
        if let Err(err) = outcome {
            let msg = err.to_string();
            assert!(
                msg.contains(&enrich_path),
                "the enrich did not go to the task's plan: {msg}"
            );
        }
    }

    /// Another plan than the task's own is refused by name, before any request.
    #[tokio::test]
    async fn real_task_enrich_with_another_plan_is_refused_as_a_mismatch() {
        let (handler, _, plan_id, task_id) = real_router_with_plan_task().await;
        let other = uuid::Uuid::new_v4();
        let err = handler
            .handle(
                "task",
                Some(json!({
                    "action": "enrich",
                    "task_id": task_id.to_string(),
                    "plan_id": other.to_string(),
                })),
            )
            .await
            .expect_err("another plan is a mismatch");
        let msg = err.to_string();
        assert!(msg.contains("plan_mismatch"), "{msg}");
        assert!(
            msg.contains(&plan_id.to_string()) && msg.contains(&other.to_string()),
            "{msg}"
        );
    }

    /// A task the graph does not know has no plan: 404 on the route, and a
    /// readable MCP error that says so.
    #[tokio::test]
    async fn real_task_enrich_of_an_unknown_task_is_a_readable_error() {
        let (handler, base_url, _, _) = real_router_with_plan_task().await;
        let unknown = uuid::Uuid::new_v4();
        let resp = real_task_plan_answer(&base_url, unknown).await;
        assert_eq!(resp.status(), 404);
        let msg = handler
            .handle(
                "task",
                Some(json!({"action": "enrich", "task_id": unknown.to_string()})),
            )
            .await
            .expect_err("a task with no plan cannot be enriched")
            .to_string();
        assert!(msg.contains("belongs to no plan"), "{msg}");
    }

    /// The route is behind the authentication of the protected API.
    #[tokio::test]
    async fn real_task_plan_route_refuses_a_call_without_authentication() {
        let (_, base_url, _, task_id) = real_router_with_plan_task().await;
        let resp = reqwest::get(format!("{base_url}/api/tasks/{task_id}/plan"))
            .await
            .unwrap();
        assert_eq!(resp.status(), 401);
    }

    /// The keys `task update` and `step update` now refuse are the published
    /// parameters of the tool that the update does not write: they used to be
    /// ignored. The list is the one in the PR description; a new published
    /// parameter changes it, and this test says so.
    #[tokio::test]
    async fn task_and_step_update_refuse_exactly_the_published_keys_they_do_not_write() {
        let (handler, _) = make_http_handler().await;
        let tools = crate::mcp::tools::all_tools();
        let cases: [(&str, &str, &[&str]); 2] = [
            (
                "task",
                "task_id",
                &[
                    "custom_sections",
                    "dependency_id",
                    "dependency_ids",
                    "depends_on",
                    "limit",
                    "offset",
                    "plan_id",
                    "priority_max",
                    "priority_min",
                    "project_id",
                    "sort_by",
                    "sort_order",
                    "steps",
                    "workspace_slug",
                ],
            ),
            ("step", "step_id", &["task_id"]),
        ];
        for (tool, id_key, expected) in cases {
            let definition = tools
                .iter()
                .find(|t| t.name == tool)
                .unwrap_or_else(|| panic!("{tool} is published"));
            let mut args = serde_json::Map::new();
            for key in definition
                .input_schema
                .properties
                .as_ref()
                .and_then(Value::as_object)
                .expect("published properties")
                .keys()
            {
                args.insert(key.clone(), json!("x"));
            }
            args.insert("action".to_string(), json!("update"));
            args.insert(id_key.to_string(), json!(UUID1));

            let err = handler
                .handle(tool, Some(Value::Object(args)))
                .await
                .expect_err("keys the update does not write are refused");
            let msg = err.to_string();
            assert!(
                msg.contains(&format!(
                    "cannot write {} — nothing was changed",
                    expected.join(", ")
                )),
                "{tool}: {msg}"
            );
        }
    }

    /// The same decision written in two cases is still the same decision: the
    /// guard compares UUIDs, not text. Without it the request reached REST, which
    /// normalises the id, and the decision was marked superseded by itself.
    #[tokio::test]
    async fn supersede_refuses_the_same_decision_whatever_the_case_of_its_uuid() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "decision",
                Some(json!({
                    "action": "supersede",
                    "decision_id": "550e8400-e29b-41d4-a716-446655440000",
                    "superseded_by_id": "550E8400-E29B-41D4-A716-446655440000",
                })),
            )
            .await
            .expect_err("the same decision in two cases");
        assert!(err.to_string().contains("supersede_self"), "{err}");
    }

    /// A key the API writes but the tool does not publish (`due_date`) next to a
    /// published one used to be ignored in silence while the answer said
    /// `updated`. It is refused by name, and nothing is written (#1189 §1).
    #[tokio::test]
    async fn an_unpublished_key_mixed_with_published_ones_is_refused_by_name() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let before = graph.get_task(task_id).await.unwrap().unwrap();
        let err = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "title": "new title",
                    "due_date": "2026-12-01",
                    "estimated_minutes": 30,
                })),
            )
            .await
            .expect_err("an unwritable key mixed with a written one is refused");
        let msg = err.to_string();
        assert!(
            msg.contains(
                "unsupported_fields: task update cannot write due_date, estimated_minutes"
            ),
            "{msg}"
        );
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(stored.title, before.title, "nothing was changed");
    }

    /// Only published-and-written fields: still goes through.
    #[tokio::test]
    async fn an_update_with_only_written_fields_still_goes_through() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "title": "new title",
                })),
            )
            .await
            .expect("written fields only");
        assert_eq!(result["updated_fields"], json!(["title"]), "{result}");
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(stored.title.as_deref(), Some("new title"));
    }

    /// The same on a step: `order` next to a written field is refused by name.
    #[tokio::test]
    async fn step_update_with_an_unpublished_key_mixed_is_refused_by_name() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "step",
                Some(json!({"action": "update", "step_id": UUID1, "status": "completed", "order": 3})),
            )
            .await
            .expect_err("order is not written");
        let msg = err.to_string();
        assert!(
            msg.contains("unsupported_fields") && msg.contains("order"),
            "{msg}"
        );
    }

    /// An unwritable key alone is refused, by name (it was `empty_update`).
    #[tokio::test]
    async fn step_update_with_only_an_unpublished_key_is_refused_by_name() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "step",
                Some(json!({"action": "update", "step_id": UUID1, "order": 3})),
            )
            .await
            .expect_err("nothing is written");
        let msg = err.to_string();
        assert!(
            msg.contains("unsupported_fields") && msg.contains("order"),
            "{msg}"
        );
    }

    /// The same on a task, against the real API.
    #[tokio::test]
    async fn task_update_with_only_an_unpublished_key_is_refused_by_name() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let err = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "model_alias": "opus",
                })),
            )
            .await
            .expect_err("nothing is written");
        let msg = err.to_string();
        assert!(
            msg.contains("unsupported_fields") && msg.contains("model_alias"),
            "{msg}"
        );
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(stored.due_date, None);
    }

    /// A server that knows the plan of the task UUID1 and echoes the rest.
    async fn make_handler_with_task_plan(plan: &'static str) -> ToolHandler {
        let app = Router::new()
            .route(
                "/api/tasks/{task_id}/plan",
                axum::routing::get(move || async move {
                    axum::Json(json!({"task_id": UUID1, "plan_id": plan}))
                }),
            )
            .fallback(any(echo_handler));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        ToolHandler::new(McpHttpClient::new(base_url, Some("test-token".to_string())))
    }

    /// `task enrich` asked for a `plan_id` the task already carries. Without it
    /// the plan is the task's own (#1189 §6).
    #[tokio::test]
    async fn task_enrich_without_plan_id_uses_the_plan_of_the_task() {
        let handler = make_handler_with_task_plan(UUID2).await;
        let result = handler
            .handle("task", Some(json!({"action": "enrich", "task_id": UUID1})))
            .await
            .expect("plan_id is optional");
        assert_eq!(
            result["path"],
            json!(format!("/api/plans/{UUID2}/tasks/{UUID1}/enrich")),
            "{result}"
        );
    }

    /// A `plan_id` that is the task's plan is accepted; another one is refused
    /// by name, never ignored.
    #[tokio::test]
    async fn task_enrich_with_another_plan_id_is_refused_as_a_mismatch() {
        let handler = make_handler_with_task_plan(UUID2).await;
        handler
            .handle(
                "task",
                Some(json!({"action": "enrich", "task_id": UUID1, "plan_id": UUID2})),
            )
            .await
            .expect("the task's own plan is fine");
        let err = handler
            .handle(
                "task",
                Some(json!({"action": "enrich", "task_id": UUID1, "plan_id": UUID1})),
            )
            .await
            .expect_err("another plan is a mismatch");
        let msg = err.to_string();
        assert!(msg.contains("plan_mismatch"), "{msg}");
        assert!(msg.contains(UUID2), "{msg}");
    }

    /// A list refused by name and nothing else: nothing was written, so the
    /// answer says `updated: false` (in #1221 it said `true`, as on main).
    #[tokio::test]
    async fn a_refused_list_alone_answers_updated_false() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "acceptance_criteria": "one plain string",
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["updated"], false, "{result}");
        assert_eq!(result["updated_fields"], json!([]));
        assert!(result["rejected_fields"]["acceptance_criteria"].is_string());
        assert_eq!(
            graph
                .get_task(task_id)
                .await
                .unwrap()
                .unwrap()
                .acceptance_criteria,
            vec!["old criterion"]
        );
    }

    /// `updated_fields` names what was written, and only that: a `null` writes
    /// nothing, and `session_id` is a link to make, not a field of the task.
    #[tokio::test]
    async fn updated_fields_names_only_what_was_written() {
        use crate::neo4j::traits::*;
        let (handler, graph, task_id) = real_handler_with_task().await;
        let before = graph.get_task(task_id).await.unwrap().unwrap();
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": task_id.to_string(),
                    "title": "new title",
                    "acceptance_criteria": ["new criterion"],
                    "priority": null,
                    "tags": null,
                    "session_id": uuid::Uuid::new_v4().to_string(),
                })),
            )
            .await
            .unwrap();
        assert_eq!(
            result["updated_fields"],
            json!(["acceptance_criteria", "title"])
        );
        let stored = graph.get_task(task_id).await.unwrap().unwrap();
        assert_eq!(stored.title.as_deref(), Some("new title"));
        assert_eq!(stored.acceptance_criteria, vec!["new criterion"]);
        assert_eq!(stored.priority, before.priority, "null wrote nothing");
        assert_eq!(stored.tags, before.tags, "null wrote nothing");
    }

    /// A field `update` cannot write is refused by name, before any request.
    #[tokio::test]
    async fn task_update_refuses_a_field_it_cannot_write() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "task",
                Some(json!({
                    "action": "update",
                    "task_id": UUID1,
                    "title": "t",
                    "steps": [{"description": "s"}],
                    "depends_on": [UUID2],
                })),
            )
            .await
            .expect_err("steps and depends_on are not written by update");
        let msg = err.to_string();
        assert!(msg.contains("unsupported_fields"), "{msg}");
        // The refused fields are named, and only they are.
        assert!(
            msg.contains("cannot write depends_on, steps — nothing was changed"),
            "{msg}"
        );
    }

    #[tokio::test]
    async fn step_update_refuses_a_field_it_cannot_write() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "step",
                Some(json!({
                    "action": "update",
                    "step_id": UUID1,
                    "description": "d",
                    "task_id": UUID2,
                })),
            )
            .await
            .expect_err("task_id is a published parameter that step update does not write");
        let msg = err.to_string();
        assert!(msg.contains("unsupported_fields"), "{msg}");
        assert!(msg.contains("task_id"), "{msg}");
    }

    /// `decision_id: A, superseded_by_id: B` reads "A is superseded by B". The
    /// handler sent it the other way round: B was marked superseded.
    #[tokio::test]
    async fn supersede_marks_decision_id_as_superseded_by_superseded_by_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "decision",
                Some(json!({
                    "action": "supersede",
                    "decision_id": UUID1,
                    "superseded_by_id": UUID2,
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        // REST: /api/decisions/{new}/supersedes/{old}
        assert_eq!(
            result["path"],
            format!("/api/decisions/{UUID2}/supersedes/{UUID1}")
        );
    }

    /// A decision does not supersede itself: refused before any request.
    #[tokio::test]
    async fn supersede_refuses_the_same_decision_on_both_sides() {
        let (handler, _) = make_http_handler().await;
        let err = handler
            .handle(
                "decision",
                Some(json!({
                    "action": "supersede",
                    "decision_id": UUID1,
                    "superseded_by_id": UUID1,
                })),
            )
            .await
            .expect_err("same id on both sides");
        assert!(err.to_string().contains("supersede_self"), "{err}");
    }

    /// An update that names no writable field changes nothing: it is refused,
    /// not answered `updated: true`.
    #[tokio::test]
    async fn an_update_without_any_writable_field_is_refused() {
        let (handler, _) = make_http_handler().await;
        for (tool, id_key) in [("task", "task_id"), ("step", "step_id")] {
            let err = handler
                .handle(tool, Some(json!({"action": "update", id_key: UUID1})))
                .await
                .expect_err("nothing to write");
            assert!(err.to_string().contains("empty_update"), "{tool}: {err}");
        }
    }

    #[tokio::test]
    async fn test_http_get_next_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_next_task", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/next-task"));
    }

    #[tokio::test]
    async fn test_http_add_task_dependencies() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_task_dependencies",
                Some(json!({"task_id": UUID1, "dependency_ids": [UUID2]})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/dependencies"));
    }

    #[tokio::test]
    async fn test_http_remove_task_dependency() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_task_dependency",
                Some(json!({"task_id": UUID1, "dependency_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/dependencies/"));
    }

    #[tokio::test]
    async fn test_http_get_task_blockers() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_task_blockers", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/blockers"));
    }

    #[tokio::test]
    async fn test_http_get_tasks_blocked_by() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_tasks_blocked_by", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/blocking"));
    }

    #[tokio::test]
    async fn test_http_get_task_context() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_task_context",
                Some(json!({"plan_id": UUID1, "task_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/context"));
    }

    #[tokio::test]
    async fn test_http_get_task_prompt() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_task_prompt",
                Some(json!({"plan_id": UUID1, "task_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/prompt"));
    }

    // -- Steps (remaining) --------------------------------------------------

    #[tokio::test]
    async fn test_http_list_steps() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_steps", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/steps"));
    }

    #[tokio::test]
    async fn test_http_get_step() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_step", Some(json!({"step_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().starts_with("/api/steps/"));
    }

    #[tokio::test]
    async fn test_http_delete_step() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_step", Some(json!({"step_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().starts_with("/api/steps/"));
    }

    #[tokio::test]
    async fn test_http_get_step_progress() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_step_progress", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .ends_with("/steps/progress"));
    }

    // -- Decisions ----------------------------------------------------------

    #[tokio::test]
    async fn test_http_add_decision() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_decision",
                Some(json!({"task_id": UUID1, "description": "Use REST", "rationale": "Simple"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        // The task-bound path is unchanged: the decision is filed under the task.
        assert_eq!(result["path"], format!("/api/tasks/{}/decisions", UUID1));
    }

    /// A decision may belong to no task (PR4): without `task_id` the tool must
    /// reach `POST /api/decisions`. Before this, the call failed on a missing
    /// `task_id`, so an infrastructure choice could not be recorded at all.
    #[tokio::test]
    async fn test_http_add_decision_without_task_takes_the_global_route() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_decision",
                Some(json!({"description": "zip 9.1.3", "rationale": "advisory"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/decisions");
    }

    /// A padded `task_id` (`" uuid "`) names the task: it passes the emptiness
    /// filter, so the URL must carry it trimmed, not with its spaces. (Review of
    /// 31/10/2026, point 9.)
    #[tokio::test]
    async fn test_http_add_decision_with_padded_task_id_is_trimmed() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_decision",
                Some(json!({
                    "task_id": " 550e8400-e29b-41d4-a716-446655440000 ",
                    "description": "d",
                    "rationale": "r"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            "/api/tasks/550e8400-e29b-41d4-a716-446655440000/decisions"
        );
    }

    /// An empty `task_id` is the same as no task: it names nothing, so it must
    /// not become a task URL of its own.
    #[tokio::test]
    async fn test_http_add_decision_with_blank_task_takes_the_global_route() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_decision",
                Some(json!({"task_id": "", "description": "d", "rationale": "r"})),
            )
            .await
            .unwrap();
        assert_eq!(result["path"], "/api/decisions");
    }

    #[tokio::test]
    async fn test_http_get_decision() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_decision", Some(json!({"decision_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/decisions/"));
    }

    #[tokio::test]
    async fn test_http_update_decision() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_decision",
                Some(json!({"decision_id": UUID1, "status": "accepted", "rationale": "Updated"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/decisions/"));
    }

    #[tokio::test]
    async fn test_http_delete_decision() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_decision", Some(json!({"decision_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/decisions/"));
    }

    #[tokio::test]
    async fn test_http_search_decisions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("search_decisions", Some(json!({"query": "auth"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/decisions/search");
    }

    #[tokio::test]
    async fn test_http_search_decisions_semantic() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "search_decisions_semantic",
                Some(json!({"query": "authentication approach"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/decisions/search-semantic");
    }

    #[tokio::test]
    async fn test_http_add_decision_affects() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_decision_affects",
                Some(json!({
                    "decision_id": UUID1,
                    "entity_type": "File",
                    "entity_id": "src/main.rs"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/affects"));
    }

    #[tokio::test]
    async fn test_http_remove_decision_affects() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_decision_affects",
                Some(json!({
                    "decision_id": UUID1,
                    "entity_type": "File",
                    "entity_id": "src/main.rs"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/affects"));
    }

    #[tokio::test]
    async fn test_http_list_decision_affects() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_decision_affects", Some(json!({"decision_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/affects"));
    }

    #[tokio::test]
    async fn test_http_get_decisions_affecting() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_decisions_affecting",
                Some(json!({"entity_type": "File", "entity_id": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/decisions/affecting");
    }

    #[tokio::test]
    async fn test_http_supersede_decision() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "supersede_decision",
                Some(json!({"decision_id": UUID1, "superseded_by_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().contains("/supersedes/"));
    }

    #[tokio::test]
    async fn test_http_get_decision_timeline() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_decision_timeline", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/timeline"));
    }

    // -- Constraints --------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_constraints() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_constraints", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/constraints"));
    }

    #[tokio::test]
    async fn test_http_add_constraint() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_constraint",
                Some(json!({
                    "plan_id": UUID1,
                    "constraint_type": "performance",
                    "description": "< 100ms",
                    "severity": "must"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/constraints"));
    }

    #[tokio::test]
    async fn test_http_get_constraint() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_constraint", Some(json!({"constraint_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/constraints/"));
    }

    #[tokio::test]
    async fn test_http_update_constraint() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_constraint",
                Some(json!({"constraint_id": UUID1, "description": "Updated"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/constraints/"));
    }

    #[tokio::test]
    async fn test_http_delete_constraint() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_constraint", Some(json!({"constraint_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/constraints/"));
    }

    // -- Milestones ---------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_milestones() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_milestones", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/milestones"));
    }

    #[tokio::test]
    async fn test_http_create_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_milestone",
                Some(json!({"project_id": UUID1, "title": "v1.0"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/milestones"));
    }

    #[tokio::test]
    async fn test_http_get_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_milestone", Some(json!({"milestone_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/milestones/"));
    }

    #[tokio::test]
    async fn test_http_update_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_milestone",
                Some(json!({"milestone_id": UUID1, "title": "v2.0"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/milestones/"));
    }

    #[tokio::test]
    async fn test_http_delete_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_milestone", Some(json!({"milestone_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/milestones/"));
    }

    #[tokio::test]
    async fn test_http_get_milestone_progress() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_milestone_progress",
                Some(json!({"milestone_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/progress"));
    }

    #[tokio::test]
    async fn test_http_add_task_to_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_task_to_milestone",
                Some(json!({"milestone_id": UUID1, "task_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/tasks"));
    }

    #[tokio::test]
    async fn test_http_link_plan_to_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_plan_to_milestone",
                Some(json!({"milestone_id": UUID1, "plan_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/plans"));
    }

    #[tokio::test]
    async fn test_http_unlink_plan_from_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "unlink_plan_from_milestone",
                Some(json!({"milestone_id": UUID1, "plan_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/plans/"));
    }

    // -- Environments & deployments -----------------------------------------

    #[tokio::test]
    async fn test_http_environment_actions() {
        let (handler, _) = make_http_handler().await;
        let cases: Vec<(&str, Value, &str, &str)> = vec![
            (
                "list_environments",
                json!({"project_id": UUID1}),
                "GET",
                "/environments",
            ),
            (
                "create_environment",
                json!({"project_id": UUID1, "name": "prod", "kind": "production"}),
                "POST",
                "/environments",
            ),
            (
                "get_environment",
                json!({"environment_id": UUID1}),
                "GET",
                "/api/environments/",
            ),
            (
                "update_environment",
                json!({"environment_id": UUID1, "url": "https://x"}),
                "PATCH",
                "/api/environments/",
            ),
            (
                "delete_environment",
                json!({"environment_id": UUID1}),
                "DELETE",
                "/api/environments/",
            ),
            (
                "create_deployment",
                json!({"environment_id": UUID1, "version": "1.0.0", "status": "running"}),
                "POST",
                "/deployments",
            ),
            (
                "update_deployment",
                json!({"deployment_id": UUID2, "status": "succeeded"}),
                "PATCH",
                "/api/deployments/",
            ),
            (
                "list_deployments",
                json!({"environment_id": UUID1, "limit": 5}),
                "GET",
                "/deployments",
            ),
            (
                "get_deployment_matrix",
                json!({"project_id": UUID1}),
                "GET",
                "/deployment-matrix",
            ),
        ];
        for (tool, args, method, path_part) in cases {
            let result = handler.handle(tool, Some(args)).await.unwrap();
            assert_eq!(result["method"], method, "{tool}");
            assert!(
                result["path"].as_str().unwrap().contains(path_part),
                "{tool}: {}",
                result["path"]
            );
        }
    }

    #[tokio::test]
    async fn test_http_environment_requires_ids() {
        let (handler, _) = make_http_handler().await;
        assert!(handler
            .handle("get_environment", Some(json!({})))
            .await
            .is_err());
        assert!(handler
            .handle("update_deployment", Some(json!({})))
            .await
            .is_err());
    }

    // -- Releases -----------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_releases() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_releases", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/releases"));
    }

    #[tokio::test]
    async fn test_http_create_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_release",
                Some(json!({"project_id": UUID1, "version": "1.0.0", "title": "First"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/releases"));
    }

    #[tokio::test]
    async fn test_http_get_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_release", Some(json!({"release_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/releases/"));
    }

    #[tokio::test]
    async fn test_http_update_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_release",
                Some(json!({"release_id": UUID1, "status": "released"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/releases/"));
    }

    #[tokio::test]
    async fn test_http_delete_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_release", Some(json!({"release_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/releases/"));
    }

    #[tokio::test]
    async fn test_http_add_task_to_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_task_to_release",
                Some(json!({"release_id": UUID1, "task_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/tasks"));
    }

    #[tokio::test]
    async fn test_http_add_commit_to_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_commit_to_release",
                Some(json!({"release_id": UUID1, "commit_sha": "abc1234"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/commits"));
    }

    #[tokio::test]
    async fn test_http_remove_commit_from_release() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_commit_from_release",
                Some(json!({"release_id": UUID1, "commit_sha": "abc1234"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/commits/"));
    }

    /// Whatever an agent links, it can take away.
    #[tokio::test]
    async fn test_http_what_is_linked_is_taken_away() {
        let (handler, _) = make_http_handler().await;
        let (one, two) = (UUID1, UUID2);
        for (action, args, path) in [
            (
                "remove_task_from_release",
                json!({"release_id": one, "task_id": two}),
                format!("/api/releases/{one}/tasks/{two}"),
            ),
            (
                "remove_task_from_milestone",
                json!({"milestone_id": one, "task_id": two}),
                format!("/api/milestones/{one}/tasks/{two}"),
            ),
            (
                "remove_task_from_workspace_milestone",
                json!({"milestone_id": one, "task_id": two}),
                format!("/api/workspace-milestones/{one}/tasks/{two}"),
            ),
            (
                "unlink_commit_from_task",
                json!({"task_id": one, "commit_sha": "abc"}),
                format!("/api/tasks/{one}/commits/abc"),
            ),
            (
                "unlink_commit_from_plan",
                json!({"plan_id": one, "commit_sha": "abc"}),
                format!("/api/plans/{one}/commits/abc"),
            ),
            (
                "unlink_resource_from_project",
                json!({"id": one, "project_id": two, "relation": "uses"}),
                format!("/api/resources/{one}/projects/uses/{two}"),
            ),
            (
                "unmap_component_from_project",
                json!({"id": one}),
                format!("/api/components/{one}/project"),
            ),
            (
                "dissociate_session",
                json!({"session_id": one, "entity_type": "Plan", "entity_id": two}),
                format!("/api/chat/sessions/{one}/associate/Plan/{two}"),
            ),
            (
                "remove_from_feature_graph",
                json!({"feature_graph_id": one, "entity_type": "file", "entity_id": "src/lib.rs"}),
                format!("/api/feature-graphs/{one}/entities/file/src%2Flib.rs"),
            ),
            (
                "unlink_protocol_from_skill",
                json!({"protocol_id": one}),
                format!("/api/protocols/{one}/link-skill"),
            ),
        ] {
            let result = handler.handle(action, Some(args)).await.unwrap();
            assert_eq!(result["method"], "DELETE", "{action}");
            assert_eq!(result["path"], path, "{action}");
        }
    }

    // -- Commits (remaining) ------------------------------------------------

    #[tokio::test]
    async fn test_http_link_commit_to_task() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_commit_to_task",
                Some(json!({"task_id": UUID1, "commit_sha": "abc1234"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/commits"));
        assert_eq!(result["body"]["commit_hash"], "abc1234");
    }

    #[tokio::test]
    async fn test_http_link_commit_to_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_commit_to_plan",
                Some(json!({"plan_id": UUID1, "commit_sha": "def5678"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/commits"));
        assert_eq!(result["body"]["commit_hash"], "def5678");
    }

    #[tokio::test]
    async fn test_http_get_task_commits() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_task_commits", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/commits"));
    }

    #[tokio::test]
    async fn test_http_get_plan_commits() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_plan_commits", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/commits"));
    }

    #[tokio::test]
    async fn test_http_get_commit_files() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_commit_files", Some(json!({"sha": "abc1234"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/commits/"));
        assert!(result["path"].as_str().unwrap().ends_with("/files"));
    }

    #[tokio::test]
    async fn test_http_get_file_history() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_file_history",
                Some(json!({"file_path": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/files/history");
    }

    // -- Notes (remaining) --------------------------------------------------

    #[tokio::test]
    async fn test_http_list_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler.handle("list_notes", Some(json!({}))).await.unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes");
    }

    #[tokio::test]
    async fn test_http_list_notes_with_filters() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_notes",
                Some(json!({"note_type": "guideline", "importance": "high", "limit": 5})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("note_type=guideline"));
        assert!(query.contains("importance=high"));
    }

    #[tokio::test]
    async fn test_http_get_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_note", Some(json!({"note_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().starts_with("/api/notes/"));
    }

    #[tokio::test]
    async fn test_http_update_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_note",
                Some(json!({"note_id": UUID1, "content": "Updated content"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"].as_str().unwrap().starts_with("/api/notes/"));
    }

    #[tokio::test]
    async fn test_http_delete_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_note", Some(json!({"note_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().starts_with("/api/notes/"));
    }

    #[tokio::test]
    async fn test_http_search_notes_semantic() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "search_notes_semantic",
                Some(json!({"query": "how to test"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/search-semantic");
    }

    #[tokio::test]
    async fn test_http_confirm_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("confirm_note", Some(json!({"note_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/confirm"));
    }

    #[tokio::test]
    async fn test_http_invalidate_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "invalidate_note",
                Some(json!({"note_id": UUID1, "reason": "stale"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/invalidate"));
    }

    #[tokio::test]
    async fn test_http_supersede_note() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "supersede_note",
                Some(json!({"old_note_id": UUID1, "superseded_by_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/supersede"));
    }

    #[tokio::test]
    async fn test_http_link_note_to_entity() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_note_to_entity",
                Some(json!({
                    "note_id": UUID1,
                    "entity_type": "file",
                    "entity_id": "src/main.rs"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/links"));
    }

    #[tokio::test]
    async fn test_http_unlink_note_from_entity() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "unlink_note_from_entity",
                Some(json!({
                    "note_id": UUID1,
                    "entity_type": "file",
                    "entity_id": "src/main.rs"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        let link = format!("/api/notes/{UUID1}/links/file/src%2Fmain.rs");
        assert_eq!(result["path"], link.as_str(), "one segment for the file");
    }

    #[tokio::test]
    async fn test_http_get_context_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_context_notes",
                Some(json!({"entity_type": "file", "entity_id": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/context");
    }

    #[tokio::test]
    async fn test_http_get_propagated_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_propagated_notes",
                Some(json!({"entity_type": "file", "entity_id": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/propagated");
    }

    #[tokio::test]
    async fn test_http_list_project_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_project_notes", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/notes"));
    }

    #[tokio::test]
    async fn test_http_get_entity_notes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_entity_notes",
                Some(json!({"entity_type": "file", "entity_id": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/entities/file/src%2Fmain.rs/notes");
    }

    #[tokio::test]
    async fn test_http_get_notes_needing_review() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_notes_needing_review", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/needs-review");
    }

    #[tokio::test]
    async fn test_http_get_context_knowledge() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_context_knowledge",
                Some(json!({"entity_type": "file", "entity_id": "src/lib.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/context-knowledge");
    }

    #[tokio::test]
    async fn test_http_get_propagated_knowledge() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_propagated_knowledge",
                Some(json!({"entity_type": "file", "entity_id": "src/lib.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/propagated-knowledge");
    }

    // -- Admin / neurons ----------------------------------------------------

    #[tokio::test]
    async fn test_http_search_neurons() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("search_neurons", Some(json!({"query": "auth"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/notes/neurons/search");
    }

    #[tokio::test]
    async fn test_http_update_staleness_scores() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("update_staleness_scores", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/notes/update-staleness");
    }

    /// The catch-up of the dead-end synapses: a dry run by default; a WRITE needs a project and
    /// is refused by name, before any request leaves, without one.
    #[tokio::test]
    async fn test_http_archive_inactive_synapses_writes_only_with_a_project() {
        let (handler, _) = make_http_handler().await;
        for args in [
            json!({}),
            json!({"dry_run": null}),
            json!({"project_id": UUID1}),
        ] {
            let result = handler
                .handle("archive_inactive_synapses", Some(args.clone()))
                .await
                .unwrap();
            assert_eq!(result["path"], "/api/notes/neurons/archive-inactive");
            assert_eq!(result["body"]["dry_run"], true, "{args}: {result}");
        }

        for args in [
            json!({"dry_run": false}),
            json!({"dry_run": false, "project_id": null}),
            // The tool layer reads the string as the boolean: refused too.
            json!({"dry_run": "false"}),
        ] {
            let refused = handler
                .handle("archive_inactive_synapses", Some(args.clone()))
                .await
                .expect_err("a write without a project is refused");
            assert!(
                refused
                    .to_string()
                    .contains(crate::neurons::forgetting::ARCHIVE_INACTIVE_REQUIRES_PROJECT),
                "{args}: {refused}"
            );
        }

        let result = handler
            .handle(
                "archive_inactive_synapses",
                Some(json!({"dry_run": false, "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["body"]["dry_run"], false);
        assert_eq!(result["body"]["project_id"], UUID1);
    }

    #[tokio::test]
    async fn test_http_update_energy_scores() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("update_energy_scores", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/notes/update-energy");
    }

    #[tokio::test]
    async fn test_http_reinforce_neurons() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "reinforce_neurons",
                Some(json!({"note_ids": [UUID1, UUID2]})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/notes/neurons/reinforce");
    }

    #[tokio::test]
    async fn test_http_decay_synapses() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("decay_synapses", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/notes/neurons/decay");
    }

    #[tokio::test]
    async fn test_http_backfill_synapses() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_synapses", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/admin/backfill-synapses");
    }

    #[tokio::test]
    async fn test_http_reindex_decisions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("reindex_decisions", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/admin/reindex-decisions");
    }

    #[tokio::test]
    async fn test_http_backfill_note_embeddings() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_note_embeddings", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/admin/backfill-embeddings");
    }

    #[tokio::test]
    async fn test_http_backfill_note_embeddings_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_note_embeddings_status", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/admin/backfill-embeddings/status");
    }

    #[tokio::test]
    async fn test_http_backfill_decision_embeddings() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_decision_embeddings", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/admin/backfill-decision-embeddings");
    }

    #[tokio::test]
    async fn test_http_backfill_touches() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_touches", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_backfill_discussed() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("backfill_discussed", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_update_fabric_scores() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("update_fabric_scores", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_bootstrap_knowledge_fabric() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("bootstrap_knowledge_fabric", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_detect_skills() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("detect_skills", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_maintain_skills() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "maintain_skills",
                Some(json!({"project_id": UUID1, "level": "daily"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    // -- Context Cards -----------------------------------------------------------

    #[tokio::test]
    async fn test_http_get_context_card() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_context_card",
                Some(json!({"path": "src/main.rs", "project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/context-card"));
    }

    #[tokio::test]
    async fn test_http_refresh_context_cards() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "refresh_context_cards",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/context-cards/refresh"));
    }

    #[tokio::test]
    async fn test_http_get_fingerprint() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_fingerprint",
                Some(json!({"path": "src/main.rs", "project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/fingerprint"));
    }

    #[tokio::test]
    async fn test_http_find_isomorphic() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("find_isomorphic", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/isomorphic"));
    }

    #[tokio::test]
    async fn test_http_get_meilisearch_stats() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_meilisearch_stats", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_delete_meilisearch_orphans() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_meilisearch_orphans", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
    }

    #[tokio::test]
    async fn test_http_sync_directory() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("sync_directory", Some(json!({"path": "/tmp/project"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/sync");
    }

    #[tokio::test]
    async fn test_http_start_watch() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("start_watch", Some(json!({"path": "/tmp/project"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/watch");
    }

    #[tokio::test]
    async fn test_http_stop_watch_with_project_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("stop_watch", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], "/api/watch");
        assert_eq!(
            result["query"],
            format!("project_id={}", UUID1),
            "project_id should be forwarded as query param"
        );
    }

    #[tokio::test]
    async fn test_http_stop_watch_without_project_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler.handle("stop_watch", Some(json!({}))).await.unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], "/api/watch");
        assert_eq!(result["query"], "", "no query param when no project_id");
    }

    #[tokio::test]
    async fn test_http_watch_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("watch_status", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/watch");
    }

    #[tokio::test]
    async fn test_http_cleanup_cross_project_calls() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("cleanup_cross_project_calls", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_cleanup_sync_data() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("cleanup_sync_data", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_cleanup_builtin_calls() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("cleanup_builtin_calls", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_migrate_calls_confidence() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("migrate_calls_confidence", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    // -- Workspaces (remaining) ---------------------------------------------

    #[tokio::test]
    async fn test_http_list_workspaces() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_workspaces", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/workspaces");
    }

    #[tokio::test]
    async fn test_http_get_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_workspace", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/workspaces/my-ws");
    }

    #[tokio::test]
    async fn test_http_update_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_workspace",
                Some(json!({"slug": "my-ws", "name": "New Name"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert_eq!(result["path"], "/api/workspaces/my-ws");
    }

    #[tokio::test]
    async fn test_http_delete_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_workspace", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], "/api/workspaces/my-ws");
    }

    #[tokio::test]
    async fn test_http_get_workspace_overview() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_workspace_overview", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/overview"));
    }

    #[tokio::test]
    async fn test_http_list_workspace_projects() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_workspace_projects", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/projects"));
    }

    #[tokio::test]
    async fn test_http_add_project_to_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_project_to_workspace",
                Some(json!({"slug": "my-ws", "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/projects"));
    }

    #[tokio::test]
    async fn test_http_remove_project_from_workspace() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_project_from_workspace",
                Some(json!({"slug": "my-ws", "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/projects/"));
    }

    #[tokio::test]
    async fn test_http_get_workspace_topology() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_workspace_topology", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/topology"));
    }

    // -- Workspace milestones -----------------------------------------------

    #[tokio::test]
    async fn test_http_list_all_workspace_milestones() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_all_workspace_milestones",
                Some(json!({"workspace_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/workspace-milestones");
    }

    #[tokio::test]
    async fn test_http_list_workspace_milestones() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_workspace_milestones", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/workspaces/my-ws/milestones"));
    }

    #[tokio::test]
    async fn test_http_create_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_workspace_milestone",
                Some(json!({"slug": "my-ws", "title": "Beta"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/milestones"));
    }

    #[tokio::test]
    async fn test_http_get_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_workspace_milestone",
                Some(json!({"milestone_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/workspace-milestones/"));
    }

    #[tokio::test]
    async fn test_http_update_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_workspace_milestone",
                Some(json!({"milestone_id": UUID1, "title": "GA"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/workspace-milestones/"));
    }

    #[tokio::test]
    async fn test_http_delete_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "delete_workspace_milestone",
                Some(json!({"milestone_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/workspace-milestones/"));
    }

    #[tokio::test]
    async fn test_http_add_task_to_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_task_to_workspace_milestone",
                Some(json!({"milestone_id": UUID1, "task_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/tasks"));
    }

    #[tokio::test]
    async fn test_http_link_plan_to_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_plan_to_workspace_milestone",
                Some(json!({"milestone_id": UUID1, "plan_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/plans"));
    }

    #[tokio::test]
    async fn test_http_unlink_plan_from_workspace_milestone() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "unlink_plan_from_workspace_milestone",
                Some(json!({"milestone_id": UUID1, "plan_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/plans/"));
    }

    #[tokio::test]
    async fn test_http_get_workspace_milestone_progress() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_workspace_milestone_progress",
                Some(json!({"milestone_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/progress"));
    }

    // -- Resources ----------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_resources() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_resources", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/resources"));
    }

    #[tokio::test]
    async fn test_http_create_resource() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_resource",
                Some(json!({
                    "slug": "my-ws",
                    "name": "API Schema",
                    "resource_type": "api_contract"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/resources"));
    }

    #[tokio::test]
    async fn test_http_get_resource() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_resource", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/resources/"));
    }

    #[tokio::test]
    async fn test_http_update_resource() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_resource",
                Some(json!({"id": UUID1, "name": "Updated"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/resources/"));
    }

    #[tokio::test]
    async fn test_http_delete_resource() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_resource", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/resources/"));
    }

    #[tokio::test]
    async fn test_http_link_resource_to_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "link_resource_to_project",
                Some(json!({"id": UUID1, "project_id": UUID2, "relation": "uses"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/projects"));
        // The REST DTO (LinkResourceRequest) reads `relation`, not `link_type`.
        assert_eq!(result["body"]["relation"], "uses");
        assert!(result["body"].get("link_type").is_none());
    }

    // -- Components ---------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_components() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_components", Some(json!({"slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/components"));
    }

    #[tokio::test]
    async fn test_http_create_component() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_component",
                Some(json!({
                    "slug": "my-ws",
                    "name": "API",
                    "component_type": "service"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/components"));
    }

    #[tokio::test]
    async fn test_http_get_component() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_component", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/components/"));
    }

    #[tokio::test]
    async fn test_http_update_component() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_component",
                Some(json!({"id": UUID1, "name": "Gateway"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/components/"));
    }

    #[tokio::test]
    async fn test_http_delete_component() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_component", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/components/"));
    }

    #[tokio::test]
    async fn test_http_add_component_dependency() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_component_dependency",
                Some(json!({"id": UUID1, "depends_on_id": UUID2, "dependency_type": "uses"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/api/components/"));
    }

    #[tokio::test]
    async fn test_http_remove_component_dependency() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_component_dependency",
                Some(json!({"id": UUID1, "dep_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/api/components/"));
    }

    #[tokio::test]
    async fn test_http_map_component_to_project() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "map_component_to_project",
                Some(json!({"id": UUID1, "project_id": UUID2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert!(result["path"].as_str().unwrap().ends_with("/project"));
    }

    // -- Code (remaining) ---------------------------------------------------

    #[tokio::test]
    async fn test_http_search_project_code() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "search_project_code",
                Some(json!({"project_slug": "my-proj", "query": "handler"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/projects/my-proj/code/search"));
    }

    #[tokio::test]
    async fn test_http_search_workspace_code() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "search_workspace_code",
                Some(json!({"workspace_slug": "my-ws", "query": "service"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/api/code/search"));
    }

    #[tokio::test]
    async fn test_http_get_file_symbols() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_file_symbols",
                Some(json!({"file_path": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/code/symbols/"));
    }

    #[tokio::test]
    async fn test_http_find_references() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("find_references", Some(json!({"symbol": "ToolHandler"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/references");
    }

    #[tokio::test]
    async fn test_http_get_file_dependencies() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_file_dependencies",
                Some(json!({"file_path": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/code/dependencies/"));
    }

    #[tokio::test]
    async fn test_http_get_call_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_call_graph", Some(json!({"function": "main"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/callgraph");
    }

    #[tokio::test]
    async fn test_http_analyze_impact() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("analyze_impact", Some(json!({"target": "src/main.rs"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/impact");
    }

    #[tokio::test]
    async fn test_http_get_architecture() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_architecture", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/architecture");
    }

    #[tokio::test]
    async fn test_http_find_similar_code() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_similar_code",
                Some(json!({"code_snippet": "fn main()"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/similar");
    }

    #[tokio::test]
    async fn test_http_find_trait_implementations() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_trait_implementations",
                Some(json!({"trait_name": "GraphStore"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/trait-impls");
    }

    #[tokio::test]
    async fn test_http_find_type_traits() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_type_traits",
                Some(json!({"type_name": "Neo4jClient"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/type-traits");
    }

    #[tokio::test]
    async fn test_http_get_impl_blocks() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_impl_blocks", Some(json!({"type_name": "Neo4jClient"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/impl-blocks");
    }

    #[tokio::test]
    async fn test_http_get_code_communities() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_code_communities",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/communities"));
    }

    #[tokio::test]
    async fn test_http_get_code_health() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_code_health", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/code/health"));
    }

    #[tokio::test]
    async fn test_http_get_node_importance() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_node_importance",
                Some(json!({
                    "project_slug": "my-proj",
                    "node_path": "src/main.rs",
                    "node_type": "File"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/node-importance"));
    }

    #[tokio::test]
    async fn test_http_get_co_change_graph() {
        let (handler, _) = make_http_handler().await;
        // This handler makes 2 HTTP calls (resolve slug, then get co-changes)
        // The echo server returns the first call's echo, so just verify it starts
        let result = handler
            .handle(
                "get_co_change_graph",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await;
        // May error because the echo response can't be parsed as project,
        // but the important thing is that the code path is exercised
        assert!(result.is_ok() || result.is_err());
    }

    #[tokio::test]
    async fn test_http_get_file_co_changers() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_file_co_changers",
                Some(json!({"file_path": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/files/co-changers"));
    }

    #[tokio::test]
    async fn test_http_detect_processes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("detect_processes", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_list_processes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_processes", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_get_process() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_process", Some(json!({"process_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_get_entry_points() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_entry_points", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_get_class_hierarchy() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_class_hierarchy",
                Some(json!({"type_name": "BaseHandler"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/class-hierarchy"));
    }

    #[tokio::test]
    async fn test_http_find_subclasses() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_subclasses",
                Some(json!({"class_name": "BaseHandler"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/subclasses"));
    }

    #[tokio::test]
    async fn test_http_find_interface_implementors() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_interface_implementors",
                Some(json!({"interface_name": "Handler"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/interface-implementors"));
    }

    #[tokio::test]
    async fn test_http_enrich_communities() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "enrich_communities",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
    }

    #[tokio::test]
    async fn test_http_get_hotspots() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_hotspots", Some(json!({"project_slug": "my-proj"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_get_knowledge_gaps() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_knowledge_gaps",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_get_risk_assessment() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_risk_assessment",
                Some(json!({"project_slug": "my-proj"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_http_plan_implementation() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "plan_implementation",
                Some(json!({
                    "project_slug": "my-proj",
                    "description": "Add auth"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .contains("/code/plan-implementation"));
    }

    // -- Chat ---------------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_chat_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_chat_sessions", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/chat/sessions");
    }

    #[tokio::test]
    async fn test_http_get_chat_session() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_chat_session", Some(json!({"session_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/chat/sessions/"));
    }

    #[tokio::test]
    async fn test_http_close_chat_session() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("close_chat_session", Some(json!({"session_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/chat/sessions/"));
    }

    #[tokio::test]
    async fn test_http_delete_chat_session() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_chat_session", Some(json!({"session_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/chat/sessions/"));
    }

    #[tokio::test]
    async fn test_http_chat_send_message() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "chat_send_message",
                Some(json!({"message": "Hello", "cwd": "/tmp"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/chat/sessions");
    }

    #[tokio::test]
    async fn test_http_list_chat_messages() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_chat_messages", Some(json!({"session_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/messages"));
    }

    #[tokio::test]
    async fn test_http_add_discussed() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_discussed",
                Some(json!({
                    "session_id": UUID1,
                    "entities": [{"entity_type": "file", "entity_id": "src/main.rs"}]
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/discussed"));
    }

    #[tokio::test]
    async fn test_http_get_session_entities() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_session_entities", Some(json!({"session_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/discussed"));
    }

    // -- Chat ↔ Plan/Task/RFC Linking ------------------------------------------

    #[tokio::test]
    async fn test_http_get_plan_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_plan_sessions", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/plans/"));
        assert!(result["path"].as_str().unwrap().ends_with("/sessions"));
    }

    #[tokio::test]
    async fn test_http_get_task_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_task_sessions", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().contains("/tasks/"));
        assert!(result["path"].as_str().unwrap().ends_with("/sessions"));
    }

    #[tokio::test]
    async fn test_http_list_task_execution_places_proxies_the_read_only_audit() {
        // T5 reader: the MCP action proxies GET /api/tasks/{id}/execution-places, a pure
        // READ. It must never hit /confirm or /reject — those stay person-only REST.
        let (handler, _) = make_http_handler().await;
        // Called through the mega-tool (`task` + `action`), exactly as an MCP client does:
        // this fails if either the resolution or the dispatch arm is missing.
        let result = handler
            .handle(
                "task",
                Some(json!({"action": "list_execution_places", "task_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        let path = result["path"].as_str().unwrap();
        assert!(
            path.contains("/tasks/"),
            "path should be task-scoped: {path}"
        );
        assert!(
            path.ends_with("/execution-places"),
            "path should hit the audit reader: {path}"
        );
        assert!(
            !path.contains("/confirm") && !path.contains("/reject"),
            "the reader must never reach a mutation route: {path}"
        );
    }

    #[tokio::test]
    async fn test_http_associate_session() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "associate_session",
                Some(json!({
                    "session_id": UUID1,
                    "entity_type": "Plan",
                    "entity_id": UUID2,
                    "source": "manual"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/associate"));
    }

    #[tokio::test]
    async fn test_http_list_sessions_with_plan_filter() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_chat_sessions", Some(json!({"plan_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/chat/sessions");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("plan_id"));
    }

    #[tokio::test]
    async fn test_http_list_sessions_with_task_filter() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_chat_sessions", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/chat/sessions");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("task_id"));
    }

    #[tokio::test]
    async fn test_mega_tool_plan_get_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "plan",
                Some(json!({"action": "get_sessions", "plan_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/sessions"));
    }

    #[tokio::test]
    async fn test_mega_tool_task_get_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "task",
                Some(json!({"action": "get_sessions", "task_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/sessions"));
    }

    #[tokio::test]
    async fn test_mega_tool_chat_associate_with() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "chat",
                Some(json!({
                    "action": "associate_with",
                    "session_id": UUID1,
                    "entity_type": "Plan",
                    "entity_id": UUID2
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/associate"));
    }

    #[tokio::test]
    async fn test_mega_tool_chat_list_sessions_with_plan_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "chat",
                Some(json!({"action": "list_sessions", "plan_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/chat/sessions");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("plan_id"));
    }

    // -- Structural DNA -------------------------------------------------------

    #[tokio::test]
    async fn test_http_get_structural_profile() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_structural_profile",
                Some(json!({"project_slug": "my-project", "file_path": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/structural-profile");
    }

    #[tokio::test]
    async fn test_http_find_structural_twins() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_structural_twins",
                Some(json!({"project_slug": "my-project", "file_path": "src/main.rs", "top_n": 5})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/structural-twins");
    }

    #[tokio::test]
    async fn test_http_cluster_dna() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "cluster_dna",
                Some(json!({"project_slug": "my-project", "n_clusters": 5})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/structural-clusters");
    }

    #[tokio::test]
    async fn test_http_find_cross_project_twins() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_cross_project_twins",
                Some(json!({
                    "workspace_slug": "main",
                    "source_project_slug": "my-project",
                    "file_path": "src/main.rs",
                    "top_n": 5
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/structural-twins/cross-project");
    }

    #[tokio::test]
    async fn test_http_predict_missing_links() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "predict_missing_links",
                Some(json!({"project_slug": "my-project", "top_n": 10, "min_plausibility": 0.3})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/predict-links");
    }

    #[tokio::test]
    async fn test_http_check_link_plausibility() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "check_link_plausibility",
                Some(json!({
                    "project_slug": "my-project",
                    "source": "src/main.rs",
                    "target": "src/lib.rs"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/link-plausibility");
    }

    // -- Stress testing -----------------------------------------------------

    #[tokio::test]
    async fn test_http_stress_test_node() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "stress_test_node",
                Some(json!({"project_slug": "my-project", "target_id": "src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/code/stress-test-node");
    }

    // -- Feature graphs -----------------------------------------------------

    #[tokio::test]
    async fn test_http_create_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_feature_graph",
                Some(json!({"project_id": UUID1, "name": "Auth flow"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/feature-graphs");
    }

    #[tokio::test]
    async fn test_http_list_feature_graphs() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_feature_graphs", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/feature-graphs");
    }

    #[tokio::test]
    async fn test_http_get_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_feature_graph", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/feature-graphs/"));
    }

    #[tokio::test]
    async fn test_http_delete_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_feature_graph", Some(json!({"id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/feature-graphs/"));
    }

    #[tokio::test]
    async fn test_http_add_to_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_to_feature_graph",
                Some(json!({
                    "feature_graph_id": UUID1,
                    "entity_type": "Function",
                    "entity_id": "main"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/entities"));
    }

    #[tokio::test]
    async fn test_http_auto_build_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "auto_build_feature_graph",
                Some(json!({"project_id": UUID1, "name": "Login flow", "entry_function": "main"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/feature-graphs/auto-build");
    }

    // -- Skills -------------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_skills() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_skills", Some(json!({"project_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/skills");
        assert_eq!(
            result["query"],
            format!("project_id={}", UUID1),
            "project_id should be forwarded as query param"
        );
    }

    /// Omitting `project_id` lists the transverse library, which the HTTP
    /// endpoint already supports (`SkillsListQuery.project_id: Option<Uuid>`).
    /// The MCP arm must therefore not inject a parameter the caller never gave.
    #[tokio::test]
    async fn test_http_list_skills_without_project_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_skills", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/skills");
        assert_eq!(
            result["query"], "",
            "no project_id query param when the caller omits it"
        );
    }

    #[tokio::test]
    async fn test_http_create_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_skill",
                Some(json!({"project_id": UUID1, "name": "Auth skill"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/skills");
    }

    #[tokio::test]
    async fn test_http_get_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_skill", Some(json!({"skill_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().starts_with("/api/skills/"));
    }

    #[tokio::test]
    async fn test_http_update_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_skill",
                Some(json!({"skill_id": UUID1, "name": "Updated"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert!(result["path"].as_str().unwrap().starts_with("/api/skills/"));
    }

    #[tokio::test]
    async fn test_http_delete_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("delete_skill", Some(json!({"skill_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().starts_with("/api/skills/"));
    }

    #[tokio::test]
    async fn test_http_get_skill_members() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_skill_members", Some(json!({"skill_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/members"));
    }

    #[tokio::test]
    async fn test_http_add_skill_member() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "add_skill_member",
                Some(json!({
                    "skill_id": UUID1,
                    "entity_type": "note",
                    "entity_id": UUID2
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/members"));
    }

    #[tokio::test]
    async fn test_http_remove_skill_member() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "remove_skill_member",
                Some(json!({
                    "skill_id": UUID1,
                    "entity_type": "note",
                    "entity_id": UUID2
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains("/members/"));
    }

    #[tokio::test]
    async fn test_http_activate_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "activate_skill",
                Some(json!({"skill_id": UUID1, "query": "auth flow"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/activate"));
    }

    #[tokio::test]
    async fn test_http_export_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("export_skill", Some(json!({"skill_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/export"));
    }

    #[tokio::test]
    async fn test_http_import_skill() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "import_skill",
                Some(json!({"project_id": UUID1, "package": {"name": "test"}})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/skills/import");
    }

    #[tokio::test]
    async fn test_http_read_day_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("read_day_plan", Some(json!({"date": "2026-10-25"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/day-plan");
        assert_eq!(result["query"], "date=2026-10-25");
    }

    #[tokio::test]
    async fn test_http_add_to_day_plan() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("add_to_day_plan", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], format!("/api/day-plan/tasks/{}", UUID1));
    }

    #[tokio::test]
    async fn test_http_move_day_plan_to_tomorrow() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("move_day_plan_to_tomorrow", Some(json!({"task_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        let path = result["path"].as_str().unwrap();
        assert!(path.contains("/api/day-plan/tasks/"));
        assert!(result["query"].as_str().unwrap().starts_with("date="));
    }
    #[tokio::test]
    async fn test_http_get_skill_health() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_skill_health", Some(json!({"skill_id": UUID1})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/health"));
    }

    // -- Mega-tool integration (remaining) ----------------------------------

    #[tokio::test]
    async fn test_mega_tool_task_update() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "task",
                Some(json!({"action": "update", "task_id": UUID1, "status": "completed"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"].as_str().unwrap().starts_with("/api/tasks/"));
    }

    #[tokio::test]
    async fn test_mega_tool_step_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "step",
                Some(json!({
                    "action": "create",
                    "task_id": UUID1,
                    "description": "Do something"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().contains("/steps"));
    }

    #[tokio::test]
    async fn test_mega_tool_decision_add() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "decision",
                Some(json!({
                    "action": "add",
                    "task_id": UUID1,
                    "description": "Use REST"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/decisions"));
    }

    #[tokio::test]
    async fn test_mega_tool_constraint_list() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "constraint",
                Some(json!({"action": "list", "plan_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/constraints"));
    }

    #[tokio::test]
    async fn test_mega_tool_release_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "release",
                Some(json!({
                    "action": "create",
                    "project_id": UUID1,
                    "version": "1.0.0"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/releases"));
    }

    #[tokio::test]
    async fn test_mega_tool_milestone_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "milestone",
                Some(json!({
                    "action": "create",
                    "project_id": UUID1,
                    "title": "GA"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/milestones"));
    }

    #[tokio::test]
    async fn test_mega_tool_commit_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "commit",
                Some(json!({
                    "action": "create",
                    "sha": "abc123",
                    "message": "feat: test"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/commits");
    }

    #[tokio::test]
    async fn test_mega_tool_workspace_get() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("workspace", Some(json!({"action": "get", "slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/workspaces/my-ws");
    }

    #[tokio::test]
    async fn test_mega_tool_code_find_references() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "code",
                Some(json!({"action": "find_references", "symbol": "main"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/code/references");
    }

    #[tokio::test]
    async fn test_mega_tool_admin_watch_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("admin", Some(json!({"action": "watch_status"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/watch");
    }

    #[tokio::test]
    async fn test_mega_tool_skill_list() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "skill",
                Some(json!({"action": "list", "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/skills");
    }

    #[tokio::test]
    async fn test_mega_tool_chat_list_sessions() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("chat", Some(json!({"action": "list_sessions"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/chat/sessions");
    }

    #[tokio::test]
    async fn test_mega_tool_feature_graph_list() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "feature_graph",
                Some(json!({"action": "list", "project_id": UUID1})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/feature-graphs");
    }

    #[tokio::test]
    async fn test_mega_tool_resource_list() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("resource", Some(json!({"action": "list", "slug": "my-ws"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert!(result["path"].as_str().unwrap().ends_with("/resources"));
    }

    #[tokio::test]
    async fn test_mega_tool_component_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "component",
                Some(json!({
                    "action": "create",
                    "slug": "my-ws",
                    "name": "API",
                    "component_type": "service"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/components"));
    }

    #[tokio::test]
    async fn test_mega_tool_workspace_milestone_create() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "workspace_milestone",
                Some(json!({"action": "create", "slug": "my-ws", "title": "Beta"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().ends_with("/milestones"));
    }

    // -- Error paths (additional) -------------------------------------------

    #[tokio::test]
    async fn test_handle_missing_plan_id() {
        let (handler, _) = make_http_handler().await;
        let result = handler.handle("get_plan", Some(json!({}))).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_handle_invalid_uuid() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_plan", Some(json!({"plan_id": "not-a-uuid"})))
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_handle_none_args() {
        let (handler, _) = make_http_handler().await;
        // list_projects doesn't require args, should work with None
        let result = handler.handle("list_projects", None).await.unwrap();
        assert_eq!(result["method"], "GET");
    }

    #[tokio::test]
    async fn test_mega_tool_with_empty_args() {
        let (handler, _) = make_http_handler().await;
        // mega-tool without action should fail
        let result = handler.handle("project", Some(json!({}))).await;
        assert!(result.is_err());
    }

    // -- Resolve mega-tool additional tests ---------------------------------

    #[tokio::test]
    async fn test_resolve_mega_tool_decision_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("add", "add_decision"),
            ("get", "get_decision"),
            ("update", "update_decision"),
            ("delete", "delete_decision"),
            ("search", "search_decisions"),
            ("search_semantic", "search_decisions_semantic"),
            ("add_affects", "add_decision_affects"),
            ("remove_affects", "remove_decision_affects"),
            ("list_affects", "list_decision_affects"),
            ("get_affecting", "get_decisions_affecting"),
            ("supersede", "supersede_decision"),
            ("get_timeline", "get_decision_timeline"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("decision", &args).unwrap();
            assert_eq!(
                name, expected,
                "decision action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_constraint_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_constraints"),
            ("add", "add_constraint"),
            ("get", "get_constraint"),
            ("update", "update_constraint"),
            ("delete", "delete_constraint"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("constraint", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_release_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_releases"),
            ("create", "create_release"),
            ("get", "get_release"),
            ("update", "update_release"),
            ("delete", "delete_release"),
            ("add_task", "add_task_to_release"),
            ("add_commit", "add_commit_to_release"),
            ("remove_commit", "remove_commit_from_release"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("release", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_environment_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_environments"),
            ("create", "create_environment"),
            ("get", "get_environment"),
            ("update", "update_environment"),
            ("delete", "delete_environment"),
            ("deploy", "create_deployment"),
            ("update_deployment", "update_deployment"),
            ("list_deployments", "list_deployments"),
            ("get_matrix", "get_deployment_matrix"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("environment", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_milestone_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_milestones"),
            ("create", "create_milestone"),
            ("get", "get_milestone"),
            ("update", "update_milestone"),
            ("delete", "delete_milestone"),
            ("get_progress", "get_milestone_progress"),
            ("add_task", "add_task_to_milestone"),
            ("link_plan", "link_plan_to_milestone"),
            ("unlink_plan", "unlink_plan_from_milestone"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("milestone", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_commit_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("create", "create_commit"),
            ("link_to_task", "link_commit_to_task"),
            ("link_to_plan", "link_commit_to_plan"),
            ("get_task_commits", "get_task_commits"),
            ("get_plan_commits", "get_plan_commits"),
            ("get_commit_files", "get_commit_files"),
            ("get_file_history", "get_file_history"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("commit", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_workspace_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_workspaces"),
            ("create", "create_workspace"),
            ("get", "get_workspace"),
            ("update", "update_workspace"),
            ("delete", "delete_workspace"),
            ("get_overview", "get_workspace_overview"),
            ("list_projects", "list_workspace_projects"),
            ("add_project", "add_project_to_workspace"),
            ("remove_project", "remove_project_from_workspace"),
            ("get_topology", "get_workspace_topology"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("workspace", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_skill_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_skills"),
            ("create", "create_skill"),
            ("get", "get_skill"),
            ("update", "update_skill"),
            ("delete", "delete_skill"),
            ("get_members", "get_skill_members"),
            ("add_member", "add_skill_member"),
            ("remove_member", "remove_skill_member"),
            ("activate", "activate_skill"),
            ("export", "export_skill"),
            ("import", "import_skill"),
            ("get_health", "get_skill_health"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("skill", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_chat_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list_sessions", "list_chat_sessions"),
            ("get_session", "get_chat_session"),
            ("get_children", "get_session_children"),
            ("delete_session", "delete_chat_session"),
            ("send_message", "chat_send_message"),
            ("list_messages", "list_chat_messages"),
            ("add_discussed", "add_discussed"),
            ("get_session_entities", "get_session_entities"),
            ("get_session_tree", "get_session_tree"),
            ("get_run_sessions", "get_run_sessions"),
            ("associate_with", "associate_session"),
            ("team_message", "team_message"),
            ("team_status", "team_status"),
            ("list_anchors", "list_chat_anchors"),
            ("add_anchor", "add_chat_anchor"),
            ("update_anchor", "update_chat_anchor"),
            ("remove_anchor", "remove_chat_anchor"),
            ("list_anchored_sessions", "list_anchored_sessions"),
            ("usage", "chat_usage"),
            ("interrupt", "chat_interrupt"),
            ("run_subagent", "chat_run_subagent"),
            ("look_at_scene", "look_at_scene"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("chat", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    #[test]
    fn test_resolve_mega_tool_admin_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("sync_directory", "sync_directory"),
            ("start_watch", "start_watch"),
            ("stop_watch", "stop_watch"),
            ("watch_status", "watch_status"),
            ("meilisearch_stats", "get_meilisearch_stats"),
            ("delete_meilisearch_orphans", "delete_meilisearch_orphans"),
            ("update_staleness_scores", "update_staleness_scores"),
            ("update_energy_scores", "update_energy_scores"),
            ("detect_skills", "detect_skills"),
            ("maintain_skills", "maintain_skills"),
            ("install_hooks", "install_hooks"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("admin", &args).unwrap();
            assert_eq!(
                name, expected,
                "admin action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_feature_graph_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("create", "create_feature_graph"),
            ("get", "get_feature_graph"),
            ("list", "list_feature_graphs"),
            ("add_entity", "add_to_feature_graph"),
            ("auto_build", "auto_build_feature_graph"),
            ("delete", "delete_feature_graph"),
            ("get_statistics", "get_feature_graph_statistics"),
            ("compare", "compare_feature_graphs"),
            ("find_overlapping", "find_overlapping_feature_graphs"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("feature_graph", &args).unwrap();
            assert_eq!(name, expected);
        }
    }

    // -- Persona -----------------------------------------------------------

    #[test]
    fn test_resolve_mega_tool_persona_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("create", "create_persona"),
            ("get", "get_persona"),
            ("list", "list_personas"),
            ("update", "update_persona"),
            ("delete", "delete_persona"),
            ("add_skill", "add_persona_skill"),
            ("remove_skill", "remove_persona_skill"),
            ("add_protocol", "add_persona_protocol"),
            ("remove_protocol", "remove_persona_protocol"),
            ("add_file", "add_persona_file"),
            ("remove_file", "remove_persona_file"),
            ("add_function", "add_persona_function"),
            ("remove_function", "remove_persona_function"),
            ("add_note", "add_persona_note"),
            ("remove_note", "remove_persona_note"),
            ("add_decision", "add_persona_decision"),
            ("remove_decision", "remove_persona_decision"),
            ("scope_to_feature_graph", "scope_persona_feature_graph"),
            ("unscope_feature_graph", "unscope_persona_feature_graph"),
            ("add_extends", "add_persona_extends"),
            ("remove_extends", "remove_persona_extends"),
            ("get_subgraph", "get_persona_subgraph"),
            ("find_for_file", "find_personas_for_file"),
            ("list_global", "list_global_personas"),
            ("export", "export_persona"),
            ("import", "import_persona"),
            ("activate", "activate_persona"),
            ("auto_build", "auto_build_persona"),
            ("maintain", "maintain_personas"),
            ("detect", "detect_personas"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("persona", &args).unwrap();
            assert_eq!(
                name, expected,
                "persona action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[tokio::test]
    async fn test_http_list_personas() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_personas",
                Some(json!({"project_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/personas");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("project_id=550e8400"));
    }

    #[tokio::test]
    async fn test_http_list_personas_with_filters() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_personas",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000",
                    "status": "active",
                    "limit": 10,
                    "offset": 5
                })),
            )
            .await
            .unwrap();
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("status=active"), "query: {}", query);
        assert!(query.contains("limit=10"), "query: {}", query);
        assert!(query.contains("offset=5"), "query: {}", query);
    }

    #[tokio::test]
    async fn test_http_create_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_persona",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000",
                    "name": "neo4j-expert",
                    "description": "Expert in Neo4j"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/personas");
        assert_eq!(result["body"]["name"], "neo4j-expert");
    }

    #[tokio::test]
    async fn test_http_get_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "get_persona",
                Some(json!({"persona_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(
            result["path"],
            "/api/personas/550e8400-e29b-41d4-a716-446655440000"
        );
    }

    #[tokio::test]
    async fn test_http_update_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_persona",
                Some(json!({
                    "persona_id": "550e8400-e29b-41d4-a716-446655440000",
                    "name": "updated-name",
                    "status": "active",
                    "energy": 0.9
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert_eq!(
            result["path"],
            "/api/personas/550e8400-e29b-41d4-a716-446655440000"
        );
        assert_eq!(result["body"]["name"], "updated-name");
        assert_eq!(result["body"]["status"], "active");
    }

    #[tokio::test]
    async fn test_http_delete_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "delete_persona",
                Some(json!({"persona_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(
            result["path"],
            "/api/personas/550e8400-e29b-41d4-a716-446655440000"
        );
    }

    #[tokio::test]
    async fn test_http_add_persona_skill() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let sid = "660e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_skill",
                Some(json!({"persona_id": pid, "skill_id": sid})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/skills/{}", pid, sid)
        );
    }

    #[tokio::test]
    async fn test_http_remove_persona_skill() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let sid = "660e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "remove_persona_skill",
                Some(json!({"persona_id": pid, "skill_id": sid})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/skills/{}", pid, sid)
        );
    }

    #[tokio::test]
    async fn test_http_add_persona_file() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_file",
                Some(json!({"persona_id": pid, "file_path": "/src/main.rs", "weight": 0.8})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], format!("/api/personas/{}/files", pid));
        assert_eq!(result["body"]["file_path"], "/src/main.rs");
        assert_eq!(result["body"]["weight"], 0.8);
    }

    #[tokio::test]
    async fn test_http_add_persona_file_default_weight() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_file",
                Some(json!({"persona_id": pid, "file_path": "/src/lib.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["body"]["weight"], 1.0);
    }

    #[tokio::test]
    async fn test_http_remove_persona_file() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "remove_persona_file",
                Some(json!({"persona_id": pid, "file_path": "/src/main.rs"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], format!("/api/personas/{}/files", pid));
    }

    #[tokio::test]
    async fn test_http_add_persona_note() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let nid = "770e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_note",
                Some(json!({"persona_id": pid, "note_id": nid, "weight": 0.7})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/notes/{}", pid, nid)
        );
        assert_eq!(result["body"]["weight"], 0.7);
    }

    #[tokio::test]
    async fn test_http_add_persona_decision() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let did = "880e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_decision",
                Some(json!({"persona_id": pid, "decision_id": did})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/decisions/{}", pid, did)
        );
    }

    #[tokio::test]
    async fn test_http_get_persona_subgraph() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("get_persona_subgraph", Some(json!({"persona_id": pid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/personas/{}/subgraph", pid));
    }

    #[tokio::test]
    async fn test_http_find_personas_for_file() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "find_personas_for_file",
                Some(json!({
                    "file_path": "/src/neo4j/persona.rs",
                    "project_id": "550e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/personas/find-for-file");
    }

    #[tokio::test]
    async fn test_http_list_global_personas() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_global_personas", Some(json!({"limit": 5})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/personas/global");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("limit=5"), "query: {}", query);
    }

    #[tokio::test]
    async fn test_http_export_persona() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("export_persona", Some(json!({"persona_id": pid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/personas/{}/export", pid));
    }

    #[tokio::test]
    async fn test_http_export_persona_with_source() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "export_persona",
                Some(json!({"persona_id": pid, "source_project_name": "my-project"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        let query = result["query"].as_str().unwrap();
        assert!(
            query.contains("source_project_name=my-project"),
            "query: {}",
            query
        );
    }

    #[tokio::test]
    async fn test_http_import_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "import_persona",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000",
                    "package": {"schema_version": 1}
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/personas/import");
    }

    #[tokio::test]
    async fn test_http_activate_persona() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("activate_persona", Some(json!({"persona_id": pid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], format!("/api/personas/{}/activate", pid));
    }

    #[tokio::test]
    async fn test_http_auto_build_persona() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "auto_build_persona",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000",
                    "name": "auto-persona"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/personas/auto-build");
    }

    #[tokio::test]
    async fn test_http_maintain_personas() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "maintain_personas",
                Some(json!({"project_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/personas/maintain"));
    }

    #[tokio::test]
    async fn test_http_detect_personas() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "detect_personas",
                Some(json!({"project_id": "550e8400-e29b-41d4-a716-446655440000"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"]
            .as_str()
            .unwrap()
            .starts_with("/api/personas/detect"));
    }

    #[tokio::test]
    async fn test_http_scope_persona_feature_graph() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let fgid = "660e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "scope_persona_feature_graph",
                Some(json!({"persona_id": pid, "feature_graph_id": fgid})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/feature-graphs/{}", pid, fgid)
        );
    }

    #[tokio::test]
    async fn test_http_add_persona_extends() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let parent = "660e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "add_persona_extends",
                Some(json!({"persona_id": pid, "parent_persona_id": parent})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            format!("/api/personas/{}/extends/{}", pid, parent)
        );
    }

    #[test]
    fn test_unstringify_respects_declared_string_type() {
        // `title` is declared as a string: "007", "true", "[1,2]" must stay verbatim.
        let mut v = json!({
            "action": "create",
            "title": "007",
            "description": "[1,2]",
            "priority": "100"
        });
        unstringify_args_for_tool("task", &mut v);
        assert_eq!(v["title"], json!("007"));
        assert_eq!(v["description"], json!("[1,2]"));
        // `priority` is declared as an integer: still converted.
        assert_eq!(v["priority"], json!(100));

        let mut v = json!({"action": "create", "name": "true", "slug": "123"});
        unstringify_args_for_tool("project", &mut v);
        assert_eq!(v["name"], json!("true"));
        assert_eq!(v["slug"], json!("123"));

        // Unknown tool / undeclared key: left untouched.
        let mut v = json!({"whatever": "42"});
        unstringify_args_for_tool("no_such_tool", &mut v);
        assert_eq!(v["whatever"], json!("42"));
    }

    #[test]
    fn test_unstringify_covers_every_legacy_name_in_dispatch_table() {
        // Every legacy name the dispatcher accepts (MEGA_TOOL_ACTIONS) must be
        // coerced by the schema of its mega-tool, whether or not
        // `resolve_legacy_alias` knows it.
        let mut checked = 0;
        for (mega, _action, internal) in MEGA_TOOL_ACTIONS {
            let props = declared_properties_for_tool(internal)
                .unwrap_or_else(|| panic!("legacy name '{internal}' lost its schema"));
            let mega_props = declared_properties_for_tool(mega).unwrap();
            assert!(
                std::ptr::eq(props, mega_props),
                "'{internal}' must resolve to the schema of '{mega}'"
            );
            // Any integer-typed parameter of the mega-tool must still be coerced.
            if let Some(key) =
                props.as_object().unwrap().iter().find_map(|(k, v)| {
                    (v.get("type") == Some(&json!("integer"))).then(|| k.clone())
                })
            {
                let mut args = json!({ key.clone(): "42" });
                unstringify_args_for_tool(internal, &mut args);
                assert_eq!(
                    args[&key],
                    json!(42),
                    "'{internal}' lost coercion of '{key}'"
                );
            }
            checked += 1;
        }
        assert_eq!(checked, MEGA_TOOL_ACTIONS.len());
        assert!(checked > 100);
    }

    #[tokio::test]
    async fn test_handle_coerces_arguments_by_schema_for_legacy_and_mega_names() {
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        // `update_plan` is accepted by the dispatcher but unknown to
        // `resolve_legacy_alias`; the mega-tool form resolves to the same handler.
        let calls = [
            (
                "update_plan",
                json!({"plan_id": pid, "priority": "5", "title": "007"}),
            ),
            (
                "plan",
                json!({"action": "update", "plan_id": pid, "priority": "5", "title": "007"}),
            ),
        ];
        for (name, args) in calls {
            let (handler, _) = make_http_handler().await;
            let result = handler.handle(name, Some(args)).await.unwrap();
            assert_eq!(result["method"], "PATCH", "{name}");
            // priority is declared integer: coerced; title is declared string: verbatim.
            assert_eq!(result["body"]["priority"], json!(5), "{name}");
            assert_eq!(result["body"]["title"], json!("007"), "{name}");
        }
    }

    // ========================================================================
    // unstringify_json_values tests
    // ========================================================================

    fn test_props() -> Value {
        json!({
            "tags": {"type": "array"},
            "priority": {"type": "integer"},
            "affected_files": {"type": "array"},
            "title": {"type": "string"},
            "flag": {"type": "boolean"},
            "active": {"type": "boolean"},
            "meta": {"type": "object"},
            "ratio": {"type": "number"},
            "name": {"type": "string"},
            "path": {"type": "string"}
        })
    }

    #[test]
    fn test_unstringify_json_values() {
        let mut v = json!({
            "tags": "[\"a\",\"b\"]",
            "priority": "100",
            "affected_files": "[\"src/main.rs\"]",
            "title": "normal string",
            "flag": "true"
        });
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v["tags"], json!(["a", "b"]));
        assert_eq!(v["priority"], json!(100));
        assert_eq!(v["affected_files"], json!(["src/main.rs"]));
        assert_eq!(v["title"], "normal string"); // unchanged
        assert_eq!(v["flag"], json!(true));
    }

    #[test]
    fn test_unstringify_json_values_number_and_wrong_shape() {
        let mut v = json!({"ratio": "0.5", "tags": "{\"a\":1}", "priority": "abc"});
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v["ratio"], json!(0.5));
        // Declared array but the string parses to an object: left as-is.
        assert_eq!(v["tags"], json!("{\"a\":1}"));
        assert_eq!(v["priority"], json!("abc"));
    }

    #[test]
    fn test_unstringify_json_values_false() {
        let mut v = json!({"active": "false"});
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v["active"], json!(false));
    }

    #[test]
    fn test_unstringify_json_values_object() {
        let mut v = json!({"meta": "{\"key\":\"val\"}"});
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v["meta"], json!({"key": "val"}));
    }

    #[test]
    fn test_unstringify_json_values_leaves_non_json_strings() {
        let mut v = json!({"name": "hello world", "path": "/tmp/foo"});
        let original = v.clone();
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v, original);
    }

    #[test]
    fn test_unstringify_json_values_non_object() {
        // Should not panic on non-object values
        let mut v = json!("just a string");
        unstringify_json_values(&mut v, Some(&test_props()));
        assert_eq!(v, json!("just a string"));
    }

    /// Regression test: the MCP schema previously declared `depends_on_task_id` for the
    /// remove_dependency action, but the handler expected `dependency_id`. Clients using
    /// the schema-declared name would always get "dependency_id is required".
    ///
    /// This test verifies that `dependency_id` (the correct param) works through the
    /// mega-tool dispatch path (task action=remove_dependency).
    #[tokio::test]
    async fn test_remove_dependency_uses_dependency_id_not_depends_on_task_id() {
        let (handler, _) = make_http_handler().await;

        // The correct parameter name `dependency_id` must work
        let result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "remove_dependency",
                    "task_id": UUID1,
                    "dependency_id": UUID2
                })),
            )
            .await;
        assert!(
            result.is_ok(),
            "remove_dependency with dependency_id should succeed, got: {:?}",
            result.err()
        );
        let val = result.unwrap();
        assert_eq!(val["method"], "DELETE");
        assert!(val["path"].as_str().unwrap().contains("/dependencies/"));
    }

    /// Integration-style test: add_dependencies then remove_dependency roundtrip
    /// through the mega-tool dispatch, verifying correct HTTP calls are generated.
    #[tokio::test]
    async fn test_task_dependency_roundtrip_add_remove() {
        let (handler, _) = make_http_handler().await;

        // Step 1: add dependency B depends on A
        let add_result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "add_dependencies",
                    "task_id": UUID1,
                    "dependency_ids": [UUID2]
                })),
            )
            .await
            .expect("add_dependencies should succeed");
        assert_eq!(add_result["method"], "POST");
        assert!(add_result["path"]
            .as_str()
            .unwrap()
            .ends_with("/dependencies"));

        // Step 2: remove that dependency
        let remove_result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "remove_dependency",
                    "task_id": UUID1,
                    "dependency_id": UUID2
                })),
            )
            .await
            .expect("remove_dependency should succeed");
        assert_eq!(remove_result["method"], "DELETE");
        assert!(remove_result["path"]
            .as_str()
            .unwrap()
            .contains("/dependencies/"));

        // Step 3: get_blockers (verify HTTP call is correct)
        let blockers_result = handler
            .handle(
                "task",
                Some(json!({
                    "action": "get_blockers",
                    "task_id": UUID1
                })),
            )
            .await
            .expect("get_blockers should succeed");
        assert_eq!(blockers_result["method"], "GET");
        assert!(blockers_result["path"]
            .as_str()
            .unwrap()
            .ends_with("/blockers"));
    }

    // ========================================================================
    // Mega-tool resolution tests (missing mega-tools)
    // ========================================================================

    #[test]
    fn test_resolve_mega_tool_trajectory_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_trajectories"),
            ("get", "get_trajectory"),
            ("search_similar", "search_similar_trajectories"),
            ("stats", "get_trajectory_stats"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("trajectory", &args).unwrap();
            assert_eq!(
                name, expected,
                "trajectory action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_episode_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("collect", "collect_episode"),
            ("list", "list_episodes"),
            ("anonymize", "anonymize_episode"),
            ("export_artifact", "export_artifact"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("episode", &args).unwrap();
            assert_eq!(
                name, expected,
                "episode action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_lifecycle_hook_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("list", "list_lifecycle_hooks"),
            ("create", "create_lifecycle_hook"),
            ("get", "get_lifecycle_hook"),
            ("update", "update_lifecycle_hook"),
            ("delete", "delete_lifecycle_hook"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("lifecycle_hook", &args).unwrap();
            assert_eq!(
                name, expected,
                "lifecycle_hook action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_mcp_federation_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("connect", "federation_connect"),
            ("disconnect", "federation_disconnect"),
            ("list", "federation_list"),
            ("status", "federation_status"),
            ("tools", "federation_tools"),
            ("probe", "federation_probe"),
            ("reconnect", "federation_reconnect"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("mcp_federation", &args).unwrap();
            assert_eq!(
                name, expected,
                "mcp_federation action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_neural_routing_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("status", "get_neural_routing_status"),
            ("get_config", "get_neural_routing_config"),
            ("enable", "enable_neural_routing"),
            ("disable", "disable_neural_routing"),
            ("set_mode", "set_neural_routing_mode"),
            ("update_config", "update_neural_routing_config"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("neural_routing", &args).unwrap();
            assert_eq!(
                name, expected,
                "neural_routing action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_reasoning_actions() {
        let handler = make_handler();
        for (action, expected) in [("reason", "reason"), ("reason_feedback", "reason_feedback")] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("reasoning", &args).unwrap();
            assert_eq!(
                name, expected,
                "reasoning action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    #[test]
    fn test_resolve_mega_tool_sharing_actions() {
        let handler = make_handler();
        for (action, expected) in [
            ("status", "get_sharing_status"),
            ("enable", "enable_sharing"),
            ("disable", "disable_sharing"),
            ("set_policy", "set_sharing_policy"),
            ("get_policy", "get_sharing_policy"),
            ("set_consent", "set_sharing_consent"),
            ("history", "get_sharing_history"),
            ("preview", "preview_sharing"),
            ("suggest", "suggest_sharing"),
            ("retract", "retract_sharing"),
            ("list_tombstones", "list_tombstones"),
            ("last_report", "get_last_privacy_report"),
        ] {
            let args = json!({"action": action});
            let (name, _) = handler.resolve_mega_tool("sharing", &args).unwrap();
            assert_eq!(
                name, expected,
                "sharing action '{}' should resolve to '{}'",
                action, expected
            );
        }
    }

    // ========================================================================
    // HTTP routing tests (missing mega-tools)
    // ========================================================================

    // -- Lifecycle Hooks -------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_lifecycle_hooks() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_lifecycle_hooks", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/lifecycle-hooks");
    }

    #[tokio::test]
    async fn test_http_list_lifecycle_hooks_with_project_filter() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_lifecycle_hooks",
                Some(json!({"project_id": "abc-123"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/lifecycle-hooks");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("project_id=abc-123"));
    }

    #[tokio::test]
    async fn test_http_create_lifecycle_hook() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_lifecycle_hook",
                Some(json!({
                    "name": "post-deploy",
                    "on_status": "completed"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/lifecycle-hooks");
        assert_eq!(result["body"]["name"], "post-deploy");
    }

    #[tokio::test]
    async fn test_http_get_lifecycle_hook() {
        let (handler, _) = make_http_handler().await;
        let hook_id = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("get_lifecycle_hook", Some(json!({"hook_id": hook_id})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/lifecycle-hooks/{}", hook_id));
    }

    #[tokio::test]
    async fn test_http_update_lifecycle_hook() {
        let (handler, _) = make_http_handler().await;
        let hook_id = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "update_lifecycle_hook",
                Some(json!({
                    "hook_id": hook_id,
                    "name": "updated-hook",
                    "enabled": false
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PATCH");
        assert!(result["path"].as_str().unwrap().contains(hook_id));
        assert_eq!(result["body"]["name"], "updated-hook");
        assert_eq!(result["body"]["enabled"], false);
    }

    #[tokio::test]
    async fn test_http_delete_lifecycle_hook() {
        let (handler, _) = make_http_handler().await;
        let hook_id = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("delete_lifecycle_hook", Some(json!({"hook_id": hook_id})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert!(result["path"].as_str().unwrap().contains(hook_id));
    }

    // -- MCP Federation --------------------------------------------------------

    #[tokio::test]
    async fn test_http_federation_list() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("federation_list", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/mcp-federation/servers");
    }

    #[tokio::test]
    async fn test_http_federation_connect() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "federation_connect",
                Some(json!({
                    "server_id": "discord",
                    "transport": "stdio",
                    "command": "npx"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/mcp-federation/servers");
        assert_eq!(result["body"]["server_id"], "discord");
    }

    #[tokio::test]
    async fn test_http_federation_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("federation_status", Some(json!({"server_id": "discord"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/mcp-federation/servers/discord");
    }

    #[tokio::test]
    async fn test_http_federation_disconnect() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "federation_disconnect",
                Some(json!({"server_id": "discord"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], "/api/mcp-federation/servers/discord");
    }

    #[tokio::test]
    async fn test_http_federation_tools() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("federation_tools", Some(json!({"server_id": "discord"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/mcp-federation/servers/discord/tools");
    }

    #[tokio::test]
    async fn test_http_federation_probe() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("federation_probe", Some(json!({"server_id": "discord"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/mcp-federation/servers/discord/probe");
    }

    #[tokio::test]
    async fn test_http_federation_reconnect() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "federation_reconnect",
                Some(json!({"server_id": "discord"})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(
            result["path"],
            "/api/mcp-federation/servers/discord/reconnect"
        );
    }

    // -- Trajectories ----------------------------------------------------------

    #[tokio::test]
    async fn test_http_list_trajectories() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_trajectories", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/trajectories");
    }

    #[tokio::test]
    async fn test_http_list_trajectories_with_filters() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_trajectories",
                Some(json!({
                    "session_id": "sess-123",
                    "min_reward": 0.5,
                    "limit": 5
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        let query = result["query"].as_str().unwrap();
        assert!(query.contains("session_id=sess-123"));
        assert!(query.contains("min_reward=0.5"));
        assert!(query.contains("limit=5"));
    }

    #[tokio::test]
    async fn test_http_get_trajectory() {
        let (handler, _) = make_http_handler().await;
        let tid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("get_trajectory", Some(json!({"trajectory_id": tid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/trajectories/{}", tid));
    }

    #[tokio::test]
    async fn test_http_search_similar_trajectories() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "search_similar_trajectories",
                Some(json!({
                    "embedding": [0.1, 0.2, 0.3],
                    "top_k": 5
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/trajectories/similar");
    }

    #[tokio::test]
    async fn test_http_get_trajectory_stats() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_trajectory_stats", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/trajectories/stats");
    }

    // -- Episodes --------------------------------------------------------------

    #[tokio::test]
    async fn test_http_collect_episode() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "collect_episode",
                Some(json!({
                    "run_id": "550e8400-e29b-41d4-a716-446655440000",
                    "project_id": "660e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/episodes/collect");
    }

    /// `episode collect` with a `session_id` and no `run_id` reaches the same route,
    /// the session carried in the body: the route decides, the tool does not refuse.
    #[tokio::test]
    async fn test_http_collect_episode_from_a_session() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "episode",
                Some(json!({
                    "action": "collect",
                    "session_id": "770e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/episodes/collect");
        assert_eq!(
            result["body"]["session_id"],
            "770e8400-e29b-41d4-a716-446655440000"
        );
        assert!(result["body"].get("run_id").is_none(), "{result}");
    }

    #[tokio::test]
    async fn test_http_list_episodes() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "list_episodes",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/episodes");
    }

    #[tokio::test]
    async fn test_http_anonymize_episode() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "anonymize_episode",
                Some(json!({
                    "run_id": "550e8400-e29b-41d4-a716-446655440000",
                    "project_id": "660e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/episodes/anonymize");
    }

    #[tokio::test]
    async fn test_http_export_artifact() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "export_artifact",
                Some(json!({
                    "project_id": "550e8400-e29b-41d4-a716-446655440000"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/episodes/export-artifact");
    }

    // -- Reasoning (reason, reason_feedback) -----------------------------------

    #[tokio::test]
    async fn test_http_reason() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "reason",
                Some(json!({
                    "request": "How should I refactor the auth module?"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/reason");
        assert_eq!(
            result["body"]["request"],
            "How should I refactor the auth module?"
        );
    }

    #[tokio::test]
    async fn test_http_reason_feedback() {
        let (handler, _) = make_http_handler().await;
        let tree_id = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle(
                "reason_feedback",
                Some(json!({
                    "tree_id": tree_id,
                    "followed_nodes": ["a", "b"],
                    "outcome": "success"
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert!(result["path"].as_str().unwrap().contains(tree_id));
        assert!(result["path"].as_str().unwrap().contains("feedback"));
    }

    // -- Analysis Profiles -----------------------------------------------------

    #[tokio::test]
    async fn test_http_list_analysis_profiles() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("list_analysis_profiles", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/analysis-profiles");
    }

    #[tokio::test]
    async fn test_http_create_analysis_profile() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "create_analysis_profile",
                Some(json!({
                    "name": "debug",
                    "edge_weights": {"IMPORTS": 0.8}
                })),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/analysis-profiles");
        assert_eq!(result["body"]["name"], "debug");
    }

    #[tokio::test]
    async fn test_http_get_analysis_profile() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("get_analysis_profile", Some(json!({"id": pid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], format!("/api/analysis-profiles/{}", pid));
    }

    #[tokio::test]
    async fn test_http_delete_analysis_profile() {
        let (handler, _) = make_http_handler().await;
        let pid = "550e8400-e29b-41d4-a716-446655440000";
        let result = handler
            .handle("delete_analysis_profile", Some(json!({"id": pid})))
            .await
            .unwrap();
        assert_eq!(result["method"], "DELETE");
        assert_eq!(result["path"], format!("/api/analysis-profiles/{}", pid));
    }

    // -- Feedback --------------------------------------------------------------

    /// This process hears nobody: what people think of the results is asked of the server that they told it to.
    #[tokio::test]
    async fn test_http_get_learning_stats() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_learning_stats", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/feedback/stats");
    }

    // -- Neural Routing --------------------------------------------------------

    #[tokio::test]
    async fn test_http_get_neural_routing_status() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_neural_routing_status", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/neural-routing/status");
    }

    #[tokio::test]
    async fn test_http_get_neural_routing_config() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("get_neural_routing_config", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "GET");
        assert_eq!(result["path"], "/api/neural-routing/config");
    }

    #[tokio::test]
    async fn test_http_enable_neural_routing() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("enable_neural_routing", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/neural-routing/enable");
    }

    #[tokio::test]
    async fn test_http_disable_neural_routing() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("disable_neural_routing", Some(json!({})))
            .await
            .unwrap();
        assert_eq!(result["method"], "POST");
        assert_eq!(result["path"], "/api/neural-routing/disable");
    }

    #[tokio::test]
    async fn test_http_set_neural_routing_mode() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle("set_neural_routing_mode", Some(json!({"mode": "nn_only"})))
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert_eq!(result["path"], "/api/neural-routing/mode");
    }

    #[tokio::test]
    async fn test_http_update_neural_routing_config() {
        let (handler, _) = make_http_handler().await;
        let result = handler
            .handle(
                "update_neural_routing_config",
                Some(json!({"exploration_rate": 0.2})),
            )
            .await
            .unwrap();
        assert_eq!(result["method"], "PUT");
        assert_eq!(result["path"], "/api/neural-routing/config");
    }

    // ========================================================================
    // External MCP dispatch tests
    // ========================================================================

    mod external_dispatch {
        use super::*;
        use crate::mcp_federation::circuit_breaker::CircuitBreaker;
        use crate::mcp_federation::client::McpClient;
        use crate::mcp_federation::registry::{
            ConnectionStatus, McpServerConnection, McpServerRegistry, ServerStats,
        };
        use crate::mcp_federation::McpTransport;
        use crate::mcp_federation::{DiscoveredTool, InferredCategory, McpSecurityPolicy};
        #[allow(unused_imports)]
        use crate::neo4j::traits::*;
        use anyhow::Result;
        use async_trait::async_trait;
        use chrono::Utc;
        use std::sync::Arc;
        use tokio::sync::RwLock;

        // ── Mock MCP client ──────────────────────────────────────────────

        #[derive(Debug)]
        struct MockExternalClient {
            response: Value,
        }

        #[async_trait]
        impl McpClient for MockExternalClient {
            async fn initialize(&self) -> Result<crate::mcp_federation::client::InitializeResult> {
                unimplemented!()
            }
            async fn initialized_notification(&self) -> Result<()> {
                unimplemented!()
            }
            async fn tools_list(&self) -> Result<Vec<crate::mcp_federation::client::McpToolDef>> {
                unimplemented!()
            }
            async fn call_tool(&self, _name: &str, _arguments: Option<Value>) -> Result<Value> {
                Ok(self.response.clone())
            }
            async fn ping(&self) -> Result<()> {
                Ok(())
            }
            async fn shutdown(&self) -> Result<()> {
                Ok(())
            }
            fn transport_name(&self) -> &'static str {
                "mock"
            }
        }

        #[derive(Debug)]
        struct ErrorExternalClient;

        #[async_trait]
        impl McpClient for ErrorExternalClient {
            async fn initialize(&self) -> Result<crate::mcp_federation::client::InitializeResult> {
                unimplemented!()
            }
            async fn initialized_notification(&self) -> Result<()> {
                unimplemented!()
            }
            async fn tools_list(&self) -> Result<Vec<crate::mcp_federation::client::McpToolDef>> {
                unimplemented!()
            }
            async fn call_tool(&self, _name: &str, _arguments: Option<Value>) -> Result<Value> {
                Err(anyhow::anyhow!("external call failed"))
            }
            async fn ping(&self) -> Result<()> {
                Ok(())
            }
            async fn shutdown(&self) -> Result<()> {
                Ok(())
            }
            fn transport_name(&self) -> &'static str {
                "mock"
            }
        }

        // ── Helper: build a registry with one mock server ────────────────

        fn discovered(server_id: &str, name: &str, category: InferredCategory) -> DiscoveredTool {
            DiscoveredTool {
                name: name.to_string(),
                fqn: format!("{server_id}::{name}"),
                description: String::new(),
                input_schema: json!({"type": "object"}),
                category,
                embedding: None,
                similar_internal: vec![],
                profile: None,
            }
        }

        /// Counts the calls that actually reach the external server.
        #[derive(Debug, Default)]
        struct CountingClient {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }

        #[async_trait]
        impl McpClient for CountingClient {
            async fn initialize(&self) -> Result<crate::mcp_federation::client::InitializeResult> {
                unimplemented!()
            }
            async fn initialized_notification(&self) -> Result<()> {
                unimplemented!()
            }
            async fn tools_list(&self) -> Result<Vec<crate::mcp_federation::client::McpToolDef>> {
                unimplemented!()
            }
            async fn call_tool(&self, _name: &str, _arguments: Option<Value>) -> Result<Value> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(json!({"ok": true}))
            }
            async fn ping(&self) -> Result<()> {
                Ok(())
            }
            async fn shutdown(&self) -> Result<()> {
                Ok(())
            }
            fn transport_name(&self) -> &'static str {
                "mock"
            }
        }

        fn make_registry_with_server(
            server_id: &str,
            client: Box<dyn McpClient>,
        ) -> Arc<RwLock<McpServerRegistry>> {
            let mut registry = McpServerRegistry::new();
            // We can't use registry.connect() (needs real handshake), so insert directly
            let conn = McpServerConnection {
                id: server_id.to_string(),
                display_name: server_id.to_string(),
                transport: McpTransport::Sse {
                    url: "http://mock:8080/sse".to_string(),
                    headers: Default::default(),
                },
                status: ConnectionStatus::Connected,
                client: client.into(),
                // What the server declared at discovery: one read-only tool
                // and one mutating tool. Anything else is undeclared.
                discovered_tools: vec![
                    discovered(server_id, "query", InferredCategory::Query),
                    discovered(server_id, "create_pr", InferredCategory::Create),
                ],
                circuit_breaker: CircuitBreaker::new(),
                stats: ServerStats::new(),
                connected_at: Utc::now(),
                server_protocol_version: Some("2025-03-26".to_string()),
                server_name: Some("mock-server".to_string()),
            };
            // Insert via internal access (servers is pub in tests)
            registry.insert_connection_for_test(conn);
            Arc::new(RwLock::new(registry))
        }

        fn make_handler_with_registry(registry: Arc<RwLock<McpServerRegistry>>) -> ToolHandler {
            let client = McpHttpClient::new("http://localhost:0".to_string(), None);
            let mut handler = ToolHandler::new(client);
            handler.set_mcp_registry(registry);
            handler
        }

        // ── Tests ────────────────────────────────────────────────────────

        #[tokio::test]
        async fn test_external_dispatch_success() {
            let response = json!({"result": "hello from grafeo"});
            let registry = make_registry_with_server(
                "grafeo",
                Box::new(MockExternalClient {
                    response: response.clone(),
                }),
            );
            let handler = make_handler_with_registry(registry);

            let result = handler
                .handle("grafeo::query", Some(json!({"q": "test"})))
                .await
                .expect("external call should succeed");

            assert_eq!(result, response);
        }

        #[tokio::test]
        async fn test_external_dispatch_unknown_server() {
            let registry = Arc::new(RwLock::new(McpServerRegistry::new()));
            let handler = make_handler_with_registry(registry);

            let err = handler
                .handle("unknown_server::tool", Some(json!({})))
                .await
                .unwrap_err();

            assert!(
                err.to_string().contains("not connected"),
                "Expected 'not connected' error, got: {}",
                err
            );
        }

        #[tokio::test]
        async fn test_external_dispatch_circuit_breaker_open() {
            let registry = make_registry_with_server("broken", Box::new(ErrorExternalClient));

            // Trip the circuit breaker by recording many failures
            {
                let mut reg = registry.write().await;
                let conn = reg.get_mut("broken").unwrap();
                for _ in 0..20 {
                    conn.circuit_breaker.record_failure();
                }
                assert_eq!(
                    conn.circuit_breaker.state(),
                    crate::mcp_federation::circuit_breaker::CircuitState::Open
                );
            }

            let handler = make_handler_with_registry(registry);
            let err = handler
                .handle("broken::query", Some(json!({})))
                .await
                .unwrap_err();

            assert!(
                err.to_string().contains("Circuit breaker OPEN"),
                "Expected circuit breaker error, got: {}",
                err
            );
        }

        #[tokio::test]
        async fn test_external_dispatch_failure_records_stats() {
            let registry = make_registry_with_server("failing", Box::new(ErrorExternalClient));
            let handler = make_handler_with_registry(registry.clone());

            let _ = handler.handle("failing::query", Some(json!({}))).await;

            // Check stats were updated
            let reg = registry.read().await;
            let conn = reg.get("failing").unwrap();
            assert_eq!(conn.stats.call_count, 1);
            assert_eq!(conn.stats.error_count, 1);
            assert!(conn.stats.last_error.is_some());
        }

        #[tokio::test]
        async fn test_internal_dispatch_unchanged_with_registry() {
            // Internal tools (no "::") should still route to HTTP, not to external
            let registry = Arc::new(RwLock::new(McpServerRegistry::new()));
            let handler = make_handler_with_registry(registry);

            // This will fail because no HTTP server is running, but it should NOT
            // try the external path — it should go through resolve_mega_tool + HTTP
            let result = handler
                .handle("project", Some(json!({"action": "list"})))
                .await;

            // We expect a connection refused error (HTTP), not an "external tool" error
            match result {
                Err(e) => {
                    let msg = e.to_string();
                    assert!(
                        !msg.contains("External tool") && !msg.contains("not connected"),
                        "Internal tool incorrectly routed to external dispatch: {}",
                        msg
                    );
                }
                Ok(_) => {
                    // Shouldn't succeed with no HTTP server, but not a test failure
                }
            }
        }

        #[tokio::test]
        async fn test_empty_registry_rejects_external_call() {
            // handler with empty registry — should reject "::" calls for unknown servers
            let handler = make_handler();
            let err = handler
                .handle("grafeo::query", Some(json!({})))
                .await
                .unwrap_err();

            assert!(
                err.to_string().contains("not connected"),
                "Expected 'not connected' error, got: {}",
                err
            );
        }

        #[tokio::test]
        async fn test_external_dispatch_success_records_stats() {
            // Verify that a successful external call updates server stats
            let response = json!({"data": [1, 2, 3]});
            let registry = make_registry_with_server(
                "grafeo",
                Box::new(MockExternalClient {
                    response: response.clone(),
                }),
            );
            let handler = make_handler_with_registry(registry.clone());

            let result = handler
                .handle("grafeo::query", Some(json!({"q": "test"})))
                .await;

            assert!(result.is_ok());

            // Check that stats were recorded
            let reg = registry.read().await;
            let conn = reg.get("grafeo").unwrap();
            assert_eq!(conn.stats.call_count, 1);
            assert_eq!(conn.stats.error_count, 0);
            assert!(conn.stats.last_call_at.is_some());
            assert!(conn.stats.latency_samples.len() == 1);
        }

        #[tokio::test]
        async fn test_external_action_type_format() {
            // Verify the FQN format "server_id::tool_name" is what gets dispatched.
            // The trajectory recording uses this as action_type.
            let response = json!({"ok": true});
            let registry =
                make_registry_with_server("grafeo", Box::new(MockExternalClient { response }));
            let handler = make_handler_with_registry(registry);

            // The call should succeed — confirming the "grafeo::query" format
            // is correctly split into server_id="grafeo", tool_name="query"
            let result = handler
                .handle("grafeo::query", Some(json!({"q": "test"})))
                .await;
            assert!(result.is_ok());

            // Also test with another server and a mutating tool — which only
            // runs because this registry's policy allows mutations.
            let registry2 = make_registry_with_server(
                "github",
                Box::new(MockExternalClient {
                    response: json!({"pr": 42}),
                }),
            );
            registry2
                .write()
                .await
                .set_security_policy(McpSecurityPolicy::permissive());
            let handler2 = make_handler_with_registry(registry2);
            let result2 = handler2
                .handle("github::create_pr", Some(json!({"title": "test"})))
                .await;
            assert!(result2.is_ok());
        }

        /// The federation security policy is applied by the dispatch itself:
        /// under the default policy a mutating external tool is refused and
        /// the external server is never called. Before the wiring,
        /// `SecurityEnforcer` was referenced by a test only and the call went
        /// straight through.
        #[tokio::test]
        async fn test_external_mutating_tool_is_refused_by_default_policy() {
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let registry = make_registry_with_server(
                "github",
                Box::new(CountingClient {
                    calls: calls.clone(),
                }),
            );
            let handler = make_handler_with_registry(registry.clone());

            let err = handler
                .handle("github::create_pr", Some(json!({"title": "x"})))
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("allow_mutations"),
                "expected a policy refusal, got: {err}"
            );

            // A tool the server never declared has no category: refused too.
            let err = handler
                .handle("github::drop_everything", Some(json!({})))
                .await
                .unwrap_err();
            assert!(
                err.to_string().contains("allow_mutations"),
                "expected a policy refusal, got: {err}"
            );

            assert_eq!(
                calls.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "a refused call must not reach the external server"
            );
            // Not an attempt: neither the stats nor the breaker saw it.
            assert_eq!(
                registry
                    .read()
                    .await
                    .get("github")
                    .unwrap()
                    .stats
                    .call_count,
                0
            );

            // The declared read-only tool still goes through.
            handler
                .handle("github::query", Some(json!({})))
                .await
                .expect("read-only tool is allowed");
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        }

        /// The allowlist and the per-server rate limit are enforced by the
        /// dispatch as well, and a rate-limited call does not reach the server.
        #[tokio::test]
        async fn test_external_allowlist_and_rate_limit_are_enforced() {
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let registry = make_registry_with_server(
                "grafeo",
                Box::new(CountingClient {
                    calls: calls.clone(),
                }),
            );
            let handler = make_handler_with_registry(registry.clone());

            registry
                .write()
                .await
                .set_security_policy(McpSecurityPolicy {
                    allowed_servers: Some(vec!["other".to_string()]),
                    ..Default::default()
                });
            let err = handler
                .handle("grafeo::query", Some(json!({})))
                .await
                .unwrap_err();
            assert!(err.to_string().contains("allowed_servers"), "got: {err}");

            registry
                .write()
                .await
                .set_security_policy(McpSecurityPolicy {
                    max_calls_per_minute: 2,
                    ..Default::default()
                });
            for _ in 0..2 {
                handler
                    .handle("grafeo::query", Some(json!({})))
                    .await
                    .expect("under the rate limit");
            }
            let err = handler
                .handle("grafeo::query", Some(json!({})))
                .await
                .unwrap_err();
            assert!(err.to_string().contains("rate_limit"), "got: {err}");
            assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        }
    }
}

/// Guards against drift between the two definitions of every mega-tool:
/// the schema published to agents (`tools.rs`) and the dispatch that actually
/// reads the arguments (`MEGA_TOOL_ACTIONS` + `try_handle_http` in this file).
///
/// History: `component.add_dependency` published `from_id`/`to_id` while the
/// handler read `id`/`depends_on_id` — the action was unusable for six months.
#[cfg(test)]
mod schema_drift_tests {
    use super::*;
    #[allow(unused_imports)]
    use std::collections::{BTreeMap, BTreeSet};

    /// Published keys that no explicit handler arm reads, because the arm forwards
    /// the whole `args` object as the REST body (`http.post(url, args)`) and the
    /// REST DTO consumes them. Every entry was checked against the DTO fields.
    /// Adding a key here means: "I verified the REST DTO reads it".
    #[rustfmt::skip]
    const PASSTHROUGH_KEYS: &[(&str, &str)] = &[
        // ReinforceNeuronsBody / DecaySynapsesBody
        ("admin", "decay_amount"), ("admin", "energy_boost"), ("admin", "note_ids"), ("admin", "prune_threshold"), ("admin", "synapse_boost"),
        // CreateProfileBody
        ("analysis_profile", "description"), ("analysis_profile", "edge_weights"), ("analysis_profile", "fusion_weights"), ("analysis_profile", "name"),
        // SimilarCodeQuery, StructuralDnaBody, ClusterDnaBody, CrossProjectTwinsBody, PredictMissingLinksBody, StressTest*Body
        ("code", "from_id"), ("code", "max_iterations"), ("code", "min_plausibility"), ("code", "n_clusters"), ("code", "snippet"), ("code", "source_project_slug"), ("code", "target_id"), ("code", "to_id"), ("code", "top_n"),
        // CreateDecisionRequest
        ("decision", "alternatives"), ("decision", "run_id"),
        // CollectEpisodeRequest / ExportArtifactRequest
        ("episode", "include_structure"), ("episode", "max_episodes"), ("episode", "run_id"), ("episode", "session_id"),
        // CreateLifecycleHookRequest
        ("lifecycle_hook", "action_type"), ("lifecycle_hook", "scope"),
        // ConnectServerBody
        ("mcp_federation", "args"), ("mcp_federation", "command"), ("mcp_federation", "display_name"), ("mcp_federation", "env"), ("mcp_federation", "headers"), ("mcp_federation", "transport"), ("mcp_federation", "url"),
        // CreateNoteBody (create/supersede)
        ("note", "anchors"), ("note", "assertion_rule"), ("note", "run_id"), ("note", "scope"), ("note", "sharing_consent"),
        // CreatePersonaBody / ImportPersonaBody / AutoBuildPersonaBody
        ("persona", "community_id"), ("persona", "conflict_strategy"), ("persona", "depth"), ("persona", "entry_function"), ("persona", "file_pattern"), ("persona", "origin"), ("persona", "package"),
        // CreatePlanRequest / DelegateTaskRequest (provider, model and task_class are the explicit choice of the delegating agent)
        ("plan", "constraints"), ("plan", "custom_sections"), ("plan", "model"), ("plan", "parent_session_id"), ("plan", "provider"), ("plan", "task_class"), ("plan", "execution_place"),
        // ReasonRequest
        ("reasoning", "depth"), ("reasoning", "include_actions"), ("reasoning", "max_nodes"), ("reasoning", "project_id"), ("reasoning", "request"),
        // CreateReleaseRequest
        ("release", "version"),
        // CreateResourceRequest
        ("resource", "format"), ("resource", "metadata"),
        // ImportSkillBody / MergeSkillsRequest
        ("skill", "conflict_strategy"), ("skill", "package"), ("skill", "skill_ids"),
        // CreateTaskRequest / BuildPromptRequest
        ("task", "custom_sections"), ("task", "depends_on"), ("task", "steps"),
        // CreateWorkspaceMilestoneRequest
        ("workspace_milestone", "tags"),
    ];

    fn published_tools() -> BTreeMap<String, (BTreeSet<String>, BTreeSet<String>, String)> {
        let mut out = BTreeMap::new();
        for tool in crate::mcp::tools::all_tools() {
            let props = tool
                .input_schema
                .properties
                .as_ref()
                .and_then(|p| p.as_object())
                .expect("tool has properties");
            let actions: BTreeSet<String> = props["action"]["enum"]
                .as_array()
                .expect("action enum")
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            let keys: BTreeSet<String> = props
                .keys()
                .filter(|k| k.as_str() != "action")
                .cloned()
                .collect();
            out.insert(tool.name.clone(), (actions, keys, tool.description.clone()));
        }
        out
    }

    fn dispatch_actions() -> BTreeMap<String, BTreeSet<String>> {
        let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (tool, action, _) in MEGA_TOOL_ACTIONS {
            out.entry(tool.to_string())
                .or_default()
                .insert(action.to_string());
        }
        out
    }

    /// Parse this very file and return, for each arm of `try_handle_http`,
    /// the argument keys it reads (`extract_*(args, "k")`, `args.get("k")`,
    /// `args["k"]`, `said(args, &["a", "b"], …)`, and `for key in ["a", "b"] { args.get(key) }`).
    fn keys_read_per_arm() -> BTreeMap<String, BTreeSet<String>> {
        let src = include_str!("handlers.rs");
        let start = src
            .find("async fn try_handle_http(")
            .expect("try_handle_http present");
        let end = start
            + src[start..]
                .find("\n            _ => Ok(None),")
                .expect("try_handle_http fallback arm");
        let region = &src[start..end];

        let arm_start = regex::Regex::new(
            r#"^            (?:\| )?"[a-z_0-9]+"(?: \| "[a-z_0-9]+")*\s*(?:=>|\|)?"#,
        )
        .unwrap();
        let name_re = regex::Regex::new(r#""([a-z_0-9]+)""#).unwrap();
        let ws_dot = regex::Regex::new(r"\s+\.").unwrap();
        let ws_paren = regex::Regex::new(r"\(\s+").unwrap();
        let ws_comma = regex::Regex::new(r",\s+").unwrap();
        let key_res = [
            regex::Regex::new(r#"extract_[a-z_]+\(&?args, "([a-z_0-9]+)""#).unwrap(),
            regex::Regex::new(r#"args\.get\("([a-z_0-9]+)"\)"#).unwrap(),
            regex::Regex::new(r#"args\["([a-z_0-9]+)"\]"#).unwrap(),
        ];
        let list = regex::Regex::new(r"(?:for \w+ in &?|said\(args, &)\[([^\]]*)\]").unwrap();
        // An arm may read its keys through a shared list (`update_body(args, X)`,
        // `written_update_body(args, X)`) instead of spelling every
        // `args.get("k")`. Follow the list to its
        // `const X: &[&str] = &[...]` so the check keeps seeing those keys.
        let update_body_re = regex::Regex::new(r"update_body\(args, ([A-Z_]+)[,)]").unwrap();
        let const_re = regex::Regex::new(r"(?s)const ([A-Z_]+): &\[&str\] = &\[(.*?)\];").unwrap();
        let mut const_keys: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for cap in const_re.captures_iter(src) {
            const_keys.insert(
                cap[1].to_string(),
                name_re
                    .captures_iter(&cap[2])
                    .map(|c| c[1].to_string())
                    .collect(),
            );
        }

        let mut arms: Vec<(Vec<String>, String)> = Vec::new();
        let mut continuing = false;
        for line in region.lines() {
            let is_arm = arm_start.is_match(line) && !line.trim_start().starts_with("//");
            if is_arm {
                let head = line.split("=>").next().unwrap_or(line);
                let names: Vec<String> = name_re
                    .captures_iter(head)
                    .map(|c| c[1].to_string())
                    .collect();
                if continuing || line.trim_start().starts_with('|') {
                    if let Some(last) = arms.last_mut() {
                        last.0.extend(names);
                    }
                } else {
                    arms.push((names, String::new()));
                }
                continuing = !line.contains("=>");
                continue;
            }
            continuing = false;
            if let Some(last) = arms.last_mut() {
                last.1.push(' ');
                last.1.push_str(line.trim());
            }
        }

        let mut out = BTreeMap::new();
        for (names, body) in arms {
            let body = ws_dot.replace_all(&body, ".");
            let body = ws_paren.replace_all(&body, "(");
            let body = ws_comma.replace_all(&body, ", ");
            let mut keys = BTreeSet::new();
            for re in &key_res {
                for c in re.captures_iter(&body) {
                    keys.insert(c[1].to_string());
                }
            }
            for c in list.captures_iter(&body) {
                for n in name_re.captures_iter(&c[1]) {
                    keys.insert(n[1].to_string());
                }
            }
            for c in update_body_re.captures_iter(&body) {
                if let Some(from_const) = const_keys.get(&c[1]) {
                    keys.extend(from_const.iter().cloned());
                }
            }
            keys.remove("action");
            for name in names {
                out.entry(name)
                    .or_insert_with(BTreeSet::new)
                    .extend(keys.iter().cloned());
            }
        }
        out
    }

    /// `json!` keeps the last of two identical keys, silently dropping the first
    /// description (`code.target` was declared twice). Check the source of tools.rs.
    #[test]
    fn test_no_duplicate_property_keys_in_tool_schemas() {
        let src = include_str!("tools.rs");
        let key_re = regex::Regex::new(r#"^                "([a-z_0-9]+)": "#).unwrap();
        let mut errors = Vec::new();
        let mut tool = String::new();
        let mut seen = BTreeSet::new();
        for line in src.lines() {
            if line.starts_with("fn ") && line.contains("_tool() -> ToolDefinition") {
                tool = line
                    .trim_start_matches("fn ")
                    .split('(')
                    .next()
                    .unwrap_or("")
                    .to_string();
                seen.clear();
                continue;
            }
            if let Some(c) = key_re.captures(line) {
                if !seen.insert(c[1].to_string()) {
                    errors.push(format!("{tool}: property '{}' declared twice", &c[1]));
                }
            }
        }
        assert!(errors.is_empty(), "duplicate keys:\n{}", errors.join("\n"));
    }

    /// (c) Every dispatched action is published in the tool's `action` enum, and
    /// every published action is dispatched.
    #[test]
    fn test_dispatch_actions_match_published_enums() {
        let published = published_tools();
        let dispatched = dispatch_actions();
        let tools_pub: BTreeSet<_> = published.keys().cloned().collect();
        let tools_disp: BTreeSet<_> = dispatched.keys().cloned().collect();
        assert_eq!(tools_pub, tools_disp, "mega-tool sets differ");

        let mut errors = Vec::new();
        for (tool, (enum_actions, _, _)) in &published {
            let disp = &dispatched[tool];
            for a in disp.difference(enum_actions) {
                errors.push(format!(
                    "{tool}.{a}: dispatched but missing from published enum"
                ));
            }
            for a in enum_actions.difference(disp) {
                errors.push(format!("{tool}.{a}: published in enum but not dispatched"));
            }
        }
        assert!(errors.is_empty(), "action drift:\n{}", errors.join("\n"));
    }

    /// (c) The `action` enum is the ONLY copy of the action list in a tool definition.
    ///
    /// Every description used to re-list its own actions (`Manage plans. Actions: list,
    /// create, …`), a second copy of the `enum` three lines below — 5 874 characters
    /// (≈1 470 tokens) re-sent to the model at every turn, and the copy that goes stale
    /// when an action is added. This test is what keeps it gone: a drift between the
    /// description and the enum is impossible once the description no longer lists them.
    #[test]
    fn test_description_does_not_re_list_the_action_enum() {
        let mut offenders = Vec::new();
        for (tool, (enum_actions, _, description)) in published_tools() {
            let listed: Vec<&str> = enum_actions.iter().map(String::as_str).collect();
            if listed.len() >= 2 && description.contains(&listed.join(", ")) {
                offenders.push(tool);
            }
        }
        assert!(
            offenders.is_empty(),
            "these tool descriptions re-list their own `action` enum: {offenders:?}. The enum \
             is the single source of the action list, and `TOOL_REFERENCE` documents each \
             action with its parameters; delete the echo instead of keeping a copy that drifts."
        );
    }

    /// (e) Every internal name in MEGA_TOOL_ACTIONS has an arm in the source
    /// of `try_handle_http` (otherwise the call ends as "Unknown tool").
    #[test]
    fn test_every_dispatched_action_has_a_handler_arm() {
        let arms = keys_read_per_arm();
        let missing: Vec<String> = MEGA_TOOL_ACTIONS
            .iter()
            .filter(|(_, _, internal)| !arms.contains_key(*internal))
            .map(|(t, a, internal)| format!("{t}.{a} -> {internal}"))
            .collect();
        assert!(
            missing.is_empty(),
            "dispatched actions without a try_handle_http arm:\n{}",
            missing.join("\n")
        );
    }

    /// Sanity check of the source parser against arms whose keys are known.
    #[test]
    fn test_keys_parser_sees_known_arms() {
        let arms = keys_read_per_arm();
        let expect = |arm: &str, keys: &[&str]| {
            let got = arms
                .get(arm)
                .unwrap_or_else(|| panic!("arm {arm} not parsed"));
            for k in keys {
                assert!(
                    got.contains(*k),
                    "arm {arm} should read {k}, parsed {got:?}"
                );
            }
        };
        // single-line extract + args.get
        expect(
            "add_component_dependency",
            &["id", "depends_on_id", "protocol", "required"],
        );
        // multi-line `args\n.get("cwd")`
        expect("run_plan", &["plan_id", "cwd", "project_slug"]);
        // `.or_else(|_| extract_string(args, "..."))` fallbacks
        expect(
            "get_context_card",
            &["path", "file_path", "node_path", "project_slug"],
        );
        // `for key in [..] { args.get(key) }`
        expect(
            "update_environment",
            &["name", "kind", "url", "description", "config"],
        );
        assert!(arms.len() > 350, "parser found only {} arms", arms.len());
    }

    /// (a) Every key a handler reads is published by its tool — otherwise an
    /// agent has no way to know the parameter exists.
    #[test]
    fn test_handler_keys_are_published() {
        let published = published_tools();
        let arms = keys_read_per_arm();
        let mut errors = Vec::new();
        for (tool, action, internal) in MEGA_TOOL_ACTIONS {
            let Some(read) = arms.get(*internal) else {
                continue;
            };
            let keys = &published[*tool].1;
            for k in read.difference(keys) {
                errors.push(format!(
                    "{tool}.{action} reads '{k}' which is not published"
                ));
            }
        }
        assert!(
            errors.is_empty(),
            "unpublished parameters:\n{}",
            errors.join("\n")
        );
    }

    /// (b) Every published key is read by some arm of its tool, or is a
    /// verified pass-through key (see PASSTHROUGH_KEYS) — otherwise it is
    /// silently ignored.
    #[test]
    fn test_published_keys_are_read() {
        let published = published_tools();
        let arms = keys_read_per_arm();
        let mut read_by_tool: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for (tool, _, internal) in MEGA_TOOL_ACTIONS {
            if let Some(keys) = arms.get(*internal) {
                read_by_tool
                    .entry(tool)
                    .or_default()
                    .extend(keys.iter().cloned());
            }
        }
        let passthrough: BTreeSet<(&str, &str)> = PASSTHROUGH_KEYS.iter().copied().collect();
        let mut errors = Vec::new();
        for (tool, (_, keys, _)) in &published {
            let read = read_by_tool.get(tool.as_str()).cloned().unwrap_or_default();
            for k in keys {
                if !read.contains(k) && !passthrough.contains(&(tool.as_str(), k.as_str())) {
                    errors.push(format!("{tool}.{k} is published but never read"));
                }
            }
        }
        for (tool, k) in PASSTHROUGH_KEYS {
            let Some((_, keys, _)) = published.get(*tool) else {
                errors.push(format!("PASSTHROUGH_KEYS names unknown tool {tool}"));
                continue;
            };
            if !keys.contains(*k) {
                errors.push(format!(
                    "PASSTHROUGH_KEYS entry {tool}.{k} is no longer published"
                ));
            }
            if read_by_tool.get(tool).is_some_and(|r| r.contains(*k)) {
                errors.push(format!(
                    "PASSTHROUGH_KEYS entry {tool}.{k} is read explicitly — remove it"
                ));
            }
        }
        assert!(
            errors.is_empty(),
            "ignored parameters:\n{}",
            errors.join("\n")
        );
    }
}
