# MCP Mega-Tools Reference

Complete documentation for the **22 mega-tools** exposed by Project Orchestrator.

---

## How Mega-Tools Work

Each mega-tool uses an **`action` parameter** to select the operation. This consolidates all functionality into a clean, organized interface.

**Example call:**
```json
{
  "tool": "project",
  "arguments": {
    "action": "sync",
    "slug": "my-project"
  }
}
```

What comes through the tools is a model's, whoever's token it carries: a note that it writes is confirmed by nobody
(`author_kind: agent`), and a task that it ends says nothing of what the delivery is worth.

---

## Quick Reference

| Mega-Tool | Actions | Description |
|-----------|---------|-------------|
| [`project`](#project) | 8 | Project CRUD, sync, roadmap |
| [`plan`](#plan) | 10 | Plan lifecycle, dependency graph, critical path |
| [`task`](#task) | 13 | Task CRUD, dependencies, blockers, context |
| [`step`](#step) | 6 | Step CRUD, progress tracking |
| [`decision`](#decision) | 12 | Decisions, semantic search, affects tracking |
| [`constraint`](#constraint) | 5 | Plan constraints |
| [`release`](#release) | 8 | Release management |
| [`environment`](#environment) | 9 | Environments and deployments |
| [`milestone`](#milestone) | 9 | Milestones with progress |
| [`commit`](#commit) | 7 | Git commit tracking, file history |
| [`note`](#note) | 20 | Knowledge notes, semantic search, propagation |
| [`workspace`](#workspace) | 10 | Multi-project workspaces |
| [`workspace_milestone`](#workspace_milestone) | 10 | Cross-project milestones |
| [`resource`](#resource) | 6 | Shared API contracts, schemas |
| [`component`](#component) | 8 | Service topology and dependencies |
| [`chat`](#chat) | 7 | Chat sessions, messages, delegation |
| [`feature_graph`](#feature_graph) | 9 | Feature graphs, auto-build, statistics |
| [`code`](#code) | 54 | Code search, analysis, health, processes, bridge, topology firewall |
| [`admin`](#admin) | 25 | Sync, watch, Knowledge Fabric, maintenance, skills |
| [`skill`](#skill) | 12 | Neural skills detection, activation |
| [`analysis_profile`](#analysis_profile) | 4 | Edge/fusion weight presets for analysis |
| [`protocol`](#protocol) | 20 | Protocol FSM: compose, simulate, run, route, transitions |
| [`reasoning`](#reasoning) | 2 | Reasoning trees from knowledge graph |

---

## project

Manage projects (codebases tracked by the orchestrator).

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List all projects | `search`, `limit`, `offset`, `sort_by`, `sort_order` |
| `create` | Register a new project | `name`, `root_path` (optional), `profile` (`software`/`work`), `description` |
| `get` | Get project by slug | `slug` |
| `update` | Update project details | `slug`, `name`, `description`, `root_path`, `profile` |
| `delete` | Delete project and all data | `slug` |
| `sync` | Parse and index codebase | `slug` |
| `get_roadmap` | Aggregated roadmap view | `slug` |
| `list_plans` | List plans for a project | `slug` |

---

## plan

Manage development plans with tasks and constraints.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List plans with filters | `project_id`, `search`, `status`, `priority_min`, `priority_max`, `limit`, `offset` |
| `create` | Create a new plan | `title`, `description`, `priority`, `project_id` |
| `get` | Get plan with tasks and constraints | `plan_id` |
| `update_status` | Update plan status | `plan_id`, `status` (draft/approved/in_progress/completed/cancelled) |
| `delete` | Delete plan, tasks, steps, constraints (its tasks' decisions are detached, kept) | `plan_id` |
| `link_to_project` | Associate plan with project | `plan_id`, `project_id` |
| `unlink_from_project` | Dissociate from project | `plan_id`, `project_id` |
| `get_dependency_graph` | Task dependency DAG | `plan_id` |
| `get_critical_path` | Longest dependency chain | `plan_id` |
| `list_plans` | List all plans | (same as `list`) |

---

## task

Manage tasks within plans.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List tasks with filters | `plan_id`, `search`, `status`, `tags`, `assigned_to`, `limit`, `offset` |
| `create` | Create a task | `plan_id`, `title`, `description`, `priority`, `tags`, `acceptance_criteria`, `affected_files` |
| `get` | Get task details | `task_id` |
| `update` | Update task fields. A published parameter this update does not write is refused (`unsupported_fields`), not dropped. A key the tool does not publish is ignored. An update that writes nothing is refused (`empty_update`). A malformed list (`acceptance_criteria`, `affected_files`) is not written and is named in `rejected_fields` of the answer. `acceptance_criteria: []` and `affected_files: []` clear the lists. `updated` is `false` when only a refused list was given | `task_id`, `status`, `title`, `description`, `assigned_to`, `priority`, `tags`, `acceptance_criteria`, `affected_files` |
| `delete` | Delete task with its steps. Its decisions survive: detached, they keep their AFFECTS and belong to no task (the answer lists them in `detached_decision_ids`; `deleted_decision_ids` stays empty) | `task_id` |
| `get_next` | Next unblocked task (highest priority) | `plan_id` |
| `add_dependencies` | Add task dependencies | `task_id`, `dependency_ids` |
| `remove_dependency` | Remove a dependency | `task_id`, `dependency_id` |
| `get_blockers` | Tasks blocking this one | `task_id` |
| `get_blocked_by` | Tasks blocked by this one | `task_id` |
| `get_context` | All that is known of a task: its steps, its constraints, its decisions, its notes, and of each file that it names its symbols, what depends on it, its notes and its decisions | `plan_id`, `task_id` |
| `get_prompt` | The same in words, for an agent that works by itself | `plan_id`, `task_id` |
| `build_prompt` | The same section by section, with sections of yours | `plan_id`, `task_id`, `custom_sections` |
| `enrich` | Keeps the prompt that a run would send now on the task, to be looked at before the run | `task_id`, `plan_id` |

---

## step

Manage steps (sub-tasks) within tasks.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List steps for a task | `task_id` |
| `create` | Add step to task | `task_id`, `description`, `verification` |
| `update` | Update a step. An unknown `step_id` is an error (404). A published parameter it does not write (`task_id`) is refused (`unsupported_fields`). An update that writes nothing is refused (`empty_update`); a key the tool does not publish is ignored | `step_id`, `status` (pending/in_progress/completed/skipped), `description`, `verification` |
| `get` | Get step by ID | `step_id` |
| `delete` | Delete step | `step_id` |
| `get_progress` | Step completion progress | `task_id` |

---

## decision

Manage architectural decisions with semantic search and impact tracking.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `add` | Record a decision | `task_id`, `description`, `rationale`, `alternatives`, `chosen_option` |
| `get` | Get decision by ID | `decision_id` |
| `update` | Update decision | `decision_id`, `description`, `chosen_option`, `status` |
| `delete` | Delete decision | `decision_id` |
| `search` | BM25 keyword search | `query` |
| `search_semantic` | Vector similarity search | `query`, `project_id` |
| `add_affects` | Link decision to impacted entity | `decision_id`, `entity_type`, `entity_id`, `impact_description` |
| `remove_affects` | Remove impact link | `decision_id`, `entity_type`, `entity_id` |
| `list_affects` | List impacted entities | `decision_id` |
| `get_affecting` | Decisions affecting an entity | `entity_type`, `entity_id` |
| `supersede` | Mark `decision_id` (the old decision) as superseded by `superseded_by_id` (the new one) | `decision_id`, `superseded_by_id` |
| `get_timeline` | Decision timeline | `task_id`, `from`, `to` |

---

## constraint

Manage plan constraints.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List constraints for a plan | `plan_id` |
| `add` | Add constraint | `plan_id`, `constraint_type` (performance/security/style/compatibility/other), `description`, `severity` (must/should/nice_to_have) |
| `get` | Get constraint by ID | `constraint_id` |
| `update` | Update constraint | `constraint_id`, `description`, `constraint_type`, `enforced_by` |
| `delete` | Delete constraint | `constraint_id` |

---

## environment

Manage project environments and their deployments.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List project environments | `project_id` |
| `create` | Create environment | `project_id`, `name`, `kind` (dev/staging/production/other), `url`, `description`, `config` |
| `get` | Get environment | `environment_id` |
| `update` | Update environment | `environment_id`, `name`, `kind`, `url`, `description`, `config` |
| `delete` | Delete environment and its deployments | `environment_id` |
| `deploy` | Record a deployment | `environment_id`, `version`, `commit_sha`, `status`, `notes`, `created_by` |
| `update_deployment` | Update a deployment | `deployment_id`, `status`, `notes`, `finished_at` |
| `list_deployments` | Deployments of an environment | `environment_id`, `limit`, `offset` |
| `get_matrix` | Environments x latest deployment | `project_id` |

---

## release

Manage releases with tasks and commits.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List project releases | `project_id` |
| `create` | Create release | `project_id`, `version`, `title`, `description`, `target_date` |
| `get` | Get release with tasks/commits | `release_id` |
| `update` | Update release | `release_id`, `status` (planned/in_progress/released/cancelled), `title`, `description`, `target_date` |
| `delete` | Delete release | `release_id` |
| `add_task` | Add task to release | `release_id`, `task_id` |
| `remove_task` | Remove task from release | `release_id`, `task_id` |
| `add_commit` | Add commit to release | `release_id`, `commit_sha` |
| `remove_commit` | Remove commit from release | `release_id`, `commit_sha` |

---

## milestone

Manage project milestones.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List project milestones | `project_id` |
| `create` | Create milestone | `project_id`, `title`, `description`, `target_date` |
| `get` | Get milestone with tasks | `milestone_id`, `include_tasks` |
| `update` | Update milestone | `milestone_id`, `title`, `status`, `target_date` |
| `delete` | Delete milestone | `milestone_id` |
| `get_progress` | Completion percentage | `milestone_id` |
| `add_task` | Add task to milestone | `milestone_id`, `task_id` |
| `remove_task` | Remove task from milestone | `milestone_id`, `task_id` |
| `link_plan` | Link plan to milestone | `milestone_id`, `plan_id` |
| `unlink_plan` | Unlink plan from milestone | `milestone_id`, `plan_id` |

---

## commit

Track git commits and link to tasks/plans.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `create` | Register a commit | `sha`, `message`, `author`, `files_changed`, `project_id` |
| `link_to_task` | Link commit → task | `task_id`, `commit_sha` |
| `link_to_plan` | Link commit → plan | `plan_id`, `commit_sha` |
| `unlink_from_task` | Unlink commit from task | `task_id`, `commit_sha` |
| `unlink_from_plan` | Unlink commit from plan | `plan_id`, `commit_sha` |
| `get_task_commits` | Commits for a task | `task_id` |
| `get_plan_commits` | Commits for a plan | `plan_id` |
| `get_commit_files` | Files changed in commit | `sha` |
| `get_file_history` | Commit history for a file | `file_path`, `limit` |

---

## note

Manage knowledge notes with semantic search and graph propagation.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List notes with filters | `project_id`, `status`, `note_type`, `importance`, `limit`, `offset` |
| `create` | Create a note | `project_id`, `note_type`, `content`, `importance`, `tags` |
| `get` | Get note by ID | `note_id` |
| `update` | Update note | `note_id`, `content`, `importance`, `status`, `tags` |
| `delete` | Delete note | `note_id` |
| `search` | BM25 keyword search | `query` |
| `search_semantic` | Vector similarity search | `query`, `project_id` |
| `confirm` | Confirm note validity (reset staleness) | `note_id` |
| `invalidate` | Mark note as obsolete | `note_id` |
| `supersede` | Replace with new note | `note_id`, `superseded_by_id` |
| `link_to_entity` | Link note to entity | `note_id`, `entity_type`, `entity_id` |
| `unlink_from_entity` | Remove link | `note_id`, `entity_type`, `entity_id` |
| `get_context` | Contextual notes for entity | `entity_type`, `entity_id` |
| `get_needing_review` | Stale/needs_review notes | — |
| `list_project` | Notes for a project | `slug` |
| `get_propagated` | Notes propagated via graph | `slug`, `file_path` |
| `get_entity` | Notes directly on entity | `entity_type`, `entity_id` |
| `get_context_knowledge` | Context knowledge | `entity_type`, `entity_id` |
| `get_propagated_knowledge` | Propagated knowledge | `entity_type`, `entity_id` |

**Note Types:** `guideline`, `gotcha`, `pattern`, `context`, `tip`, `observation`, `assertion`, `rfc`

**Note Status:** `active`, `needs_review`, `stale`, `obsolete`, `archived`

**Importance Levels:** `critical`, `high`, `medium`, `low`

---

## workspace

Manage multi-project workspaces.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List workspaces | `limit`, `offset` |
| `create` | Create workspace | `name`, `description` |
| `get` | Get workspace by slug | `slug` |
| `update` | Update workspace | `slug`, `name`, `description` |
| `delete` | Delete workspace | `slug` |
| `get_overview` | Overview with projects, milestones, resources | `slug` |
| `list_projects` | Projects in workspace | `slug` |
| `add_project` | Add project to workspace | `slug`, `project_id`, `role` |
| `remove_project` | Remove project | `slug`, `project_id` |
| `get_topology` | Component topology graph | `slug` |

---

## workspace_milestone

Manage cross-project milestones.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list_all` | All workspace milestones | `workspace_id` |
| `list` | Milestones for a workspace | `slug`, `status` |
| `create` | Create workspace milestone | `slug`, `title`, `description`, `target_date` |
| `get` | Get milestone details | `milestone_id` |
| `update` | Update milestone | `milestone_id`, `title`, `status`, `target_date` |
| `delete` | Delete milestone | `milestone_id` |
| `add_task` | Add task from any project | `milestone_id`, `task_id` |
| `remove_task` | Remove task from milestone | `milestone_id`, `task_id` |
| `link_plan` | Link plan to milestone | `milestone_id`, `plan_id` |
| `unlink_plan` | Unlink plan | `milestone_id`, `plan_id` |
| `get_progress` | Completion percentage | `milestone_id` |

---

## resource

Manage shared resources (API contracts, schemas).

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List workspace resources | `slug` |
| `create` | Create resource | `slug`, `name`, `resource_type`, `description`, `file_path`, `url`, `version` |
| `get` | Get resource details | `id` |
| `update` | Update resource | `id`, `name`, `description`, `file_path`, `url`, `version` |
| `delete` | Delete resource | `id` |
| `link_to_project` | Link resource to project: it implements it, or uses it | `id`, `project_id`, `relation` |
| `unlink_from_project` | Unlink resource from project | `id`, `project_id`, `relation` |

**Resource Types:** `api_contract`, `schema`, `config`, `documentation`, `other`

---

## component

Manage workspace components and service topology.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List workspace components | `slug` |
| `create` | Create component | `slug`, `name`, `component_type`, `description`, `runtime`, `tags` |
| `get` | Get component details | `id` |
| `update` | Update component | `id`, `name`, `description`, `runtime`, `tags` |
| `delete` | Delete component | `id` |
| `add_dependency` | Add component dependency | `from_id`, `to_id`, `dependency_type` |
| `remove_dependency` | Remove dependency | `from_id`, `to_id` |
| `map_to_project` | Say which project holds its code: one at most, the former is left | `id`, `project_id` |
| `unmap_from_project` | Say that no project holds its code | `id` |

**Component Types:** `service`, `library`, `database`, `queue`, `external`

---

## chat

Manage chat sessions and messages.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list_sessions` | List chat sessions | `project_slug`, `limit`, `offset` |
| `get_session` | Get session details | `session_id` |
| `delete_session` | Delete session | `session_id` |
| `send_message` | Send message and wait for response | `message`, `cwd`, `project_slug`, `workspace_slug`, `model` |
| `list_messages` | List message history | `session_id`, `limit`, `offset` |
| `add_discussed` | Mark entities as discussed | `session_id`, `entities` |
| `look_at_scene` | A 3D scene (`iso-scene`) as a picture, before it is given: what its numbers name, and what cannot be seen from there | `scene`, `around`, `over`, `moment` |
| `get_session_entities` | Get entities discussed in session | `session_id`, `project_id` |
| `list_anchors` | Context anchors of a session, with the `version` of the set | `session_id` |
| `add_anchor` | Anchor a session on an entity (idempotent: the same target twice is one anchor) | `session_id`, `target_type`, `target_id`, `roles`, `if_match` |
| `update_anchor` | Give (`promote`) or take away (`demote`) one role | `session_id`, `anchor_id`, `operation`, `role`, `version`, `if_match` |
| `remove_anchor` | Remove an anchor (never the origin one) | `session_id`, `anchor_id`, `version`, `if_match` |
| `list_anchored_sessions` | Reverse read: the conversations anchored on one entity, paged by cursor (`limit` ≤ 100) | `target_type`, `target_id`, `state`, `limit`, `cursor` |

Anchors: who placed an anchor is taken from the caller's token, never from the
call. A person's own token places as `user`; an agent session's token, an MCP
token and the anonymous user place as `agent`, and an agent may only add a
`mention` (never `focus` nor `origin`, never remove or demote a `focus`). Only a
`user` anchor on a project or a workspace opens that project's content to the
conversation. `if_match` is the `version` of the anchor set read last: a change
of the set since then refuses the call with 409 and the current set.

---

## feature_graph

A feature graph is the part of the code that makes a feature. One that was auto-built is built again, as it was asked, each time the code of its project is read; one made by hand is left alone.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `create` | Create feature graph | `project_id`, `name`, `description` |
| `get` | Get feature graph: each entity with its signature, its file and its line | `id` |
| `list` | List feature graphs | `project_id` |
| `add_entity` | Add entity to graph: a file (its path, from the root or from the directory of the project), or a function, a struct, a trait, an enum by its name | `feature_graph_id`, `entity_id`, `entity_type`, `role` |
| `remove_entity` | Remove entity from graph | `feature_graph_id`, `entity_type`, `entity_id` |
| `auto_build` | Auto-build from code analysis | `project_id`, `name`, `description`, `entry_function`, `depth`, `include_relations`, `filter_community` |
| `delete` | Delete feature graph | `id` |
| `get_statistics` | What it holds, how it holds together, what goes in and out | `id` |
| `compare` | What two graphs share | `id_a`, `id_b` |
| `find_overlapping` | The graphs of the same project that share something with this one | `id`, `min_overlap` |

---

## code

Code exploration, search, and analytics (36 actions).

### Search & Navigation

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `search` | Semantic code search | `query`, `project_slug`, `path_prefix`, `language`, `limit` |
| `search_project` | Search within a project | `project_slug`, `query`, `path_prefix`, `language`, `limit` |
| `search_workspace` | Search across workspace | `workspace_slug`, `query`, `path_prefix`, `language`, `limit` |
| `get_file_symbols` | Functions, structs, traits, enums in file | `file_path`, `project_slug` |
| `find_references` | All usages of a symbol | `symbol`, `project_slug`, `limit` |
| `get_file_dependencies` | File imports and dependents | `file_path`, `project_slug` |
| `get_call_graph` | Function call graph, up to `depth` calls away (5 at most) | `function`, `depth`, `direction`, `project_slug` |
| `analyze_impact` | What a change to a file or to a function may touch; `multi` weighs five signals | `target`, `target_type`, `project_slug`, `profile`, `multi` |
| `get_architecture` | Codebase overview | `project_slug`, `workspace_slug` |
| `find_similar` | Find similar code snippets | `snippet`, `project_slug`, `limit` |

A relative `file_path` is from the directory of `project_slug`. Without a project, it names the one file whose path ends
with it.

### Type System & Heritage

With `project_slug`, what is of this project only.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `find_trait_implementations` | Types implementing a trait | `trait_name`, `project_slug` |
| `find_type_traits` | Traits implemented by a type | `type_name`, `project_slug` |
| `get_impl_blocks` | All impl blocks for a type | `type_name`, `project_slug` |
| `get_class_hierarchy` | Full class hierarchy (parents + children) | `type_name`, `max_depth`, `project_slug` |
| `find_subclasses` | All transitive subclasses | `class_name`, `project_slug` |
| `find_interface_implementors` | All interface implementors | `interface_name`, `project_slug` |

### Process Detection

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `get_entry_points` | Functions that nothing calls and that call others | `project_slug`, `limit` |
| `list_processes` | All detected business processes | `project_slug` |
| `get_process` | Steps of a process | `process_id` |
| `detect_processes` | Find the processes of a project again | `project_slug` |

### Analytics & Health (GDS)

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `get_communities` | Louvain community clusters | `project_slug`, `min_size` |
| `enrich_communities` | Compute the communities again, with their members and their cohesion | `project_slug` |
| `get_health` | Full health report (hotspots, gaps, risk, neural); a section that could not be computed is `null` | `project_slug`, `god_function_threshold` |
| `get_node_importance` | PageRank and betweenness of a file (by its path) or of a function (by its name), among those of its kind | `project_slug`, `node_path`, `node_type` (file/function) |
| `plan_implementation` | AI-assisted implementation planning | `project_slug`, `description`, `entry_points`, `scope` |
| `get_co_change_graph` | Files that change together | `project_slug` |
| `get_file_co_changers` | Co-changers for a specific file | `file_path` |
| `get_hotspots` | High-churn files | `project_slug`, `limit` |
| `get_knowledge_gaps` | Under-documented files | `project_slug`, `limit` |
| `get_risk_assessment` | Composite risk scores | `project_slug`, `limit` |
| `get_homeostasis` | How far what is known of a project is from its balance | `project_slug` |
| `get_structural_drift` | Files that no longer look like their community | `project_slug`, `warning_threshold`, `critical_threshold` |
| `get_learning_health` | How the feedback loop of a project does | `project_slug` |

### Shape of the Code

A file is named from the directory of `project_slug`, or by its whole path. What follows comes from the analysis of the
project (`admin(action: "sync_directory")`, then a few seconds).

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `get_context_card` | What the analysis measured of a file, together | `project_slug`, `file_path` |
| `refresh_context_cards` | Ask for the analysis that makes the cards | `project_slug` |
| `get_fingerprint` | Place of a file in the code, in 17 numbers that compare from a project to another | `project_slug`, `file_path` |
| `get_structural_profile` | How far a file is from the most central ones of its project | `project_slug`, `file_path` |
| `find_structural_twins` | Files that look the most like one: surroundings, name, size | `project_slug`, `file_path`, `top_n` |
| `find_cross_project_twins` | The same, in the other projects of a workspace | `workspace_slug`, `source_project_slug`, `file_path`, `top_n` |
| `cluster_dna` | Files by the place that they have in the project | `project_slug`, `n_clusters` |
| `find_isomorphic` | Files that have the same surroundings | `project_slug`, `min_group_size` |
| `suggest_structural_templates` | Shapes that a project repeats | `project_slug`, `min_occurrences` |
| `predict_missing_links` | Links that a project lacks the most plausibly | `project_slug`, `top_n`, `min_plausibility` |
| `check_link_plausibility` | How plausible a link between two files is | `project_slug`, `source`, `target` |
| `find_bridges` | Imports that alone hold two parts of the code together | `project_slug` |
| `stress_test_node` | What losing a file leaves alone | `project_slug`, `target_id` |
| `stress_test_edge` | Whether two parts hold together by one import | `project_slug`, `from_id`, `to_id` |
| `stress_test_cascade` | What a file takes with it: the files that nothing else imports, and so on | `project_slug`, `target_id`, `max_iterations` |

### Bridge Subgraph & Topology Firewall

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `get_bridge` | Bridge subgraph between two nodes (bottlenecks, bridge score) | `project_slug`, `source`, `target`, `max_hops`, `top_bottlenecks` |
| `check_topology` | Check all topology rule violations | `project_slug` |
| `list_topology_rules` | List topology rules | `project_slug` |
| `create_topology_rule` | Create topology rule | `project_slug`, `rule_type` (must_not_import/must_not_call/max_distance/max_fan_out/no_circular), `source_pattern`, `description`, `target_pattern`, `threshold`, `severity` (error/warning) |
| `delete_topology_rule` | Delete topology rule | `rule_id` |
| `check_file_topology` | Check if new imports would violate rules | `project_slug`, `file_path`, `new_imports` (array) |

---

## admin

Administrative operations: sync, watch, Knowledge Fabric, maintenance.

### Sync & Watch

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `sync_directory` | Manual directory sync | `path`, `project_id` (`path` is then its directory, or one inside it) |
| `start_watch` | Start file watcher | `project_id`, or `path` for code of no project |
| `stop_watch` | Stop file watcher | — |
| `watch_status` | Get watcher status | — |

### Meilisearch Maintenance

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `meilisearch_stats` | Code index statistics | — |
| `delete_meilisearch_orphans` | Clean orphan documents | — |

### Data Cleanup

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `cleanup_cross_project_calls` | Remove cross-project CALLS | — |
| `cleanup_builtin_calls` | Remove builtin function calls | — |
| `migrate_calls_confidence` | Migrate confidence scores | — |
| `cleanup_sync_data` | Clean stale sync data | — |

### Knowledge Fabric

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `bootstrap_knowledge_fabric` | Initialize all fabric relations | `project_id` |
| `update_fabric_scores` | Recalculate GDS multi-layer scores | `project_id` |
| `update_staleness_scores` | Recalculate note staleness | `project_id` |
| `update_energy_scores` | Recalculate neural energy | `project_id` |
| `backfill_touches` | Backfill TOUCHES from git history | `project_id` |
| `backfill_discussed` | Backfill DISCUSSED relations | — |
| `backfill_synapses` | Backfill SYNAPSE relations | — |
| `backfill_decision_embeddings` | Generate decision embeddings | — |

### Neural Maintenance

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `search_neurons` | Search neural notes | `query`, `min_strength`, `limit` |
| `reinforce_neurons` | Co-activate notes (boost synapses) | `note_ids`, `energy_boost`, `synapse_boost` |
| `decay_synapses` | Decay weak synapses | `decay_amount`, `prune_threshold` |
| `detect_skills` | Auto-detect neural skills | `project_id` |
| `install_hooks` | Install git hooks for auto-tracking | `project_id`, `cwd`, `port` |

---

## skill

Manage neural skills (emergent knowledge clusters).

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List skills | `project_id`, `limit`, `offset` |
| `create` | Create skill | `project_id`, `name`, `description`, `tags`, `trigger_patterns`, `context_template` |
| `get` | Get skill details | `skill_id` |
| `update` | Update skill | `skill_id`, `name`, `description`, `status`, `energy`, `cohesion`, `tags` |
| `delete` | Delete skill | `skill_id` |
| `get_members` | Get skill members (notes/decisions) | `skill_id` |
| `add_member` | Add member to skill | `skill_id`, `entity_id`, `entity_type` |
| `remove_member` | Remove member | `skill_id`, `entity_id`, `entity_type` |
| `activate` | Activate skill with query | `skill_id`, `query` |
| `export` | Export skill package | `skill_id`, `source_project_name` |
| `import` | Import skill package | `project_id`, `package`, `conflict_strategy` |
| `get_health` | Skill health metrics | `skill_id` |

**Skill Status:** `emerging`, `active`, `dormant`, `archived`, `imported`

**Trigger Pattern Types:** `regex`, `file_glob`, `semantic`

---

## analysis_profile

Manage analysis profiles (edge/fusion weight presets for GDS analytics).

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List analysis profiles | `project_id` |
| `create` | Create analysis profile | `name`, `project_slug`, `description`, `edge_weights` (object), `fusion_weights` (object) |
| `get` | Get analysis profile by ID | `id` |
| `delete` | Delete analysis profile | `id` |

**Edge Weights:** `{"IMPORTS": 0.7, "CALLS": 0.5, "CO_CHANGED": 0.3, ...}` — relative weight of each edge type in GDS computations.

**Fusion Weights:** `{"structural": 0.3, "temporal": 0.4, "semantic": 0.3}` — how to blend structural, temporal, and semantic signals.

---

## protocol

Manage Protocol FSMs (Pattern Federation) for repeatable workflows.

### Protocol CRUD

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `list` | List protocols for project | `project_id`, `category`, `limit`, `offset` |
| `create` | Create protocol | `project_id`, `name`, `description`, `category` (system/business), `relevance_vector` |
| `get` | Get protocol with states & transitions | `protocol_id` |
| `update` | Update protocol | `protocol_id`, `name`, `description`, `relevance_vector` |
| `delete` | Delete protocol and all states/transitions | `protocol_id` |

### States & Transitions

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `add_state` | Add state to protocol | `protocol_id`, `name`, `state_type` (start/intermediate/terminal), `description`, `action` |
| `delete_state` | Delete a state | `protocol_id`, `state_id` |
| `list_states` | List states | `protocol_id` |
| `add_transition` | Add transition | `protocol_id`, `from_state`, `to_state`, `trigger`, `guard` |
| `delete_transition` | Delete transition | `protocol_id`, `transition_id` |
| `list_transitions` | List transitions | `protocol_id` |

### Runtime

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `start_run` | Start a protocol run | `protocol_id`, `plan_id`, `task_id` |
| `transition` | Fire a transition on a running protocol | `run_id`, `trigger` |
| `get_run` | Get run with current state and history | `run_id` |
| `list_runs` | List runs for a protocol | `protocol_id`, `status` |
| `cancel_run` | Cancel a running protocol | `run_id` |
| `fail_run` | Mark run as failed | `run_id`, `error` |
| `report_progress` | Report progress during long state | `run_id`, `state_name`, `sub_action`, `processed`, `total` |

### Composition & Routing

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `compose` | One-shot creation (skill + protocol + states + transitions) | `project_id`, `name`, `states`, `transitions`, `notes`, `relevance_vector` |
| `simulate` | Dry-run activation (affinity score) | `protocol_id`, `context`, `plan_id` |
| `route` | Rank protocols by context affinity | `project_id`, `plan_id`, `phase`, `domain` |

**Protocol Categories:** `system`, `business`

**State Types:** `start`, `intermediate`, `terminal`, `generator`

**Run Statuses:** `running`, `completed`, `failed`, `cancelled`

---

## reasoning

Build reasoning trees from the knowledge graph.

| Action | Description | Key Parameters |
|--------|-------------|----------------|
| `reason` | Build a reasoning tree from a natural language query | `request`, `project_id`, `depth`, `include_actions`, `max_nodes` |
| `reason_feedback` | Provide feedback to reinforce useful paths | `tree_id`, `followed_nodes`, `outcome` (success/partial/failure) |
