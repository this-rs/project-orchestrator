//! Neo4j Plan operations
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::{pascal_to_snake_case, Neo4jClient, WhereBuilder};
use super::models::*;
use crate::plan::models::UpdatePlanRequest;
use anyhow::{bail, Result};
use neo4rs::query;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use uuid::Uuid;

// ============================================================================
// Task enrichment counts (for dependency graph view)
// ============================================================================

/// Counts of related entities for a task node (steps, notes, decisions)
#[derive(Debug, Clone, Default)]
pub struct TaskEnrichmentCounts {
    pub step_count: usize,
    pub completed_step_count: usize,
    pub note_count: usize,
    pub decision_count: usize,
}

/// Individual step info for dependency graph visualization
#[derive(Debug, Clone, Serialize)]
pub struct StepSummary {
    pub id: String,
    pub order: u32,
    pub description: String,
    pub status: String,
    pub verification: Option<String>,
}

/// Chat session summary linked to a task (via SPAWNED_BY{task_id})
///
/// Deliberately carries no "is it running" flag. It used to, read from
/// `cs.is_streaming` — a property **nothing in this codebase ever writes**,
/// so it was `false` for every session that has ever existed and the plan
/// graph's `active_session_count` was permanently zero. Liveness lives in
/// the running `ChatManager`; the handler stamps it from there.
#[derive(Debug, Clone, Serialize)]
pub struct TaskSessionSummary {
    pub session_id: String,
    pub title: Option<String>,
    pub child_count: usize,
}

/// File discussed in chat sessions linked to a task (via DISCUSSED relation)
#[derive(Debug, Clone, Serialize)]
pub struct TaskDiscussedFile {
    pub file_path: String,
    pub mention_count: i64,
}

/// Full enrichment data for a task node (counts + step details + sessions + discussed files)
#[derive(Debug, Clone, Default)]
pub struct TaskEnrichmentData {
    pub counts: TaskEnrichmentCounts,
    pub steps: Vec<StepSummary>,
    pub sessions: Vec<TaskSessionSummary>,
    pub discussed_files: Vec<TaskDiscussedFile>,
}

/// Compute file conflicts from a list of (id, affected_files) pairs.
/// Checks all pairs for shared affected_files. Used by both DAG and Wave views.
pub fn compute_file_conflicts(items: &[(Uuid, &[String])]) -> Vec<FileConflict> {
    let mut conflicts = Vec::new();
    for i in 0..items.len() {
        let files_a: HashSet<&str> = items[i].1.iter().map(|s| s.as_str()).collect();
        if files_a.is_empty() {
            continue;
        }
        for j in (i + 1)..items.len() {
            let shared: Vec<String> = items[j]
                .1
                .iter()
                .filter(|f| files_a.contains(f.as_str()))
                .cloned()
                .collect();
            if !shared.is_empty() {
                conflicts.push(FileConflict {
                    task_a: items[i].0,
                    task_b: items[j].0,
                    shared_files: shared,
                });
            }
        }
    }
    conflicts
}

// ============================================================================
// Wave computation types
// ============================================================================

/// A single wave containing tasks that can be executed in parallel
#[derive(Debug, Serialize, Clone)]
pub struct Wave {
    /// Wave number (1-indexed)
    pub wave_number: usize,
    /// Tasks in this wave
    pub tasks: Vec<WaveTask>,
    /// Number of tasks in this wave
    pub task_count: usize,
    /// Whether this wave was split due to file conflicts
    pub split_from_conflicts: bool,
}

/// A task within a wave
#[derive(Debug, Serialize, Clone)]
pub struct WaveTask {
    pub id: Uuid,
    pub title: Option<String>,
    /// Serialized through serde (`snake_case`, e.g. `in_progress`) like every
    /// other task status in the API — never through `Debug` (`InProgress`).
    pub status: TaskStatus,
    pub priority: Option<i32>,
    pub affected_files: Vec<String>,
    pub depends_on: Vec<Uuid>,
}

/// A conflict between two tasks sharing affected_files
#[derive(Debug, Serialize, Clone)]
pub struct FileConflict {
    pub task_a: Uuid,
    pub task_b: Uuid,
    pub shared_files: Vec<String>,
}

/// Summary statistics for wave computation
#[derive(Debug, Serialize)]
pub struct WaveSummary {
    pub total_tasks: usize,
    pub total_waves: usize,
    pub max_parallel: usize,
    pub critical_path_length: usize,
    pub dependency_edges: usize,
    pub conflicts_detected: usize,
}

/// Complete wave computation result
#[derive(Debug, Serialize)]
pub struct WaveComputationResult {
    pub waves: Vec<Wave>,
    pub summary: WaveSummary,
    pub conflicts: Vec<FileConflict>,
    pub edges: Vec<(Uuid, Uuid)>,
}

/// Normalise the client-supplied plan status filter to the stored PascalCase
/// values. Unknown values are kept as-is (they simply match nothing) and are
/// always bound as a Cypher parameter. `None` means "no status filter".
pub(crate) fn plan_status_values(statuses: Option<&[String]>) -> Option<Vec<String>> {
    let statuses = statuses?;
    if statuses.is_empty() {
        return None;
    }
    Some(
        statuses
            .iter()
            .map(|s| match s.to_lowercase().as_str() {
                "draft" => "Draft".to_string(),
                "approved" => "Approved".to_string(),
                "in_progress" => "InProgress".to_string(),
                "completed" => "Completed".to_string(),
                "cancelled" => "Cancelled".to_string(),
                _ => s.clone(),
            })
            .collect(),
    )
}

/// AND-clause for the plan status filter: only the `$statuses` placeholder,
/// whatever the values are (they are bound by the caller).
pub(crate) fn plan_status_clause(values: Option<&[String]>) -> String {
    match values {
        Some(_) => "AND p.status IN $statuses".to_string(),
        None => String::new(),
    }
}

/// The wave computation itself, on a plan's dependency graph as
/// `get_plan_dependency_graph` returns it (`edges` are `(from, to)` where `from`
/// DEPENDS_ON `to`). Shared by every backend that ports `compute_waves`, so the
/// waves, their order, the conflict split and the summary are computed by ONE
/// algorithm (Kahn's, with level grouping).
///
/// Returns an error if the dependency graph contains cycles.
pub fn compute_waves_from_graph(
    tasks: &[TaskNode],
    edges: Vec<(Uuid, Uuid)>,
) -> Result<WaveComputationResult> {
    if tasks.is_empty() {
        return Ok(WaveComputationResult {
            waves: vec![],
            summary: WaveSummary {
                total_tasks: 0,
                total_waves: 0,
                max_parallel: 0,
                critical_path_length: 0,
                dependency_edges: 0,
                conflicts_detected: 0,
            },
            conflicts: vec![],
            edges: vec![],
        });
    }

    // 2. Build adjacency list + in-degree map
    // edges are (from, to) where `from` DEPENDS_ON `to`
    // meaning `to` must complete before `from` can start
    let task_map: HashMap<Uuid, &TaskNode> = tasks.iter().map(|t| (t.id, t)).collect();

    // Dependencies: task -> set of tasks it depends on
    let mut deps_of: HashMap<Uuid, HashSet<Uuid>> = HashMap::new();
    // Reverse: task -> set of tasks that depend on it
    let mut dependents_of: HashMap<Uuid, HashSet<Uuid>> = HashMap::new();
    // In-degree: number of unresolved dependencies
    let mut in_degree: HashMap<Uuid, usize> = HashMap::new();

    // Initialize all tasks with zero in-degree
    for task in tasks {
        in_degree.insert(task.id, 0);
        deps_of.insert(task.id, HashSet::new());
        dependents_of.insert(task.id, HashSet::new());
    }

    // Build edges
    for &(from, to) in &edges {
        // `from` depends on `to`
        if task_map.contains_key(&from) && task_map.contains_key(&to) {
            deps_of.entry(from).or_default().insert(to);
            dependents_of.entry(to).or_default().insert(from);
            *in_degree.entry(from).or_default() += 1;
        }
    }

    // 3. Kahn's algorithm with level grouping
    // Start with all tasks that have zero in-degree (no dependencies)
    let mut queue: VecDeque<Uuid> = in_degree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(&id, _)| id)
        .collect();

    // Sort initial queue deterministically: by priority desc, then title asc
    let mut initial: Vec<Uuid> = queue.drain(..).collect();
    initial.sort_by(|a, b| {
        let pa = task_map[a].priority.unwrap_or(0);
        let pb = task_map[b].priority.unwrap_or(0);
        pb.cmp(&pa).then_with(|| {
            let ta = task_map[a].title.as_deref().unwrap_or("");
            let tb = task_map[b].title.as_deref().unwrap_or("");
            ta.cmp(tb)
        })
    });
    queue.extend(initial);

    let mut waves: Vec<Wave> = Vec::new();
    let mut processed_count = 0;
    let mut task_wave: HashMap<Uuid, usize> = HashMap::new(); // task_id -> wave_number

    while !queue.is_empty() {
        // All tasks in the current queue form one wave
        let current_level: Vec<Uuid> = queue.drain(..).collect();
        let wave_number = waves.len() + 1; // 1-indexed

        let mut wave_tasks: Vec<WaveTask> = Vec::new();
        let mut next_queue: Vec<Uuid> = Vec::new();

        for &task_id in &current_level {
            processed_count += 1;
            task_wave.insert(task_id, wave_number);

            if let Some(task) = task_map.get(&task_id) {
                wave_tasks.push(WaveTask {
                    id: task.id,
                    title: task.title.clone(),
                    status: task.status.clone(),
                    priority: task.priority,
                    affected_files: task.affected_files.clone(),
                    depends_on: deps_of
                        .get(&task_id)
                        .map(|s| s.iter().copied().collect())
                        .unwrap_or_default(),
                });
            }

            // Decrement in-degree for all dependents
            if let Some(dependents) = dependents_of.get(&task_id) {
                for &dep_id in dependents {
                    if let Some(deg) = in_degree.get_mut(&dep_id) {
                        *deg -= 1;
                        if *deg == 0 {
                            next_queue.push(dep_id);
                        }
                    }
                }
            }
        }

        // Sort wave tasks deterministically
        wave_tasks.sort_by(|a, b| {
            let pa = a.priority.unwrap_or(0);
            let pb = b.priority.unwrap_or(0);
            pb.cmp(&pa).then_with(|| {
                let ta = a.title.as_deref().unwrap_or("");
                let tb = b.title.as_deref().unwrap_or("");
                ta.cmp(tb)
            })
        });

        let task_count = wave_tasks.len();
        waves.push(Wave {
            wave_number,
            tasks: wave_tasks,
            task_count,
            split_from_conflicts: false,
        });

        // Sort next queue deterministically before adding
        next_queue.sort_by(|a, b| {
            let pa = task_map[a].priority.unwrap_or(0);
            let pb = task_map[b].priority.unwrap_or(0);
            pb.cmp(&pa).then_with(|| {
                let ta = task_map[a].title.as_deref().unwrap_or("");
                let tb = task_map[b].title.as_deref().unwrap_or("");
                ta.cmp(tb)
            })
        });
        queue.extend(next_queue);
    }

    // 4. Cycle detection: if we didn't process all tasks, there's a cycle
    if processed_count < tasks.len() {
        let cycle_tasks: Vec<String> = tasks
            .iter()
            .filter(|t| !task_wave.contains_key(&t.id))
            .map(|t| format!("{} ({})", t.title.as_deref().unwrap_or("untitled"), t.id))
            .collect();
        bail!(
            "Cycle detected in dependency graph! Tasks involved: {}",
            cycle_tasks.join(", ")
        );
    }

    // 5. Conflict splitting — detect affected_files intersections within each wave
    let mut all_conflicts: Vec<FileConflict> = Vec::new();
    let mut split_waves: Vec<Wave> = Vec::new();
    let mut wave_counter = 0usize;

    for wave in &waves {
        // Build conflict graph for tasks in this wave
        let mut conflicts_in_wave: Vec<(usize, usize, Vec<String>)> = Vec::new();

        for i in 0..wave.tasks.len() {
            let files_a: HashSet<&str> = wave.tasks[i]
                .affected_files
                .iter()
                .map(|s| s.as_str())
                .collect();
            if files_a.is_empty() {
                continue;
            }
            for j in (i + 1)..wave.tasks.len() {
                let shared: Vec<String> = wave.tasks[j]
                    .affected_files
                    .iter()
                    .filter(|f| files_a.contains(f.as_str()))
                    .cloned()
                    .collect();
                if !shared.is_empty() {
                    conflicts_in_wave.push((i, j, shared.clone()));
                    all_conflicts.push(FileConflict {
                        task_a: wave.tasks[i].id,
                        task_b: wave.tasks[j].id,
                        shared_files: shared,
                    });
                }
            }
        }

        if conflicts_in_wave.is_empty() {
            // No conflicts — keep wave as-is
            wave_counter += 1;
            split_waves.push(Wave {
                wave_number: wave_counter,
                tasks: wave.tasks.clone(),
                task_count: wave.task_count,
                split_from_conflicts: false,
            });
        } else {
            // Greedy graph coloring to partition into conflict-free groups
            let n = wave.tasks.len();
            let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n];
            for &(i, j, _) in &conflicts_in_wave {
                adj[i].insert(j);
                adj[j].insert(i);
            }

            let mut colors: Vec<Option<usize>> = vec![None; n];
            // Sort by degree descending for better coloring
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| adj[*b].len().cmp(&adj[*a].len()));

            for idx in order {
                let used: HashSet<usize> = adj[idx]
                    .iter()
                    .filter_map(|&neighbor| colors[neighbor])
                    .collect();
                let mut color = 0;
                while used.contains(&color) {
                    color += 1;
                }
                colors[idx] = Some(color);
            }

            // Group tasks by color → each color = one sub-wave
            let max_color = colors.iter().filter_map(|c| *c).max().unwrap_or(0);
            for color in 0..=max_color {
                let group_tasks: Vec<WaveTask> = wave
                    .tasks
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| colors[*i] == Some(color))
                    .map(|(_, t)| t.clone())
                    .collect();
                if !group_tasks.is_empty() {
                    wave_counter += 1;
                    let task_count = group_tasks.len();
                    split_waves.push(Wave {
                        wave_number: wave_counter,
                        tasks: group_tasks,
                        task_count,
                        split_from_conflicts: true,
                    });
                }
            }
        }
    }

    // 6. Compute critical path length (longest chain)
    let mut longest_path: HashMap<Uuid, usize> = HashMap::new();
    for wave in &split_waves {
        for task in &wave.tasks {
            let max_dep_path = task
                .depends_on
                .iter()
                .filter_map(|dep_id| longest_path.get(dep_id))
                .max()
                .copied()
                .unwrap_or(0);
            longest_path.insert(task.id, max_dep_path + 1);
        }
    }
    let critical_path_length = longest_path.values().max().copied().unwrap_or(0);

    // 7. Compute summary
    let max_parallel = split_waves.iter().map(|w| w.task_count).max().unwrap_or(0);

    let summary = WaveSummary {
        total_tasks: tasks.len(),
        total_waves: split_waves.len(),
        max_parallel,
        critical_path_length,
        dependency_edges: edges.len(),
        conflicts_detected: all_conflicts.len(),
    };

    Ok(WaveComputationResult {
        waves: split_waves,
        summary,
        conflicts: all_conflicts,
        edges,
    })
}

impl Neo4jClient {
    // ========================================================================
    // Plan operations
    // ========================================================================

    /// Create a new plan
    pub async fn create_plan(&self, plan: &PlanNode) -> Result<()> {
        let q = query(
            r#"
            CREATE (p:Plan {
                id: $id,
                title: $title,
                description: $description,
                status: $status,
                created_at: datetime($created_at),
                created_by: $created_by,
                priority: $priority,
                project_id: $project_id
            })
            "#,
        )
        .param("id", plan.id.to_string())
        .param("title", plan.title.clone())
        .param("description", plan.description.clone())
        .param("status", format!("{:?}", plan.status))
        .param("created_at", plan.created_at.to_rfc3339())
        .param("created_by", plan.created_by.clone())
        .param("priority", plan.priority as i64)
        .param(
            "project_id",
            plan.project_id.map(|id| id.to_string()).unwrap_or_default(),
        );

        self.graph.run(q).await?;

        // Link to project if specified
        if let Some(project_id) = plan.project_id {
            let q = query(
                r#"
                MATCH (project:Project {id: $project_id})
                MATCH (plan:Plan {id: $plan_id})
                MERGE (project)-[:HAS_PLAN]->(plan)
                "#,
            )
            .param("project_id", project_id.to_string())
            .param("plan_id", plan.id.to_string());

            self.graph.run(q).await?;
        }

        Ok(())
    }

    /// Get a plan by ID
    pub async fn get_plan(&self, id: Uuid) -> Result<Option<PlanNode>> {
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})
            RETURN p
            "#,
        )
        .param("id", id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            Ok(Some(self.node_to_plan(&node)?))
        } else {
            Ok(None)
        }
    }

    /// Helper to convert Neo4j node to PlanNode
    pub(crate) fn node_to_plan(&self, node: &neo4rs::Node) -> Result<PlanNode> {
        Ok(PlanNode {
            id: node.get::<String>("id")?.parse()?,
            title: node.get("title")?,
            description: node.get("description")?,
            status: serde_json::from_str(&format!(
                "\"{}\"",
                pascal_to_snake_case(&node.get::<String>("status")?)
            ))
            .unwrap_or(PlanStatus::Draft),
            created_at: node
                .get::<String>("created_at")?
                .parse()
                .unwrap_or_else(|_| chrono::Utc::now()),
            created_by: node.get("created_by")?,
            priority: node.get::<i64>("priority")? as i32,
            project_id: node.get::<String>("project_id").ok().and_then(|s| {
                if s.is_empty() {
                    None
                } else {
                    s.parse().ok()
                }
            }),
            execution_context: node
                .get::<String>("execution_context")
                .ok()
                .filter(|s| !s.is_empty()),
            persona: node.get::<String>("persona").ok().filter(|s| !s.is_empty()),
        })
    }

    /// List all active plans
    pub async fn list_active_plans(&self) -> Result<Vec<PlanNode>> {
        let q = query(
            r#"
            MATCH (p:Plan)
            WHERE p.status IN ['Draft', 'Approved', 'InProgress']
            RETURN p
            ORDER BY p.priority DESC, p.created_at DESC, p.id DESC
            "#,
        );

        let mut result = self.graph.execute(q).await?;
        let mut plans = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            // Neo4j finds a plan by its status, then reads it: one that was deleted in between comes bare, and the others
            // are still there.
            if node.keys().is_empty() {
                continue;
            }
            plans.push(self.node_to_plan(&node)?);
        }

        Ok(plans)
    }

    /// List active plans for a specific project
    pub async fn list_project_plans(&self, project_id: Uuid) -> Result<Vec<PlanNode>> {
        let q = query(
            r#"
            MATCH (project:Project {id: $project_id})-[:HAS_PLAN]->(p:Plan)
            WHERE p.status IN ['Draft', 'Approved', 'InProgress']
            RETURN p
            ORDER BY p.priority DESC, p.created_at DESC, p.id DESC
            "#,
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut plans = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            plans.push(self.node_to_plan(&node)?);
        }

        Ok(plans)
    }

    /// Count plans for a project (lightweight COUNT query, no data transfer).
    pub async fn count_project_plans(&self, project_id: Uuid) -> Result<i64> {
        let q = query(
            "MATCH (project:Project {id: $project_id})-[:HAS_PLAN]->(p:Plan) WHERE p.status IN ['Draft', 'Approved', 'InProgress'] RETURN count(p) AS cnt",
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            Ok(row.get::<i64>("cnt")?)
        } else {
            Ok(0)
        }
    }

    /// List plans for a project with filters
    pub async fn list_plans_for_project(
        &self,
        project_id: Uuid,
        status_filter: Option<Vec<String>>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<PlanNode>, usize)> {
        // Build status filter (values are bound, never spliced into the Cypher)
        let status_values = plan_status_values(status_filter.as_deref());
        let status_clause = plan_status_clause(status_values.as_deref());

        // Count total
        let count_q = query(&format!(
            r#"
            MATCH (project:Project {{id: $project_id}})-[:HAS_PLAN]->(p:Plan)
            WHERE true {}
            RETURN count(p) AS total
            "#,
            status_clause
        ))
        .param("project_id", project_id.to_string());
        let count_q = match &status_values {
            Some(v) => count_q.param("statuses", v.clone()),
            None => count_q,
        };

        let count_rows = self.execute_with_params(count_q).await?;
        let total: i64 = count_rows
            .first()
            .and_then(|r| r.get("total").ok())
            .unwrap_or(0);

        // Get plans
        let q = query(&format!(
            r#"
            MATCH (project:Project {{id: $project_id}})-[:HAS_PLAN]->(p:Plan)
            WHERE true {}
            RETURN p
            ORDER BY p.priority DESC, p.created_at DESC, p.id DESC
            SKIP $offset
            LIMIT $limit
            "#,
            status_clause
        ))
        .param("project_id", project_id.to_string())
        .param("offset", offset as i64)
        .param("limit", limit as i64);
        let q = match &status_values {
            Some(v) => q.param("statuses", v.clone()),
            None => q,
        };

        let mut result = self.graph.execute(q).await?;
        let mut plans = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            plans.push(self.node_to_plan(&node)?);
        }

        Ok((plans, total as usize))
    }

    /// Update plan fields (title, description, priority)
    pub async fn update_plan(&self, id: Uuid, updates: &UpdatePlanRequest) -> Result<()> {
        let mut set_clauses = Vec::new();

        if updates.title.is_some() {
            set_clauses.push("p.title = $title");
        }
        if updates.description.is_some() {
            set_clauses.push("p.description = $description");
        }
        if updates.priority.is_some() {
            set_clauses.push("p.priority = $priority");
        }

        if set_clauses.is_empty() {
            return Ok(());
        }

        let cypher = format!("MATCH (p:Plan {{id: $id}}) SET {}", set_clauses.join(", "));
        let mut q = query(&cypher).param("id", id.to_string());

        if let Some(title) = &updates.title {
            q = q.param("title", title.clone());
        }
        if let Some(description) = &updates.description {
            q = q.param("description", description.clone());
        }
        if let Some(priority) = updates.priority {
            q = q.param("priority", priority as i64);
        }

        self.graph.run(q).await?;
        Ok(())
    }

    /// Update plan status
    pub async fn update_plan_status(&self, id: Uuid, status: PlanStatus) -> Result<()> {
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})
            SET p.status = $status
            "#,
        )
        .param("id", id.to_string())
        .param("status", format!("{:?}", status));

        self.graph.run(q).await?;
        Ok(())
    }

    /// Slugs of every project a plan belongs to.
    ///
    /// A plan can be linked to several projects: `link_plan_to_project` MERGEs a
    /// new HAS_PLAN edge and keeps the previous ones, but it also OVERWRITES
    /// `plan.project_id` with the last project linked. So the field names one
    /// project at most and not reliably the first — the HAS_PLAN edges are the
    /// real membership, and both are read here.
    ///
    /// Used to scope task-context retrieval (similar code, related decisions) to
    /// the plan's own projects instead of the whole index.
    pub async fn list_plan_project_slugs(&self, plan_id: Uuid) -> Result<Vec<String>> {
        let q = query(
            r#"
            MATCH (plan:Plan {id: $plan_id})
            OPTIONAL MATCH (linked:Project)-[:HAS_PLAN]->(plan)
            OPTIONAL MATCH (primary:Project) WHERE primary.id = plan.project_id
            WITH collect(DISTINCT linked.slug) + collect(DISTINCT primary.slug) AS slugs
            RETURN [s IN slugs WHERE s IS NOT NULL] AS slugs
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut slugs: Vec<String> = match result.next().await? {
            Some(row) => row.get("slugs").unwrap_or_default(),
            None => Vec::new(),
        };
        slugs.sort();
        slugs.dedup();
        Ok(slugs)
    }

    /// Link a plan to a project (creates HAS_PLAN relationship)
    pub async fn link_plan_to_project(&self, plan_id: Uuid, project_id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (project:Project {id: $project_id})
            MATCH (plan:Plan {id: $plan_id})
            OPTIONAL MATCH (previous:Project) WHERE previous.id = plan.project_id
            FOREACH (_ IN CASE WHEN previous IS NULL THEN [] ELSE [1] END |
                MERGE (previous)-[:HAS_PLAN]->(plan))
            SET plan.project_id = $project_id
            MERGE (project)-[:HAS_PLAN]->(plan)
            "#,
        )
        .param("project_id", project_id.to_string())
        .param("plan_id", plan_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Unlink a plan from its project
    pub async fn unlink_plan_from_project(&self, plan_id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (plan:Plan {id: $plan_id})
            OPTIONAL MATCH (:Project)-[r:HAS_PLAN]->(plan)
            DELETE r
            SET plan.project_id = null
            "#,
        )
        .param("plan_id", plan_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Delete a plan and its tasks, steps and constraints. Its tasks' decisions
    /// are NOT destroyed (same rule as `delete_task`, issue #1189): they are
    /// detached (the `INFORMED_BY` edge goes, the decision and its AFFECTS stay)
    /// and, when the plan belongs to a project, kept in it by `HAS_DECISION`.
    pub async fn delete_plan(&self, plan_id: Uuid) -> Result<()> {
        // Delete all steps belonging to tasks of this plan
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})-[:HAS_TASK]->(t:Task)-[:HAS_STEP]->(s:Step)
            DETACH DELETE s
            "#,
        )
        .param("id", plan_id.to_string());
        self.graph.run(q).await?;

        // Detach (not delete) the decisions of this plan's tasks. The project
        // edge is written first, in the same statement, so they stay in the
        // project's scope; a plan with no project leaves them with no project.
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})-[:HAS_TASK]->(:Task)-[r:INFORMED_BY]->(d:Decision)
            OPTIONAL MATCH (proj:Project)-[:HAS_PLAN]->(p)
            WITH r, d, collect(DISTINCT proj) AS projects
            FOREACH (pr IN projects | MERGE (pr)-[:HAS_DECISION]->(d))
            WITH collect(r) AS links
            FOREACH (r IN links | DELETE r)
            "#,
        )
        .param("id", plan_id.to_string());
        self.graph.run(q).await?;

        // Delete all tasks belonging to this plan
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})-[:HAS_TASK]->(t:Task)
            DETACH DELETE t
            "#,
        )
        .param("id", plan_id.to_string());
        self.graph.run(q).await?;

        // Delete all constraints belonging to this plan
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})-[:CONSTRAINED_BY]->(c:Constraint)
            DETACH DELETE c
            "#,
        )
        .param("id", plan_id.to_string());
        self.graph.run(q).await?;

        // Delete the plan itself
        let q = query(
            r#"
            MATCH (p:Plan {id: $id})
            DETACH DELETE p
            "#,
        )
        .param("id", plan_id.to_string());
        self.graph.run(q).await?;

        Ok(())
    }

    /// Get dependency graph for a plan (all tasks and their dependencies)
    pub async fn get_plan_dependency_graph(
        &self,
        plan_id: Uuid,
    ) -> Result<(Vec<TaskNode>, Vec<(Uuid, Uuid)>)> {
        // Get all tasks in the plan
        let tasks = self.get_plan_tasks(plan_id).await?;

        // Get all DEPENDS_ON edges between tasks in this plan
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(t:Task)-[:DEPENDS_ON]->(dep:Task)<-[:HAS_TASK]-(p)
            RETURN t.id AS from_id, dep.id AS to_id
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut edges = Vec::new();

        while let Some(row) = result.next().await? {
            let from_id: String = row.get("from_id")?;
            let to_id: String = row.get("to_id")?;
            if let (Ok(from), Ok(to)) = (from_id.parse::<Uuid>(), to_id.parse::<Uuid>()) {
                edges.push((from, to));
            }
        }

        Ok((tasks, edges))
    }

    /// Find critical path in a plan (longest chain of dependencies)
    pub async fn get_plan_critical_path(&self, plan_id: Uuid) -> Result<Vec<TaskNode>> {
        // Get all paths from tasks with no incoming deps to tasks with no outgoing deps
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(start:Task)
            WHERE NOT EXISTS { MATCH (start)-[:DEPENDS_ON]->(:Task) }
            MATCH (p)-[:HAS_TASK]->(end:Task)
            WHERE NOT EXISTS { MATCH (:Task)-[:DEPENDS_ON]->(end) }
            MATCH path = (start)<-[:DEPENDS_ON*0..]-(end)
            WHERE ALL(node IN nodes(path) WHERE (p)-[:HAS_TASK]->(node))
            WITH path, length(path) AS pathLength, [n IN nodes(path) | n.id] AS path_ids
            ORDER BY pathLength DESC, path_ids DESC
            LIMIT 1
            UNWIND nodes(path) AS task
            RETURN DISTINCT task
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("task")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// Batch-fetch step counts, note counts, and decision counts for a list of task IDs.
    /// Returns a HashMap<task_id_string, TaskEnrichmentCounts>.
    /// Uses a single Cypher query with UNWIND for efficiency.
    pub async fn get_task_enrichment_counts(
        &self,
        task_ids: &[String],
    ) -> Result<HashMap<String, TaskEnrichmentCounts>> {
        if task_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let q = query(
            r#"
            UNWIND $task_ids AS tid
            MATCH (t:Task {id: tid})
            OPTIONAL MATCH (t)-[:HAS_STEP]->(s:Step)
            WITH t, tid,
                 count(s) AS total_steps,
                 count(CASE WHEN s.status = 'Completed' THEN 1 END) AS done_steps
            OPTIONAL MATCH (t)-[:INFORMED_BY]->(d:Decision)
            WITH t, tid, total_steps, done_steps, count(d) AS decision_count
            OPTIONAL MATCH (n:Note)-[:LINKED_TO]->(t)
            RETURN tid,
                   total_steps,
                   done_steps,
                   decision_count,
                   count(n) AS note_count
            "#,
        )
        .param("task_ids", task_ids.to_vec());

        let mut result = self.graph.execute(q).await?;
        let mut map = HashMap::new();

        while let Some(row) = result.next().await? {
            let tid: String = row.get("tid")?;
            let step_count: i64 = row.get("total_steps").unwrap_or(0);
            let completed_step_count: i64 = row.get("done_steps").unwrap_or(0);
            let note_count: i64 = row.get("note_count").unwrap_or(0);
            let decision_count: i64 = row.get("decision_count").unwrap_or(0);

            map.insert(
                tid,
                TaskEnrichmentCounts {
                    step_count: step_count as usize,
                    completed_step_count: completed_step_count as usize,
                    note_count: note_count as usize,
                    decision_count: decision_count as usize,
                },
            );
        }

        Ok(map)
    }

    /// Batch-fetch full enrichment data (counts + individual step details) for dependency graph.
    /// Uses two efficient queries: one for counts, one for step details.
    pub async fn get_task_enrichment_data(
        &self,
        task_ids: &[String],
    ) -> Result<HashMap<String, TaskEnrichmentData>> {
        if task_ids.is_empty() {
            return Ok(HashMap::new());
        }

        // 1. Get counts (reuse existing logic)
        let counts = self.get_task_enrichment_counts(task_ids).await?;

        // 2. Get step details in a single batch query
        let q = query(
            r#"
            UNWIND $task_ids AS tid
            MATCH (t:Task {id: tid})-[:HAS_STEP]->(s:Step)
            RETURN tid,
                   s.id AS step_id,
                   COALESCE(s.order, 0) AS step_order,
                   s.description AS description,
                   s.status AS status,
                   s.verification AS verification
            ORDER BY tid, step_order, s.id ASC
            "#,
        )
        .param("task_ids", task_ids.to_vec());

        let mut result = self.graph.execute(q).await?;
        let mut steps_map: HashMap<String, Vec<StepSummary>> = HashMap::new();

        while let Some(row) = result.next().await? {
            let tid: String = row.get("tid")?;
            let step_id: String = row.get("step_id").unwrap_or_default();
            let order: i64 = row.get("step_order").unwrap_or(0);
            let description: String = row.get("description").unwrap_or_default();
            let status: String = row.get("status").unwrap_or_else(|_| "Pending".to_string());
            // A step that has none holds an empty text.
            let verification: Option<String> = row.get("verification").ok();
            let verification = verification.filter(|said| !said.is_empty());

            steps_map.entry(tid).or_default().push(StepSummary {
                id: step_id,
                order: order as u32,
                description,
                status,
                verification,
            });
        }

        // 3. Get chat sessions linked to tasks via SPAWNED_BY{task_id}
        let session_q = query(
            r#"
            UNWIND $task_ids AS tid
            OPTIONAL MATCH (cs:ChatSession)-[sb:SPAWNED_BY]->(parent:ChatSession)
            WHERE sb.task_id = tid
            WITH tid, cs
            WHERE cs IS NOT NULL
            OPTIONAL MATCH (child:ChatSession)-[:SPAWNED_BY]->(cs)
            RETURN tid,
                   cs.id AS session_id,
                   cs.title AS title,
                   count(child) AS child_count
            "#,
        )
        .param("task_ids", task_ids.to_vec());

        let mut session_result = self.graph.execute(session_q).await?;
        let mut sessions_map: HashMap<String, Vec<TaskSessionSummary>> = HashMap::new();

        while let Some(row) = session_result.next().await? {
            let tid: String = row.get("tid")?;
            let session_id: Option<String> = row.get("session_id").ok();
            if let Some(sid) = session_id {
                if !sid.is_empty() {
                    let title: Option<String> = row.get("title").ok();
                    let child_count: i64 = row.get("child_count").unwrap_or(0);

                    sessions_map
                        .entry(tid)
                        .or_default()
                        .push(TaskSessionSummary {
                            session_id: sid,
                            title,
                            child_count: child_count as usize,
                        });
                }
            }
        }

        // 4. Get discussed files from sessions linked to tasks
        let discussed_q = query(
            r#"
            UNWIND $task_ids AS tid
            MATCH (cs:ChatSession)-[sb:SPAWNED_BY]->(parent:ChatSession)
            WHERE sb.task_id = tid
            MATCH (cs)-[d:DISCUSSED]->(f:File)
            RETURN tid,
                   f.path AS file_path,
                   sum(d.mention_count) AS mention_count
            ORDER BY tid, mention_count DESC, file_path DESC
            "#,
        )
        .param("task_ids", task_ids.to_vec());

        let mut discussed_result = self.graph.execute(discussed_q).await?;
        let mut discussed_map: HashMap<String, Vec<TaskDiscussedFile>> = HashMap::new();

        while let Some(row) = discussed_result.next().await? {
            let tid: String = row.get("tid")?;
            let file_path: String = row.get("file_path").unwrap_or_default();
            let mention_count: i64 = row.get("mention_count").unwrap_or(1);

            if !file_path.is_empty() {
                discussed_map
                    .entry(tid)
                    .or_default()
                    .push(TaskDiscussedFile {
                        file_path,
                        mention_count,
                    });
            }
        }

        // 5. Merge counts + steps + sessions + discussed files
        let mut data_map = HashMap::new();
        for tid in task_ids {
            data_map.insert(
                tid.clone(),
                TaskEnrichmentData {
                    counts: counts.get(tid).cloned().unwrap_or_default(),
                    steps: steps_map.remove(tid).unwrap_or_default(),
                    sessions: sessions_map.remove(tid).unwrap_or_default(),
                    discussed_files: discussed_map.remove(tid).unwrap_or_default(),
                },
            );
        }

        Ok(data_map)
    }

    /// Compute execution waves for a plan using topological sort (Kahn's algorithm)
    ///
    /// Waves represent groups of tasks that can be executed in parallel.
    /// Wave 1 contains tasks with no dependencies, wave 2 contains tasks
    /// that only depend on wave 1, etc.
    ///
    /// Returns an error if the dependency graph contains cycles.
    pub async fn compute_waves(&self, plan_id: Uuid) -> Result<WaveComputationResult> {
        // 1. Get the DAG: tasks + dependency edges
        let (tasks, edges) = self.get_plan_dependency_graph(plan_id).await?;
        compute_waves_from_graph(&tasks, edges)
    }

    /// List plans with filters and pagination
    ///
    /// Returns (plans, total_count)
    #[allow(clippy::too_many_arguments)]
    pub async fn list_plans_filtered(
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
    ) -> Result<(Vec<PlanNode>, usize)> {
        let mut where_builder = WhereBuilder::new();
        where_builder
            .add_status_filter("p", statuses)
            .add_priority_filter("p", priority_min, priority_max)
            .add_search_filter("p", search);

        let where_clause = where_builder.build();
        let order_field = match sort_by {
            Some("priority") => "COALESCE(p.priority, 0)",
            Some("title") => "p.title",
            Some("status") => "p.status",
            _ => "p.created_at",
        };
        let order_dir = if sort_order == "asc" { "ASC" } else { "DESC" };

        let match_clause = if project_id.is_some() {
            "MATCH (proj:Project {id: $scope_project_id})-[:HAS_PLAN]->(p:Plan)".to_string()
        } else if workspace_slug.is_some() {
            "MATCH (w:Workspace {slug: $scope_workspace_slug})<-[:BELONGS_TO_WORKSPACE]-(proj:Project)-[:HAS_PLAN]->(p:Plan)".to_string()
        } else {
            "MATCH (p:Plan)".to_string()
        };

        // Count query (DISTINCT to avoid duplicates when a plan is linked to multiple projects in the same workspace)
        let count_cypher = format!(
            "{} {} RETURN count(DISTINCT p) AS total",
            match_clause, where_clause
        );
        let scope = |q: neo4rs::Query| {
            let q = where_builder.bind(q);
            let q = match project_id {
                Some(pid) => q.param("scope_project_id", pid.to_string()),
                None => q,
            };
            match (project_id, workspace_slug) {
                (None, Some(ws)) => q.param("scope_workspace_slug", ws.to_string()),
                _ => q,
            }
        };
        let count_result = self
            .execute_with_params(scope(query(&count_cypher)))
            .await?;
        let total: i64 = count_result
            .first()
            .and_then(|r| r.get("total").ok())
            .unwrap_or(0);

        // Data query (DISTINCT to avoid duplicates when a plan is linked to multiple projects in the same workspace)
        let cypher = format!(
            r#"
            {}
            {}
            RETURN DISTINCT p
            ORDER BY {} {}, p.id
            SKIP {}
            LIMIT {}
            "#,
            match_clause, where_clause, order_field, order_dir, offset, limit
        );

        let mut result = self.graph.execute(scope(query(&cypher))).await?;
        let mut plans = Vec::new();
        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            plans.push(self.node_to_plan(&node)?);
        }

        Ok((plans, total as usize))
    }

    // ========================================================================
    // What a project holds, in numbers
    // ========================================================================

    pub async fn count_project(&self, project_id: Uuid) -> Result<ProjectCounts> {
        let row = |cypher: String| {
            let asked = query(&cypher).param("pid", project_id.to_string());
            async move { self.graph.execute(asked).await?.next().await }
        };
        let of_the_code = "MATCH (:Project {id: $pid})-[:CONTAINS]->(f:File)
                           OPTIONAL MATCH (f)-[:CONTAINS]->(s:Function)
                           RETURN count(DISTINCT f) AS files, count(DISTINCT s) AS functions";
        let of_the_work = "MATCH (p:Project {id: $pid})
                           OPTIONAL MATCH (p)-[:HAS_PLAN]->(plan:Plan)
                           OPTIONAL MATCH (plan)-[:HAS_TASK]->(:Task)-[:HAS_STEP]->(step:Step)
                           WITH p, count(DISTINCT plan) AS plans, count(DISTINCT step) AS steps
                           OPTIONAL MATCH (p)-[:HAS_MILESTONE]->(m:Milestone)
                           WITH p, plans, steps, count(DISTINCT m) AS milestones
                           OPTIONAL MATCH (p)-[:HAS_RELEASE]->(r:Release)
                           RETURN plans, steps, milestones, count(DISTINCT r) AS releases";
        let of_the_chat = "MATCH (:Project {id: $pid})-[:HAS_CHAT_SESSION]->(s:ChatSession)
                           WITH DISTINCT s
                           RETURN count(s) AS conversations,
                                  sum(coalesce(s.message_count, 0)) AS messages,
                                  sum(toFloat(coalesce(s.total_cost_usd, 0.0))) AS cost";
        let of_what_was_said =
            "MATCH (:Project {id: $pid})-[:HAS_CHAT_SESSION]->(:ChatSession)-[:DISCUSSED]->(e)
             RETURN count(DISTINCT e) AS discussed";
        let of_decisions = format!(
            "MATCH {} WHERE proj.id = $pid RETURN count(DISTINCT d) AS decisions",
            super::decision::DECISION_PROJECT_PATH
        );
        let rows = [
            of_the_code.to_string(),
            of_the_work.to_string(),
            of_the_chat.to_string(),
            of_what_was_said.to_string(),
            of_decisions,
        ];
        let mut found = Vec::new();
        for cypher in rows {
            found.push(row(cypher).await?);
        }
        let number = |of: usize, column: &str| -> usize {
            let read = found[of]
                .as_ref()
                .and_then(|row| row.get::<i64>(column).ok());
            read.unwrap_or(0) as usize
        };
        let cost = found[2]
            .as_ref()
            .and_then(|row| row.get::<f64>("cost").ok());

        let by_type = query(
            "MATCH (n:Note {project_id: $pid})
             RETURN n.note_type AS kind, count(n) AS notes,
                    sum(CASE WHEN n.status IN ['needs_review', 'stale'] THEN 1 ELSE 0 END) AS to_review",
        );
        let by_type = by_type.param("pid", project_id.to_string());
        let (mut notes, mut to_review) = (std::collections::BTreeMap::new(), 0);
        let mut rows = self.graph.execute(by_type).await?;
        while let Some(row) = rows.next().await? {
            let (kind, count): (String, i64) = (row.get("kind")?, row.get("notes")?);
            notes.insert(kind, count as usize);
            to_review += row.get::<i64>("to_review")? as usize;
        }
        let mut tasks = self
            .get_progress_batch(ProgressKind::Project, &[project_id])
            .await?;
        Ok(ProjectCounts {
            files: number(0, "files"),
            functions: number(0, "functions"),
            notes,
            to_review,
            decisions: number(4, "decisions"),
            plans: number(1, "plans"),
            tasks: tasks.remove(&project_id).unwrap_or_default(),
            steps: number(1, "steps"),
            milestones: number(1, "milestones"),
            releases: number(1, "releases"),
            conversations: number(2, "conversations"),
            messages: number(2, "messages") as i64,
            cost_usd: cost.unwrap_or(0.0),
            discussed: number(3, "discussed"),
        })
    }

    // ========================================================================
    // Graph visualization — PM layer
    // ========================================================================

    /// Get all PM entities and edges for the graph visualization layer.
    /// Uses efficient bulk Cypher queries scoped by project_id.
    pub async fn get_pm_graph_data(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<(Vec<PmGraphNode>, Vec<PmGraphEdge>)> {
        // The nodes: one branch of the union for each kind, each with its own limit.
        let nodes_query = query(
            "MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(p:Plan)
             RETURN p.id AS id, 'plan' AS type, p.title AS label,
                    p.status AS status, p.priority AS priority,
                    null AS target_date, null AS version, null AS step_order, null AS created_at
             ORDER BY p.priority DESC, p.id DESC
             LIMIT $lim

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(pl:Plan)-[:HAS_TASK]->(t:Task)
             RETURN t.id AS id, 'task' AS type, t.title AS label,
                    t.status AS status, t.priority AS priority,
                    null AS target_date, null AS version, null AS step_order, null AS created_at
             LIMIT $lim

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t:Task)-[:HAS_STEP]->(s:Step)
             RETURN s.id AS id, 'step' AS type, s.description AS label,
                    s.status AS status, null AS priority,
                    null AS target_date, null AS version, s.order AS step_order, null AS created_at
             LIMIT $lim

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_MILESTONE]->(m:Milestone)
             RETURN m.id AS id, 'milestone' AS type, m.title AS label,
                    m.status AS status, null AS priority,
                    toString(m.target_date) AS target_date, null AS version, null AS step_order,
                    null AS created_at
             LIMIT $lim

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_RELEASE]->(r:Release)
             RETURN r.id AS id, 'release' AS type, r.title AS label,
                    r.status AS status, null AS priority,
                    toString(r.target_date) AS target_date, r.version AS version, null AS step_order,
                    null AS created_at
             LIMIT $lim

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK*0..1]->()
                   -[:RESULTED_IN|RESOLVED_BY]->(c:Commit)
             WITH DISTINCT c
             ORDER BY c.timestamp DESC, c.hash DESC
             LIMIT $lim
             RETURN c.hash AS id, 'commit' AS type, c.message AS label,
                    null AS status, null AS priority,
                    null AS target_date, null AS version, null AS step_order,
                    toString(c.timestamp) AS created_at",
        )
        .param("pid", project_id.to_string())
        .param("lim", limit as i64);

        let mut nodes = Vec::new();
        let mut result = self.graph.execute(nodes_query).await?;
        while let Some(row) = result.next().await? {
            let text = |column: &str| row.get::<Option<String>>(column).ok().flatten();
            let number = |column: &str| row.get::<Option<i64>>(column).ok().flatten();
            let date = |column: &str| {
                let said = text(column)?;
                let read = chrono::DateTime::parse_from_rfc3339(&said).ok()?;
                Some(read.with_timezone(&chrono::Utc).to_rfc3339())
            };
            let details = PmGraphDetails {
                status: text("status"),
                priority: number("priority"),
                target_date: date("target_date"),
                version: text("version"),
                order: number("step_order"),
                created_at: date("created_at"),
            };
            let label = text("label").unwrap_or_default();
            let (id, kind): (String, String) = (row.get("id")?, row.get("type")?);
            nodes.push(PmGraphNode::new(id, &kind, &label, details));
        }

        let edges_query = query(
            "MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(pl:Plan)-[:HAS_TASK]->(t:Task)
             RETURN pl.id AS source, t.id AS target, 'HAS_TASK' AS rel_type

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t:Task)-[:HAS_STEP]->(s:Step)
             RETURN t.id AS source, s.id AS target, 'HAS_STEP' AS rel_type

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t1:Task)-[:DEPENDS_ON]->(t2:Task)
             RETURN t1.id AS source, t2.id AS target, 'DEPENDS_ON' AS rel_type

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(pl:Plan)-[:TARGETS_MILESTONE]->(m:Milestone)
             RETURN pl.id AS source, m.id AS target, 'TARGETS_MILESTONE' AS rel_type

             UNION ALL

             MATCH (proj:Project {id: $pid})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK*0..1]->(from)
                   -[r:RESULTED_IN|RESOLVED_BY]->(c:Commit)
             RETURN DISTINCT from.id AS source, c.hash AS target, type(r) AS rel_type",
        )
        .param("pid", project_id.to_string());
        // Of the commits that are shown only: a project has many, and each touches many files.
        let commits = nodes.iter().filter(|n| n.node_type == "commit");
        let touched_query = query(
            "MATCH (c:Commit)-[:TOUCHES]->(f:File)
             WHERE c.hash IN $commits
             RETURN DISTINCT c.hash AS source, f.path AS target, 'TOUCHES' AS rel_type",
        )
        .param("commits", commits.map(|c| c.id.clone()).collect::<Vec<_>>());

        let mut edges = Vec::new();
        for asked in [edges_query, touched_query] {
            let mut result = self.graph.execute(asked).await?;
            while let Some(row) = result.next().await? {
                edges.push(PmGraphEdge {
                    source: row.get("source")?,
                    target: row.get("target")?,
                    rel_type: row.get("rel_type")?,
                    attributes: None,
                });
            }
        }
        Ok((nodes, edges))
    }
}

impl Neo4jClient {
    /// Aggregate task counters for many plans / projects / milestones in one query.
    ///
    /// Entities with no task are still present in the result (all zeros) so the
    /// caller never has to distinguish "unknown" from "empty".
    pub async fn get_progress_batch(
        &self,
        kind: ProgressKind,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, TaskCounts>> {
        let mut out: HashMap<Uuid, TaskCounts> =
            ids.iter().map(|id| (*id, TaskCounts::default())).collect();
        if ids.is_empty() {
            return Ok(out);
        }

        let of_milestones = |label: &str| {
            format!(
                r#"
                MATCH (e:{label}) WHERE e.id IN $ids
                OPTIONAL MATCH (e)-[:INCLUDES_TASK]->(t1:Task)
                OPTIONAL MATCH (p:Plan)-[:TARGETS_MILESTONE]->(e), (p)-[:HAS_TASK]->(t2:Task)
                WITH e, collect(DISTINCT t1) AS a, collect(DISTINCT t2) AS b
                RETURN e.id AS id, a + [y IN b WHERE NOT y IN a] AS tasks
                "#
            )
        };
        let cypher = match kind {
            ProgressKind::Plan => r#"
                MATCH (e:Plan) WHERE e.id IN $ids
                OPTIONAL MATCH (e)-[:HAS_TASK]->(t:Task)
                WITH e, collect(t) AS tasks
                RETURN e.id AS id, tasks
                "#
            .to_string(),
            ProgressKind::Project => r#"
                MATCH (e:Project) WHERE e.id IN $ids
                OPTIONAL MATCH (e)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t:Task)
                WITH e, collect(DISTINCT t) AS tasks
                RETURN e.id AS id, tasks
                "#
            .to_string(),
            ProgressKind::Milestone => of_milestones("Milestone"),
            ProgressKind::WorkspaceMilestone => of_milestones("WorkspaceMilestone"),
        };

        let q = query(&cypher).param("ids", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>());
        let mut result = self.graph.execute(q).await?;
        while let Some(row) = result.next().await? {
            let Ok(id_str) = row.get::<String>("id") else {
                continue;
            };
            let Ok(id) = Uuid::parse_str(&id_str) else {
                continue;
            };
            let nodes: Vec<neo4rs::Node> = row.get("tasks").unwrap_or_default();
            let mut c = TaskCounts {
                total: nodes.len() as u32,
                ..TaskCounts::default()
            };
            for n in &nodes {
                match n.get::<String>("status").unwrap_or_default().as_str() {
                    "Completed" | "completed" => c.completed += 1,
                    "InProgress" | "in_progress" => c.in_progress += 1,
                    "Blocked" | "blocked" => c.blocked += 1,
                    "Failed" | "failed" => c.failed += 1,
                    "Interrupted" | "interrupted" => c.interrupted += 1,
                    _ => c.pending += 1,
                }
            }
            out.insert(id, c);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod injection_tests {
    use super::{plan_status_clause, plan_status_values};
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn plan_status_values_normalises_known_and_keeps_payload_as_data() {
        let input = vec![
            "in_progress".to_string(),
            "a' OR 1=1 //".to_string(),
            "x\\".to_string(),
        ];
        let out = plan_status_values(Some(&input)).unwrap();
        assert_eq!(out[0], "InProgress");
        // the payload is returned verbatim: it is bound, not interpolated
        assert_eq!(out[1], "a' OR 1=1 //");
        assert_eq!(out[2], "x\\");
        let clause = plan_status_clause(Some(&out));
        assert_eq!(clause, "AND p.status IN $statuses");
        assert!(!clause.contains("OR 1=1") && !clause.contains('\''));
        assert!(plan_status_clause(None).is_empty());
        assert!(plan_status_values(Some(&[])).is_none());
        assert!(plan_status_values(None).is_none());
    }
}
