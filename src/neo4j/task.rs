//! Neo4j Task operations
use super::unsigned::unsigned;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::{pascal_to_snake_case, Neo4jClient, WhereBuilder};
use super::models::*;
use crate::plan::models::TaskDetails;
use anyhow::Result;
use neo4rs::query;
use uuid::Uuid;

impl Neo4jClient {
    // ========================================================================
    // Task operations
    // ========================================================================

    /// Create a task for a plan
    pub async fn create_task(&self, plan_id: Uuid, task: &TaskNode) -> Result<()> {
        let now = task.created_at.to_rfc3339();
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})
            CREATE (t:Task {
                id: $id,
                title: $title,
                description: $description,
                status: $status,
                priority: $priority,
                tags: $tags,
                acceptance_criteria: $acceptance_criteria,
                affected_files: $affected_files,
                estimated_complexity: $estimated_complexity,
                frustration_score: 0.0,
                due_date: $due_date,
                estimated_minutes: $estimated_minutes,
                created_at: datetime($created_at),
                updated_at: datetime($updated_at)
            })
            CREATE (p)-[:HAS_TASK]->(t)
            RETURN t.id AS created_id
            "#,
        )
        .param("plan_id", plan_id.to_string())
        .param("id", task.id.to_string())
        .param("title", task.title.clone().unwrap_or_default())
        .param("description", task.description.clone())
        .param("status", format!("{:?}", task.status))
        .param("priority", task.priority.unwrap_or(0) as i64)
        .param("tags", task.tags.clone())
        .param("acceptance_criteria", task.acceptance_criteria.clone())
        .param("affected_files", task.affected_files.clone())
        .param(
            "estimated_complexity",
            task.estimated_complexity.map(|c| c as i64).unwrap_or(0),
        )
        .param(
            "due_date",
            task.due_date
                .map(|d| d.format("%Y-%m-%d").to_string())
                .unwrap_or_default(),
        )
        .param(
            "estimated_minutes",
            task.estimated_minutes.map(|m| m as i64).unwrap_or(0),
        )
        .param("created_at", now.clone())
        .param("updated_at", now);

        let mut result = self.graph.execute(q).await?;
        if result.next().await?.is_none() {
            anyhow::bail!(Missing::new("Plan", plan_id));
        }
        Ok(())
    }

    /// Get tasks for a plan
    pub async fn get_plan_tasks(&self, plan_id: Uuid) -> Result<Vec<TaskNode>> {
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(t:Task)
            RETURN t
            ORDER BY COALESCE(t.priority, 0) DESC, t.created_at, t.id ASC
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("t")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// `PlanStore::list_plan_tasks_scoped` : UNE requête, intersection projet attesté ×
    /// plan, total et page issus du même ensemble ordonné.
    ///
    /// * Projet absent, plan absent, plan hors projet ou sans projet : aucune ligne →
    ///   `None` (invisible). Plan visible sans tâche : une ligne, `total = 0` → `Some`.
    /// * Appartenance alignée sur `Entree::appartient_a` (Obrain) : propriété
    ///   `Plan.project_id` OU arête `HAS_PLAN`. `WITH DISTINCT p` absorbe le double lien.
    /// * Tri `COALESCE(priority,0) DESC, created_at ASC, id ASC` (celui de
    ///   `get_plan_tasks`), puis `collect` de cet ensemble : le moteur matérialise et trie
    ///   TOUTES les tâches du plan (coût O(n log n) côté serveur, aucun pushdown de
    ///   pagination) ; seule la page sort sur le réseau.
    /// * L'ordre de `collect` après `WITH … ORDER BY` est celui d'usage de Neo4j (le
    ///   précédent du dépôt : `plan.rs` `collect(t) AS tasks`), non une garantie
    ///   contractuelle du langage ; le test de qualification le vérifie.
    /// * Aucune isolation au-delà de l'ensemble matérialisé par cette requête : une
    ///   écriture concurrente (déliaison A→B) n'est pas arbitrée ici.
    pub async fn list_plan_tasks_scoped(
        &self,
        projet_atteste: Uuid,
        plan_id: Uuid,
        tri: TriTaches,
        limite: usize,
        decalage: usize,
    ) -> Result<Option<(Vec<TaskNode>, usize)>> {
        let (debut, fin) = bornes_page(limite, decalage);
        let cypher = cypher_plan_tasks_scoped(&tri);
        let q = query(&cypher)
            .param("project_id", projet_atteste.to_string())
            .param("plan_id", plan_id.to_string())
            .param("debut", debut)
            .param("fin", fin);

        let mut result = self.graph.execute(q).await?;
        let Some(row) = result.next().await? else {
            return Ok(None);
        };
        // Pas de repli sur « vide » : une erreur de décodage remonte.
        let total: i64 = row.get("total")?;
        let nodes: Vec<neo4rs::Node> = row.get("page")?;
        let page = nodes
            .iter()
            .map(|n| self.node_to_task(n))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some((page, usize::try_from(total)?)))
    }

    /// Tasks and DEPENDS_ON edges of several plans in two grouped queries
    /// (constant, whatever the number of plans).
    pub async fn get_plans_task_graph(&self, plan_ids: &[Uuid]) -> Result<PlansTaskGraph> {
        let mut graph = PlansTaskGraph::default();
        if plan_ids.is_empty() {
            return Ok(graph);
        }
        let ids: Vec<String> = plan_ids.iter().map(|u| u.to_string()).collect();
        let q = query(
            r#"
            UNWIND $ids AS pid
            MATCH (p:Plan {id: pid})-[:HAS_TASK]->(t:Task)
            RETURN p.id AS plan_id, t
            ORDER BY COALESCE(t.priority, 0) DESC, t.created_at, t.id ASC
            "#,
        )
        .param("ids", ids.clone());
        let mut result = self.graph.execute(q).await?;
        while let Some(row) = result.next().await? {
            let plan_id: String = row.get("plan_id")?;
            let node: neo4rs::Node = row.get("t")?;
            if let Ok(plan_id) = plan_id.parse::<Uuid>() {
                graph.tasks.push((plan_id, self.node_to_task(&node)?));
            }
        }
        let q = query(
            r#"
            UNWIND $ids AS pid
            MATCH (p:Plan {id: pid})-[:HAS_TASK]->(t:Task)-[:DEPENDS_ON]->(d:Task)<-[:HAS_TASK]-(p)
            RETURN t.id AS from_id, d.id AS to_id
            "#,
        )
        .param("ids", ids);
        let mut result = self.graph.execute(q).await?;
        while let Some(row) = result.next().await? {
            let from_id: String = row.get("from_id")?;
            let to_id: String = row.get("to_id")?;
            if let (Ok(from), Ok(to)) = (from_id.parse::<Uuid>(), to_id.parse::<Uuid>()) {
                graph.edges.push((from, to));
            }
        }
        Ok(graph)
    }

    /// Helper to convert Neo4j node to TaskNode
    pub(crate) fn node_to_task(&self, node: &neo4rs::Node) -> Result<TaskNode> {
        Ok(TaskNode {
            id: node.get::<String>("id")?.parse()?,
            title: node.get::<String>("title").ok().filter(|s| !s.is_empty()),
            description: node.get("description")?,
            status: serde_json::from_str(&format!(
                "\"{}\"",
                pascal_to_snake_case(&node.get::<String>("status")?)
            ))
            .unwrap_or(TaskStatus::Pending),
            assigned_to: node.get("assigned_to").ok(),
            interrupted_at: node
                .get::<String>("interrupted_at")
                .ok()
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&chrono::Utc)),
            interrupted_reason: node
                .get::<String>("interrupted_reason")
                .ok()
                .filter(|s| !s.is_empty()),
            priority: node.get::<i64>("priority").ok().map(|v| v as i32),
            tags: node.get("tags").unwrap_or_default(),
            acceptance_criteria: node.get("acceptance_criteria").unwrap_or_default(),
            affected_files: node.get("affected_files").unwrap_or_default(),
            estimated_complexity: node
                .get::<i64>("estimated_complexity")
                .ok()
                .filter(|&v| v > 0)
                .map(|v| v as u32),
            actual_complexity: node
                .get::<i64>("actual_complexity")
                .ok()
                .filter(|&v| v > 0)
                .map(|v| v as u32),
            due_date: node
                .get::<String>("due_date")
                .ok()
                .filter(|s| !s.is_empty())
                .and_then(|s| chrono::NaiveDate::parse_from_str(&s, "%Y-%m-%d").ok()),
            estimated_minutes: node
                .get::<i64>("estimated_minutes")
                .ok()
                .filter(|&v| v > 0)
                .map(|v| v as u32),
            created_at: node
                .get::<String>("created_at")?
                .parse()
                .unwrap_or_else(|_| chrono::Utc::now()),
            updated_at: node
                .get::<String>("updated_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            started_at: node
                .get::<String>("started_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            completed_at: node
                .get::<String>("completed_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            frustration_score: node.get::<f64>("frustration_score").unwrap_or(0.0),
            execution_context: node
                .get::<String>("execution_context")
                .ok()
                .filter(|s| !s.is_empty()),
            persona: node.get::<String>("persona").ok().filter(|s| !s.is_empty()),
            prompt_cache: node
                .get::<String>("prompt_cache")
                .ok()
                .filter(|s| !s.is_empty()),
        })
    }

    /// Convert a Neo4j Node to a StepNode
    fn node_to_step(&self, node: &neo4rs::Node) -> Option<StepNode> {
        Some(StepNode {
            id: node.get::<String>("id").ok()?.parse().ok()?,
            order: unsigned(node.get::<i64>("order").ok()?, u32::MAX),
            description: node.get::<String>("description").ok()?,
            status: node
                .get::<String>("status")
                .ok()
                .map(|s| decode_step_status(&s))
                .unwrap_or(StepStatus::Pending),
            verification: node
                .get::<String>("verification")
                .ok()
                .filter(|s| !s.is_empty()),
            created_at: node
                .get::<String>("created_at")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(chrono::Utc::now),
            updated_at: node
                .get::<String>("updated_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            completed_at: node
                .get::<String>("completed_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            execution_context: node
                .get::<String>("execution_context")
                .ok()
                .filter(|s| !s.is_empty()),
            persona: node.get::<String>("persona").ok().filter(|s| !s.is_empty()),
        })
    }

    // node_to_decision is defined in decision.rs as an associated function

    /// Get full task details including steps, decisions, dependencies, and modified files
    pub async fn get_task_with_full_details(&self, task_id: Uuid) -> Result<Option<TaskDetails>> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            OPTIONAL MATCH (t)-[:HAS_STEP]->(s:Step)
            OPTIONAL MATCH (t)-[:INFORMED_BY]->(d:Decision)
            OPTIONAL MATCH (t)-[:DEPENDS_ON]->(dep:Task)
            OPTIONAL MATCH (t)-[:MODIFIES]->(f:File)
            RETURN t,
                   collect(DISTINCT s) AS steps,
                   collect(DISTINCT d) AS decisions,
                   collect(DISTINCT dep.id) AS depends_on,
                   collect(DISTINCT f.path) AS files
            "#,
        )
        .param("id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;

        let row = match result.next().await? {
            Some(r) => r,
            None => return Ok(None),
        };

        let task_node: neo4rs::Node = row.get("t")?;
        let task = self.node_to_task(&task_node)?;

        // Parse steps
        let step_nodes: Vec<neo4rs::Node> = row.get("steps").unwrap_or_default();
        let mut steps: Vec<StepNode> = step_nodes
            .iter()
            .filter_map(|n| self.node_to_step(n))
            .collect();
        steps.sort_by_key(|s| s.order);

        // Parse decisions
        let decision_nodes: Vec<neo4rs::Node> = row.get("decisions").unwrap_or_default();
        let decisions: Vec<DecisionNode> = decision_nodes
            .iter()
            .filter_map(|n| Self::node_to_decision(n).ok())
            .collect();

        // Parse dependencies
        let depends_on_strs: Vec<String> = row.get("depends_on").unwrap_or_default();
        let depends_on: Vec<Uuid> = depends_on_strs
            .into_iter()
            .filter_map(|s| s.parse().ok())
            .collect();

        let modifies_files: Vec<String> = row.get("files").unwrap_or_default();

        Ok(Some(TaskDetails {
            task,
            steps,
            decisions,
            depends_on,
            modifies_files,
        }))
    }

    /// Analyze the impact of a task on the codebase (files it modifies + their dependents)
    pub async fn analyze_task_impact(&self, task_id: Uuid) -> Result<Vec<String>> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})-[:MODIFIES]->(f:File)
            OPTIONAL MATCH (f)<-[:IMPORTS*1..3]-(dependent:File)
            RETURN f.path AS file, collect(DISTINCT dependent.path) AS dependents
            "#,
        )
        .param("id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut impacted = Vec::new();

        while let Some(row) = result.next().await? {
            let file: String = row.get("file")?;
            impacted.push(file);
            let dependents: Vec<String> = row.get("dependents").unwrap_or_default();
            impacted.extend(dependents);
        }

        impacted.sort();
        impacted.dedup();
        Ok(impacted)
    }

    /// Find pending tasks in a plan that are blocked by uncompleted dependencies
    pub async fn find_blocked_tasks(
        &self,
        plan_id: Uuid,
    ) -> Result<Vec<(TaskNode, Vec<TaskNode>)>> {
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(t:Task {status: 'Pending'})
            MATCH (t)-[:DEPENDS_ON]->(blocker:Task)
            WHERE blocker.status <> 'Completed'
            RETURN t, collect(blocker) AS blockers
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut blocked = Vec::new();

        while let Some(row) = result.next().await? {
            let task_node: neo4rs::Node = row.get("t")?;
            let task = self.node_to_task(&task_node)?;

            let blocker_nodes: Vec<neo4rs::Node> = row.get("blockers").unwrap_or_default();
            let blockers: Vec<TaskNode> = blocker_nodes
                .iter()
                .filter_map(|n| self.node_to_task(n).ok())
                .collect();

            blocked.push((task, blockers));
        }

        Ok(blocked)
    }

    /// Update task status
    pub async fn update_task_status(&self, task_id: Uuid, status: TaskStatus) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        let q = match status {
            TaskStatus::InProgress => query(
                r#"
                MATCH (t:Task {id: $id})
                SET t.status = $status,
                    t.started_at = datetime($now),
                    t.updated_at = datetime($now)
                REMOVE t.interrupted_at, t.interrupted_reason
                "#,
            ),
            TaskStatus::Completed | TaskStatus::Failed => query(
                r#"
                MATCH (t:Task {id: $id})
                SET t.status = $status,
                    t.completed_at = datetime($now),
                    t.updated_at = datetime($now)
                REMOVE t.interrupted_at, t.interrupted_reason
                "#,
            ),
            TaskStatus::Blocked => query(
                r#"
                MATCH (t:Task {id: $id})
                SET t.status = $status,
                    t.frustration_score = CASE
                        WHEN coalesce(t.frustration_score, 0.0) + 0.2 > 1.0 THEN 1.0
                        ELSE coalesce(t.frustration_score, 0.0) + 0.2
                    END,
                    t.updated_at = datetime($now)
                REMOVE t.interrupted_at, t.interrupted_reason
                "#,
            ),
            // Every arm ends an interruption: resumed, closed, blocked or parked as pending.
            _ => query(
                r#"
                MATCH (t:Task {id: $id})
                SET t.status = $status,
                    t.updated_at = datetime($now)
                REMOVE t.interrupted_at, t.interrupted_reason
                "#,
            ),
        }
        .param("id", task_id.to_string())
        .param("status", format!("{:?}", status))
        .param("now", now);

        self.graph.run(q).await?;
        Ok(())
    }

    /// Marks a task `Interrupted`, with when and why. Only a task that is not already finished
    /// can be interrupted: completed and failed work is left as it is, and the answer says so
    /// (`Ok(false)`), so a caller sweeping many tasks can count what it really changed.
    pub async fn interrupt_task(&self, task_id: Uuid, reason: &str) -> Result<bool> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            WHERE t.status IN ['Pending', 'InProgress', 'Blocked', 'Interrupted']
            SET t.status = 'Interrupted',
                t.interrupted_at = coalesce(t.interrupted_at, datetime($now)),
                t.interrupted_reason = $reason,
                t.updated_at = datetime($now)
            RETURN count(t) AS changed
            "#,
        )
        .param("id", task_id.to_string())
        .param("reason", reason.to_owned())
        .param("now", chrono::Utc::now().to_rfc3339());
        let mut rows = self.graph.execute(q).await?;
        let changed = match rows.next().await? {
            Some(row) => row.get::<i64>("changed").unwrap_or(0),
            None => 0,
        };
        Ok(changed > 0)
    }

    /// Add task dependency
    pub async fn add_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (t:Task {id: $task_id})
            MATCH (dep:Task {id: $depends_on_id})
            MERGE (t)-[:DEPENDS_ON]->(dep)
            "#,
        )
        .param("task_id", task_id.to_string())
        .param("depends_on_id", depends_on_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Remove task dependency
    pub async fn remove_task_dependency(&self, task_id: Uuid, depends_on_id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (t:Task {id: $task_id})-[r:DEPENDS_ON]->(dep:Task {id: $depends_on_id})
            DELETE r
            "#,
        )
        .param("task_id", task_id.to_string())
        .param("depends_on_id", depends_on_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Get tasks that block this task (dependencies that are not completed)
    pub async fn get_task_blockers(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        let q = query(
            r#"
            MATCH (t:Task {id: $task_id})-[:DEPENDS_ON]->(blocker:Task)
            WHERE blocker.status <> 'Completed'
            RETURN blocker
            ORDER BY COALESCE(blocker.priority, 0) DESC, blocker.id DESC
            "#,
        )
        .param("task_id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("blocker")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// Get tasks blocked by this task (tasks depending on this one)
    pub async fn get_tasks_blocked_by(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        let q = query(
            r#"
            MATCH (blocked:Task)-[:DEPENDS_ON]->(t:Task {id: $task_id})
            RETURN blocked
            ORDER BY COALESCE(blocked.priority, 0) DESC, blocked.id DESC
            "#,
        )
        .param("task_id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("blocked")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// Get all dependencies for a task (all tasks it depends on, regardless of status)
    pub async fn get_task_dependencies(&self, task_id: Uuid) -> Result<Vec<TaskNode>> {
        let q = query(
            r#"
            MATCH (t:Task {id: $task_id})-[:DEPENDS_ON]->(dep:Task)
            RETURN dep
            ORDER BY COALESCE(dep.priority, 0) DESC, dep.id DESC
            "#,
        )
        .param("task_id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("dep")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// Get next available task (no unfinished dependencies)
    pub async fn get_next_available_task(&self, plan_id: Uuid) -> Result<Option<TaskNode>> {
        let q = query(
            r#"
            MATCH (p:Plan {id: $plan_id})-[:HAS_TASK]->(t:Task {status: 'Pending'})
            WHERE NOT EXISTS {
                MATCH (t)-[:DEPENDS_ON]->(dep:Task)
                WHERE dep.status <> 'Completed'
            }
            RETURN t
            ORDER BY COALESCE(t.priority, 0) DESC, t.created_at, t.id ASC
            LIMIT 1
            "#,
        )
        .param("plan_id", plan_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("t")?;
            Ok(Some(self.node_to_task(&node)?))
        } else {
            Ok(None)
        }
    }

    /// Get a single task by ID
    pub async fn get_task(&self, task_id: Uuid) -> Result<Option<TaskNode>> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            RETURN t
            "#,
        )
        .param("id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("t")?;
            Ok(Some(self.node_to_task(&node)?))
        } else {
            Ok(None)
        }
    }

    /// Update a task with new values
    pub async fn update_task(
        &self,
        task_id: Uuid,
        updates: &crate::plan::models::UpdateTaskRequest,
    ) -> Result<()> {
        let mut set_clauses = Vec::new();

        if updates.title.is_some() {
            set_clauses.push("t.title = $title");
        }
        if updates.description.is_some() {
            set_clauses.push("t.description = $description");
        }
        if updates.priority.is_some() {
            set_clauses.push("t.priority = $priority");
        }
        if updates.tags.is_some() {
            set_clauses.push("t.tags = $tags");
        }
        if updates.acceptance_criteria.is_some() {
            set_clauses.push("t.acceptance_criteria = $acceptance_criteria");
        }
        if updates.affected_files.is_some() {
            set_clauses.push("t.affected_files = $affected_files");
        }
        if updates.actual_complexity.is_some() {
            set_clauses.push("t.actual_complexity = $actual_complexity");
        }
        if updates.estimated_complexity.is_some() {
            set_clauses.push("t.estimated_complexity = $estimated_complexity");
        }
        if updates.due_date.is_some() {
            set_clauses.push("t.due_date = $due_date");
        }
        if updates.estimated_minutes.is_some() {
            set_clauses.push("t.estimated_minutes = $estimated_minutes");
        }
        if updates.assigned_to.is_some() {
            set_clauses.push("t.assigned_to = $assigned_to");
        }

        if set_clauses.is_empty() {
            return Ok(());
        }

        // Always update updated_at
        set_clauses.push("t.updated_at = datetime($updated_at)");

        let cypher = format!("MATCH (t:Task {{id: $id}}) SET {}", set_clauses.join(", "));

        let mut q = query(&cypher)
            .param("id", task_id.to_string())
            .param("updated_at", chrono::Utc::now().to_rfc3339());

        if let Some(ref title) = updates.title {
            q = q.param("title", title.clone());
        }
        if let Some(ref desc) = updates.description {
            q = q.param("description", desc.clone());
        }
        if let Some(priority) = updates.priority {
            q = q.param("priority", priority as i64);
        }
        if let Some(ref tags) = updates.tags {
            q = q.param("tags", tags.clone());
        }
        if let Some(ref criteria) = updates.acceptance_criteria {
            q = q.param("acceptance_criteria", criteria.clone());
        }
        if let Some(ref files) = updates.affected_files {
            q = q.param("affected_files", files.clone());
        }
        if let Some(complexity) = updates.actual_complexity {
            q = q.param("actual_complexity", complexity as i64);
        }
        if let Some(complexity) = updates.estimated_complexity {
            q = q.param("estimated_complexity", complexity as i64);
        }
        if let Some(due) = updates.due_date {
            q = q.param("due_date", due.format("%Y-%m-%d").to_string());
        }
        if let Some(minutes) = updates.estimated_minutes {
            q = q.param("estimated_minutes", minutes as i64);
        }
        if let Some(ref assigned) = updates.assigned_to {
            q = q.param("assigned_to", assigned.clone());
        }

        self.graph.run(q).await?;
        Ok(())
    }

    /// Update pre-enrichment fields on a task (execution_context, persona, prompt_cache).
    ///
    /// Used by the pre-enrichment pipeline to cache context and prompt data
    /// so the runner can skip the expensive ContextBuilder calls.
    pub async fn update_task_enrichment(
        &self,
        task_id: Uuid,
        execution_context: Option<&str>,
        persona: Option<&str>,
        prompt_cache: Option<&str>,
    ) -> Result<()> {
        let mut set_clauses = Vec::new();

        if execution_context.is_some() {
            set_clauses.push("t.execution_context = $execution_context");
        }
        if persona.is_some() {
            set_clauses.push("t.persona = $persona");
        }
        if prompt_cache.is_some() {
            set_clauses.push("t.prompt_cache = $prompt_cache");
        }

        if set_clauses.is_empty() {
            return Ok(());
        }

        set_clauses.push("t.updated_at = datetime($updated_at)");

        let cypher = format!("MATCH (t:Task {{id: $id}}) SET {}", set_clauses.join(", "));

        let mut q = query(&cypher)
            .param("id", task_id.to_string())
            .param("updated_at", chrono::Utc::now().to_rfc3339());

        if let Some(ctx) = execution_context {
            q = q.param("execution_context", ctx.to_string());
        }
        if let Some(p) = persona {
            q = q.param("persona", p.to_string());
        }
        if let Some(pc) = prompt_cache {
            q = q.param("prompt_cache", pc.to_string());
        }

        self.graph.run(q).await?;
        Ok(())
    }

    /// Delete a task and its steps, detach its decisions (they survive, with
    /// no task), and report both.
    pub async fn delete_task(&self, task_id: Uuid) -> Result<crate::neo4j::models::TaskDeletion> {
        // Delete all steps belonging to this task. The aggregation yields one
        // row even when nothing matches, so the count is always read.
        let q = query(
            r#"
            MATCH (t:Task {id: $id})-[:HAS_STEP]->(s:Step)
            WITH collect(DISTINCT s) AS steps
            FOREACH (s IN steps | DETACH DELETE s)
            RETURN size(steps) AS steps_deleted
            "#,
        )
        .param("id", task_id.to_string());
        let mut result = self.graph.execute(q).await?;
        let steps_deleted = match result.next().await? {
            Some(row) => row.get::<i64>("steps_deleted")?.max(0) as usize,
            None => 0,
        };

        // The task's decisions survive it (issue #1189): only the
        // `(Task)-[:INFORMED_BY]->(Decision)` edge goes, the decision and its
        // AFFECTS edges stay. A decision recorded with `create_decision` has
        // NO direct project edge: its project is reached only through that
        // INFORMED_BY edge (Project -> Plan -> Task -> Decision), which every
        // project-scoped read relies on. So, BEFORE the edge goes and in the
        // SAME statement (atomic), the task's project, when it has one, is
        // linked to the decision by `HAS_DECISION` (what `create_decision_global`
        // writes when a project is given); otherwise the decision would survive
        // but vanish from its project's lists and searches. A task whose plan
        // has no project gets no such edge (there is no project to keep it in).
        // MERGE keeps it idempotent and shared with a second task's decision.
        // The decision then has no task, if this was its only one; with a second
        // INFORMED_BY task it stays linked to that one. Ids are read in the same
        // statement; the aggregation yields one row even when nothing matches.
        let q = query(
            r#"
            MATCH (t:Task {id: $id})-[r:INFORMED_BY]->(d:Decision)
            OPTIONAL MATCH (proj:Project)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t)
            WITH r, d, collect(DISTINCT proj) AS projects
            FOREACH (p IN projects | MERGE (p)-[:HAS_DECISION]->(d))
            WITH collect(r) AS links, collect(DISTINCT d.id) AS ids
            FOREACH (r IN links | DELETE r)
            RETURN ids
            "#,
        )
        .param("id", task_id.to_string());
        let mut result = self.graph.execute(q).await?;
        let detached_decision_ids = match result.next().await? {
            Some(row) => row
                .get::<Vec<String>>("ids")?
                .iter()
                .filter_map(|id| id.parse().ok())
                .collect(),
            None => Vec::new(),
        };

        // Delete the task itself
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            DETACH DELETE t
            "#,
        )
        .param("id", task_id.to_string());
        self.graph.run(q).await?;

        Ok(crate::neo4j::models::TaskDeletion {
            steps_deleted,
            deleted_decision_ids: Vec::new(),
            detached_decision_ids,
        })
    }

    /// Resolve the explicit task target, or the plan default. Never pick an
    /// arbitrary HAS_PLAN edge when the plan spans several projects.
    pub async fn get_project_for_task(&self, task_id: Uuid) -> Result<Option<ProjectNode>> {
        let q = query(
            r#"
            MATCH (p:Plan)-[:HAS_TASK]->(t:Task {id: $task_id})
            OPTIONAL MATCH (member:Project)-[:HAS_PLAN]->(p)
            WITH p, t, collect(DISTINCT member.id) AS members
            WITH p, t, members,
                 coalesce(t.execution_project_id, p.project_id,
                     CASE WHEN size(members) = 1 THEN head(members) END) AS target
            OPTIONAL MATCH (proj:Project {id: target})
            WHERE target = p.project_id OR target IN members
            RETURN target, proj, size(members) AS member_count
            "#,
        )
        .param("task_id", task_id.to_string());
        let mut result = self.graph.execute(q).await?;
        let Some(row) = result.next().await? else {
            return Ok(None);
        };
        let target: Option<String> = row.get("target")?;
        let project: Option<neo4rs::Node> = row.get("proj")?;
        let count: i64 = row.get("member_count")?;
        match (target, project) {
            (_, Some(node)) => Ok(Some(self.node_to_project(&node)?)),
            (Some(_), None) => anyhow::bail!("Task {task_id} has an invalid execution project"),
            (None, None) if count > 1 => {
                anyhow::bail!("Task {task_id} has no unambiguous default project")
            }
            _ => Ok(None),
        }
    }

    pub async fn get_task_execution_project(&self, task_id: Uuid) -> Result<Option<Uuid>> {
        let q = query("MATCH (t:Task {id: $id}) RETURN t.execution_project_id AS target")
            .param("id", task_id.to_string());
        let mut result = self.graph.execute(q).await?;
        let Some(row) = result.next().await? else {
            anyhow::bail!("Task {task_id} not found");
        };
        let target: Option<String> = row.get("target")?;
        target
            .map(|id| Uuid::parse_str(&id))
            .transpose()
            .map_err(Into::into)
    }

    pub async fn set_task_execution_project(
        &self,
        task_id: Uuid,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let q = if let Some(project_id) = project_id {
            query(
                r#"
                MATCH (p:Plan)-[:HAS_TASK]->(t:Task {id: $id}), (proj:Project {id: $project})
                WHERE (p.project_id = $project OR (proj)-[:HAS_PLAN]->(p))
                  AND NOT t.status IN ['InProgress', 'in_progress']
                SET t.execution_project_id = $project
                RETURN t.id AS id
                "#,
            ).param("project", project_id.to_string())
        } else {
            query(
                "MATCH (t:Task {id: $id}) WHERE NOT t.status IN ['InProgress', 'in_progress'] REMOVE t.execution_project_id RETURN t.id AS id",
            )
        }.param("id", task_id.to_string());
        let mut result = self.graph.execute(q).await?;
        if result.next().await?.is_none() {
            anyhow::bail!("Task {task_id} not found, running, or project not in its plan");
        }
        Ok(())
    }

    /// Get the plan UUID that owns a given task.
    pub async fn get_plan_id_for_task(&self, task_id: Uuid) -> Result<Option<Uuid>> {
        let q = query(
            r#"
            MATCH (p:Plan)-[:HAS_TASK]->(t:Task {id: $task_id})
            RETURN p.id AS plan_id
            LIMIT 1
            "#,
        )
        .param("task_id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let plan_id_str: String = row.get("plan_id")?;
            let plan_id = Uuid::parse_str(&plan_id_str)?;
            Ok(Some(plan_id))
        } else {
            Ok(None)
        }
    }

    /// Link a task to files it modifies
    pub async fn link_task_to_files(&self, task_id: Uuid, file_paths: &[String]) -> Result<()> {
        for path in file_paths {
            let q = query(
                r#"
                MATCH (t:Task {id: $task_id})
                MATCH (f:File {path: $path})
                MERGE (t)-[:MODIFIES]->(f)
                "#,
            )
            .param("task_id", task_id.to_string())
            .param("path", path.clone());

            self.graph.run(q).await?;
        }
        Ok(())
    }

    /// List all tasks across all plans with filters and pagination
    ///
    /// Returns (tasks_with_plan_info, total_count)
    #[allow(clippy::too_many_arguments)]
    pub async fn list_all_tasks_filtered(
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
    ) -> Result<(Vec<TaskWithPlan>, usize)> {
        let mut where_builder = WhereBuilder::new();
        where_builder
            .add_status_filter("t", statuses)
            .add_priority_filter("t", priority_min, priority_max)
            .add_tags_filter("t", tags)
            .add_assigned_to_filter("t", assigned_to);

        // Build plan filter if specified
        let plan_match = if plan_id.is_some() {
            "MATCH (p:Plan {id: $scope_plan_id})-[:HAS_TASK]->(t:Task)".to_string()
        } else if project_id.is_some() {
            "MATCH (proj:Project {id: $scope_project_id})-[:HAS_PLAN]->(p:Plan)-[:HAS_TASK]->(t:Task)".to_string()
        } else if workspace_slug.is_some() {
            "MATCH (w:Workspace {slug: $scope_workspace_slug})<-[:BELONGS_TO_WORKSPACE]-(proj:Project)-[:HAS_PLAN]->(p:Plan)-[:HAS_TASK]->(t:Task)".to_string()
        } else {
            "MATCH (p:Plan)-[:HAS_TASK]->(t:Task)".to_string()
        };

        let where_clause = where_builder.build();
        let order_field = match sort_by {
            Some("priority") => "COALESCE(t.priority, 0)",
            Some("title") => "t.title",
            Some("status") => "t.status",
            Some("created_at") => "t.created_at",
            Some("updated_at") => "t.updated_at",
            _ => "COALESCE(t.priority, 0) DESC, t.created_at",
        };
        let order_dir = if sort_by.is_some() && sort_order == "asc" {
            "ASC"
        } else if sort_by.is_some() {
            "DESC"
        } else {
            "" // Default ordering already includes direction
        };

        // Count query. DISTINCT, here and below: a plan linked to two projects of the
        // workspace matches twice.
        let count_cypher = format!(
            "{} {} RETURN count(DISTINCT t) AS total",
            plan_match, where_clause
        );
        let scope = |q: neo4rs::Query| {
            let q = where_builder.bind(q);
            if let Some(pid) = plan_id {
                q.param("scope_plan_id", pid.to_string())
            } else if let Some(pid) = project_id {
                q.param("scope_project_id", pid.to_string())
            } else if let Some(ws) = workspace_slug {
                q.param("scope_workspace_slug", ws.to_string())
            } else {
                q
            }
        };
        let count_result = self
            .execute_with_params(scope(query(&count_cypher)))
            .await?;
        let total: i64 = count_result
            .first()
            .and_then(|r| r.get("total").ok())
            .unwrap_or(0);

        // Data query
        let cypher = format!(
            r#"
            {}
            {}
            RETURN DISTINCT t, p.id AS plan_id, p.title AS plan_title,
                   COALESCE(p.status, '') AS plan_status
            ORDER BY {} {}, t.id
            SKIP {}
            LIMIT {}
            "#,
            plan_match, where_clause, order_field, order_dir, offset, limit
        );

        let mut result = self.graph.execute(scope(query(&cypher))).await?;
        let mut tasks = Vec::new();
        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("t")?;
            let plan_id_str: String = row.get("plan_id")?;
            let plan_title: String = row.get("plan_title")?;
            let plan_status: String = row.get("plan_status").unwrap_or_default();
            tasks.push(TaskWithPlan {
                task: self.node_to_task(&node)?,
                plan_id: plan_id_str.parse()?,
                plan_title,
                plan_status: if plan_status.is_empty() {
                    None
                } else {
                    Some(pascal_to_snake_case(&plan_status))
                },
            });
        }

        Ok((tasks, total as usize))
    }

    // ========================================================================
    // Frustration — Bio-inspired adaptive stress signal
    // ========================================================================

    /// Increment frustration score for a task by a given delta (clamped to [0, 1]).
    pub async fn increment_frustration(&self, task_id: Uuid, delta: f64) -> Result<f64> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            SET t.frustration_score = CASE
                WHEN coalesce(t.frustration_score, 0.0) + $delta > 1.0 THEN 1.0
                ELSE coalesce(t.frustration_score, 0.0) + $delta
            END
            RETURN t.frustration_score AS score
            "#,
        )
        .param("id", task_id.to_string())
        .param("delta", delta);

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            Ok(row.get::<f64>("score").unwrap_or(0.0))
        } else {
            Ok(0.0)
        }
    }

    /// Decrement frustration score for a task (clamped to 0.0 minimum).
    pub async fn decrement_frustration(&self, task_id: Uuid, delta: f64) -> Result<f64> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            SET t.frustration_score = CASE
                WHEN coalesce(t.frustration_score, 0.0) - $delta < 0.0 THEN 0.0
                ELSE coalesce(t.frustration_score, 0.0) - $delta
            END
            RETURN t.frustration_score AS score
            "#,
        )
        .param("id", task_id.to_string())
        .param("delta", delta);

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            Ok(row.get::<f64>("score").unwrap_or(0.0))
        } else {
            Ok(0.0)
        }
    }

    /// Get current frustration score for a task.
    pub async fn get_frustration(&self, task_id: Uuid) -> Result<f64> {
        let q = query(
            r#"
            MATCH (t:Task {id: $id})
            RETURN coalesce(t.frustration_score, 0.0) AS score
            "#,
        )
        .param("id", task_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            Ok(row.get::<f64>("score").unwrap_or(0.0))
        } else {
            Ok(0.0)
        }
    }

    /// Get the parent task ID for a step (via HAS_STEP relationship).
    /// Returns None if the step is not found or has no parent task.
    pub async fn get_step_parent_task_id(&self, step_id: Uuid) -> Result<Option<Uuid>> {
        let q = query(
            r#"
            MATCH (t:Task)-[:HAS_STEP]->(s:Step {id: $step_id})
            RETURN t.id AS task_id
            LIMIT 1
            "#,
        )
        .param("step_id", step_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let task_id_str: String = row.get("task_id").unwrap_or_default();
            Ok(Uuid::parse_str(&task_id_str).ok())
        } else {
            Ok(None)
        }
    }
}

/// Décode le statut d'une étape tel qu'il est stocké (`{:?}`, donc en PascalCase :
/// `InProgress`). Même conversion que `node_to_task` et que `step.rs` : sans elle,
/// `InProgress` tombait sur `Pending` et masquait une progression réellement enregistrée.
fn decode_step_status(stored: &str) -> StepStatus {
    serde_json::from_str(&format!("\"{}\"", pascal_to_snake_case(stored)))
        .unwrap_or(StepStatus::Pending)
}

#[cfg(test)]
mod step_status_decode_tests {
    use super::*;

    /// Discriminant : sur l'ancien décodeur (`to_lowercase`), `InProgress` rendait
    /// `Pending`. Chaque variante doit revenir à l'identique depuis sa forme stockée.
    #[test]
    fn every_step_status_round_trips_through_its_stored_form() {
        for status in [
            StepStatus::Pending,
            StepStatus::InProgress,
            StepStatus::Completed,
            StepStatus::Skipped,
        ] {
            assert_eq!(decode_step_status(&format!("{status:?}")), status);
        }
    }

    /// Parité avec le décodeur de statut de tâche (`node_to_task`) : même entrée,
    /// même progression lue.
    #[test]
    fn in_progress_is_read_as_in_progress_not_pending() {
        assert_eq!(decode_step_status("InProgress"), StepStatus::InProgress);
        assert_ne!(decode_step_status("InProgress"), StepStatus::Pending);
    }

    /// Une valeur inconnue garde le repli `Pending` (comportement inchangé).
    #[test]
    fn unknown_stored_value_falls_back_to_pending() {
        assert_eq!(decode_step_status("Bogus"), StepStatus::Pending);
        assert_eq!(decode_step_status(""), StepStatus::Pending);
    }
}

/// Fragment `ORDER BY` fixe d'un champ et d'un sens. Seuls ces fragments entrent dans la
/// requête : aucun texte client. Null : `Priorite` vaut 0. `due_date` absente est stockée
/// sous NULL ou `''` : `coalesce(x, '') = ''` les réunit, et elles passent APRÈS les valeurs
/// dans les deux sens (décision PO « absents toujours derniers »). `updated_at` est un
/// datetime natif (jamais `''`) : `x IS NULL ASC` suffit, nuls avant les valeurs.
fn fragment_tri(champ: ChampTri, sens: SensTri) -> &'static str {
    use ChampTri::*;
    use SensTri::*;
    match (champ, sens) {
        (Priorite, Asc) => "COALESCE(t.priority, 0) ASC",
        (Priorite, Desc) => "COALESCE(t.priority, 0) DESC",
        (DateEcheance, Asc) => "(coalesce(t.due_date, '') = '') ASC, coalesce(t.due_date, '') ASC",
        (DateEcheance, Desc) => {
            "(coalesce(t.due_date, '') = '') ASC, coalesce(t.due_date, '') DESC"
        }
        (CreeLe, Asc) => "t.created_at ASC",
        (CreeLe, Desc) => "t.created_at DESC",
        (MisAJourLe, Asc) => "t.updated_at IS NULL ASC, t.updated_at ASC",
        (MisAJourLe, Desc) => "t.updated_at IS NULL ASC, t.updated_at DESC",
    }
}

/// Requête unique de `list_plan_tasks_scoped`, construite à partir de fragments fixes.
/// Zéro ligne = portée invisible. `WITH DISTINCT p, t` supprime les doublons de lignes
/// (plusieurs `HAS_TASK` entre le même plan et la même tâche) AVANT le tri et le total.
fn cypher_plan_tasks_scoped(tri: &TriTaches) -> String {
    let mut ordre: Vec<&str> = tri
        .effectives()
        .into_iter()
        .map(|(champ, sens)| fragment_tri(champ, sens))
        .collect();
    ordre.push("t.id ASC");
    format!(
        r#"
    MATCH (proj:Project {{id: $project_id}})
    MATCH (p:Plan {{id: $plan_id}})
    WHERE p.project_id = $project_id OR (proj)-[:HAS_PLAN]->(p)
    WITH DISTINCT p
    OPTIONAL MATCH (p)-[:HAS_TASK]->(t:Task)
    WITH DISTINCT p, t
    WITH p, t ORDER BY {ordre}
    WITH p, collect(t) AS tasks
    WITH tasks, size(tasks) AS total
    WITH tasks, total,
         CASE WHEN $debut < total THEN $debut ELSE total END AS premier,
         CASE WHEN $fin < total THEN $fin ELSE total END AS dernier
    RETURN total, tasks[premier..dernier] AS page
"#,
        ordre = ordre.join(", ")
    )
}

/// Bornes `[debut, fin)` de la page, en `i64` (type des entiers Cypher), sans
/// débordement : un décalage ou une limite hors plage se saturent à `i64::MAX`, et
/// `fin >= debut` toujours.
fn bornes_page(limite: usize, decalage: usize) -> (i64, i64) {
    let debut = i64::try_from(decalage).unwrap_or(i64::MAX);
    let fin = debut.saturating_add(i64::try_from(limite).unwrap_or(i64::MAX));
    (debut, fin)
}

#[cfg(test)]
mod portee_tests {
    use super::*;

    #[test]
    fn bornes_sans_debordement() {
        assert_eq!(bornes_page(50, 100), (100, 150));
        assert_eq!(bornes_page(0, 7), (7, 7));
        assert_eq!(bornes_page(usize::MAX, usize::MAX), (i64::MAX, i64::MAX));
        assert_eq!(bornes_page(10, usize::MAX), (i64::MAX, i64::MAX));
    }

    #[test]
    fn ordre_par_defaut_est_l_historique_po() {
        let c = cypher_plan_tasks_scoped(&TriTaches::default());
        assert!(c.contains(
            "WITH p, t ORDER BY COALESCE(t.priority, 0) DESC, t.created_at ASC, t.id ASC"
        ));
    }

    #[test]
    fn nuls_passes_avant_les_valeurs_dans_les_deux_sens() {
        for sens in [SensTri::Asc, SensTri::Desc] {
            let tri = TriTaches {
                cles: vec![(ChampTri::DateEcheance, sens)],
            };
            let c = cypher_plan_tasks_scoped(&tri);
            assert!(
                c.contains("(coalesce(t.due_date, '') = '') ASC, coalesce(t.due_date, '') "),
                "{sens:?}"
            );
            assert!(c.contains("t.id ASC"), "id en dernier recours");
        }
    }

    #[test]
    fn cles_repetees_ignorees_la_premiere_compte() {
        let tri = TriTaches {
            cles: vec![
                (ChampTri::CreeLe, SensTri::Desc),
                (ChampTri::CreeLe, SensTri::Asc),
            ],
        };
        assert_eq!(tri.effectives(), vec![(ChampTri::CreeLe, SensTri::Desc)]);
    }

    #[test]
    fn requete_dedoublonne_avant_tri_et_total() {
        let c = cypher_plan_tasks_scoped(&TriTaches::default());
        assert!(c.contains("WITH DISTINCT p, t"));
        assert!(c.contains("size(tasks) AS total"));
        // Les deux bornes sont ramenées à `total` avant la découpe (Neo4j 5.26 rejette
        // les indices hors plage, y compris usize::MAX converti en i64::MAX).
        assert!(c.contains("CASE WHEN $debut < total THEN $debut ELSE total END"));
        assert!(c.contains("CASE WHEN $fin < total THEN $fin ELSE total END"));
        assert!(c.contains("tasks[premier..dernier] AS page"));
        assert!(c.contains("p.project_id = $project_id OR (proj)-[:HAS_PLAN]->(p)"));
    }

    #[test]
    fn aucun_texte_client_dans_la_requete() {
        // Toute clé passe par un fragment fixe : seuls les paramètres sont libres.
        let tri = TriTaches {
            cles: vec![
                (ChampTri::MisAJourLe, SensTri::Desc),
                (ChampTri::Priorite, SensTri::Asc),
            ],
        };
        let c = cypher_plan_tasks_scoped(&tri);
        let params: Vec<&str> = c
            .split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'))
            .filter(|m| m.starts_with('$'))
            .collect();
        for p in params {
            assert!(
                ["$project_id", "$plan_id", "$debut", "$fin"].contains(&p),
                "paramètre inattendu {p}"
            );
        }
        assert!(c.contains(
            "t.updated_at IS NULL ASC, t.updated_at DESC, COALESCE(t.priority, 0) ASC, t.id ASC"
        ));
    }
}
