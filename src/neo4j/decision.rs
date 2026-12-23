//! Neo4j Decision operations
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::Neo4jClient;
use super::models::*;
use crate::notes::models::EntityType;
use anyhow::Result;
use neo4rs::query;
use std::str::FromStr;
use uuid::Uuid;

/// The one traversal from a decision to its project, binding `d` and `proj`.
///
/// Two ways a decision belongs to a project, in ONE pattern (a variable-length
/// union over the four edge types, 1 to 3 hops):
/// - through its task: `(Project)-[:HAS_PLAN]->(Plan)-[:HAS_TASK]->(Task)-[:INFORMED_BY]->(Decision)`
///   — a plan is attached to its project by `HAS_PLAN` (no `(Plan)-[:BELONGS_TO]->(Project)`
///   edge is ever written, and a task carries no `plan_id` property: a filter written
///   that way matched nothing);
/// - directly: `(Project)-[:HAS_DECISION]->(Decision)`, written by
///   [`Neo4jClient::create_decision_global`] for a decision recorded with no task but
///   a project. Before this edge the project of such a decision lived only in its
///   search document, and every project-scoped read missed it.
///
/// No other chain of these types reaches a `Decision` from a `Project` in 1–3 hops
/// (`HAS_DECISION` is written from a Project only, `INFORMED_BY` from a Task only), so
/// the union adds no spurious path.
pub(crate) const DECISION_PROJECT_PATH: &str =
    "(proj:Project)-[:HAS_DECISION|HAS_PLAN|HAS_TASK|INFORMED_BY*1..3]->(d:Decision)";

/// Map a client-supplied entity type to its Neo4j label. The label is spliced
/// into the Cypher (labels cannot be parameters), so anything that is not a
/// known [`EntityType`] is rejected rather than interpolated.
pub(crate) fn safe_entity_label(entity_type: &str) -> Result<&'static str> {
    EntityType::from_str(entity_type)
        .map(|t| t.neo4j_label())
        .map_err(|e| {
            anyhow::anyhow!(
                "invalid entity_type '{}': {}",
                entity_type.escape_debug(),
                e
            )
        })
}

/// What an entity is matched with: a relative path from a whole component on (`a.rs` is not the
/// end of `data.rs`).
fn matched_path(entity_id: &str, relative: bool) -> String {
    match relative {
        true => format!("/{entity_id}"),
        false => entity_id.to_string(),
    }
}

impl Neo4jClient {
    // ========================================================================
    // Decision operations
    // ========================================================================

    /// Deserialize a DecisionNode from a neo4rs::Node.
    pub(crate) fn node_to_decision(node: &neo4rs::Node) -> Result<DecisionNode> {
        Ok(DecisionNode {
            id: node.get::<String>("id")?.parse()?,
            description: node.get("description")?,
            rationale: node.get("rationale")?,
            alternatives: node.get::<Vec<String>>("alternatives").unwrap_or_default(),
            chosen_option: node
                .get::<String>("chosen_option")
                .ok()
                .filter(|s| !s.is_empty()),
            decided_by: node.get::<String>("decided_by").ok().unwrap_or_default(),
            decided_at: node
                .get::<String>("decided_at")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(chrono::Utc::now),
            status: node
                .get::<String>("status")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(DecisionStatus::Accepted),
            // Embeddings are not loaded by default (too large for list queries).
            // Use get_decision_embedding() for explicit retrieval.
            embedding: None,
            embedding_model: node.get::<String>("embedding_model").ok(),
            scar_intensity: node.get("scar_intensity").unwrap_or(0.0),
            sharing_consent: node
                .get::<String>("sharing_consent")
                .ok()
                .map(|s| crate::episodes::distill_models::SharingConsent::from_db_str(&s))
                .unwrap_or_default(),
        })
    }

    /// Record a decision
    pub async fn create_decision(&self, task_id: Uuid, decision: &DecisionNode) -> Result<()> {
        let q = query(
            r#"
            MATCH (t:Task {id: $task_id})
            CREATE (d:Decision {
                id: $id,
                description: $description,
                rationale: $rationale,
                alternatives: $alternatives,
                chosen_option: $chosen_option,
                decided_by: $decided_by,
                decided_at: datetime($decided_at),
                status: $status,
                sharing_consent: $sharing_consent
            })
            CREATE (t)-[:INFORMED_BY]->(d)
            RETURN d.id AS created_id
            "#,
        )
        .param("task_id", task_id.to_string())
        .param("id", decision.id.to_string())
        .param("description", decision.description.clone())
        .param("rationale", decision.rationale.clone())
        .param("alternatives", decision.alternatives.clone())
        .param(
            "chosen_option",
            decision.chosen_option.clone().unwrap_or_default(),
        )
        .param("decided_by", decision.decided_by.clone())
        .param("decided_at", decision.decided_at.to_rfc3339())
        .param("status", decision.status.to_string())
        .param(
            "sharing_consent",
            decision.sharing_consent.as_db_str().to_string(),
        );

        let mut result = self.graph.execute(q).await?;
        if result.next().await?.is_none() {
            anyhow::bail!(
                "Failed to create decision: Task {} not found in Neo4j",
                task_id
            );
        }
        Ok(())
    }

    /// Record a decision attached to no task.
    ///
    /// Unlike [`create_decision`], there is no task to link: the node is created
    /// on its own. This is the path for a choice made outside any plan; the
    /// task-bound path keeps its integrity check (bug 3693617b).
    ///
    /// With a `project_id`, the decision is attached to the project by a direct
    /// `(Project)-[:HAS_DECISION]->(Decision)` edge, the second branch of
    /// [`DECISION_PROJECT_PATH`]: it is then read wherever the project's decisions
    /// are (list by status, timeline, project graph, vector search, backfill). A
    /// project that does not exist is an error — an identifier that names nothing is
    /// not a scope — and nothing is created.
    pub async fn create_decision_global(
        &self,
        decision: &DecisionNode,
        project_id: Option<Uuid>,
    ) -> Result<()> {
        let cypher = if project_id.is_some() {
            r#"
            MATCH (p:Project {id: $project_id})
            CREATE (d:Decision {
                id: $id,
                description: $description,
                rationale: $rationale,
                alternatives: $alternatives,
                chosen_option: $chosen_option,
                decided_by: $decided_by,
                decided_at: datetime($decided_at),
                status: $status,
                sharing_consent: $sharing_consent
            })
            CREATE (p)-[:HAS_DECISION]->(d)
            RETURN d.id AS created_id
            "#
        } else {
            r#"
            CREATE (d:Decision {
                id: $id,
                description: $description,
                rationale: $rationale,
                alternatives: $alternatives,
                chosen_option: $chosen_option,
                decided_by: $decided_by,
                decided_at: datetime($decided_at),
                status: $status,
                sharing_consent: $sharing_consent
            })
            RETURN d.id AS created_id
            "#
        };
        let mut q = query(cypher).param("id", decision.id.to_string());
        if let Some(pid) = project_id {
            q = q.param("project_id", pid.to_string());
        }
        let q = q
            .param("description", decision.description.clone())
            .param("rationale", decision.rationale.clone())
            .param("alternatives", decision.alternatives.clone())
            .param(
                "chosen_option",
                decision.chosen_option.clone().unwrap_or_default(),
            )
            .param("decided_by", decision.decided_by.clone())
            .param("decided_at", decision.decided_at.to_rfc3339())
            .param("status", decision.status.to_string())
            .param(
                "sharing_consent",
                decision.sharing_consent.as_db_str().to_string(),
            );

        let mut result = self.graph.execute(q).await?;
        if result.next().await?.is_none() {
            match project_id {
                Some(pid) => anyhow::bail!(
                    "Failed to create decision: Project {} not found in Neo4j",
                    pid
                ),
                None => anyhow::bail!("Failed to create decision: nothing was created"),
            }
        }
        Ok(())
    }

    /// Get a single decision by ID
    pub async fn get_decision(&self, decision_id: Uuid) -> Result<Option<DecisionNode>> {
        let q = query(
            r#"
            MATCH (d:Decision {id: $id})
            RETURN d
            "#,
        )
        .param("id", decision_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            Ok(Some(Self::node_to_decision(&node)?))
        } else {
            Ok(None)
        }
    }

    /// Update a decision
    pub async fn update_decision(
        &self,
        decision_id: Uuid,
        description: Option<String>,
        rationale: Option<String>,
        chosen_option: Option<String>,
        status: Option<DecisionStatus>,
    ) -> Result<()> {
        let mut set_clauses = vec![];
        if description.is_some() {
            set_clauses.push("d.description = $description");
        }
        if rationale.is_some() {
            set_clauses.push("d.rationale = $rationale");
        }
        if chosen_option.is_some() {
            set_clauses.push("d.chosen_option = $chosen_option");
        }
        if status.is_some() {
            set_clauses.push("d.status = $status");
        }

        if set_clauses.is_empty() {
            return Ok(());
        }

        let cypher = format!(
            "MATCH (d:Decision {{id: $id}}) SET {}",
            set_clauses.join(", ")
        );

        let mut q = query(&cypher).param("id", decision_id.to_string());
        if let Some(description) = description {
            q = q.param("description", description);
        }
        if let Some(rationale) = rationale {
            q = q.param("rationale", rationale);
        }
        if let Some(chosen_option) = chosen_option {
            q = q.param("chosen_option", chosen_option);
        }
        if let Some(status) = status {
            q = q.param("status", status.to_string());
        }

        self.graph.run(q).await?;
        Ok(())
    }

    /// Delete a decision
    pub async fn delete_decision(&self, decision_id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (d:Decision {id: $id})
            DETACH DELETE d
            "#,
        )
        .param("id", decision_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Get decisions related to an entity.
    ///
    /// Finds decisions connected via:
    /// 1. Direct (Decision)-[:AFFECTS]->(entity) — if AFFECTS relations exist (P3)
    /// 2. Indirect via task linkage — (Task)-[:INFORMED_BY]->(Decision): those of the task
    ///    itself for a Task, those of the tasks whose affected_files mention the path for a File
    ///
    /// Returns up to `limit` decisions ordered by decided_at DESC.
    pub async fn get_decisions_for_entity(
        &self,
        entity_type: &str,
        entity_id: &str,
        limit: u32,
    ) -> Result<Vec<DecisionNode>> {
        // entity_type ends up in a label position: only a known label may pass.
        let entity_type = safe_entity_label(entity_type)?;
        // Try both direct AFFECTS and indirect via task affected_files.
        // For File entities with relative paths, use ENDS WITH matching
        // since Neo4j stores absolute paths.
        let is_relative_file = entity_type == "File" && !entity_id.starts_with('/');
        let match_field = if entity_type == "File" { "path" } else { "id" };

        let (target_clause, match_value) = if is_relative_file {
            let suffix = format!("/{}", entity_id);
            (
                format!(
                    "OPTIONAL MATCH (d1:Decision)-[:AFFECTS]->(target:{})\n            WHERE target.{} ENDS WITH $entity_id",
                    entity_type, match_field
                ),
                suffix,
            )
        } else {
            (
                format!(
                    "OPTIONAL MATCH (d1:Decision)-[:AFFECTS]->(target:{} {{{}: $entity_id}})",
                    entity_type, match_field
                ),
                entity_id.to_string(),
            )
        };

        // For affected_files (Path 2), also handle relative paths:
        // affected_files typically stores relative paths, so check both
        // exact match and suffix match to cover all cases. A relative one names a file
        // of the project of its task.
        let affected_files_clause = if entity_type == "Task" {
            "WHERE t.id = $entity_id"
        } else if is_relative_file {
            "WHERE $entity_id_raw IN t.affected_files\n               OR ANY(af IN t.affected_files WHERE af ENDS WITH $entity_id)"
        } else {
            r#"WHERE $entity_id IN t.affected_files
               OR (ANY(af IN t.affected_files WHERE $entity_id ENDS WITH '/' + af)
                   AND EXISTS {
                       MATCH (t)<-[:HAS_TASK]-(:Plan)<-[:HAS_PLAN]-(:Project)
                             -[:CONTAINS]->(:File {path: $entity_id})
                   })"#
        };

        let cypher = format!(
            r#"
            // Path 1: Direct AFFECTS relation (P3 — may not exist yet)
            {}
            WITH collect(DISTINCT d1) AS direct_decisions

            // Path 2: Indirect via Task affected_files containing entity_id
            OPTIONAL MATCH (t:Task)-[:INFORMED_BY]->(d2:Decision)
            {}
            WITH direct_decisions, collect(DISTINCT d2) AS indirect_decisions

            // Merge and deduplicate
            WITH [d IN direct_decisions + indirect_decisions WHERE d IS NOT NULL] AS all_decisions
            UNWIND all_decisions AS d
            WITH DISTINCT d
            RETURN d
            ORDER BY d.decided_at DESC, d.id DESC
            LIMIT $limit
            "#,
            target_clause, affected_files_clause,
        );

        let mut q = query(&cypher)
            .param("entity_id", match_value)
            .param("limit", limit as i64);

        // Add raw entity_id param for affected_files matching with relative paths
        if is_relative_file {
            q = q.param("entity_id_raw", entity_id.to_string());
        }

        let mut result = self.graph.execute(q).await?;
        let mut decisions = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            decisions.push(Self::node_to_decision(&node)?);
        }

        Ok(decisions)
    }

    /// Store a vector embedding on a Decision node.
    ///
    /// Uses `db.create.setNodeVectorProperty` to ensure the correct type
    /// for the HNSW vector index. Also stores the model name for traceability.
    pub async fn set_decision_embedding(
        &self,
        decision_id: Uuid,
        embedding: &[f32],
        model: &str,
    ) -> Result<()> {
        let embedding_f64: Vec<f64> = embedding.iter().map(|&x| x as f64).collect();

        let q = query(
            r#"
            MATCH (d:Decision {id: $id})
            CALL db.create.setNodeVectorProperty(d, 'embedding', $embedding)
            SET d.embedding_model = $model,
                d.embedded_at = datetime()
            "#,
        )
        .param("id", decision_id.to_string())
        .param("embedding", embedding_f64)
        .param("model", model.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Retrieve the stored vector embedding for a Decision node.
    ///
    /// Returns None if the decision has no embedding (not yet embedded).
    pub async fn get_decision_embedding(&self, decision_id: Uuid) -> Result<Option<Vec<f32>>> {
        let q = query(
            r#"
            MATCH (d:Decision {id: $id})
            WHERE d.embedding IS NOT NULL
            RETURN d.embedding AS embedding
            "#,
        )
        .param("id", decision_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let embedding_f64: Vec<f64> = row.get("embedding")?;
            let embedding_f32: Vec<f32> = embedding_f64.iter().map(|&x| x as f32).collect();
            Ok(Some(embedding_f32))
        } else {
            Ok(None)
        }
    }

    /// Get all decisions with their linked task_id.
    /// Used by the reindex command to rebuild MeiliSearch from Neo4j.
    pub async fn get_all_decisions_with_task_id(&self) -> Result<Vec<(DecisionNode, Uuid)>> {
        let q = query(
            r#"
            MATCH (t:Task)-[:INFORMED_BY]->(d:Decision)
            RETURN d, t.id AS task_id
            ORDER BY d.decided_at DESC, d.id DESC
            "#,
        );

        let mut result = self.graph.execute(q).await?;
        let mut decisions = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            let task_id_str: String = row.get("task_id")?;
            if let (Ok(decision), Ok(task_id)) =
                (Self::node_to_decision(&node), task_id_str.parse::<Uuid>())
            {
                decisions.push((decision, task_id));
            }
        }

        Ok(decisions)
    }

    /// Get all Decision IDs that have no embedding yet.
    /// Used by the backfill command.
    pub async fn get_decisions_without_embedding(&self) -> Result<Vec<(Uuid, String, String)>> {
        let q = query(
            r#"
            MATCH (d:Decision)
            WHERE d.embedding IS NULL
            RETURN d.id AS id, d.description AS description, d.rationale AS rationale
            "#,
        );

        let mut result = self.graph.execute(q).await?;
        let mut decisions = Vec::new();

        while let Some(row) = result.next().await? {
            let id: String = row.get("id")?;
            let description: String = row.get::<String>("description").unwrap_or_default();
            let rationale: String = row.get::<String>("rationale").unwrap_or_default();
            if let Ok(uuid) = id.parse::<Uuid>() {
                decisions.push((uuid, description, rationale));
            }
        }

        Ok(decisions)
    }

    /// Semantic search over Decision embeddings using Neo4j vector index.
    ///
    /// Returns decisions ordered by cosine similarity to the query embedding.
    /// When `project_id` is provided, fetches `limit * 3` results from the global
    /// vector index and filters post-query (the index is global, not project-scoped).
    pub async fn search_decisions_by_vector(
        &self,
        query_embedding: &[f32],
        limit: usize,
        project_id: Option<&str>,
    ) -> Result<Vec<(DecisionNode, f64)>> {
        self.capabilities()
            .require("Neo4j", Capability::VectorSearch)?;
        let embedding_f64: Vec<f64> = query_embedding.iter().map(|&x| x as f64).collect();

        // When filtering by project, overfetch x3 then filter post-query
        let fetch_limit = if project_id.is_some() {
            limit * 3
        } else {
            limit
        };

        let cypher = if project_id.is_some() {
            // Filter by project through the one decision→project traversal
            // (an EXISTS: a decision informing several tasks is one row).
            format!(
                r#"
            CALL db.index.vector.queryNodes('decision_embedding', $fetch_limit, $embedding)
            YIELD node AS d, score
            WHERE EXISTS {{ MATCH {DECISION_PROJECT_PATH} WHERE proj.id = $project_id }}
            RETURN d, score
            ORDER BY score DESC, d.id DESC
            LIMIT $limit
            "#
            )
        } else {
            r#"
            CALL db.index.vector.queryNodes('decision_embedding', $fetch_limit, $embedding)
            YIELD node AS d, score
            RETURN d, score
            ORDER BY score DESC, d.id DESC
            "#
            .to_string()
        };

        let mut q = query(&cypher)
            .param("fetch_limit", fetch_limit as i64)
            .param("limit", limit as i64)
            .param("embedding", embedding_f64);

        if let Some(pid) = project_id {
            q = q.param("project_id", pid.to_string());
        }

        let mut result = self.graph.execute(q).await?;
        let mut results = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            let score: f64 = row.get("score")?;
            results.push((Self::node_to_decision(&node)?, score));
        }

        Ok(results)
    }

    /// Get decisions that AFFECT a given entity (reverse AFFECTS lookup).
    ///
    /// Finds decisions connected via `(Decision)-[:AFFECTS]->(entity)`.
    /// Defaults to status_filter = "accepted" when not specified.
    pub async fn get_decisions_affecting(
        &self,
        entity_type: &str,
        entity_id: &str,
        status_filter: Option<&str>,
    ) -> Result<Vec<DecisionNode>> {
        let status = status_filter.unwrap_or("accepted");
        // entity_type ends up in a label position: only a known label may pass.
        let entity_type = safe_entity_label(entity_type)?;

        let relative = entity_type == "File" && !entity_id.starts_with('/');
        let entity_id = matched_path(entity_id, relative);
        let cypher = if relative {
            format!(
                r#"
                MATCH (d:Decision)-[:AFFECTS]->(e:{}) WHERE e.path ENDS WITH $entity_id
                AND ($status IS NULL OR d.status = $status)
                RETURN DISTINCT d
                ORDER BY d.decided_at DESC, d.id DESC
                "#,
                entity_type
            )
        } else {
            let match_field = if entity_type == "File" { "path" } else { "id" };
            format!(
                r#"
                MATCH (d:Decision)-[:AFFECTS]->(e:{} {{{}: $entity_id}})
                WHERE ($status IS NULL OR d.status = $status)
                RETURN d
                ORDER BY d.decided_at DESC, d.id DESC
                "#,
                entity_type, match_field
            )
        };

        let q = query(&cypher)
            .param("entity_id", entity_id)
            .param("status", status.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut decisions = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            decisions.push(Self::node_to_decision(&node)?);
        }

        Ok(decisions)
    }

    // ========================================================================
    // AFFECTS relations (Decision → Entity)
    // ========================================================================

    /// Get the project ID for a decision (traverses Decision←Task←Plan←Project).
    ///
    /// Returns `None` if the decision or project chain doesn't exist.
    pub async fn get_decision_project_id(&self, decision_id: Uuid) -> Result<Option<String>> {
        Ok(self
            .get_decision_project_ids(&[decision_id])
            .await?
            .remove(&decision_id)
            .map(|p| p.to_string()))
    }

    /// Project of each decision, in ONE query (`UNWIND`), through the one
    /// traversal every decision→project lookup uses
    /// ([`DECISION_PROJECT_PATH`]). A decision whose plan has no project (or
    /// an unknown id) is absent from the map: its project is not verifiable.
    /// A decision informing tasks of several projects maps to the smallest
    /// project id (deterministic; same rule as the mock).
    pub async fn get_decision_project_ids(
        &self,
        decision_ids: &[Uuid],
    ) -> Result<std::collections::HashMap<Uuid, Uuid>> {
        let mut out = std::collections::HashMap::new();
        if decision_ids.is_empty() {
            return Ok(out);
        }
        let ids: Vec<String> = decision_ids.iter().map(|id| id.to_string()).collect();
        let cypher = format!(
            r#"
            UNWIND $ids AS did
            MATCH {DECISION_PROJECT_PATH}
            WHERE d.id = did
            WITH did, min(proj.id) AS project_id
            RETURN did, project_id
            "#
        );
        let q = query(&cypher).param("ids", ids);
        let mut result = self.graph.execute(q).await?;
        while let Some(row) = result.next().await? {
            let did: String = row.get("did")?;
            let pid: String = row.get("project_id")?;
            if let (Ok(d), Ok(p)) = (Uuid::parse_str(&did), Uuid::parse_str(&pid)) {
                out.insert(d, p);
            }
        }
        Ok(out)
    }

    /// Create an AFFECTS relation from a Decision to any entity in the graph.
    ///
    /// `entity_type` is parsed via [`EntityType::from_str`] so callers may pass
    /// the snake_case MCP convention (`"file"`, `"workspace_milestone"`) or the
    /// PascalCase Neo4j label form (`"File"`, `"WorkspaceMilestone"`) —
    /// internally we always use the canonical [`EntityType::neo4j_label`] to
    /// build the Cypher.
    ///
    /// The entity is matched by [`EntityType::match_property`] (`path` for
    /// `File`, `hash` for `Commit`, `id` for everything else). For `File`
    /// targets, a relative `entity_id` (not starting with `/`) is matched via
    /// `ENDS WITH` against the stored absolute path, preserving the previous
    /// behaviour for convenience.
    ///
    /// Returns `Err` if `entity_type` is not a recognized variant, or if the
    /// Decision and entity could not both be matched in the graph (previously
    /// this case was a silent no-op which made the AFFECTS edge an
    /// unverifiable claim — see the R\* RFC `19b89465`).
    pub async fn add_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        impact_description: Option<&str>,
    ) -> Result<()> {
        let etype = EntityType::from_str(entity_type)
            .map_err(|e| anyhow::anyhow!("add_decision_affects: invalid entity_type: {e}"))?;
        let label = etype.neo4j_label();
        let match_field = etype.match_property();

        let relative = matches!(etype, EntityType::File) && !entity_id.starts_with('/');
        let cypher = if relative {
            // Relative path: match against full absolute paths via ENDS WITH.
            format!(
                r#"
                MATCH (d:Decision {{id: $did}})
                MATCH (e:{label}) WHERE e.path ENDS WITH $eid
                MERGE (d)-[r:AFFECTS]->(e)
                SET r.impact_description = $desc,
                    r.created_at = datetime()
                RETURN d.id AS did, e.path AS matched
                "#,
            )
        } else {
            format!(
                r#"
                MATCH (d:Decision {{id: $did}})
                MATCH (e:{label} {{{match_field}: $eid}})
                MERGE (d)-[r:AFFECTS]->(e)
                SET r.impact_description = $desc,
                    r.created_at = datetime()
                RETURN d.id AS did, e.{match_field} AS matched
                "#,
            )
        };

        let q = query(&cypher)
            .param("did", decision_id.to_string())
            .param("eid", matched_path(entity_id, relative))
            .param("desc", impact_description.unwrap_or("").to_string());

        let mut result = self.graph.execute(q).await?;
        if result.next().await?.is_none() {
            anyhow::bail!(
                "add_decision_affects: no matching {} found for {} (the decision {} or the target entity does not exist in the graph)",
                label,
                entity_id,
                decision_id,
            );
        }
        Ok(())
    }

    /// Remove an AFFECTS relation from a Decision to an entity.
    ///
    /// Symmetric to [`Self::add_decision_affects`]: `entity_type` accepts both
    /// MCP snake_case and Neo4j PascalCase forms, and the function returns
    /// `Err` if `entity_type` is unknown or if no matching AFFECTS edge exists
    /// (so callers can distinguish "nothing to remove" from "successfully
    /// removed").
    pub async fn remove_decision_affects(
        &self,
        decision_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<()> {
        let etype = EntityType::from_str(entity_type)
            .map_err(|e| anyhow::anyhow!("remove_decision_affects: invalid entity_type: {e}"))?;
        let label = etype.neo4j_label();
        let match_field = etype.match_property();

        let relative = matches!(etype, EntityType::File) && !entity_id.starts_with('/');
        let cypher = if relative {
            format!(
                r#"
                MATCH (d:Decision {{id: $did}})-[r:AFFECTS]->(e:{label}) WHERE e.path ENDS WITH $eid
                DELETE r
                RETURN count(r) AS removed
                "#,
            )
        } else {
            format!(
                r#"
                MATCH (d:Decision {{id: $did}})-[r:AFFECTS]->(e:{label} {{{match_field}: $eid}})
                DELETE r
                RETURN count(r) AS removed
                "#,
            )
        };

        let q = query(&cypher)
            .param("did", decision_id.to_string())
            .param("eid", matched_path(entity_id, relative));

        let mut result = self.graph.execute(q).await?;
        match result.next().await? {
            Some(row) => {
                let removed: i64 = row.get("removed").unwrap_or(0);
                if removed == 0 {
                    anyhow::bail!(
                        "remove_decision_affects: no AFFECTS edge from decision {} to {} {}",
                        decision_id,
                        label,
                        entity_id,
                    );
                }
                Ok(())
            }
            None => anyhow::bail!(
                "remove_decision_affects: query returned no rows (decision {} or {} {} likely missing)",
                decision_id,
                label,
                entity_id,
            ),
        }
    }

    /// List all entities affected by a Decision.
    ///
    /// Returns tuples of (entity_type, entity_id, impact_description).
    pub async fn list_decision_affects(&self, decision_id: Uuid) -> Result<Vec<AffectsRelation>> {
        let q = query(
            r#"
            MATCH (d:Decision {id: $did})-[r:AFFECTS]->(e)
            RETURN labels(e)[0] AS entity_type,
                   coalesce(e.path, e.id, e.hash) AS entity_id,
                   coalesce(e.name, e.path, e.id, e.hash) AS entity_name,
                   r.impact_description AS impact_description
            ORDER BY entity_type, entity_id
            "#,
        )
        .param("did", decision_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut affects = Vec::new();

        while let Some(row) = result.next().await? {
            affects.push(AffectsRelation {
                entity_type: row.get::<String>("entity_type").unwrap_or_default(),
                entity_id: row.get::<String>("entity_id").unwrap_or_default(),
                entity_name: row.get::<String>("entity_name").ok(),
                impact_description: row
                    .get::<String>("impact_description")
                    .ok()
                    .filter(|s| !s.is_empty()),
            });
        }

        Ok(affects)
    }

    // ========================================================================
    // Decision Timeline
    // ========================================================================

    /// Get a timeline of decisions, optionally filtered by task and date range.
    ///
    /// ONE entry per decision, by `decided_at` descending: the decisions it
    /// supersedes, the nearest first (then the latest), and the latest of those
    /// that supersede it. (A decision came back once per path of its chain, and
    /// once per decision superseding it.)
    ///
    /// The task is optional on the decision too: a decision recorded with no task
    /// (`create_decision_global`) is in the timeline unless a `task_id` filter asks
    /// for one task's decisions. (It used to be excluded by a mandatory `MATCH` on
    /// the task.)
    pub async fn get_decision_timeline(
        &self,
        task_id: Option<Uuid>,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Vec<DecisionTimelineEntry>> {
        let mut where_clauses = Vec::new();
        if task_id.is_some() {
            where_clauses.push("t.id = $task_id".to_string());
        }
        if from.is_some() {
            where_clauses.push("d.decided_at >= datetime($from)".to_string());
        }
        if to.is_some() {
            where_clauses.push("d.decided_at <= datetime($to)".to_string());
        }

        let where_clause = if where_clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", where_clauses.join(" AND "))
        };

        let cypher = format!(
            r#"
            MATCH (d:Decision)
            OPTIONAL MATCH (t:Task)-[:INFORMED_BY]->(d)
            WITH d, t
            {}
            WITH DISTINCT d
            OPTIONAL MATCH chain = (d)-[:SUPERSEDES*]->(old:Decision)
            WHERE old <> d
            WITH d, old, min(length(chain)) AS depth
            ORDER BY depth, old.decided_at DESC, old.id DESC
            WITH d, collect(old.id) AS chain_ids
            OPTIONAL MATCH (newer:Decision)-[:SUPERSEDES]->(d)
            WITH d, chain_ids, newer
            ORDER BY newer.decided_at DESC, newer.id DESC
            WITH d, chain_ids, head(collect(newer.id)) AS superseded_by
            RETURN d, chain_ids, superseded_by
            ORDER BY d.decided_at DESC, d.id DESC
            "#,
            where_clause
        );

        let mut q = query(&cypher);
        if let Some(tid) = task_id {
            q = q.param("task_id", tid.to_string());
        }
        if let Some(f) = from {
            q = q.param("from", f.to_string());
        }
        if let Some(t) = to {
            q = q.param("to", t.to_string());
        }

        let mut result = self.graph.execute(q).await?;
        let mut entries = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            // The timeline now reaches every decision, including ones no task informs:
            // a node that cannot be decoded (a property missing) is skipped and logged,
            // it does not take the whole timeline down.
            let decision = match Self::node_to_decision(&node) {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!(
                        decision_id = %node.get::<String>("id").unwrap_or_default(),
                        error = %e,
                        "decision left out of the timeline: it cannot be decoded"
                    );
                    continue;
                }
            };

            let chain_ids: Vec<Uuid> = row
                .get::<Vec<String>>("chain_ids")
                .unwrap_or_default()
                .iter()
                .filter_map(|s| s.parse().ok())
                .collect();

            let superseded_by: Option<Uuid> = row
                .get::<String>("superseded_by")
                .ok()
                .and_then(|s| s.parse().ok());

            entries.push(DecisionTimelineEntry {
                decision,
                supersedes_chain: chain_ids,
                superseded_by,
            });
        }

        Ok(entries)
    }

    /// List decisions with a given status, newest first, with the recording
    /// task and owning project. The project is the task's plan's, or — for a
    /// decision recorded with no task — the one it is attached to directly
    /// (`HAS_DECISION`).
    ///
    /// Default scope is every project. `project_id` wins over
    /// `workspace_slug`. All values are bound parameters; the only
    /// interpolated fragments are static strings. The status match is an
    /// equality on `d.status` (indexed by `decision_status`) and the page is
    /// bounded by `LIMIT`.
    pub async fn list_decisions_by_status(
        &self,
        status: DecisionStatus,
        project_id: Option<Uuid>,
        workspace_slug: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<DecisionListItem>, usize)> {
        let scope = if project_id.is_some() {
            "WHERE project_id = $project_id"
        } else if workspace_slug.is_some() {
            "WHERE project_id IN [(w:Workspace {slug: $workspace_slug})<-[:BELONGS_TO_WORKSPACE]-(p:Project) | p.id]"
        } else {
            ""
        };
        let bind = |q: neo4rs::Query| -> neo4rs::Query {
            let q = q.param("status", status.to_string());
            if let Some(pid) = project_id {
                q.param("project_id", pid.to_string())
            } else if let Some(ws) = workspace_slug {
                q.param("workspace_slug", ws.to_string())
            } else {
                q
            }
        };
        // One row per decision (LIMIT 1 on the recording task) so the count
        // and the page agree.
        let head = r#"
            MATCH (d:Decision {status: $status})
            OPTIONAL MATCH (t:Task)-[:INFORMED_BY]->(d)
            OPTIONAL MATCH (proj:Project)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t)
            WITH d, head(collect({task: t.id, project: proj.id})) AS link
            OPTIONAL MATCH (direct:Project)-[:HAS_DECISION]->(d)
            WITH d, link, head(collect(direct.id)) AS direct_project
            WITH d, link.task AS task_id, coalesce(link.project, direct_project) AS project_id
        "#;

        let count_cypher = format!("{} {} RETURN count(d) AS total", head, scope);
        let mut count_result = self.graph.execute(bind(query(&count_cypher))).await?;
        let total = if let Some(row) = count_result.next().await? {
            row.get::<i64>("total").unwrap_or(0) as usize
        } else {
            0
        };
        if total == 0 {
            return Ok((vec![], 0));
        }

        let list_cypher = format!(
            "{} {} RETURN d, task_id, project_id \
             ORDER BY d.decided_at DESC, d.id DESC SKIP $offset LIMIT $limit",
            head, scope
        );
        let list_q = bind(
            query(&list_cypher)
                .param("offset", offset as i64)
                .param("limit", limit as i64),
        );

        let mut result = self.graph.execute(list_q).await?;
        let mut items = Vec::new();
        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("d")?;
            items.push(DecisionListItem {
                decision: Self::node_to_decision(&node)?,
                task_id: row
                    .get::<String>("task_id")
                    .ok()
                    .and_then(|s| s.parse().ok()),
                project_id: row
                    .get::<String>("project_id")
                    .ok()
                    .and_then(|s| s.parse().ok()),
            });
        }
        Ok((items, total))
    }

    // ========================================================================
    // SUPERSEDES relation (Decision → Decision)
    // ========================================================================

    /// Mark a decision as superseded by a newer decision.
    ///
    /// Sets the old decision's status to 'superseded' and creates a
    /// SUPERSEDES relationship from the new decision to the old one.
    pub async fn supersede_decision(
        &self,
        new_decision_id: Uuid,
        old_decision_id: Uuid,
    ) -> Result<()> {
        let q = query(
            r#"
            MATCH (new:Decision {id: $new_id})
            MATCH (old:Decision {id: $old_id})
            SET old.status = 'superseded'
            MERGE (new)-[r:SUPERSEDES]->(old)
            ON CREATE SET r.created_at = datetime()
            "#,
        )
        .param("new_id", new_decision_id.to_string())
        .param("old_id", old_decision_id.to_string());

        self.graph.run(q).await?;
        Ok(())
    }

    // ========================================================================
    // Graph visualization batch queries
    // ========================================================================

    /// Get all decisions scoped to a project — through its tasks or attached
    /// directly ([`DECISION_PROJECT_PATH`]) — along with their AFFECTS relations.
    /// Used by the graph visualization endpoint.
    pub async fn get_project_decisions_for_graph(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(DecisionNode, Vec<AffectsRelation>)>> {
        // Step 1: Get all decisions for this project (one row per decision: a
        // decision informing several tasks of the project is one node).
        let cypher = format!(
            r#"
            MATCH {DECISION_PROJECT_PATH}
            WHERE proj.id = $pid
            WITH DISTINCT d
            RETURN d.id AS id, d.description AS description, d.rationale AS rationale,
                   d.alternatives AS alternatives, d.chosen_option AS chosen_option,
                   d.decided_by AS decided_by, d.decided_at AS decided_at,
                   d.status AS status,
                   d.sharing_consent AS sharing_consent
            "#
        );
        let q = query(&cypher).param("pid", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut decisions: Vec<DecisionNode> = Vec::new();
        while let Some(row) = result.next().await? {
            let id_str: String = row.get("id").unwrap_or_default();
            let id = id_str.parse::<Uuid>().unwrap_or_default();
            if id.is_nil() {
                continue;
            }
            let alts_raw: Vec<String> = row.get("alternatives").unwrap_or_default();
            let status: DecisionStatus = row
                .get::<String>("status")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(DecisionStatus::Accepted);
            let decided_at_str: String = row.get("decided_at").unwrap_or_default();

            decisions.push(DecisionNode {
                id,
                description: row.get("description").unwrap_or_default(),
                rationale: row.get("rationale").unwrap_or_default(),
                alternatives: alts_raw,
                chosen_option: row.get("chosen_option").ok(),
                decided_by: row
                    .get("decided_by")
                    .unwrap_or_else(|_| "unknown".to_string()),
                decided_at: decided_at_str
                    .parse()
                    .unwrap_or_else(|_| chrono::Utc::now()),
                status,
                embedding: None,
                embedding_model: None,
                scar_intensity: row.get("scar_intensity").unwrap_or(0.0),
                sharing_consent: row
                    .get::<String>("sharing_consent")
                    .ok()
                    .map(|s| crate::episodes::distill_models::SharingConsent::from_db_str(&s))
                    .unwrap_or_default(),
            });
        }

        // Step 2: For each decision, get AFFECTS relations
        let mut results = Vec::new();
        for decision in decisions {
            let affects = self
                .list_decision_affects(decision.id)
                .await
                .unwrap_or_default();
            results.push((decision, affects));
        }

        Ok(results)
    }
}

#[cfg(test)]
mod parent_existence_tests {
    use super::super::models::{DecisionNode, DecisionStatus};
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use uuid::Uuid;

    fn dummy_decision(task_id: Uuid) -> DecisionNode {
        let _ = task_id;
        DecisionNode {
            id: Uuid::new_v4(),
            description: "d".into(),
            rationale: String::new(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "agent".into(),
            decided_at: chrono::Utc::now(),
            status: DecisionStatus::Proposed,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        }
    }

    /// create_decision must return Err when the task does not exist.
    /// Regression for bug 3693617b.
    #[tokio::test]
    async fn create_decision_rejects_missing_task() {
        let db = MockGraphStore::new();
        let ghost_task = Uuid::new_v4();
        let d = dummy_decision(ghost_task);
        let err = db.create_decision(ghost_task, &d).await.unwrap_err();
        assert!(
            err.to_string().contains("not found in Neo4j"),
            "unexpected error: {err}"
        );
    }

    /// A decision attached to no task is accepted and readable (PR4).
    ///
    /// The task-bound path is untouched: the test above still guards bug 3693617b.
    #[tokio::test]
    async fn create_decision_global_accepts_decision_without_task() {
        let db = MockGraphStore::new();
        let d = dummy_decision(Uuid::new_v4());
        let id = d.id;
        db.create_decision_global(&d, None).await.unwrap();
        let got = db.get_decision(id).await.unwrap();
        assert!(got.is_some(), "une decision sans tache doit etre relisible");
    }

    /// create_decision must succeed when the task exists.
    #[tokio::test]
    async fn create_decision_accepts_existing_task() {
        use super::super::models::{TaskNode, TaskStatus};
        let db = MockGraphStore::new();
        let task = TaskNode {
            id: Uuid::new_v4(),
            title: Some("t".into()),
            description: String::new(),
            status: TaskStatus::Pending,
            assigned_to: None,
            interrupted_at: None,
            interrupted_reason: None,
            priority: None,
            tags: vec![],
            acceptance_criteria: vec![],
            affected_files: vec![],
            estimated_complexity: None,
            due_date: None,
            estimated_minutes: None,
            actual_complexity: None,
            created_at: chrono::Utc::now(),
            updated_at: None,
            started_at: None,
            completed_at: None,
            frustration_score: 0.0,
            execution_context: None,
            persona: None,
            prompt_cache: None,
        };
        db.tasks.write().await.insert(task.id, task.clone());
        let d = dummy_decision(task.id);
        db.create_decision(task.id, &d).await.unwrap();
        let stored = db.get_decision(d.id).await.unwrap();
        assert!(stored.is_some());
    }
}

#[cfg(test)]
mod injection_tests {
    use super::safe_entity_label;
    #[test]
    fn entity_label_is_whitelisted() {
        assert_eq!(safe_entity_label("File").unwrap(), "File");
        assert_eq!(safe_entity_label("function").unwrap(), "Function");
        for payload in [
            "File) DETACH DELETE n //",
            "a' OR 1=1 //",
            "Function {id: 'x'}) RETURN d //",
            "x\\",
            "",
        ] {
            assert!(safe_entity_label(payload).is_err(), "accepted: {payload}");
        }
    }
}
