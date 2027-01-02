//! Neo4j Project operations
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::{Neo4jClient, WhereBuilder, WhereParam};
use super::file_uid::{
    canonical_path_update, canonical_root, declared_root_of, try_canonical_root, PathPolicy,
};
use super::models::*;
use anyhow::Result;
use neo4rs::query;
use uuid::Uuid;

/// A stored scaffolding level is a `u8`. A negative or an overflow is NOT a level
/// — but it IS a configuration someone wrote, so losing it is said, not silent.
fn scaffolding_override_from_stored(raw: i64, node: &neo4rs::Node) -> Option<u8> {
    let level = super::unsigned::unsigned_opt::<u8>(raw);
    if level.is_none() {
        tracing::warn!(
            project = %node.get::<String>("id").unwrap_or_default(),
            stored = raw,
            "scaffolding_override out of 0..=255: ignored, the default scaffolding applies"
        );
    }
    level
}

impl Neo4jClient {
    // ========================================================================
    // Project operations
    // ========================================================================

    /// Create a new project
    pub async fn create_project(&self, project: &ProjectNode) -> Result<()> {
        let q = query(
            r#"
            CREATE (p:Project {
                id: $id,
                name: $name,
                slug: $slug,
                root_path: $root_path,
                canonical_path: $canonical_path,
                declared_path: $declared_path,
                paths_declared: true,
                description: $description,
                created_at: datetime($created_at),
                watch_enabled: $watch_enabled,
                profile: $profile
            })
            "#,
        )
        .param("id", project.id.to_string())
        .param("name", project.name.clone())
        .param("slug", project.slug.clone())
        .param("root_path", project.root_path.clone())
        // La racine canonique est ce que le graphe stocke réellement comme chemin
        // (le sync résout les liens) : sans elle, on ne sait pas calculer le
        // chemin relatif d'un fichier, donc pas son identité (`file_uid`).
        .param("canonical_path", canonical_root(Some(&project.root_path)))
        // La forme déclarée NORMALISÉE (tilde étendu, sans `/` final) : c'est
        // elle que tout le Cypher lit, jamais `root_path` brut.
        .param("declared_path", declared_root_of(&project.root_path))
        .param(
            "description",
            project.description.clone().unwrap_or_default(),
        )
        .param("created_at", project.created_at.to_rfc3339())
        .param("watch_enabled", project.watch_enabled)
        .param("profile", project.profile.as_str());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Get a project by ID
    pub async fn get_project(&self, id: Uuid) -> Result<Option<ProjectNode>> {
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            RETURN p
            "#,
        )
        .param("id", id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            Ok(Some(self.node_to_project(&node)?))
        } else {
            Ok(None)
        }
    }

    /// Get a project by slug
    pub async fn get_project_by_slug(&self, slug: &str) -> Result<Option<ProjectNode>> {
        let q = query(
            r#"
            MATCH (p:Project {slug: $slug})
            RETURN p
            "#,
        )
        .param("slug", slug);

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            Ok(Some(self.node_to_project(&node)?))
        } else {
            Ok(None)
        }
    }

    /// List all projects
    pub async fn list_projects(&self) -> Result<Vec<ProjectNode>> {
        let q = query(
            r#"
            MATCH (p:Project)
            RETURN p
            ORDER BY p.name, p.id ASC
            "#,
        );

        let mut result = self.graph.execute(q).await?;
        let mut projects = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            projects.push(self.node_to_project(&node)?);
        }

        Ok(projects)
    }

    /// Update project fields (name, description, root_path, profile).
    ///
    /// `root_path: Some("")` clears the path.
    pub async fn update_project(
        &self,
        id: Uuid,
        name: Option<String>,
        description: Option<Option<String>>,
        root_path: Option<String>,
        profile: Option<ProjectProfile>,
    ) -> Result<()> {
        let mut set_clauses = vec![];

        if name.is_some() {
            set_clauses.push("p.name = $name");
        }
        if description.is_some() {
            set_clauses.push("p.description = $description");
        }
        if root_path.is_some() {
            set_clauses.push("p.root_path = $root_path");
            // La racine déclarée a changé : la canonique aussi, sans quoi les
            // identités de fichiers resteraient calculées contre l'ancienne.
            set_clauses.push("p.canonical_path = $canonical_path");
            set_clauses.push("p.declared_path = $declared_path");
        }
        if profile.is_some() {
            set_clauses.push("p.profile = $profile");
        }

        if set_clauses.is_empty() {
            return Ok(());
        }

        let canonical = canonical_root(root_path.as_deref());
        let cypher = format!(
            "MATCH (p:Project {{id: $id}}) SET {}",
            set_clauses.join(", ")
        );

        let mut q = query(&cypher).param("id", id.to_string());

        if let Some(name) = name {
            q = q.param("name", name);
        }
        if let Some(desc) = description {
            q = q.param("description", desc.unwrap_or_default());
        }
        if let Some(root_path) = root_path {
            q = q.param("declared_path", declared_root_of(&root_path));
            q = q.param("root_path", root_path);
            q = q.param("canonical_path", canonical);
        }
        if let Some(profile) = profile {
            q = q.param("profile", profile.as_str());
        }

        self.graph.run(q).await?;
        Ok(())
    }

    /// Fill `canonical_path` for projects that predate it.
    ///
    /// The canonical root cannot be computed in Cypher (no `realpath`), so the
    /// existing projects are repaired here, in Rust, at boot — before the
    /// `File.uid` backfill, which reads it. Idempotent: only the projects whose
    /// value is missing or differs from the resolved one are written.
    ///
    /// Returns `(scanned, updated)`.
    pub async fn ensure_project_canonical_paths(&self) -> Result<(usize, usize)> {
        let q = query(
            r#"
            MATCH (p:Project)
            WHERE p.root_path IS NOT NULL AND p.root_path <> ''
            RETURN p.id AS id, p.root_path AS root_path, p.canonical_path AS canonical_path,
                   p.declared_path AS declared_path
            "#,
        );
        let mut result = self.graph.execute(q).await?;

        let mut scanned = 0usize;
        let mut updated = 0usize;
        while let Some(row) = result.next().await? {
            scanned += 1;
            let Ok(id) = row.get::<String>("id") else {
                continue;
            };
            let declared = row.get::<String>("root_path").unwrap_or_default();
            let stored = row.get::<String>("canonical_path").unwrap_or_default();
            let stored_declared = row.get::<String>("declared_path").unwrap_or_default();
            // The normalized declared root (tilde expanded, no trailing `/`):
            // the only form the Cypher side reads, never the raw `root_path`.
            let normalized = declared_root_of(&declared);
            let declared_update =
                (!normalized.is_empty() && normalized != stored_declared).then_some(normalized);
            // A root that cannot be resolved at THIS boot (a volume not mounted)
            // never overwrites a value computed when it was: that would change
            // how every uid of the project is derived, in silence.
            let resolved = try_canonical_root(Some(&declared));
            if resolved.is_none() && !stored.is_empty() {
                tracing::warn!(
                    project = %id,
                    declared = %declared,
                    stored = %stored,
                    "Project root cannot be resolved at this boot: canonical_path kept as stored"
                );
            }
            let canonical_update = canonical_path_update(&stored, resolved.as_deref(), &declared);
            if declared_update.is_none() && canonical_update.is_none() {
                continue;
            }
            let q = query(
                "MATCH (p:Project {id: $id})
                 SET p.canonical_path = coalesce($canonical, p.canonical_path),
                     p.declared_path = coalesce($declared, p.declared_path)",
            )
            .param("id", id)
            .param("canonical", canonical_update)
            .param("declared", declared_update);
            if self.graph.run(q).await.is_ok() {
                updated += 1;
            }
        }
        Ok((scanned, updated))
    }

    /// Forget that this project's paths are in the declared form — after a
    /// rename pass failed, so that no sync writes a vocabulary the nodes do not
    /// have yet. The next `migrate file-paths --apply` sets it again.
    pub async fn unmark_paths_declared(&self, id: Uuid) -> Result<()> {
        self.graph
            .run(
                query("MATCH (p:Project {id: $id}) REMOVE p.paths_declared")
                    .param("id", id.to_string()),
            )
            .await?;
        Ok(())
    }

    /// The stored form of this project's paths — see [`PathPolicy`]. A project
    /// that does not exist has no vocabulary: paths are kept as given.
    pub async fn path_policy(&self, id: Uuid) -> Result<PathPolicy> {
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            RETURN coalesce(p.declared_path, p.root_path, '') AS root,
                   coalesce(p.canonical_path, '') AS canonical,
                   coalesce(p.paths_declared, false) AS declared
            "#,
        )
        .param("id", id.to_string());
        let mut result = self.graph.execute(q).await?;
        Ok(match result.next().await? {
            Some(row) => PathPolicy::new(
                &row.get::<String>("root").unwrap_or_default(),
                &row.get::<String>("canonical").unwrap_or_default(),
                row.get::<bool>("declared").unwrap_or(false),
            ),
            None => PathPolicy::none(),
        })
    }

    /// Record that this project's paths are stored in the DECLARED form. Set by
    /// `migrate file-paths --apply` before the rename passes, so a sync that
    /// runs during the migration writes the form the rename converges to.
    pub async fn mark_paths_declared(&self, id: Uuid) -> Result<()> {
        self.graph
            .run(
                query("MATCH (p:Project {id: $id}) SET p.paths_declared = true")
                    .param("id", id.to_string()),
            )
            .await?;
        Ok(())
    }

    /// Update project last_synced timestamp
    pub async fn update_project_synced(&self, id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            SET p.last_synced = datetime($now)
            "#,
        )
        .param("id", id.to_string())
        .param("now", chrono::Utc::now().to_rfc3339());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Update project analytics_computed_at timestamp
    pub async fn update_project_analytics_timestamp(&self, id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            SET p.analytics_computed_at = datetime($now)
            "#,
        )
        .param("id", id.to_string())
        .param("now", chrono::Utc::now().to_rfc3339());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Update project last_co_change_computed_at timestamp
    pub async fn update_project_co_change_timestamp(&self, id: Uuid) -> Result<()> {
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            SET p.last_co_change_computed_at = datetime($now)
            "#,
        )
        .param("id", id.to_string())
        .param("now", chrono::Utc::now().to_rfc3339());

        self.graph.run(q).await?;
        Ok(())
    }

    /// Set or clear the scaffolding level override on a project (biomimicry T8).
    /// Pass None to clear the override and return to auto-computed level.
    pub async fn set_scaffolding_override(&self, id: Uuid, level: Option<u8>) -> Result<()> {
        let q = if let Some(lvl) = level {
            query("MATCH (p:Project {id: $id}) SET p.scaffolding_override = $level")
                .param("id", id.to_string())
                .param("level", lvl.min(4) as i64)
        } else {
            query("MATCH (p:Project {id: $id}) REMOVE p.scaffolding_override")
                .param("id", id.to_string())
        };
        self.graph.run(q).await?;
        Ok(())
    }

    /// Set the watch_enabled flag on a project.
    ///
    /// When false, the file watcher will not auto-start for this project at boot.
    pub async fn set_watch_enabled(&self, id: Uuid, enabled: bool) -> Result<()> {
        let q = query("MATCH (p:Project {id: $id}) SET p.watch_enabled = $enabled")
            .param("id", id.to_string())
            .param("enabled", enabled);
        self.graph.run(q).await?;
        Ok(())
    }

    /// Set or clear default_note_energy on a project (homeostasis).
    pub async fn set_default_note_energy(&self, id: Uuid, energy: Option<f64>) -> Result<()> {
        let q = if let Some(e) = energy {
            query("MATCH (p:Project {id: $id}) SET p.default_note_energy = $energy")
                .param("id", id.to_string())
                .param("energy", e.clamp(0.0, 1.0))
        } else {
            query("MATCH (p:Project {id: $id}) REMOVE p.default_note_energy")
                .param("id", id.to_string())
        };
        self.graph.run(q).await?;
        Ok(())
    }

    /// Delete a project and all its data
    pub async fn delete_project(&self, id: Uuid, project_name: &str) -> Result<()> {
        // A plan that another project has too only leaves this one.
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[r:HAS_PLAN]->(plan:Plan)<-[:HAS_PLAN]-(other:Project)
            WITH r, plan, min(other.id) AS other
            DELETE r
            SET plan.project_id = CASE plan.project_id WHEN $id THEN other
                                  ELSE plan.project_id END
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // The commits that it alone knows, while what knows them is there.
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            CALL {
                WITH p
                MATCH (p)-[:HAS_PLAN]->(:Plan)-[:RESULTED_IN]->(c:Commit)
                RETURN c
                UNION
                WITH p
                MATCH (p)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(:Task)-[:RESOLVED_BY]->(c:Commit)
                RETURN c
                UNION
                WITH p
                MATCH (p)-[:HAS_RELEASE]->(:Release)-[:INCLUDES_COMMIT]->(c:Commit)
                RETURN c
                UNION
                WITH p
                MATCH (p)-[:CONTAINS]->(:File)<-[:TOUCHES]-(c:Commit)
                RETURN c
            }
            WITH p, c
            WHERE NOT EXISTS { MATCH (plan:Plan)-[:RESULTED_IN]->(c) WHERE NOT (p)-[:HAS_PLAN]->(plan) }
              AND NOT EXISTS {
                  MATCH (task:Task)-[:RESOLVED_BY]->(c)
                  WHERE NOT (p)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(task)
              }
              AND NOT EXISTS {
                  MATCH (release:Release)-[:INCLUDES_COMMIT]->(c)
                  WHERE NOT (p)-[:HAS_RELEASE]->(release)
              }
              AND NOT EXISTS { MATCH (c)-[:TOUCHES]->(f:File) WHERE NOT (p)-[:CONTAINS]->(f) }
            DETACH DELETE c
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // ================================================================
        // Phase 1: Archive knowledge (Notes + Decisions) — preserve, don't delete
        // ================================================================

        // Archive notes: detach from project + files, set status=archived
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[r:HAS_NOTE]->(n:Note)
            // Remove LINKED_TO relationships to files/symbols of THIS project
            OPTIONAL MATCH (n)-[lt:LINKED_TO]->(target)
                WHERE (target:File OR target:Function OR target:Struct OR target:Trait OR target:Enum)
                AND EXISTS { MATCH (target)<-[:CONTAINS*1..2]-(p) }
            DELETE lt, r
            SET n.status = 'archived',
                n.project_id = null,
                n.archived_from_project = $project_name,
                n.archived_at = datetime()
            "#,
        )
        .param("id", id.to_string())
        .param("project_name", project_name);
        self.graph.run(q).await?;

        // Archive decisions: detach from tasks + files, set status=archived
        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            CALL {
                WITH p
                MATCH (p)-[r:HAS_DECISION]->(d:Decision)
                RETURN d, r
                UNION
                WITH p
                MATCH (p)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(:Task)-[r:INFORMED_BY]->(d:Decision)
                RETURN d, r
            }
            // Remove AFFECTS relationships to files of THIS project
            OPTIONAL MATCH (d)-[aff:AFFECTS]->(target)
                WHERE (target:File OR target:Function OR target:Struct)
                AND EXISTS { MATCH (target)<-[:CONTAINS*1..2]-(p) }
            DELETE aff, r
            // One that another project has too stays as it is.
            WITH DISTINCT d
            WHERE NOT EXISTS {
                MATCH (d)<-[:HAS_DECISION]-(other:Project) WHERE other.id <> $id
            } AND NOT EXISTS {
                MATCH (d)<-[:INFORMED_BY]-(:Task)<-[:HAS_TASK]-(:Plan)<-[:HAS_PLAN]-(other:Project)
                WHERE other.id <> $id
            }
            SET d.status = 'archived',
                d.archived_from_project = $project_name,
                d.archived_at = datetime()
            "#,
        )
        .param("id", id.to_string())
        .param("project_name", project_name);
        self.graph.run(q).await?;

        // ================================================================
        // Phase 2: Cascade delete structural entities (leaf-first order)
        // ================================================================

        // Delete steps (must come before tasks)
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_PLAN]->(plan:Plan)-[:HAS_TASK]->(task:Task)-[:HAS_STEP]->(s:Step)
            DETACH DELETE s
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete constraints (must come before plans)
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_PLAN]->(plan:Plan)-[:CONSTRAINED_BY]->(c:Constraint)
            DETACH DELETE c
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete plans + tasks (decisions already detached in phase 1)
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_PLAN]->(plan:Plan)
            OPTIONAL MATCH (plan)-[:HAS_TASK]->(task:Task)
            DETACH DELETE task, plan
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete milestones
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_MILESTONE]->(m:Milestone)
            DETACH DELETE m
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete releases
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_RELEASE]->(r:Release)
            DETACH DELETE r
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete environments and their deployments
        let q = query(
            r#"
            MATCH (p:Project {id: $id})-[:HAS_ENVIRONMENT]->(e:Environment)
            OPTIONAL MATCH (e)-[:HAS_DEPLOYMENT]->(d:Deployment)
            DETACH DELETE d, e
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // Delete feature graphs
        let q = query(
            r#"
            MATCH (fg:FeatureGraph {project_id: $id})
            DETACH DELETE fg
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        // ================================================================
        // Phase 3: Delete code structure (files + symbols)
        // ================================================================

        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            OPTIONAL MATCH (p)-[:CONTAINS]->(f:File)
            OPTIONAL MATCH (f)-[:CONTAINS]->(symbol)
            DETACH DELETE symbol, f
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;
        self.delete_project_processes(id).await?;

        // ================================================================
        // Phase 4: Delete the project node itself
        // ================================================================

        let q = query(
            r#"
            MATCH (p:Project {id: $id})
            DETACH DELETE p
            "#,
        )
        .param("id", id.to_string());
        self.graph.run(q).await?;

        Ok(())
    }

    /// Helper to convert Neo4j node to ProjectNode
    pub(crate) fn node_to_project(&self, node: &neo4rs::Node) -> Result<ProjectNode> {
        Ok(ProjectNode {
            id: node.get::<String>("id")?.parse()?,
            name: node.get("name")?,
            slug: node.get("slug")?,
            // Absent or empty for a project with no codebase.
            root_path: node.get::<String>("root_path").unwrap_or_default(),
            description: node.get("description").ok(),
            created_at: node
                .get::<String>("created_at")?
                .parse()
                .unwrap_or_else(|_| chrono::Utc::now()),
            last_synced: node
                .get::<String>("last_synced")
                .ok()
                .and_then(|s| s.parse().ok()),
            analytics_computed_at: node
                .get::<String>("analytics_computed_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            last_co_change_computed_at: node
                .get::<String>("last_co_change_computed_at")
                .ok()
                .and_then(|s| s.parse().ok()),
            default_note_energy: node
                .get::<f64>("default_note_energy")
                .ok()
                .filter(|&v| v < 1.0), // None means default (1.0)
            scaffolding_override: node
                .get::<i64>("scaffolding_override")
                .ok()
                .and_then(|raw| scaffolding_override_from_stored(raw, node)),
            sharing_policy: node
                .get::<String>("sharing_policy")
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok()),
            watch_enabled: node.get::<bool>("watch_enabled").unwrap_or(true),
            // A node without the property predates profiles: it is software.
            profile: node
                .get::<String>("profile")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or_default(),
        })
    }

    /// Get project progress stats (total, completed, in_progress, pending)
    pub async fn get_project_progress(&self, project_id: Uuid) -> Result<(u32, u32, u32, u32)> {
        // Count tasks across all plans for this project
        let q = query(
            r#"
            MATCH (project:Project {id: $project_id})-[:HAS_PLAN]->(p:Plan)-[:HAS_TASK]->(t:Task)
            RETURN count(t) AS total,
                   sum(CASE WHEN t.status = 'Completed' THEN 1 ELSE 0 END) AS completed,
                   sum(CASE WHEN t.status = 'InProgress' THEN 1 ELSE 0 END) AS in_progress,
                   sum(CASE WHEN t.status = 'Pending' THEN 1 ELSE 0 END) AS pending
            "#,
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        if let Some(row) = result.next().await? {
            let total: i64 = row.get("total")?;
            let completed: i64 = row.get("completed")?;
            let in_progress: i64 = row.get("in_progress")?;
            let pending: i64 = row.get("pending")?;
            Ok((
                total as u32,
                completed as u32,
                in_progress as u32,
                pending as u32,
            ))
        } else {
            Ok((0, 0, 0, 0))
        }
    }

    /// The dependencies with both ends in the project, inside a plan or between two of them,
    /// each one once.
    ///
    /// Two `MATCH`, not one: a relationship is used once per pattern, so a single one that
    /// goes through `HAS_PLAN` on both sides never matches two tasks of the SAME plan.
    pub async fn get_project_task_dependencies(
        &self,
        project_id: Uuid,
    ) -> Result<Vec<(Uuid, Uuid)>> {
        let q = query(
            r#"
            MATCH (project:Project {id: $project_id})-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(t:Task)-[:DEPENDS_ON]->(dep:Task)
            MATCH (project)-[:HAS_PLAN]->(:Plan)-[:HAS_TASK]->(dep)
            RETURN DISTINCT t.id AS from_id, dep.id AS to_id
            ORDER BY from_id, to_id
            "#,
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut edges = Vec::new();

        while let Some(row) = result.next().await? {
            let from_id: String = row.get("from_id")?;
            let to_id: String = row.get("to_id")?;
            if let (Ok(from), Ok(to)) = (from_id.parse::<Uuid>(), to_id.parse::<Uuid>()) {
                edges.push((from, to));
            }
        }

        Ok(edges)
    }

    /// Get all tasks for a project (across all plans)
    pub async fn get_project_tasks(&self, project_id: Uuid) -> Result<Vec<TaskNode>> {
        let q = query(
            r#"
            MATCH (project:Project {id: $project_id})-[:HAS_PLAN]->(p:Plan)-[:HAS_TASK]->(t:Task)
            RETURN t
            ORDER BY COALESCE(t.priority, 0) DESC, t.created_at, t.id ASC
            "#,
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut tasks = Vec::new();

        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("t")?;
            tasks.push(self.node_to_task(&node)?);
        }

        Ok(tasks)
    }

    /// List projects with search and pagination
    pub async fn list_projects_filtered(
        &self,
        search: Option<&str>,
        limit: usize,
        offset: usize,
        sort_by: Option<&str>,
        sort_order: &str,
    ) -> Result<(Vec<ProjectNode>, usize)> {
        let mut where_builder = WhereBuilder::new();
        if let Some(words) = search.filter(|words| !words.trim().is_empty()) {
            where_builder.add_bound(
                "any(said IN [p.name, p.slug, p.description] WHERE toLower(said) CONTAINS {})",
                WhereParam::Str(words.to_lowercase()),
            );
        }

        let where_clause = where_builder.build();
        let order_field = match sort_by {
            Some("created_at") => "p.created_at",
            Some("last_synced") => "p.last_synced",
            _ => "p.name",
        };
        let order_dir = if sort_order == "asc" { "ASC" } else { "DESC" };

        // Count query
        let count_cypher = format!(
            "MATCH (p:Project) {} RETURN count(p) AS total",
            where_clause
        );
        let count_result = self
            .execute_with_params(where_builder.bind(query(&count_cypher)))
            .await?;
        let total: i64 = count_result
            .first()
            .and_then(|r| r.get("total").ok())
            .unwrap_or(0);

        // Data query
        let cypher = format!(
            r#"
            MATCH (p:Project)
            {}
            RETURN p
            ORDER BY {} {}, p.id
            SKIP {}
            LIMIT {}
            "#,
            where_clause, order_field, order_dir, offset, limit
        );

        let mut result = self
            .graph
            .execute(where_builder.bind(query(&cypher)))
            .await?;
        let mut projects = Vec::new();
        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("p")?;
            projects.push(self.node_to_project(&node)?);
        }

        Ok((projects, total as usize))
    }

    /// When each project last got a deep maintenance pass.
    pub async fn get_deep_maintenance_times(
        &self,
    ) -> Result<Vec<(Uuid, chrono::DateTime<chrono::Utc>)>> {
        let mut result = self
            .graph
            .execute(query(
                "MATCH (p:Project) WHERE p.last_deep_maintenance_at IS NOT NULL
                 RETURN p.id AS id, toString(p.last_deep_maintenance_at) AS at",
            ))
            .await?;
        let mut times = Vec::new();
        while let Some(row) = result.next().await? {
            let id: String = row.get("id")?;
            let at: String = row.get("at")?;
            if let (Ok(id), Ok(at)) = (
                Uuid::parse_str(&id),
                chrono::DateTime::parse_from_rfc3339(&at),
            ) {
                times.push((id, at.with_timezone(&chrono::Utc)));
            }
        }
        Ok(times)
    }

    /// Record that a project's deep maintenance pass started now.
    pub async fn mark_deep_maintenance(&self, project_id: Uuid) -> Result<()> {
        self.graph
            .run(
                query("MATCH (p:Project {id: $id}) SET p.last_deep_maintenance_at = datetime()")
                    .param("id", project_id.to_string()),
            )
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::scaffolding_override_from_stored;
    use neo4rs::{BoltInteger, BoltList, BoltNode, BoltString, BoltType};

    fn node() -> neo4rs::Node {
        neo4rs::Node::new(BoltNode::new(
            BoltInteger::new(1),
            BoltList::new(),
            [(BoltString::new("id"), BoltType::from("p"))]
                .into_iter()
                .collect(),
        ))
    }

    /// A level in 0..=255 is the level; a negative (the graph's "none") or an
    /// overflow is no level — and is logged, since it is a configuration someone wrote.
    #[test]
    fn a_scaffolding_level_out_of_range_is_none_and_logged() {
        let n = node();
        assert_eq!(scaffolding_override_from_stored(0, &n), Some(0));
        assert_eq!(scaffolding_override_from_stored(255, &n), Some(255));
        assert_eq!(scaffolding_override_from_stored(-1, &n), None);
        assert_eq!(scaffolding_override_from_stored(256, &n), None);
    }
}
