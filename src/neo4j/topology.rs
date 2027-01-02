//! Neo4j Topology Firewall operations (GraIL Plan 3)
//!
//! CRUD for topology rules and violation checking.
//! Inspired by GraIL negative triples — encodes architectural constraints
//! as forbidden relationships in the knowledge graph.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::Neo4jClient;
use crate::graph::models::{TopologyRule, TopologyRuleType, TopologySeverity, TopologyViolation};
use crate::graph::topology::{
    self, Forbidden, CYCLES_TOLD, FARTHEST, LONGEST_CYCLE, NEIGHBOURS_TOLD, TOLD,
};
use anyhow::Result;
use neo4rs::query;
use tracing::warn;

impl Neo4jClient {
    // ========================================================================
    // Conversion helpers
    // ========================================================================

    /// Convert a Neo4j node to a [`TopologyRule`].
    fn node_to_topology_rule(&self, node: &neo4rs::Node) -> Result<TopologyRule> {
        let rule_type_str: String = node.get("rule_type")?;
        let rule_type = TopologyRuleType::from_str_loose(&rule_type_str)
            .ok_or_else(|| anyhow::anyhow!("Unknown rule_type: {}", rule_type_str))?;

        let severity_str: String = node.get("severity")?;
        let severity = TopologySeverity::from_str_loose(&severity_str)
            .ok_or_else(|| anyhow::anyhow!("Unknown severity: {}", severity_str))?;

        let threshold: Option<i64> = node.get::<i64>("threshold").ok();
        let target_pattern: Option<String> = node
            .get::<String>("target_pattern")
            .ok()
            .filter(|s| !s.is_empty());

        Ok(TopologyRule {
            id: node.get("id")?,
            project_id: node.get("project_id")?,
            rule_type,
            source_pattern: node.get("source_pattern")?,
            target_pattern,
            threshold: threshold.map(|t| t as u32),
            severity,
            description: node.get("description")?,
        })
    }

    // ========================================================================
    // CRUD operations
    // ========================================================================

    /// Create a topology rule.
    pub async fn create_topology_rule(&self, rule: &TopologyRule) -> Result<()> {
        let q = query(
            r#"
            CREATE (r:TopologyRule {
                id: $id,
                project_id: $project_id,
                rule_type: $rule_type,
                source_pattern: $source_pattern,
                target_pattern: $target_pattern,
                threshold: $threshold,
                severity: $severity,
                description: $description
            })
            "#,
        )
        .param("id", rule.id.clone())
        .param("project_id", rule.project_id.clone())
        .param("rule_type", rule.rule_type.to_string())
        .param("source_pattern", rule.source_pattern.clone())
        .param(
            "target_pattern",
            rule.target_pattern.clone().unwrap_or_default(),
        )
        .param("threshold", rule.threshold.map(i64::from))
        .param("severity", rule.severity.to_string())
        .param("description", rule.description.clone());

        self.graph.run(q).await?;
        Ok(())
    }

    /// List all topology rules for a project.
    pub async fn list_topology_rules(&self, project_id: &str) -> Result<Vec<TopologyRule>> {
        let q = query(
            r#"
            MATCH (r:TopologyRule {project_id: $project_id})
            RETURN r
            ORDER BY r.rule_type, r.source_pattern, r.id ASC
            "#,
        )
        .param("project_id", project_id.to_string());

        let mut result = self.graph.execute(q).await?;
        let mut rules = Vec::new();
        while let Some(row) = result.next().await? {
            let node: neo4rs::Node = row.get("r")?;
            match self.node_to_topology_rule(&node) {
                Ok(rule) => rules.push(rule),
                Err(e) => warn!(error = %e, "Failed to parse TopologyRule node"),
            }
        }
        Ok(rules)
    }

    /// Delete a topology rule, and say which project it was of: none when it is not there.
    pub async fn delete_topology_rule(&self, rule_id: &str) -> Result<Option<String>> {
        let q = query(
            r#"
            MATCH (r:TopologyRule {id: $id})
            WITH r, r.project_id AS project_id
            DETACH DELETE r
            RETURN project_id
            "#,
        )
        .param("id", rule_id.to_string());

        let rows = self.execute_with_params(q).await?;
        let of = rows.first().map(|row| row.get("project_id"));
        Ok(of.transpose()?)
    }

    // ========================================================================
    // Violation checking: the queries find the links, `graph::topology` judges them
    // ========================================================================

    /// Check all topology rules of a project, the worst breaches first.
    pub async fn check_topology_rules(&self, project_id: &str) -> Result<Vec<TopologyViolation>> {
        let rules = self.list_topology_rules(project_id).await?;
        let root = self.root_of(project_id).await?;
        let mut breaches = Vec::new();
        for rule in &rules {
            let of_rule = match rule.rule_type {
                TopologyRuleType::MustNotImport => {
                    self.forbidden_imports(rule, project_id, root.as_deref())
                        .await?
                }
                TopologyRuleType::MustNotCall => {
                    self.forbidden_calls(rule, project_id, root.as_deref())
                        .await?
                }
                TopologyRuleType::MaxFanOut => {
                    self.too_many_imports(rule, project_id, root.as_deref())
                        .await?
                }
                TopologyRuleType::NoCircular => {
                    self.circular_imports(rule, project_id, root.as_deref())
                        .await?
                }
                TopologyRuleType::MaxDistance => {
                    self.too_near(rule, project_id, root.as_deref()).await?
                }
            };
            breaches.extend(of_rule);
        }
        Ok(topology::worst_first(breaches))
    }

    /// The root of a project: what the patterns of its rules start from.
    async fn root_of(&self, project_id: &str) -> Result<Option<String>> {
        let Ok(id) = project_id.parse() else {
            return Ok(None);
        };
        let project = self.get_project(id).await?;
        Ok(project.and_then(|p| p.expanded_root_path()))
    }

    /// The query of a rule, with its project and its two patterns.
    fn query_of(
        statement: &str,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> neo4rs::Query {
        let target = topology::target_of(rule);
        query(statement)
            .param("project_id", project_id.to_string())
            .param("source", topology::pattern_in(root, &rule.source_pattern))
            .param("target", topology::pattern_in(root, target))
            .param("threshold", topology::threshold_of(rule))
    }

    async fn forbidden_imports(
        &self,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> Result<Vec<TopologyViolation>> {
        let statement = format!(
            "MATCH (s:File {{project_id: $project_id}})-[:IMPORTS]->(t:File {{project_id: $project_id}}) \
             WHERE s.path =~ $source AND t.path =~ $target \
             RETURN s.path AS violator, t.path AS target \
             ORDER BY violator, target LIMIT {TOLD}"
        );
        let q = Self::query_of(&statement, rule, project_id, root);
        let mut breaches = Vec::new();
        for row in self.execute_with_params(q).await? {
            let (violator, target): (String, String) = (row.get("violator")?, row.get("target")?);
            let link = Forbidden {
                relation: "IMPORTS",
                violator: &violator,
                target: &target,
                functions: None,
            };
            breaches.push(topology::forbidden(rule, link));
        }
        Ok(breaches)
    }

    async fn forbidden_calls(
        &self,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> Result<Vec<TopologyViolation>> {
        let statement = format!(
            "MATCH (s:Function {{project_id: $project_id}})-[:CALLS]->(t:Function {{project_id: $project_id}}) \
             WHERE s.file_path =~ $source AND t.file_path =~ $target \
             RETURN s.file_path AS violator, t.file_path AS target, s.name AS caller, t.name AS callee \
             ORDER BY violator, target, s.id, t.id LIMIT {TOLD}"
        );
        let q = Self::query_of(&statement, rule, project_id, root);
        let mut breaches = Vec::new();
        for row in self.execute_with_params(q).await? {
            let (violator, target): (String, String) = (row.get("violator")?, row.get("target")?);
            let (caller, callee): (String, String) = (row.get("caller")?, row.get("callee")?);
            let link = Forbidden {
                relation: "CALLS",
                violator: &violator,
                target: &target,
                functions: Some((&caller, &callee)),
            };
            breaches.push(topology::forbidden(rule, link));
        }
        Ok(breaches)
    }

    async fn too_many_imports(
        &self,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> Result<Vec<TopologyViolation>> {
        let statement = format!(
            "MATCH (f:File {{project_id: $project_id}}) \
             WHERE f.path =~ $source \
             WITH f, size([(f)-[:IMPORTS]->(x:File) | x]) AS imports \
             WHERE imports > $threshold \
             RETURN f.path AS violator, imports \
             ORDER BY imports DESC, violator DESC LIMIT {TOLD}"
        );
        let q = Self::query_of(&statement, rule, project_id, root);
        let mut breaches = Vec::new();
        for row in self.execute_with_params(q).await? {
            let violator: String = row.get("violator")?;
            let breach = topology::too_many_imports(rule, &violator, row.get("imports")?);
            breaches.push(breach);
        }
        Ok(breaches)
    }

    async fn circular_imports(
        &self,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> Result<Vec<TopologyViolation>> {
        let statement = format!(
            "MATCH path = (f:File {{project_id: $project_id}})-[:IMPORTS*2..{LONGEST_CYCLE}]->(f) \
             WHERE f.path =~ $source \
             RETURN f.path AS violator, min(length(path)) AS shortest \
             ORDER BY shortest, violator LIMIT {CYCLES_TOLD}"
        );
        let q = Self::query_of(&statement, rule, project_id, root);
        let mut breaches = Vec::new();
        for row in self.execute_with_params(q).await? {
            let violator: String = row.get("violator")?;
            breaches.push(topology::circular(rule, &violator, row.get("shortest")?));
        }
        Ok(breaches)
    }

    async fn too_near(
        &self,
        rule: &TopologyRule,
        project_id: &str,
        root: Option<&str>,
    ) -> Result<Vec<TopologyViolation>> {
        let statement = format!(
            "MATCH (s:File {{project_id: $project_id}}), (t:File {{project_id: $project_id}}) \
             WHERE s.path =~ $source AND t.path =~ $target AND s <> t \
             MATCH p = shortestPath((s)-[:IMPORTS*..{FARTHEST}]->(t)) \
             WITH s.path AS violator, t.path AS target, length(p) AS distance \
             WHERE distance < $threshold \
             RETURN violator, target, distance \
             ORDER BY distance, violator, target LIMIT {NEIGHBOURS_TOLD}"
        );
        let q = Self::query_of(&statement, rule, project_id, root);
        let mut breaches = Vec::new();
        for row in self.execute_with_params(q).await? {
            let (violator, target): (String, String) = (row.get("violator")?, row.get("target")?);
            let distance = row.get("distance")?;
            breaches.push(topology::too_near(rule, &violator, &target, distance));
        }
        Ok(breaches)
    }

    /// Check if new imports of a file would break a rule: see [`topology::new_imports`]. Only the rules are
    /// read (target: under 50 ms).
    pub async fn check_file_topology(
        &self,
        project_id: &str,
        file_path: &str,
        new_imports: &[String],
    ) -> Result<Vec<TopologyViolation>> {
        if new_imports.is_empty() {
            return Ok(vec![]);
        }
        let rules = self.list_topology_rules(project_id).await?;
        let root = self.root_of(project_id).await?;
        let root = root.as_deref();
        Ok(topology::new_imports(&rules, root, file_path, new_imports))
    }
}
