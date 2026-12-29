//! Neo4j Feature Graph operations
use super::unsigned::unsigned_opt;
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use super::client::{still_there, Neo4jClient};
use super::models::*;
use crate::graph::features::{self, Border};
use anyhow::Result;
use neo4rs::{query, Query};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// How far a feature goes from its entry function.
struct Reach<'a> {
    depth: u32,
    /// The relations to follow besides the calls: all of them when nothing is said.
    relations: Option<&'a [String]>,
    /// To stay in the community of the function.
    bounded: bool,
}

impl<'a> Reach<'a> {
    fn of(graph: &'a FeatureGraphNode) -> Self {
        Self {
            depth: graph.build_depth.unwrap_or(2).clamp(1, 5),
            relations: graph.include_relations.as_deref(),
            bounded: graph.filter_community.unwrap_or(true),
        }
    }
}

/// What a graph is to include: the names of each kind (the paths, for the files), by the role that they have.
type Included = BTreeMap<(&'static str, &'static str), BTreeSet<String>>;

/// Under its project: no row when there is none, and nothing is created.
fn creation(graph: &FeatureGraphNode) -> Query {
    let relations = graph.include_relations.as_ref();
    let relations = relations.map(|r| serde_json::to_string(r).unwrap_or_default());
    // A property set to null is not there.
    query(
        "MATCH (p:Project {id: $project_id})
         CREATE (fg:FeatureGraph {
             id: $id,
             name: $name,
             description: $description,
             project_id: $project_id,
             created_at: $created_at,
             updated_at: $updated_at,
             entry_function: $entry_function,
             build_depth: $build_depth,
             include_relations: $include_relations,
             filter_community: $filter_community
         })-[:BELONGS_TO]->(p)
         RETURN fg.id AS id",
    )
    .param("id", graph.id.to_string())
    .param("name", graph.name.clone())
    .param("description", graph.description.clone().unwrap_or_default())
    .param("project_id", graph.project_id.to_string())
    .param("created_at", graph.created_at.to_rfc3339())
    .param("updated_at", graph.updated_at.to_rfc3339())
    .param(
        "entry_function",
        graph.entry_function.clone().unwrap_or_default(),
    )
    .param("build_depth", graph.build_depth.map(i64::from).unwrap_or(0))
    .param("include_relations", relations.unwrap_or_default())
    .param("filter_community", graph.filter_community)
}

/// The pattern of an entity of the code, by its path for a file and by its name for the rest: those of the project, when
/// one is given (a path is of one project only). `None` for a kind that no graph includes.
fn named_entity(kind: &str, in_project: bool, name: &str) -> Option<String> {
    let label = match kind.to_lowercase().as_str() {
        "file" => return Some(format!("(e:File {{path: {name}}})")),
        "function" => "Function",
        "struct" => "Struct",
        "trait" => "Trait",
        "enum" => "Enum",
        _ => return None,
    };
    let project = match in_project {
        true => "<-[:CONTAINS]-(:File)<-[:CONTAINS]-(:Project {id: $project_id})",
        false => "",
    };
    Some(format!("(e:{label} {{name: {name}}}){project}"))
}

/// The writes that have a graph include all this, a query for each kind and role.
fn inclusion(graph: &FeatureGraphNode, included: &Included) -> Vec<Query> {
    let (id, project) = (graph.id.to_string(), graph.project_id.to_string());
    let kinds = included.iter().filter(|(_, names)| !names.is_empty());
    let mut writes: Vec<Query> = kinds
        .filter_map(|((kind, role), names)| {
            let entity = named_entity(kind, true, "name")?;
            let write = query(&format!(
                "MATCH (fg:FeatureGraph {{id: $fg_id}})
                 UNWIND $names AS name
                 MATCH {entity}
                 MERGE (fg)-[r:INCLUDES_ENTITY]->(e)
                 SET r.role = $role"
            ))
            .param("fg_id", id.clone())
            .param("project_id", project.clone())
            .param("role", *role)
            .param("names", names.iter().cloned().collect::<Vec<_>>());
            Some(write)
        })
        .collect();
    let dated = query("MATCH (fg:FeatureGraph {id: $fg_id}) SET fg.updated_at = $now")
        .param("fg_id", id)
        .param("now", chrono::Utc::now().to_rfc3339());
    writes.push(dated);
    writes
}

impl Neo4jClient {
    // ================================================================
    // Feature Graphs
    // ================================================================

    pub async fn create_feature_graph(&self, fg: &FeatureGraphNode) -> Result<()> {
        let made = self.execute_with_params(creation(fg)).await?;
        anyhow::ensure!(!made.is_empty(), Missing::new("Project", fg.project_id));
        Ok(())
    }

    pub async fn get_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphNode>> {
        let q = query("MATCH (fg:FeatureGraph {id: $id}) RETURN fg").param("id", id.to_string());

        let rows = self.execute_with_params(q).await?;
        if let Some(row) = rows.first() {
            let node: neo4rs::Node = row.get("fg")?;
            Ok(Some(self.node_to_feature_graph(&node)?))
        } else {
            Ok(None)
        }
    }

    pub async fn get_feature_graph_detail(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>> {
        let fg = self.get_feature_graph(id).await?;
        let Some(fg) = fg else { return Ok(None) };

        let q = query(
            "MATCH (fg:FeatureGraph {id: $id})-[r:INCLUDES_ENTITY]->(e)
             RETURN labels(e)[0] AS entity_type,
                    COALESCE(e.path, e.name, e.id) AS entity_id,
                    COALESCE(e.name, e.path) AS name,
                    r.role AS role,
                    e.pagerank AS pagerank,
                    COALESCE(e.file_path, e.path) AS file_path,
                    left(COALESCE(e.docstring, ''), 2000) AS docstring,
                    e.visibility AS visibility,
                    e.line_start AS line_start,
                    e.params AS params,
                    e.return_type AS return_type,
                    COALESCE(e.is_async, false) AS is_async,
                    COALESCE(e.is_unsafe, false) AS is_unsafe",
        )
        .param("id", id.to_string());

        let rows = self.execute_with_params(q).await?;

        // Find max pagerank for normalization (0.0–1.0 within the feature graph)
        let max_pr = rows
            .iter()
            .filter_map(|row| row.get::<f64>("pagerank").ok())
            .fold(0.0_f64, f64::max);

        let entities = rows
            .iter()
            .map(|row| {
                let raw_pr: Option<f64> = row.get::<f64>("pagerank").ok();
                let importance_score = if max_pr > 0.0 {
                    raw_pr.map(|pr| pr / max_pr)
                } else {
                    None
                };
                let entity_type = row.get::<String>("entity_type").unwrap_or_default();
                let name = row.get::<String>("name").ok();
                let non_empty =
                    |k: &str| row.get::<String>(k).ok().filter(|v| !v.trim().is_empty());
                let visibility = non_empty("visibility").and_then(|v| normalize_visibility(&v));
                let signature = match (entity_type.as_str(), name.as_deref()) {
                    ("Function", Some(n)) => Some(build_function_signature(
                        n,
                        visibility.as_deref(),
                        row.get::<bool>("is_async").unwrap_or(false),
                        row.get::<bool>("is_unsafe").unwrap_or(false),
                        non_empty("params").as_deref(),
                        non_empty("return_type").as_deref(),
                    )),
                    ("Struct", Some(n)) => {
                        Some(build_type_signature("struct", n, visibility.as_deref()))
                    }
                    ("Trait", Some(n)) => {
                        Some(build_type_signature("trait", n, visibility.as_deref()))
                    }
                    ("Enum", Some(n)) => {
                        Some(build_type_signature("enum", n, visibility.as_deref()))
                    }
                    _ => None,
                };
                FeatureGraphEntity {
                    entity_type,
                    entity_id: row.get::<String>("entity_id").unwrap_or_default(),
                    name,
                    role: row.get::<String>("role").ok(),
                    importance_score,
                    file_path: non_empty("file_path"),
                    docstring: row
                        .get::<String>("docstring")
                        .ok()
                        .and_then(|d| clean_entity_docstring(&d)),
                    signature,
                    line_start: row
                        .get::<i64>("line_start")
                        .ok()
                        .and_then(|l| u32::try_from(l).ok()),
                    visibility,
                }
            })
            .collect();

        // Fetch intra-graph relations (CALLS, IMPORTS, EXTENDS, IMPLEMENTS etc.)
        let rel_q = query(
            "MATCH (fg:FeatureGraph {id: $id})-[:INCLUDES_ENTITY]->(a)
             MATCH (fg)-[:INCLUDES_ENTITY]->(b)
             WHERE a <> b
             MATCH (a)-[r:CALLS|IMPORTS|EXTENDS|IMPLEMENTS|IMPLEMENTS_TRAIT|IMPLEMENTS_FOR]->(b)
             RETURN labels(a)[0] AS source_type,
                    COALESCE(a.path, a.name, a.id) AS source_id,
                    labels(b)[0] AS target_type,
                    COALESCE(b.path, b.name, b.id) AS target_id,
                    type(r) AS relation_type",
        )
        .param("id", id.to_string());

        let rel_rows = self.execute_with_params(rel_q).await?;
        let relations = rel_rows
            .iter()
            .map(|row| FeatureGraphRelation {
                source_type: row.get::<String>("source_type").unwrap_or_default(),
                source_id: row.get::<String>("source_id").unwrap_or_default(),
                target_type: row.get::<String>("target_type").unwrap_or_default(),
                target_id: row.get::<String>("target_id").unwrap_or_default(),
                relation_type: row.get::<String>("relation_type").unwrap_or_default(),
            })
            .collect();

        Ok(Some(FeatureGraphDetail {
            graph: fg,
            entities,
            relations,
        }))
    }

    pub async fn list_feature_graphs(
        &self,
        project_id: Option<Uuid>,
    ) -> Result<Vec<FeatureGraphNode>> {
        let cypher = if project_id.is_some() {
            "MATCH (fg:FeatureGraph {project_id: $pid})
             OPTIONAL MATCH (fg)-[:INCLUDES_ENTITY]->(e)
             RETURN fg, count(e) AS entity_count
             ORDER BY fg.updated_at DESC, fg.id DESC"
        } else {
            "MATCH (fg:FeatureGraph)
             OPTIONAL MATCH (fg)-[:INCLUDES_ENTITY]->(e)
             RETURN fg, count(e) AS entity_count
             ORDER BY fg.updated_at DESC, fg.id DESC"
        };

        let q = query(cypher).param(
            "pid",
            project_id.map(|id| id.to_string()).unwrap_or_default(),
        );

        let rows = self.execute_with_params(q).await?;
        let mut graphs = Vec::new();
        for row in &rows {
            let node: neo4rs::Node = row.get("fg")?;
            if still_there(&node) {
                let mut fg = self.node_to_feature_graph(&node)?;
                fg.entity_count = row.get::<i64>("entity_count").ok();
                graphs.push(fg);
            }
        }
        Ok(graphs)
    }

    pub async fn list_feature_graphs_among(
        &self,
        wanted: &FeatureGraphsWanted<'_>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<FeatureGraphNode>, usize)> {
        const WANTED: &str = "
            MATCH (fg:FeatureGraph)
            WHERE ($every OR fg.project_id IN $projects)
              AND ($words = ''
                OR toLower(fg.name) CONTAINS $words
                OR toLower(coalesce(fg.description, '')) CONTAINS $words
                OR toLower(coalesce(fg.entry_function, '')) CONTAINS $words)
            ";
        let projects = wanted.projects.unwrap_or_default().iter();
        let projects: Vec<String> = projects.map(Uuid::to_string).collect();
        let asked = |rest: &str| {
            query(&format!("{WANTED}{rest}"))
                .param("every", wanted.projects.is_none())
                .param("projects", projects.clone())
                .param("words", wanted.words.to_lowercase())
        };
        let counted = asked("RETURN count(fg) AS total");
        let counted = self.execute_with_params(counted).await?;
        let total = match counted.first() {
            Some(row) => row.get::<i64>("total")?,
            None => 0,
        };
        if total == 0 {
            return Ok((vec![], 0));
        }
        let order = match wanted.sort {
            FeatureGraphSort::Changed => "fg.updated_at DESC",
            FeatureGraphSort::Name => "toLower(fg.name)",
            FeatureGraphSort::Entities => "entity_count DESC",
        };
        let most = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
        let page = asked(&format!(
            "RETURN fg, COUNT {{ (fg)-[:INCLUDES_ENTITY]->() }} AS entity_count
             ORDER BY {order}, fg.id DESC
             SKIP $offset LIMIT $limit"
        ));
        let page = page
            .param("offset", most(offset))
            .param("limit", most(limit));
        let rows = self.execute_with_params(page).await?;
        let mut graphs = Vec::new();
        for row in &rows {
            let node: neo4rs::Node = row.get("fg")?;
            if still_there(&node) {
                let mut graph = self.node_to_feature_graph(&node)?;
                graph.entity_count = Some(row.get("entity_count")?);
                graphs.push(graph);
            }
        }
        Ok((graphs, total as usize))
    }

    pub async fn delete_feature_graph(&self, id: Uuid) -> Result<bool> {
        let q = query(
            "MATCH (fg:FeatureGraph {id: $id})
             DETACH DELETE fg
             RETURN count(fg) AS deleted",
        )
        .param("id", id.to_string());

        let rows = self.execute_with_params(q).await?;
        if let Some(row) = rows.first() {
            let deleted: i64 = row.get("deleted").unwrap_or(0);
            Ok(deleted > 0)
        } else {
            Ok(false)
        }
    }

    /// `false` when the code has no such entity, or when there is no such graph: nothing is added.
    pub async fn add_entity_to_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
        role: Option<&str>,
        project_id: Option<Uuid>,
    ) -> Result<bool> {
        let entity = named_entity(entity_type, project_id.is_some(), "$entity_id")
            .ok_or_else(|| anyhow::anyhow!("Unsupported entity type: {entity_type}"))?;
        // No role leaves the one that it had.
        let role_clause = role.map_or("", |_| ", r.role = $role");
        let q = query(&format!(
            "MATCH (fg:FeatureGraph {{id: $fg_id}})
             MATCH {entity}
             MERGE (fg)-[r:INCLUDES_ENTITY]->(e)
             SET fg.updated_at = $now{role_clause}
             RETURN count(e) AS added"
        ))
        .param("fg_id", feature_graph_id.to_string())
        .param("entity_id", entity_id)
        .param("role", role.unwrap_or_default())
        .param(
            "project_id",
            project_id.map(|id| id.to_string()).unwrap_or_default(),
        )
        .param("now", chrono::Utc::now().to_rfc3339());
        let rows = self.execute_with_params(q).await?;
        let added = rows
            .first()
            .map(|row| row.get::<i64>("added"))
            .transpose()?;
        Ok(added > Some(0))
    }

    pub async fn remove_entity_from_feature_graph(
        &self,
        feature_graph_id: Uuid,
        entity_type: &str,
        entity_id: &str,
    ) -> Result<bool> {
        let match_prop = match entity_type.to_lowercase().as_str() {
            "file" => "path",
            _ => "name",
        };
        let label = match entity_type.to_lowercase().as_str() {
            "file" => "File",
            "function" => "Function",
            "struct" => "Struct",
            "trait" => "Trait",
            "enum" => "Enum",
            _ => return Err(anyhow::anyhow!("Unsupported entity type: {}", entity_type)),
        };

        let cypher = format!(
            "MATCH (fg:FeatureGraph {{id: $fg_id}})-[r:INCLUDES_ENTITY]->(e:{} {{{}: $entity_id}})
             DELETE r
             RETURN count(r) AS deleted",
            label, match_prop
        );

        let q = query(&cypher)
            .param("fg_id", feature_graph_id.to_string())
            .param("entity_id", entity_id.to_string());

        let rows = self.execute_with_params(q).await?;
        if let Some(row) = rows.first() {
            let deleted: i64 = row.get("deleted").unwrap_or(0);
            Ok(deleted > 0)
        } else {
            Ok(false)
        }
    }

    /// Expand a feature graph by finding semantically similar functions via vector search.
    ///
    /// For each input function that has an embedding stored in Neo4j, performs HNSW vector
    /// search to find the top-5 most similar functions in the project. Results are filtered
    /// by cosine score > 0.8 and optionally by Louvain community membership.
    ///
    /// Returns `(function_name, file_path, cosine_score)` for new functions not already
    /// in the input set, deduplicated by keeping the best score per function.
    ///
    /// Best-effort: returns empty Vec on any error (embeddings not available, index missing, etc.)
    pub async fn expand_by_vector_similarity(
        &self,
        functions: &[String],
        project_id: Uuid,
        community_filter: Option<i64>,
    ) -> Vec<(String, String, f64)> {
        let func_set: std::collections::HashSet<&str> =
            functions.iter().map(|s| s.as_str()).collect();

        // Batch-retrieve embeddings for all input functions
        let q = query(
            r#"
            MATCH (fn:Function)<-[:CONTAINS]-(f:File)<-[:CONTAINS]-(p:Project {id: $project_id})
            WHERE fn.name IN $names AND fn.embedding IS NOT NULL
            RETURN fn.name AS name, fn.embedding AS embedding
            "#,
        )
        .param("project_id", project_id.to_string())
        .param("names", functions.to_vec());

        let rows = match self.execute_with_params(q).await {
            Ok(rows) => rows,
            Err(e) => {
                tracing::debug!(
                    "expand_by_vector_similarity: failed to get embeddings: {}",
                    e
                );
                return Vec::new();
            }
        };

        if rows.is_empty() {
            return Vec::new();
        }

        // For each function with an embedding, do vector search for neighbors
        let mut candidates: Vec<(String, String, f64)> = Vec::new();
        for row in &rows {
            let _name: String = match row.get("name") {
                Ok(n) => n,
                Err(_) => continue,
            };
            let embedding: Vec<f64> = match row.get("embedding") {
                Ok(e) => e,
                Err(_) => continue,
            };
            let embedding_f32: Vec<f32> = embedding.iter().map(|&x| x as f32).collect();

            let neighbors = match self
                .vector_search_functions(&embedding_f32, 5, Some(project_id))
                .await
            {
                Ok(n) => n,
                Err(_) => continue,
            };

            for (func_name, file_path, score) in neighbors {
                if func_set.contains(func_name.as_str()) || score < 0.8 {
                    continue;
                }
                candidates.push((func_name, file_path, score));
            }
        }

        // Deduplicate: keep best score per function
        let mut best: std::collections::HashMap<String, (String, f64)> =
            std::collections::HashMap::new();
        for (name, path, score) in candidates {
            let entry = best.entry(name).or_insert((path.clone(), 0.0));
            if score > entry.1 {
                *entry = (path, score);
            }
        }

        // Apply community filter if provided — single batch query
        if let Some(target_cid) = community_filter {
            let candidate_names: Vec<String> = best.keys().cloned().collect();
            if !candidate_names.is_empty() {
                let cq = query(
                    r#"
                    MATCH (fn:Function)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p:Project {id: $project_id})
                    WHERE fn.name IN $names
                    RETURN fn.name AS name, fn.community_id AS cid
                    "#,
                )
                .param("project_id", project_id.to_string())
                .param("names", candidate_names);

                if let Ok(crows) = self.execute_with_params(cq).await {
                    let mut allowed: std::collections::HashSet<String> =
                        std::collections::HashSet::new();
                    for crow in &crows {
                        if let Ok(name) = crow.get::<String>("name") {
                            let cid: Option<i64> = crow.get::<i64>("cid").ok();
                            // Allow if same community or no community data
                            if cid.is_none() || cid == Some(target_cid) {
                                allowed.insert(name);
                            }
                        }
                    }
                    best.retain(|name, _| allowed.contains(name));
                }
            }
        }

        best.into_iter()
            .map(|(name, (path, score))| (name, path, score))
            .collect()
    }

    /// Expand a feature graph by finding related files from the same Louvain community.
    ///
    /// For each input file that has a `community_id` in Neo4j, finds other files in the
    /// same community sorted by PageRank (descending), limited to `max_per_community` per
    /// community. Only returns files not already in the input set.
    ///
    /// Uses a single Cypher query for efficiency (no N+1 pattern).
    ///
    /// Best-effort: returns empty Vec on any error (GDS not run, no community data, etc.)
    pub async fn expand_by_community(
        &self,
        file_paths: &[String],
        project_id: Uuid,
        max_per_community: usize,
    ) -> Vec<String> {
        if file_paths.is_empty() {
            return Vec::new();
        }

        // Single query: for each input file's community, find top-N peers by pagerank
        let q = query(
            r#"
            MATCH (source:File)<-[:CONTAINS]-(p:Project {id: $project_id})
            WHERE source.path IN $paths AND source.community_id IS NOT NULL
            WITH DISTINCT source.community_id AS cid, p
            MATCH (peer:File)<-[:CONTAINS]-(p)
            WHERE peer.community_id = cid AND NOT peer.path IN $paths
            WITH cid, peer
            ORDER BY COALESCE(peer.pagerank, 0.0) DESC, peer.path DESC
            WITH cid, collect(peer.path)[..$limit] AS top_peers
            UNWIND top_peers AS peer_path
            RETURN DISTINCT peer_path
            "#,
        )
        .param("project_id", project_id.to_string())
        .param("paths", file_paths.to_vec())
        .param("limit", max_per_community as i64);

        match self.execute_with_params(q).await {
            Ok(rows) => rows
                .iter()
                .filter_map(|row| row.get::<String>("peer_path").ok())
                .collect(),
            Err(e) => {
                tracing::debug!("expand_by_community failed: {}", e);
                Vec::new()
            }
        }
    }

    /// What surrounds a function: `None` when the project has no function of this name.
    async fn surroundings(
        &self,
        project_id: Uuid,
        entry_function: &str,
        reach: &Reach<'_>,
    ) -> Result<Option<Included>> {
        let should_include = |relation: &str| features::follows(reach.relations, relation);
        let (depth, filter_community) = (reach.depth, reach.bounded);

        // Step 1: Collect all related functions and their files via call graph
        // We collect the entry function + callers + callees, plus community_id for filtering
        let q = query(&format!(
            r#"
            MATCH (entry:Function {{name: $name}})<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p:Project {{id: $project_id}})
            OPTIONAL MATCH (entry)-[:CALLS*1..{depth}]->(callee:Function)
            WHERE EXISTS {{ MATCH (callee)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p) }}
            OPTIONAL MATCH (caller:Function)-[:CALLS*1..{depth}]->(entry)
            WHERE EXISTS {{ MATCH (caller)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p) }}
            WITH entry,
                 collect(DISTINCT callee) AS callees_nodes,
                 collect(DISTINCT caller) AS callers_nodes
            WITH entry, callees_nodes, callers_nodes,
                 [entry] + callees_nodes + callers_nodes AS all_funcs
            UNWIND all_funcs AS f
            WITH DISTINCT f
            WHERE f IS NOT NULL
            RETURN f.name AS func_name, f.file_path AS file_path,
                   f.community_id AS community_id
            "#,
            depth = depth
        ))
        .param("name", entry_function)
        .param("project_id", project_id.to_string());

        let rows = self.execute_with_params(q).await?;

        // Collect unique functions with community info
        let mut functions: Vec<(String, Option<String>, Option<i64>)> = Vec::new();
        let mut files: std::collections::HashSet<String> = std::collections::HashSet::new();

        for row in &rows {
            if let Ok(func_name) = row.get::<String>("func_name") {
                let file_path: Option<String> = row.get::<String>("file_path").ok();
                let community_id: Option<i64> = row.get::<i64>("community_id").ok();
                if let Some(ref fp) = file_path {
                    if !fp.is_empty() {
                        files.insert(fp.clone());
                    }
                }
                functions.push((func_name, file_path, community_id));
            }
        }

        if functions.is_empty() {
            return Ok(None);
        }

        // Step 1a: Community-based filtering (post-traversal)
        // Keep same community OR direct (depth=1) connection OR no community data
        if filter_community {
            let entry_community = functions
                .iter()
                .find(|(name, _, _)| name == entry_function)
                .and_then(|(_, _, cid)| *cid);

            if let Some(entry_cid) = entry_community {
                // Get direct (depth=1) callees and callers for the entry function
                let direct_q = query(
                    r#"
                    MATCH (entry:Function {name: $name})<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p:Project {id: $project_id})
                    OPTIONAL MATCH (entry)-[:CALLS]->(dc:Function)
                    WHERE EXISTS { MATCH (dc)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p) }
                    OPTIONAL MATCH (caller:Function)-[:CALLS]->(entry)
                    WHERE EXISTS { MATCH (caller)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p) }
                    WITH collect(DISTINCT dc.name) AS direct_callees,
                         collect(DISTINCT caller.name) AS direct_callers
                    RETURN direct_callees + direct_callers AS direct_names
                    "#,
                )
                .param("name", entry_function)
                .param("project_id", project_id.to_string());

                let direct_rows = self.execute_with_params(direct_q).await?;
                let mut direct_set: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                if let Some(row) = direct_rows.first() {
                    if let Ok(names) = row.get::<Vec<String>>("direct_names") {
                        for n in names {
                            if !n.is_empty() {
                                direct_set.insert(n);
                            }
                        }
                    }
                }

                // Filter: keep entry + same community + direct connections + unknown community
                functions.retain(|(fname, _, cid)| {
                    fname == entry_function
                        || direct_set.contains(fname)
                        || cid.is_none()
                        || *cid == Some(entry_cid)
                });

                // Rebuild files set from remaining functions
                files.clear();
                for (_, fp, _) in &functions {
                    if let Some(ref fp) = fp {
                        if !fp.is_empty() {
                            files.insert(fp.clone());
                        }
                    }
                }
            }
            // If entry has no community_id → no filtering (backward compat)
        }

        // Step 1b: Expand via IMPLEMENTS_TRAIT + IMPLEMENTS_FOR for structs/enums in collected files
        // The structs and the enums, each as (kind, name)
        let mut types: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        let mut traits: std::collections::HashSet<String> = std::collections::HashSet::new();

        if !files.is_empty()
            && (should_include("implements_trait") || should_include("implements_for"))
        {
            let file_list: Vec<String> = files.iter().cloned().collect();
            let types_q = query(
                r#"
                MATCH (f:File)<-[:CONTAINS]-(p:Project {id: $project_id})
                WHERE f.path IN $files
                OPTIONAL MATCH (f)-[:CONTAINS]->(s:Struct)
                OPTIONAL MATCH (f)-[:CONTAINS]->(e:Enum)
                WITH collect(DISTINCT s) + collect(DISTINCT e) AS types
                UNWIND types AS t
                WITH DISTINCT t WHERE t IS NOT NULL
                OPTIONAL MATCH (impl:Impl)-[:IMPLEMENTS_FOR]->(t)
                OPTIONAL MATCH (impl)-[:IMPLEMENTS_TRAIT]->(tr:Trait)
                RETURN t.name AS type_name, labels(t)[0] AS type_label,
                       collect(DISTINCT tr.name) AS trait_names
                "#,
            )
            .param("project_id", project_id.to_string())
            .param("files", file_list);

            let type_rows = self.execute_with_params(types_q).await?;
            for row in &type_rows {
                if let (Ok(label), Ok(name)) = (
                    row.get::<String>("type_label"),
                    row.get::<String>("type_name"),
                ) {
                    types.insert((label.to_lowercase(), name));
                }
                if let Ok(trait_list) = row.get::<Vec<String>>("trait_names") {
                    for t in trait_list {
                        if !t.is_empty() && !features::is_common_trait(&t) {
                            traits.insert(t);
                        }
                    }
                }
            }
        }

        // Step 1c: Expand via IMPORTS — include files imported by the feature's files
        if !files.is_empty() && should_include("imports") {
            let file_list: Vec<String> = files.iter().cloned().collect();
            let imports_q = query(
                r#"
                MATCH (f:File)-[:IMPORTS]->(imported:File)<-[:CONTAINS]-(p:Project {id: $project_id})
                WHERE f.path IN $files
                RETURN DISTINCT imported.path AS imported_path
                "#,
            )
            .param("project_id", project_id.to_string())
            .param("files", file_list);

            let import_rows = self.execute_with_params(imports_q).await?;
            for row in &import_rows {
                if let Ok(imported_path) = row.get::<String>("imported_path") {
                    if !imported_path.is_empty() {
                        files.insert(imported_path);
                    }
                }
            }
        }

        // Step 1d: Expand via vector similarity — find semantically similar functions (best-effort)
        // Uses HNSW vector search on function embeddings, filtered by community if enabled
        // Functions added here get role "support" instead of "core_logic"
        let mut vector_expanded_funcs: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        {
            let func_names: Vec<String> = functions.iter().map(|(n, _, _)| n.clone()).collect();
            let entry_cid = functions
                .iter()
                .find(|(n, _, _)| n == entry_function)
                .and_then(|(_, _, cid)| *cid);
            let community_filter = if filter_community { entry_cid } else { None };

            let vector_neighbors = self
                .expand_by_vector_similarity(&func_names, project_id, community_filter)
                .await;

            for (func_name, file_path, _score) in vector_neighbors {
                if !functions.iter().any(|(n, _, _)| n == &func_name) {
                    if !file_path.is_empty() {
                        files.insert(file_path.clone());
                    }
                    vector_expanded_funcs.insert(func_name.clone());
                    functions.push((func_name, Some(file_path), None));
                }
            }
        }

        // Step 1e: Expand via community — find related files in the same Louvain cluster (best-effort)
        // For each file's community, adds top-5 peers by PageRank that aren't already included
        {
            let file_list: Vec<String> = files.iter().cloned().collect();
            let community_files = self.expand_by_community(&file_list, project_id, 5).await;

            for file_path in community_files {
                files.insert(file_path);
            }
        }

        let mut included = Included::new();
        for (name, _, _) in functions {
            let role = if name == entry_function {
                "entry_point"
            } else if vector_expanded_funcs.contains(&name) {
                "support"
            } else {
                "core_logic"
            };
            included.entry(("function", role)).or_default().insert(name);
        }
        included.insert(("file", "support"), files.into_iter().collect());
        for (kind, name) in types {
            let kind = if kind == "enum" { "enum" } else { "struct" };
            let of_kind = included.entry((kind, "data_model")).or_default();
            of_kind.insert(name);
        }
        included.insert(("trait", "trait_contract"), traits.into_iter().collect());
        Ok(Some(included))
    }

    /// Creates a graph of what surrounds a function. `None` when the project has no function of this name.
    #[allow(clippy::too_many_arguments)]
    pub async fn auto_build_feature_graph(
        &self,
        name: &str,
        description: Option<&str>,
        project_id: Uuid,
        entry_function: &str,
        depth: u32,
        include_relations: Option<&[String]>,
        filter_community: Option<bool>,
    ) -> Result<Option<FeatureGraphDetail>> {
        let now = chrono::Utc::now();
        let graph = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: name.to_string(),
            description: description.map(str::to_string),
            project_id,
            created_at: now,
            updated_at: now,
            entity_count: None,
            entry_function: Some(entry_function.to_string()),
            build_depth: Some(depth.clamp(1, 5)),
            include_relations: include_relations.map(<[_]>::to_vec),
            filter_community,
        };
        let reach = Reach::of(&graph);
        let found = self.surroundings(project_id, entry_function, &reach);
        let Some(included) = found.await? else {
            return Ok(None);
        };
        let mut writes = vec![creation(&graph)];
        writes.extend(inclusion(&graph, &included));
        self.write_whole(writes).await?;
        let written = self.get_feature_graph_detail(graph.id).await?;
        written.map(Some).ok_or_else(|| {
            anyhow::anyhow!("Feature graph {} disappeared after its build", graph.id)
        })
    }

    /// Builds a graph again as it was built, from what the code has become: what is found takes the place of what it
    /// included. `None` for a graph that was not built from a function. When there is no such function any more, the
    /// graph stays as it is, and this fails.
    pub async fn refresh_feature_graph(&self, id: Uuid) -> Result<Option<FeatureGraphDetail>> {
        let graph = self.get_feature_graph(id).await?;
        let graph = graph.ok_or_else(|| Missing::new("Feature graph", id))?;
        let Some(entry) = &graph.entry_function else {
            return Ok(None);
        };
        let reach = Reach::of(&graph);
        let found = self.surroundings(graph.project_id, entry, &reach);
        let included = found.await?.ok_or_else(|| {
            anyhow::anyhow!("No function found matching '{entry}' during refresh")
        })?;
        let mut writes =
            vec![
                query("MATCH (:FeatureGraph {id: $fg_id})-[r:INCLUDES_ENTITY]->() DELETE r")
                    .param("fg_id", id.to_string()),
            ];
        writes.extend(inclusion(&graph, &included));
        self.write_whole(writes).await?;
        self.get_feature_graph_detail(id).await
    }

    /// Get the top N most connected functions for a project, ranked by
    /// (callers + callees). Used for auto-generating feature graphs after sync.
    pub async fn get_top_entry_functions(
        &self,
        project_id: Uuid,
        limit: usize,
    ) -> Result<Vec<String>> {
        let q = query(
            r#"
            MATCH (f:Function)<-[:CONTAINS]-(:File)<-[:CONTAINS]-(p:Project {id: $project_id})
            OPTIONAL MATCH (f)-[:CALLS]->(callee:Function)
            OPTIONAL MATCH (caller:Function)-[:CALLS]->(f)
            WITH f, count(DISTINCT callee) AS callees, count(DISTINCT caller) AS callers
            WITH f, callers + callees AS connections
            WHERE connections > 0
            RETURN f.name AS name
            ORDER BY connections DESC, f.id DESC
            LIMIT $limit
            "#,
        )
        .param("project_id", project_id.to_string())
        .param("limit", limit as i64);

        let mut result = self.graph.execute(q).await?;
        let mut functions = Vec::new();

        while let Some(row) = result.next().await? {
            if let Ok(name) = row.get::<String>("name") {
                functions.push(name);
            }
        }

        Ok(functions)
    }

    /// Compute statistics for a feature graph.
    pub async fn get_feature_graph_statistics(
        &self,
        id: Uuid,
    ) -> Result<Option<FeatureGraphStatistics>> {
        let Some(detail) = self.get_feature_graph_detail(id).await? else {
            return Ok(None);
        };
        let q = query(
            "MATCH (fg:FeatureGraph {id: $id})-[:INCLUDES_ENTITY]->(a)
             MATCH (a)-[r:CALLS|IMPORTS|EXTENDS|IMPLEMENTS|IMPLEMENTS_TRAIT|IMPLEMENTS_FOR]-(b)
             WHERE NOT (fg)-[:INCLUDES_ENTITY]->(b)
             RETURN COALESCE(a.path, a.name) AS a_id, startNode(r) = a AS is_outgoing",
        )
        .param("id", id.to_string());
        let mut stream = self.graph.execute(q).await?;
        let mut border = Border::default();
        while let Some(row) = stream.next().await? {
            border.cross(
                row.get("a_id").unwrap_or_default(),
                row.get("is_outgoing").unwrap_or(false),
            );
        }
        Ok(Some(features::statistics(detail, border)))
    }

    /// Compare two feature graphs.
    pub async fn compare_feature_graphs(
        &self,
        id_a: Uuid,
        id_b: Uuid,
    ) -> Result<Option<FeatureGraphComparison>> {
        let Some(a) = self.get_feature_graph_detail(id_a).await? else {
            return Ok(None);
        };
        let b = self.get_feature_graph_detail(id_b).await?;
        Ok(b.map(|b| features::comparison(&a, &b)))
    }

    /// Find feature graphs that overlap with a reference graph.
    pub async fn find_overlapping_feature_graphs(
        &self,
        id: Uuid,
        min_overlap: f64,
    ) -> Result<Vec<FeatureGraphOverlap>> {
        let Some(reference) = self.get_feature_graph_detail(id).await? else {
            return Ok(vec![]);
        };
        let project = Some(reference.graph.project_id);
        let mut others = Vec::new();
        for other in self.list_feature_graphs(project).await? {
            others.extend(self.get_feature_graph_detail(other.id).await?);
        }
        Ok(features::overlaps(&reference, &others, min_overlap))
    }

    fn node_to_feature_graph(&self, node: &neo4rs::Node) -> Result<FeatureGraphNode> {
        Ok(FeatureGraphNode {
            id: node.get::<String>("id")?.parse()?,
            name: node.get("name")?,
            description: node.get::<String>("description").ok().and_then(|s| {
                if s.is_empty() {
                    None
                } else {
                    Some(s)
                }
            }),
            project_id: node.get::<String>("project_id")?.parse()?,
            created_at: node
                .get::<String>("created_at")?
                .parse()
                .unwrap_or_else(|_| chrono::Utc::now()),
            updated_at: node
                .get::<String>("updated_at")?
                .parse()
                .unwrap_or_else(|_| chrono::Utc::now()),
            entity_count: None,
            // Stored `''` and `0` for a graph that nobody built from a function.
            entry_function: node
                .get::<String>("entry_function")
                .ok()
                .filter(|f| !f.is_empty()),
            build_depth: node
                .get::<i64>("build_depth")
                .ok()
                .filter(|depth| *depth > 0)
                .and_then(unsigned_opt::<u32>),
            include_relations: node
                .get::<String>("include_relations")
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok()),
            filter_community: node.get::<bool>("filter_community").ok(),
        })
    }
}
