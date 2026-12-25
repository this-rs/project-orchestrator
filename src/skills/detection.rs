//! Skill Detection Engine — Louvain community detection on the SYNAPSE graph.
//!
//! Detects emergent neural skill clusters by analyzing the SYNAPSE (Note↔Note)
//! subgraph using the Louvain algorithm. Each detected community of strongly
//! connected notes becomes a candidate skill.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::graph::algorithms::{compute_cohesion, louvain_communities};
use crate::graph::{AnalyticsConfig, CodeEdge, CodeEdgeType, CodeGraph, CodeNode, CodeNodeType};

#[allow(unused_imports)]
use crate::notes::NoteManager;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

/// Notes processed per self-heal backfill batch when the SYNAPSE graph is
/// found to be under `min_notes_for_detection`. Kept small and single-batch
/// (unlike `SynapseReplenishCheck`'s global 12h sweep) so an on-demand
/// `detect_skills`/maintenance call stays fast and project-scoped instead of
/// risking a multi-minute multi-tenant rebuild.
const SELF_HEAL_BATCH_SIZE: usize = 200;
/// Max neighbours linked per note during self-heal (mirrors the heartbeat's
/// default so calibrated similarity thresholds behave consistently).
const SELF_HEAL_MAX_NEIGHBORS: usize = 10;

// ============================================================================
// Configuration
// ============================================================================

/// Configuration for the skill detection pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillDetectionConfig {
    /// Minimum SYNAPSE weight to include in the graph (default: 0.1)
    pub min_synapse_weight: f64,
    /// Minimum number of notes in a cluster to become a skill (default: 3)
    pub min_cluster_size: usize,
    /// Minimum cohesion score for a cluster to become a skill (default: 0.3)
    pub min_cohesion: f64,
    /// Louvain resolution parameter — higher = smaller communities (default: 1.5)
    pub louvain_resolution: f64,
    /// Overlap threshold for deduplication with existing skills (default: 0.7)
    pub overlap_threshold: f64,
    /// Minimum number of notes with synapses required before detection (default: 15)
    pub min_notes_for_detection: usize,
}

impl Default for SkillDetectionConfig {
    fn default() -> Self {
        Self {
            min_synapse_weight: 0.1,
            min_cluster_size: 3,
            min_cohesion: 0.5,
            louvain_resolution: 1.5,
            overlap_threshold: 0.7,
            min_notes_for_detection: 15,
        }
    }
}

// ============================================================================
// Detection Result
// ============================================================================

/// Status of the detection pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ClusterDetectionStatus {
    /// Detection completed successfully.
    Success,
    /// Not enough data to run detection.
    InsufficientData,
}

/// Result of the skill detection pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterDetectionResult {
    /// Overall status of detection.
    pub status: ClusterDetectionStatus,
    /// Detected skill candidates (empty if insufficient data).
    pub candidates: Vec<SkillCandidate>,
    /// Total number of notes in the SYNAPSE graph.
    pub total_notes: usize,
    /// Total number of SYNAPSE edges used.
    pub total_synapses: usize,
    /// Global modularity score from Louvain.
    pub modularity: f64,
    /// Human-readable message.
    pub message: String,
}

/// A candidate skill detected by Louvain community detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillCandidate {
    /// Community ID from Louvain.
    pub community_id: u32,
    /// Note IDs belonging to this cluster.
    pub member_note_ids: Vec<String>,
    /// Cohesion score (0.0 - 1.0).
    pub cohesion: f64,
    /// Number of notes in the cluster.
    pub size: usize,
    /// Auto-generated label from common path prefix heuristic.
    pub label: String,
}

// ============================================================================
// Post-filtering: prune weakly-connected members
// ============================================================================

/// Minimum average internal SYNAPSE weight for a note to stay in a cluster.
/// Notes below this threshold are considered "noise" — they got pulled into
/// the community by transitive synapse chains but aren't semantically core.
const MIN_INTERNAL_WEIGHT: f64 = 0.2;

/// Filter out cluster members whose average SYNAPSE weight to other members
/// is below `MIN_INTERNAL_WEIGHT`.
///
/// This removes notes that Louvain assigned to a community transitively
/// but that have weak direct connections to other cluster members.
///
/// After filtering, clusters that drop below `min_cluster_size` are removed entirely.
pub fn filter_weak_members(
    candidates: Vec<SkillCandidate>,
    edges: &[(String, String, f64)],
    min_cluster_size: usize,
) -> Vec<SkillCandidate> {
    // Build edge weight lookup: (from, to) → weight (bidirectional)
    let mut weight_map: HashMap<(&str, &str), f64> = HashMap::new();
    for (from, to, w) in edges {
        weight_map.insert((from.as_str(), to.as_str()), *w);
        weight_map.insert((to.as_str(), from.as_str()), *w);
    }

    candidates
        .into_iter()
        .filter_map(|mut candidate| {
            if candidate.member_note_ids.len() <= min_cluster_size {
                // Too small to prune — keep as-is (Louvain already validated cohesion)
                return Some(candidate);
            }

            let members: std::collections::HashSet<&str> = candidate
                .member_note_ids
                .iter()
                .map(|s| s.as_str())
                .collect();

            // Compute average internal weight for each member
            let strong_members: Vec<String> = candidate
                .member_note_ids
                .iter()
                .filter(|note_id| {
                    let other_members: Vec<&&str> =
                        members.iter().filter(|m| **m != note_id.as_str()).collect();

                    if other_members.is_empty() {
                        return true; // single-member cluster, keep
                    }

                    let total_weight: f64 = other_members
                        .iter()
                        .map(|other| {
                            weight_map
                                .get(&(note_id.as_str(), **other))
                                .copied()
                                .unwrap_or(0.0)
                        })
                        .sum();

                    let avg_weight = total_weight / other_members.len() as f64;
                    avg_weight >= MIN_INTERNAL_WEIGHT
                })
                .cloned()
                .collect();

            let pruned = candidate.member_note_ids.len() - strong_members.len();
            if pruned > 0 {
                tracing::debug!(
                    community = candidate.community_id,
                    pruned,
                    remaining = strong_members.len(),
                    "Pruned {} weakly-connected members from cluster #{}",
                    pruned,
                    candidate.community_id
                );
            }

            if strong_members.len() < min_cluster_size {
                // Cluster too small after pruning — discard
                None
            } else {
                candidate.size = strong_members.len();
                candidate.member_note_ids = strong_members;
                Some(candidate)
            }
        })
        .collect()
}

// ============================================================================
// Cluster → Skill Conversion
// ============================================================================

/// Convert a detected cluster into a SkillNode with computed metrics.
///
/// - `name` is generated from member note tags (via `naming::generate_skill_name`)
/// - `energy` = weighted average of note energies (weighted by importance)
/// - `cohesion` = from Louvain community cohesion score
/// - `coverage` = cluster size (number of nodes in the Louvain community)
pub fn cluster_to_skill(
    candidate: &SkillCandidate,
    notes: &[crate::notes::Note],
    project_id: uuid::Uuid,
    _total_notes: usize,
) -> crate::skills::SkillNode {
    use super::naming::generate_skill_name;

    // Collect tags from member notes for naming
    let tags_per_note: Vec<Vec<String>> = notes.iter().map(|n| n.tags.clone()).collect();
    let name = generate_skill_name(&tags_per_note, candidate.community_id, None);

    // Compute weighted energy: sum(energy × importance_weight) / sum(importance_weight)
    let (weighted_sum, weight_sum) = notes.iter().fold((0.0_f64, 0.0_f64), |(ws, wt), note| {
        let w = note.importance.weight();
        (ws + note.computed_energy() * w, wt + w)
    });
    let energy = if weight_sum > 0.0 {
        (weighted_sum / weight_sum).clamp(0.0, 1.0)
    } else {
        0.5 // default if no notes
    };

    // note_count = actual member count, coverage = cluster size (note count)
    let note_count = notes.len() as i64;
    let coverage = candidate.size as i64;

    // Collect all unique tags from member notes
    let mut all_tags: Vec<String> = notes.iter().flat_map(|n| n.tags.iter().cloned()).collect();
    all_tags.sort();
    all_tags.dedup();

    let mut skill = crate::skills::SkillNode::new(Some(project_id), name);
    skill.energy = energy.clamp(0.0, 1.0);
    skill.cohesion = candidate.cohesion.clamp(0.0, 1.0);
    skill.note_count = note_count;
    skill.coverage = coverage;
    skill.tags = all_tags;
    // Description summarizing the cluster
    skill.description = format!(
        "Auto-detected skill from {} notes (cohesion: {:.2}, modularity cluster #{})",
        candidate.size, candidate.cohesion, candidate.community_id
    );

    skill
}

/// Compute the Jaccard similarity between two sets of note IDs.
///
/// Jaccard = |intersection| / |union|
pub fn jaccard_similarity(set_a: &[String], set_b: &[String]) -> f64 {
    let a: std::collections::HashSet<&str> = set_a.iter().map(|s| s.as_str()).collect();
    let b: std::collections::HashSet<&str> = set_b.iter().map(|s| s.as_str()).collect();
    let intersection = a.intersection(&b).count();
    let union = a.union(&b).count();
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

// ============================================================================
// Deduplication
// ============================================================================

/// Outcome of deduplication for a single candidate.
#[derive(Debug, Clone)]
pub enum DeduplicationOutcome {
    /// Candidate is new — should be created as a fresh skill.
    New(SkillCandidate),
    /// Candidate overlaps significantly with an existing skill — merge into it.
    Merge {
        existing_skill_id: Uuid,
        candidate: SkillCandidate,
        jaccard: f64,
    },
}

/// Collapse near-duplicate candidates against **each other** (inter-candidate
/// dedup), before comparing against existing skills.
///
/// Louvain can emit multiple candidates covering almost the same member set
/// (constat 5: duplicate skills). Greedy pass in input order: a candidate is
/// dropped if its Jaccard against an already-kept candidate exceeds
/// `overlap_threshold`. Guarantees no surviving candidate pair with
/// Jaccard > `overlap_threshold`.
pub fn dedupe_inter_candidates(
    candidates: Vec<SkillCandidate>,
    overlap_threshold: f64,
) -> Vec<SkillCandidate> {
    let mut kept: Vec<SkillCandidate> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let is_dup = kept.iter().any(|k| {
            jaccard_similarity(&candidate.member_note_ids, &k.member_note_ids) > overlap_threshold
        });
        if !is_dup {
            kept.push(candidate);
        }
    }
    kept
}

/// Deduplicate candidates against existing skills.
///
/// For each candidate, compute the Jaccard similarity of its member_note_ids
/// against each existing skill's member set. If Jaccard > overlap_threshold,
/// the candidate is classified as a Merge (update existing skill); otherwise
/// it's classified as New (create fresh skill).
///
/// If a candidate overlaps with multiple existing skills, the one with the
/// highest Jaccard score wins.
pub fn deduplicate_candidates(
    candidates: Vec<SkillCandidate>,
    existing_skills: &[(Uuid, Vec<String>)], // (skill_id, member_note_ids)
    overlap_threshold: f64,
) -> Vec<DeduplicationOutcome> {
    candidates
        .into_iter()
        .map(|candidate| {
            // Find the existing skill with highest Jaccard overlap
            let best_match = existing_skills
                .iter()
                .map(|(skill_id, members)| {
                    let jaccard = jaccard_similarity(&candidate.member_note_ids, members);
                    (*skill_id, jaccard)
                })
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            match best_match {
                Some((skill_id, jaccard)) if jaccard >= overlap_threshold => {
                    DeduplicationOutcome::Merge {
                        existing_skill_id: skill_id,
                        candidate,
                        jaccard,
                    }
                }
                _ => DeduplicationOutcome::New(candidate),
            }
        })
        .collect()
}

// ============================================================================
// Persistence
// ============================================================================

/// Persist detected skills into the graph store.
///
/// For each `DeduplicationOutcome`:
/// - `New`: creates a new SkillNode + adds all members
/// - `Merge`: updates the existing skill's energy/cohesion + syncs members
///
/// Returns the list of created or updated SkillNode IDs.
pub async fn persist_detected_skills(
    graph_store: &dyn crate::neo4j::traits::GraphStore,
    outcomes: &[DeduplicationOutcome],
    notes: &HashMap<String, crate::notes::Note>,
    project_id: Uuid,
    total_notes: usize,
) -> anyhow::Result<Vec<Uuid>> {
    let mut result_ids = Vec::new();

    for outcome in outcomes {
        match outcome {
            DeduplicationOutcome::New(candidate) => {
                // Collect member notes for this candidate
                let member_notes: Vec<&crate::notes::Note> = candidate
                    .member_note_ids
                    .iter()
                    .filter_map(|id| notes.get(id))
                    .collect();

                let member_notes_owned: Vec<crate::notes::Note> =
                    member_notes.iter().map(|n| (*n).clone()).collect();

                // Convert cluster to skill
                let skill =
                    cluster_to_skill(candidate, &member_notes_owned, project_id, total_notes);
                let skill_id = skill.id;

                // Create the skill node
                graph_store.create_skill(&skill).await?;

                // Add all members
                for note in &member_notes {
                    graph_store
                        .add_skill_member(skill_id, "note", note.id)
                        .await?;
                }

                result_ids.push(skill_id);
            }
            DeduplicationOutcome::Merge {
                existing_skill_id,
                candidate,
                ..
            } => {
                // Get the existing skill
                if let Some(mut skill) = graph_store.get_skill(*existing_skill_id).await? {
                    // Collect member notes
                    let member_notes: Vec<&crate::notes::Note> = candidate
                        .member_note_ids
                        .iter()
                        .filter_map(|id| notes.get(id))
                        .collect();

                    let member_notes_owned: Vec<crate::notes::Note> =
                        member_notes.iter().map(|n| (*n).clone()).collect();

                    // Recompute energy from current members
                    let (weighted_sum, weight_sum) =
                        member_notes_owned
                            .iter()
                            .fold((0.0_f64, 0.0_f64), |(ws, wt), note| {
                                let w = note.importance.weight();
                                (ws + note.computed_energy() * w, wt + w)
                            });
                    if weight_sum > 0.0 {
                        skill.energy = (weighted_sum / weight_sum).clamp(0.0, 1.0);
                    }
                    skill.cohesion = candidate.cohesion.clamp(0.0, 1.0);
                    skill.coverage = candidate.size as i64;
                    skill.updated_at = chrono::Utc::now();

                    // Update the skill
                    graph_store.update_skill(&skill).await?;

                    // Add new members (add_skill_member uses MERGE, so duplicates are safe)
                    for note in &member_notes {
                        graph_store
                            .add_skill_member(*existing_skill_id, "note", note.id)
                            .await?;
                    }

                    result_ids.push(*existing_skill_id);
                }
            }
        }
    }

    Ok(result_ids)
}

// ============================================================================
// Graph Construction
// ============================================================================

/// Build a CodeGraph from SYNAPSE edges for Louvain community detection.
///
/// Each note becomes a node (CodeNodeType::Function as proxy), and each
/// SYNAPSE edge becomes a weighted edge. The graph is ready for `louvain_communities()`.
pub fn build_synapse_graph(edges: &[(String, String, f64)], project_id: &str) -> CodeGraph {
    // Collect unique note IDs
    let mut note_ids: Vec<&str> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (from, to, _) in edges {
        if seen.insert(from.as_str()) {
            note_ids.push(from.as_str());
        }
        if seen.insert(to.as_str()) {
            note_ids.push(to.as_str());
        }
    }

    let mut graph = CodeGraph::with_capacity(note_ids.len(), edges.len());

    // Add note nodes (using Function as proxy since CodeNodeType has no Note variant)
    for note_id in &note_ids {
        graph.add_node(CodeNode {
            id: note_id.to_string(),
            node_type: CodeNodeType::Function,
            path: None,
            name: note_id.to_string(),
            project_id: Some(project_id.to_string()),
        });
    }

    // Add SYNAPSE edges
    for (from, to, weight) in edges {
        graph.add_edge(
            from,
            to,
            CodeEdge {
                edge_type: CodeEdgeType::Synapse,
                weight: *weight,
            },
        );
    }

    graph
}

// ============================================================================
// Detection Pipeline
// ============================================================================

/// Run the Louvain-based skill detection pipeline on SYNAPSE edges.
///
/// Returns detected skill candidates filtered by minimum cluster size and cohesion.
pub fn detect_skill_candidates(
    edges: &[(String, String, f64)],
    project_id: &str,
    config: &SkillDetectionConfig,
) -> ClusterDetectionResult {
    // Collect unique note IDs to check threshold
    let mut unique_notes = std::collections::HashSet::new();
    for (from, to, _) in edges {
        unique_notes.insert(from.as_str());
        unique_notes.insert(to.as_str());
    }
    let total_notes = unique_notes.len();
    let total_synapses = edges.len();

    // Cold start guard: not enough data
    if total_notes < config.min_notes_for_detection {
        let suggestion = if total_notes >= 10 {
            " Try running admin(action: 'backfill_synapses') to accelerate synapse creation."
        } else {
            " Continue creating notes and synapses will form naturally."
        };

        return ClusterDetectionResult {
            status: ClusterDetectionStatus::InsufficientData,
            candidates: Vec::new(),
            total_notes,
            total_synapses,
            modularity: 0.0,
            message: format!(
                "Project has {} notes with synapses. Minimum required: {}.{}",
                total_notes, config.min_notes_for_detection, suggestion
            ),
        };
    }

    // Build the graph
    let graph = build_synapse_graph(edges, project_id);

    if graph.node_count() == 0 {
        return ClusterDetectionResult {
            status: ClusterDetectionStatus::InsufficientData,
            candidates: Vec::new(),
            total_notes: 0,
            total_synapses: 0,
            modularity: 0.0,
            message: "No notes found in SYNAPSE graph.".to_string(),
        };
    }

    // Configure Louvain
    let analytics_config = AnalyticsConfig {
        louvain_resolution: config.louvain_resolution,
        ..Default::default()
    };

    // Run Louvain community detection
    let (node_to_community, communities, modularity) =
        louvain_communities(&graph, &analytics_config);

    // Compute cohesion per community
    let cohesion_map = compute_cohesion(&graph, &communities, &node_to_community);

    // Filter communities: apply min_cluster_size and min_cohesion
    let candidates: Vec<SkillCandidate> = communities
        .into_iter()
        .filter_map(|community| {
            let cohesion = cohesion_map.get(&community.id).copied().unwrap_or(0.0);

            if community.size < config.min_cluster_size {
                return None;
            }
            if cohesion < config.min_cohesion {
                return None;
            }

            Some(SkillCandidate {
                community_id: community.id,
                member_note_ids: community.members.clone(),
                cohesion,
                size: community.size,
                label: community.label.clone(),
            })
        })
        .collect();

    // Post-filter: prune weakly-connected members from each cluster
    let candidates = filter_weak_members(candidates, edges, config.min_cluster_size);

    let n_candidates = candidates.len();
    ClusterDetectionResult {
        status: ClusterDetectionStatus::Success,
        candidates,
        total_notes,
        total_synapses,
        modularity,
        message: format!(
            "Detected {} skill candidates from {} notes and {} synapses (modularity: {:.3})",
            n_candidates, total_notes, total_synapses, modularity
        ),
    }
}

/// Self-heals a decayed SYNAPSE graph before it is read for
/// detection/evolution, and returns the (possibly repaired) edge list.
///
/// `SynapseDecayCheck` erodes SYNAPSE weights unconditionally every 6h, while
/// creation is otherwise event-driven (note create/update) or the periodic
/// `SynapseReplenishCheck` heartbeat (every 12h). Between two heartbeat ticks
/// — or if the heartbeat is disabled/lagging — the graph can fall below
/// `min_notes_for_detection`, and both `detect_skills_pipeline` and
/// `run_weekly_maintenance` would otherwise silently no-op forever (see
/// `heartbeat/checks/synapse_replenish.rs` for the original diagnosis).
///
/// This bridges that gap for on-demand/scheduled callers: when the fetched
/// edge list is under threshold and a `NoteManager` is available, it runs one
/// bounded, project-scoped `backfill_synapses` pass (stored embeddings +
/// vector search, no external embedding calls needed) and re-fetches the
/// edges once. Returns `(edges, synapses_repaired)` — `synapses_repaired` is
/// 0 when the graph was already healthy or no `NoteManager` was supplied.
pub async fn ensure_synapse_graph_health(
    graph_store: &dyn crate::neo4j::traits::GraphStore,
    note_manager: Option<&NoteManager>,
    project_id: Uuid,
    config: &SkillDetectionConfig,
) -> anyhow::Result<(Vec<(String, String, f64)>, usize)> {
    let edges = graph_store
        .get_synapse_graph(project_id, config.min_synapse_weight)
        .await?;

    let mut unique_notes = std::collections::HashSet::new();
    for (from, to, _) in &edges {
        unique_notes.insert(from.as_str());
        unique_notes.insert(to.as_str());
    }

    if unique_notes.len() >= config.min_notes_for_detection {
        return Ok((edges, 0));
    }

    let Some(nm) = note_manager else {
        return Ok((edges, 0));
    };

    tracing::info!(
        %project_id,
        unique_notes = unique_notes.len(),
        threshold = config.min_notes_for_detection,
        "detect_skills: synapse graph under threshold, running bounded self-heal"
    );

    let progress = nm
        .backfill_synapses(
            SELF_HEAL_BATCH_SIZE,
            0.0,
            SELF_HEAL_MAX_NEIGHBORS,
            None,
            Some(project_id),
        )
        .await?;

    if progress.synapses_created == 0 {
        return Ok((edges, 0));
    }

    let repaired_edges = graph_store
        .get_synapse_graph(project_id, config.min_synapse_weight)
        .await?;

    tracing::info!(
        %project_id,
        synapses_created = progress.synapses_created,
        "detect_skills: self-heal repaired {} synapses",
        progress.synapses_created
    );

    Ok((repaired_edges, progress.synapses_created))
}

// ============================================================================
// Full Pipeline Orchestrator
// ============================================================================

/// Result of the full detect_skills pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectSkillsPipelineResult {
    /// Detection status
    pub status: ClusterDetectionStatus,
    /// Number of skill candidates detected by Louvain
    pub skills_detected: usize,
    /// Number of new skills created
    pub skills_created: usize,
    /// Number of existing skills updated (merged)
    pub skills_updated: usize,
    /// Total notes in the SYNAPSE graph
    pub total_notes: usize,
    /// Total SYNAPSE edges
    pub total_synapses: usize,
    /// Louvain modularity score
    pub modularity: f64,
    /// Human-readable summary message
    pub message: String,
    /// IDs of created/updated skills
    pub skill_ids: Vec<Uuid>,
    /// Number of note→file anchors created during the auto-anchor prelude (Step 0).
    /// This ensures all notes have fresh LINKED_TO relations before clustering.
    #[serde(default)]
    pub anchors_created: usize,
    /// Number of SYNAPSE edges (re)created by the bounded, project-scoped
    /// self-heal pass triggered when the graph was under
    /// `min_notes_for_detection`. Zero when the graph was already healthy or
    /// no `NoteManager` was supplied. See `ensure_synapse_graph_health`.
    #[serde(default)]
    pub synapses_repaired: usize,
}

/// Run the full skill detection pipeline:
/// 0. Auto-anchor notes to files (ensures fresh LINKED_TO for FileGlob triggers)
/// 1. Fetch SYNAPSE graph from store
/// 2. Run Louvain community detection
/// 3. Deduplicate against existing skills
/// 4. Persist new/updated skills
/// 5. Generate triggers and context templates
///
/// This function is idempotent — re-running updates existing skills
/// rather than creating duplicates.
///
/// `note_manager`: when `Some`, enables the bounded self-heal described in
/// [`ensure_synapse_graph_health`] — pass `None` only in contexts without a
/// `NoteManager` (e.g. unit tests), which preserves the prior no-op-on-empty
/// behavior.
pub async fn detect_skills_pipeline(
    graph_store: &dyn crate::neo4j::traits::GraphStore,
    note_manager: Option<&NoteManager>,
    project_id: Uuid,
    config: &SkillDetectionConfig,
) -> anyhow::Result<DetectSkillsPipelineResult> {
    let project_id_str = project_id.to_string();

    // Load project root_path for path relativization in trigger generation
    let root_path = graph_store
        .get_project(project_id)
        .await
        .ok()
        .flatten()
        .and_then(|p| p.expanded_root_path());

    // Step 0: Auto-anchor notes to files mentioned in their content.
    // This ensures all notes have fresh LINKED_TO relations before clustering,
    // so that generated FileGlob triggers reference correct files.
    let anchors_created =
        match crate::skills::activation::auto_anchor_notes_for_project(graph_store, project_id)
            .await
        {
            Ok(result) => {
                if result.anchors_created > 0 {
                    tracing::info!(
                        %project_id,
                        anchors = result.anchors_created,
                        notes = result.notes_processed,
                        "detect_skills: auto-anchor prelude created {} anchors",
                        result.anchors_created
                    );
                }
                result.anchors_created
            }
            Err(e) => {
                tracing::warn!(
                    %project_id,
                    "detect_skills: auto-anchor prelude failed (continuing): {}",
                    e
                );
                0
            }
        };

    // Step 1: Fetch SYNAPSE edges, self-healing a decayed graph first when
    // possible (see `ensure_synapse_graph_health` — bridges the gap between
    // heartbeat replenish ticks for on-demand callers).
    let (edges, synapses_repaired) =
        ensure_synapse_graph_health(graph_store, note_manager, project_id, config).await?;

    // Step 2: Run Louvain detection
    let detection = detect_skill_candidates(&edges, &project_id_str, config);

    if detection.status == ClusterDetectionStatus::InsufficientData {
        let mut message = detection.message;
        if synapses_repaired > 0 {
            message = format!(
                "{} (self-heal repaired {} synapses but the graph is still below threshold — \
                 continue creating notes or re-run detect_skills shortly.)",
                message, synapses_repaired
            );
        }
        return Ok(DetectSkillsPipelineResult {
            status: ClusterDetectionStatus::InsufficientData,
            skills_detected: 0,
            skills_created: 0,
            skills_updated: 0,
            total_notes: detection.total_notes,
            total_synapses: detection.total_synapses,
            modularity: 0.0,
            message,
            skill_ids: Vec::new(),
            anchors_created,
            synapses_repaired,
        });
    }

    let skills_detected = detection.candidates.len();

    // Step 3: Fetch existing skills for deduplication
    let existing_skills = graph_store.get_live_skills_for_project(project_id).await?;
    let mut existing_members: Vec<(Uuid, Vec<String>)> = Vec::new();
    for skill in &existing_skills {
        let (notes, decisions) = graph_store.get_skill_members(skill.id).await?;
        // Include decision members (MEMBER_OF_SKILL) alongside notes so dedup
        // accounts for decision-backed skills and does not split them (constat 5).
        let member_ids: Vec<String> = notes
            .iter()
            .map(|n| n.id.to_string())
            .chain(decisions.iter().map(|d| d.id.to_string()))
            .collect();
        existing_members.push((skill.id, member_ids));
    }

    // Step 4a: Inter-candidate dedup (collapse near-identical Louvain candidates)
    let candidates = dedupe_inter_candidates(detection.candidates, config.overlap_threshold);

    // Step 4b: Deduplicate against existing skills
    let outcomes = deduplicate_candidates(candidates, &existing_members, config.overlap_threshold);

    let skills_created = outcomes
        .iter()
        .filter(|o| matches!(o, DeduplicationOutcome::New(_)))
        .count();
    let skills_updated = outcomes
        .iter()
        .filter(|o| matches!(o, DeduplicationOutcome::Merge { .. }))
        .count();

    // Step 5: Fetch notes for conversion
    let mut notes_map: HashMap<String, crate::notes::Note> = HashMap::new();
    for outcome in &outcomes {
        let note_ids = match outcome {
            DeduplicationOutcome::New(c) => &c.member_note_ids,
            DeduplicationOutcome::Merge { candidate, .. } => &candidate.member_note_ids,
        };
        for note_id_str in note_ids {
            if !notes_map.contains_key(note_id_str) {
                if let Ok(uuid) = uuid::Uuid::parse_str(note_id_str) {
                    if let Ok(Some(note)) = graph_store.get_note(uuid).await {
                        notes_map.insert(note_id_str.clone(), note);
                    }
                }
            }
        }
    }

    // Step 6: Persist skills
    let skill_ids = persist_detected_skills(
        graph_store,
        &outcomes,
        &notes_map,
        project_id,
        detection.total_notes,
    )
    .await?;

    // Step 7: Generate triggers and templates for each skill
    generate_triggers_for_skills(graph_store, project_id, root_path.as_deref(), &skill_ids).await?;

    let message = format!(
        "Detected {} candidates from {} notes/{} synapses (modularity: {:.3}). Created {} new, updated {} existing skills.",
        skills_detected,
        detection.total_notes,
        detection.total_synapses,
        detection.modularity,
        skills_created,
        skills_updated
    );

    Ok(DetectSkillsPipelineResult {
        status: ClusterDetectionStatus::Success,
        skills_detected,
        skills_created,
        skills_updated,
        total_notes: detection.total_notes,
        total_synapses: detection.total_synapses,
        modularity: detection.modularity,
        message,
        skill_ids,
        anchors_created,
        synapses_repaired,
    })
}

/// Generate trigger patterns and the context template of `skill_ids` from
/// their member notes. Trigger quality is evaluated against the project's
/// notes, and file globs are made relative to `root_path`.
///
/// Used right after detection persists skills, and by maintenance to backfill
/// skills that never got triggers — skill evolution creates its New skills
/// without any, and a skill without triggers can never be activated.
pub async fn generate_triggers_for_skills(
    graph_store: &dyn crate::neo4j::traits::GraphStore,
    project_id: Uuid,
    root_path: Option<&str>,
    skill_ids: &[Uuid],
) -> anyhow::Result<usize> {
    if skill_ids.is_empty() {
        return Ok(0);
    }
    let mut updated = 0;
    // Fetch all project notes for quality evaluation
    let all_project_notes = {
        let max_notes = 5000;
        let filters = crate::notes::NoteFilters {
            limit: Some(max_notes),
            ..Default::default()
        };
        let (notes, _) = graph_store
            .list_notes(Some(project_id), None, &filters)
            .await?;
        if notes.len() >= max_notes as usize {
            tracing::warn!(
                project_id = %project_id,
                count = notes.len(),
                "Project has ≥{} notes — trigger quality evaluation may be incomplete",
                max_notes
            );
        }
        notes
    };

    for skill_id in skill_ids {
        if let Ok(Some(mut skill)) = graph_store.get_skill(*skill_id).await {
            // Get member notes for this skill
            let (member_notes, _) = graph_store.get_skill_members(*skill_id).await?;

            // Generate triggers (no embeddings for now)
            let embeddings = HashMap::new();
            let trigger_result = crate::skills::triggers::generate_all_triggers(
                &member_notes,
                &all_project_notes,
                &embeddings,
                root_path,
            );
            skill.trigger_patterns = trigger_result.triggers;

            // Generate context template
            skill.context_template = Some(crate::skills::templates::generate_context_template(
                &skill.name,
                &skill.description,
                &member_notes,
            ));

            skill.updated_at = chrono::Utc::now();
            graph_store.update_skill(&skill).await?;
            updated += 1;
        }
    }
    Ok(updated)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    /// Helper: create a set of SYNAPSE edges forming 3 distinct clusters.
    fn make_3_clusters() -> Vec<(String, String, f64)> {
        let mut edges = Vec::new();

        // Cluster A: notes 1-5 (fully connected)
        for i in 1..=5 {
            for j in (i + 1)..=5 {
                edges.push((format!("note-{}", i), format!("note-{}", j), 0.9));
            }
        }

        // Cluster B: notes 6-10 (fully connected)
        for i in 6..=10 {
            for j in (i + 1)..=10 {
                edges.push((format!("note-{}", i), format!("note-{}", j), 0.85));
            }
        }

        // Cluster C: notes 11-15 (fully connected)
        for i in 11..=15 {
            for j in (i + 1)..=15 {
                edges.push((format!("note-{}", i), format!("note-{}", j), 0.8));
            }
        }

        // Weak inter-cluster links
        edges.push(("note-1".to_string(), "note-6".to_string(), 0.15));
        edges.push(("note-6".to_string(), "note-11".to_string(), 0.12));

        edges
    }

    #[test]
    fn test_build_synapse_graph() {
        let edges = vec![
            ("a".to_string(), "b".to_string(), 0.5),
            ("b".to_string(), "c".to_string(), 0.7),
            ("a".to_string(), "c".to_string(), 0.3),
        ];

        let graph = build_synapse_graph(&edges, "proj-1");
        assert_eq!(graph.node_count(), 3);
        assert_eq!(graph.edge_count(), 3);
    }

    #[test]
    fn test_build_synapse_graph_deduplicates_nodes() {
        let edges = vec![
            ("a".to_string(), "b".to_string(), 0.5),
            ("a".to_string(), "c".to_string(), 0.3),
            ("b".to_string(), "c".to_string(), 0.7),
        ];

        let graph = build_synapse_graph(&edges, "proj-1");
        assert_eq!(graph.node_count(), 3); // a, b, c — no duplicates
    }

    #[test]
    fn test_detect_insufficient_data() {
        // Only 5 notes — below threshold of 15
        let edges = vec![
            ("n1".to_string(), "n2".to_string(), 0.5),
            ("n2".to_string(), "n3".to_string(), 0.6),
            ("n3".to_string(), "n4".to_string(), 0.7),
            ("n4".to_string(), "n5".to_string(), 0.8),
        ];
        let config = SkillDetectionConfig::default();

        let result = detect_skill_candidates(&edges, "proj-1", &config);
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);
        assert!(result.candidates.is_empty());
        assert!(result.message.contains("Minimum required: 15"));
    }

    #[test]
    fn test_detect_3_clusters() {
        let edges = make_3_clusters();
        let config = SkillDetectionConfig {
            min_notes_for_detection: 3, // lower threshold for test
            min_cluster_size: 3,
            min_cohesion: 0.3,
            louvain_resolution: 1.5,
            ..Default::default()
        };

        let result = detect_skill_candidates(&edges, "proj-1", &config);
        assert_eq!(result.status, ClusterDetectionStatus::Success);
        assert_eq!(result.total_notes, 15);
        // Should detect 3 clusters (Louvain on clearly separated communities)
        assert!(
            result.candidates.len() >= 2,
            "Expected at least 2 clusters, got {}",
            result.candidates.len()
        );
        // All candidates should have size >= 3
        for c in &result.candidates {
            assert!(c.size >= 3, "Cluster too small: {}", c.size);
            assert!(c.cohesion >= 0.3, "Cohesion too low: {}", c.cohesion);
        }
    }

    #[test]
    fn test_detect_filters_small_clusters() {
        // Create a graph with one big cluster and one tiny one
        let mut edges = Vec::new();
        // Big cluster: notes 1-10
        for i in 1..=10 {
            for j in (i + 1)..=10 {
                edges.push((format!("n{}", i), format!("n{}", j), 0.9));
            }
        }
        // Tiny cluster: notes 11-12 (only 2 notes)
        edges.push(("n11".to_string(), "n12".to_string(), 0.8));

        let config = SkillDetectionConfig {
            min_notes_for_detection: 3,
            min_cluster_size: 3,
            ..Default::default()
        };

        let result = detect_skill_candidates(&edges, "proj-1", &config);
        // The tiny cluster (2 notes) should be filtered out
        for c in &result.candidates {
            assert!(c.size >= 3);
        }
    }

    #[test]
    fn test_config_defaults() {
        let config = SkillDetectionConfig::default();
        assert_eq!(config.min_synapse_weight, 0.1);
        assert_eq!(config.min_cluster_size, 3);
        assert_eq!(config.min_cohesion, 0.5);
        assert_eq!(config.louvain_resolution, 1.5);
        assert_eq!(config.overlap_threshold, 0.7);
        assert_eq!(config.min_notes_for_detection, 15);
    }

    #[test]
    fn test_detect_empty_graph() {
        let edges: Vec<(String, String, f64)> = Vec::new();
        let config = SkillDetectionConfig {
            min_notes_for_detection: 0,
            ..Default::default()
        };

        let result = detect_skill_candidates(&edges, "proj-1", &config);
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);
        assert!(result.candidates.is_empty());
    }

    #[test]
    fn test_detect_suggestion_near_threshold() {
        // 12 notes — between 10 and 15, should suggest backfill_synapses
        let mut edges = Vec::new();
        for i in 1..=12 {
            for j in (i + 1)..=12 {
                edges.push((format!("n{}", i), format!("n{}", j), 0.5));
            }
        }
        let config = SkillDetectionConfig::default(); // threshold = 15

        let result = detect_skill_candidates(&edges, "proj-1", &config);
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);
        assert!(result.message.contains("backfill_synapses"));
    }

    // ================================================================
    // cluster_to_skill tests
    // ================================================================

    fn make_test_note(
        id: &str,
        energy: f64,
        importance: crate::notes::NoteImportance,
        tags: Vec<&str>,
    ) -> crate::notes::Note {
        use chrono::Utc;
        crate::notes::Note {
            id: uuid::Uuid::parse_str(id).unwrap_or_else(|_| uuid::Uuid::new_v4()),
            project_id: Some(uuid::Uuid::nil()),
            note_type: crate::notes::NoteType::Observation,
            status: crate::notes::NoteStatus::Active,
            importance,
            scope: crate::notes::NoteScope::Project,
            content: format!("Test note {}", id),
            tags: tags.into_iter().map(|t| t.to_string()).collect(),
            anchors: vec![],
            created_at: Utc::now(),
            created_by: "test".to_string(),
            author_kind: crate::notes::NoteAuthorKind::Agent,
            confidence: None,
            human_confirmed_at: None,
            human_confirmed_by: None,
            last_confirmed_at: None,
            last_confirmed_by: None,
            staleness_score: 0.0,
            energy,
            last_activated: None,
            reactivation_count: 0,
            last_reactivated: None,
            freshness_pinged_at: None,
            activation_count: 0,
            supersedes: None,
            superseded_by: None,
            valid_from: None,
            valid_until: None,
            revision: None,
            changes: vec![],
            assertion_rule: None,
            last_assertion_result: None,
            revision_reason: None,
            memory_horizon: crate::notes::MemoryHorizon::Operational,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        }
    }

    #[test]
    fn test_cluster_to_skill_energy_weighted() {
        let candidate = SkillCandidate {
            community_id: 1,
            member_note_ids: vec!["a".into(), "b".into()],
            cohesion: 0.8,
            size: 2,
            label: "test".into(),
        };

        let notes = vec![
            make_test_note(
                "00000000-0000-0000-0000-000000000001",
                1.0,
                crate::notes::NoteImportance::Critical,
                vec!["api"],
            ),
            make_test_note(
                "00000000-0000-0000-0000-000000000002",
                0.2,
                crate::notes::NoteImportance::Low,
                vec!["api"],
            ),
        ];

        let skill = cluster_to_skill(&candidate, &notes, uuid::Uuid::nil(), 10);
        // Critical weight=1.0, Low weight=0.3
        // weighted = (1.0*1.0 + 0.2*0.3) / (1.0+0.3) = 1.06/1.3 ≈ 0.815
        assert!(
            skill.energy > 0.7,
            "Energy should be weighted towards critical note, got {}",
            skill.energy
        );
        assert_eq!(skill.cohesion, 0.8);
        assert_eq!(skill.coverage, 2); // 2 notes in cluster
    }

    #[test]
    fn test_cluster_to_skill_name_from_tags() {
        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec![],
            cohesion: 0.5,
            size: 3,
            label: "test".into(),
        };

        let notes = vec![
            make_test_note(
                "00000000-0000-0000-0000-000000000001",
                0.5,
                crate::notes::NoteImportance::Medium,
                vec!["neo4j", "cypher"],
            ),
            make_test_note(
                "00000000-0000-0000-0000-000000000002",
                0.5,
                crate::notes::NoteImportance::Medium,
                vec!["neo4j", "graph"],
            ),
            make_test_note(
                "00000000-0000-0000-0000-000000000003",
                0.5,
                crate::notes::NoteImportance::Medium,
                vec!["neo4j"],
            ),
        ];

        let skill = cluster_to_skill(&candidate, &notes, uuid::Uuid::nil(), 10);
        assert!(
            skill.name.contains("Neo4j"),
            "Expected 'Neo4j' in skill name '{}'",
            skill.name
        );
    }

    // ================================================================
    // jaccard_similarity tests
    // ================================================================

    #[test]
    fn test_jaccard_identical() {
        let a = vec!["x".into(), "y".into(), "z".into()];
        assert_eq!(jaccard_similarity(&a, &a), 1.0);
    }

    #[test]
    fn test_jaccard_disjoint() {
        let a = vec!["x".into(), "y".into()];
        let b = vec!["z".into(), "w".into()];
        assert_eq!(jaccard_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_jaccard_partial_overlap() {
        let a = vec!["x".into(), "y".into(), "z".into()];
        let b = vec!["y".into(), "z".into(), "w".into()];
        // intersection={y,z}=2, union={x,y,z,w}=4 → 0.5
        assert!((jaccard_similarity(&a, &b) - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_jaccard_empty() {
        let a: Vec<String> = vec![];
        let b: Vec<String> = vec![];
        assert_eq!(jaccard_similarity(&a, &b), 0.0);
    }

    // ================================================================
    // dedupe_inter_candidates tests
    // ================================================================

    #[test]
    fn test_dedupe_inter_candidates_collapses_near_duplicates() {
        let mk = |cid: u32, members: &[&str]| SkillCandidate {
            community_id: cid,
            member_note_ids: members.iter().map(|s| s.to_string()).collect(),
            cohesion: 0.8,
            size: members.len(),
            label: format!("c{cid}"),
        };
        let candidates = vec![
            mk(0, &["a", "b", "c", "d"]),
            mk(1, &["a", "b", "c", "d", "e"]), // Jaccard 4/5=0.8 > 0.7 → dropped
            mk(2, &["x", "y", "z"]),           // disjoint → kept
        ];
        let kept = dedupe_inter_candidates(candidates, 0.7);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].community_id, 0);
        assert_eq!(kept[1].community_id, 2);
        // No surviving pair exceeds the threshold.
        for i in 0..kept.len() {
            for j in (i + 1)..kept.len() {
                assert!(
                    jaccard_similarity(&kept[i].member_note_ids, &kept[j].member_note_ids) <= 0.7
                );
            }
        }
    }

    // ================================================================
    // deduplicate_candidates tests
    // ================================================================

    #[test]
    fn test_deduplicate_no_existing_skills() {
        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["a".into(), "b".into(), "c".into()],
            cohesion: 0.8,
            size: 3,
            label: "test".into(),
        }];
        let existing: Vec<(Uuid, Vec<String>)> = vec![];
        let results = deduplicate_candidates(candidates, &existing, 0.7);
        assert_eq!(results.len(), 1);
        assert!(matches!(results[0], DeduplicationOutcome::New(_)));
    }

    #[test]
    fn test_deduplicate_high_overlap_merges() {
        let existing_id = Uuid::new_v4();
        let candidates = vec![SkillCandidate {
            community_id: 0,
            // 4 out of 5 overlap with existing → Jaccard = 4/5 = 0.8
            member_note_ids: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            cohesion: 0.8,
            size: 4,
            label: "test".into(),
        }];
        let existing = vec![(
            existing_id,
            vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
        )];
        let results = deduplicate_candidates(candidates, &existing, 0.7);
        assert_eq!(results.len(), 1);
        match &results[0] {
            DeduplicationOutcome::Merge {
                existing_skill_id,
                jaccard,
                ..
            } => {
                assert_eq!(*existing_skill_id, existing_id);
                assert!(*jaccard >= 0.7);
            }
            _ => panic!("Expected Merge outcome"),
        }
    }

    #[test]
    fn test_deduplicate_low_overlap_creates_new() {
        let existing_id = Uuid::new_v4();
        let candidates = vec![SkillCandidate {
            community_id: 0,
            // Only 1 overlap out of 5 → Jaccard = 1/5 = 0.2
            member_note_ids: vec!["x".into(), "y".into(), "z".into()],
            cohesion: 0.8,
            size: 3,
            label: "test".into(),
        }];
        let existing = vec![(existing_id, vec!["a".into(), "b".into(), "x".into()])];
        let results = deduplicate_candidates(candidates, &existing, 0.7);
        assert_eq!(results.len(), 1);
        assert!(matches!(results[0], DeduplicationOutcome::New(_)));
    }

    #[test]
    fn test_deduplicate_best_match_wins() {
        let skill_a = Uuid::new_v4();
        let skill_b = Uuid::new_v4();
        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["a".into(), "b".into(), "c".into()],
            cohesion: 0.8,
            size: 3,
            label: "test".into(),
        }];
        // skill_a has 1/4 overlap (0.25), skill_b has 3/3 overlap (1.0)
        let existing = vec![
            (
                skill_a,
                vec!["a".into(), "x".into(), "y".into(), "z".into()],
            ),
            (skill_b, vec!["a".into(), "b".into(), "c".into()]),
        ];
        let results = deduplicate_candidates(candidates, &existing, 0.7);
        match &results[0] {
            DeduplicationOutcome::Merge {
                existing_skill_id, ..
            } => {
                assert_eq!(*existing_skill_id, skill_b);
            }
            _ => panic!("Expected Merge with skill_b"),
        }
    }

    // ========================================================================
    // Async tests for detect_skills_pipeline (requires MockGraphStore)
    // ========================================================================

    #[tokio::test]
    async fn test_pipeline_runs_auto_anchor_prelude() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::neo4j::models::{FileNode, ProjectNode};
        use crate::notes::models::{Note, NoteImportance, NoteScope, NoteStatus, NoteType};
        use chrono::Utc;

        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create project with root_path
        let project = ProjectNode {
            id: project_id,
            name: "anchor-test".to_string(),
            slug: "anchor-test".to_string(),
            root_path: "/tmp/anchor-test".to_string(),
            description: None,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: true,
            profile: Default::default(),
        };
        store.create_project(&project).await.unwrap();

        // Create a File node with absolute path
        let file = FileNode {
            path: "/tmp/anchor-test/src/main.rs".to_string(),
            language: "rust".to_string(),
            hash: "abc123".to_string(),
            last_parsed: Utc::now(),
            project_id: Some(project_id),
        };
        store.upsert_file(&file).await.unwrap();

        // Create a note mentioning the file (relative path)
        let note = Note {
            id: Uuid::new_v4(),
            project_id: Some(project_id),
            note_type: NoteType::Tip,
            importance: NoteImportance::Medium,
            scope: NoteScope::Project,
            status: NoteStatus::Active,
            content: "Remember to check src/main.rs for the entry point.".to_string(),
            tags: vec![],
            anchors: vec![],
            created_by: "test".to_string(),
            created_at: Utc::now(),
            author_kind: crate::notes::NoteAuthorKind::Agent,
            confidence: None,
            human_confirmed_at: None,
            human_confirmed_by: None,
            last_confirmed_at: None,
            last_confirmed_by: None,
            staleness_score: 0.0,
            energy: 0.5,
            last_activated: None,
            reactivation_count: 0,
            last_reactivated: None,
            freshness_pinged_at: None,
            activation_count: 0,
            supersedes: None,
            superseded_by: None,
            valid_from: None,
            valid_until: None,
            revision: None,
            changes: vec![],
            assertion_rule: None,
            last_assertion_result: None,
            revision_reason: None,
            memory_horizon: crate::notes::MemoryHorizon::Operational,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        store.create_note(&note).await.unwrap();

        // Run detect_skills_pipeline — it will have InsufficientData (no synapses)
        // but the auto-anchor prelude should still run and create LINKED_TO
        let config = SkillDetectionConfig {
            min_notes_for_detection: 100, // force InsufficientData
            ..Default::default()
        };
        let result = detect_skills_pipeline(&store, None, project_id, &config)
            .await
            .unwrap();

        // Pipeline should report the anchor was created
        assert_eq!(result.anchors_created, 1, "Should have created 1 anchor");
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);

        // Verify the LINKED_TO relation was actually created
        let anchors = store.get_note_anchors(note.id).await.unwrap();
        assert_eq!(anchors.len(), 1, "Note should have 1 anchor");
        assert_eq!(anchors[0].entity_id, "/tmp/anchor-test/src/main.rs");
    }

    // ================================================================
    // filter_weak_members tests
    // ================================================================

    #[test]
    fn test_filter_weak_members_prunes_loosely_connected() {
        // Cluster of 5 notes: n1-n4 are strongly connected (weight 0.9),
        // n5 is only weakly connected to n1 (weight 0.05), no edges to n2-n4.
        let edges = vec![
            ("n1".into(), "n2".into(), 0.9),
            ("n1".into(), "n3".into(), 0.9),
            ("n1".into(), "n4".into(), 0.9),
            ("n2".into(), "n3".into(), 0.9),
            ("n2".into(), "n4".into(), 0.9),
            ("n3".into(), "n4".into(), 0.9),
            // n5 weakly connected — only to n1, low weight
            ("n1".into(), "n5".into(), 0.05),
        ];

        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec![
                "n1".into(),
                "n2".into(),
                "n3".into(),
                "n4".into(),
                "n5".into(),
            ],
            cohesion: 0.7,
            size: 5,
            label: "test".into(),
        }];

        let result = filter_weak_members(candidates, &edges, 3);
        assert_eq!(result.len(), 1);
        // n5 should be pruned (avg internal weight = 0.05/4 = 0.0125 < 0.2)
        assert!(
            !result[0].member_note_ids.contains(&"n5".to_string()),
            "n5 should be pruned, members: {:?}",
            result[0].member_note_ids
        );
        assert_eq!(result[0].size, 4);
    }

    #[test]
    fn test_filter_weak_members_keeps_strong_cluster() {
        // All notes strongly connected — nothing to prune
        let edges = vec![
            ("n1".into(), "n2".into(), 0.8),
            ("n1".into(), "n3".into(), 0.7),
            ("n2".into(), "n3".into(), 0.9),
        ];

        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["n1".into(), "n2".into(), "n3".into()],
            cohesion: 0.8,
            size: 3,
            label: "strong".into(),
        }];

        let result = filter_weak_members(candidates, &edges, 3);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].size, 3); // nothing pruned
    }

    #[test]
    fn test_filter_weak_members_removes_cluster_below_min_size() {
        // Cluster of 4 notes, 2 are weak → after pruning only 2 remain → below min_cluster_size=3
        let edges = vec![
            ("n1".into(), "n2".into(), 0.9),
            // n3 and n4 only weakly connected
            ("n1".into(), "n3".into(), 0.02),
            ("n1".into(), "n4".into(), 0.01),
        ];

        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["n1".into(), "n2".into(), "n3".into(), "n4".into()],
            cohesion: 0.5,
            size: 4,
            label: "fragile".into(),
        }];

        let result = filter_weak_members(candidates, &edges, 3);
        // After pruning n3 and n4, only 2 remain → below min_cluster_size → cluster removed
        assert!(
            result.is_empty(),
            "Cluster should be removed after pruning, got {:?}",
            result
        );
    }

    #[test]
    fn test_filter_weak_members_skips_small_clusters() {
        // Cluster at min_cluster_size — don't prune (too small to risk)
        let edges = vec![
            ("n1".into(), "n2".into(), 0.05), // weak, but cluster is at min size
            ("n2".into(), "n3".into(), 0.9),
        ];

        let candidates = vec![SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["n1".into(), "n2".into(), "n3".into()],
            cohesion: 0.6,
            size: 3,
            label: "tiny".into(),
        }];

        let result = filter_weak_members(candidates, &edges, 3);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].size, 3); // kept as-is, no pruning
    }

    #[tokio::test]
    async fn test_pipeline_auto_anchor_no_project_still_works() {
        use crate::neo4j::mock::MockGraphStore;

        let store = MockGraphStore::new();
        let fake_project_id = Uuid::new_v4();

        // No project exists — pipeline should handle gracefully
        let config = SkillDetectionConfig::default();
        let result = detect_skills_pipeline(&store, None, fake_project_id, &config)
            .await
            .unwrap();

        assert_eq!(result.anchors_created, 0);
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);
    }

    // ================================================================
    // ensure_synapse_graph_health / self-heal tests
    // ================================================================

    /// Seed `count` notes in `project_id`, each with a near-identical
    /// embedding (cosine similarity ~1.0), so `backfill_synapses`'s vector
    /// search finds neighbours comfortably above the auto-calibrated
    /// min_similarity floor (0.75 fallback on a synapse-free graph).
    async fn seed_notes_with_similar_embeddings(
        store: &crate::neo4j::mock::MockGraphStore,
        project_id: Uuid,
        count: usize,
    ) {
        for i in 0..count {
            let note = crate::notes::Note::new(
                Some(project_id),
                crate::notes::NoteType::Observation,
                format!("note {i}"),
                "test".to_string(),
            );
            store.create_note(&note).await.unwrap();
            let embedding: Vec<f32> = vec![1.0, 0.0, 0.0, (i as f32) * 0.001];
            store
                .set_note_embedding(note.id, &embedding, "test-model")
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn test_ensure_synapse_graph_health_skips_without_note_manager() {
        use crate::neo4j::mock::MockGraphStore;

        let store = MockGraphStore::new();
        let project = crate::test_helpers::test_project();
        let project_id = project.id;
        store.create_project(&project).await.unwrap();

        let config = SkillDetectionConfig::default();

        // No NoteManager supplied — self-heal must be skipped entirely, even
        // though the graph (0 notes) is under min_notes_for_detection.
        let (edges, repaired) = ensure_synapse_graph_health(&store, None, project_id, &config)
            .await
            .unwrap();

        assert!(edges.is_empty());
        assert_eq!(repaired, 0, "no self-heal should run without a NoteManager");
    }

    #[tokio::test]
    async fn test_ensure_synapse_graph_health_no_op_when_nothing_needs_synapses() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::neo4j::traits::GraphStore;

        let store = std::sync::Arc::new(MockGraphStore::new());
        let meili = std::sync::Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let project = crate::test_helpers::test_project();
        let project_id = project.id;
        store.create_project(&project).await.unwrap();

        // No notes exist at all — backfill_synapses has nothing to do.
        let nm = NoteManager::new(store.clone() as std::sync::Arc<dyn GraphStore>, meili);
        let config = SkillDetectionConfig::default();

        let (edges, repaired) =
            ensure_synapse_graph_health(store.as_ref(), Some(&nm), project_id, &config)
                .await
                .unwrap();

        assert!(edges.is_empty());
        assert_eq!(repaired, 0);
    }

    #[tokio::test]
    async fn test_ensure_synapse_graph_health_repairs_decayed_graph() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::neo4j::traits::GraphStore;

        let store = std::sync::Arc::new(MockGraphStore::new());
        let meili = std::sync::Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let project = crate::test_helpers::test_project();
        let project_id = project.id;
        store.create_project(&project).await.unwrap();

        seed_notes_with_similar_embeddings(&store, project_id, 20).await;

        let nm = NoteManager::new(store.clone() as std::sync::Arc<dyn GraphStore>, meili);
        let config = SkillDetectionConfig::default(); // min_notes_for_detection: 15

        let (_edges, repaired) =
            ensure_synapse_graph_health(store.as_ref(), Some(&nm), project_id, &config)
                .await
                .unwrap();

        // NOTE: MockGraphStore::get_synapse_graph always returns an empty Vec
        // regardless of synapses actually created (a pre-existing mock
        // simplification, unrelated to this fix) — so we assert on
        // `repaired` (sourced from backfill_synapses' own progress return)
        // rather than on the re-fetched `edges`.
        assert!(
            repaired > 0,
            "self-heal should have created synapses from similar embeddings"
        );
    }

    #[tokio::test]
    async fn test_pipeline_reports_repair_when_still_insufficient_after_self_heal() {
        use crate::neo4j::mock::MockGraphStore;
        use crate::neo4j::traits::GraphStore;

        let store = std::sync::Arc::new(MockGraphStore::new());
        let meili = std::sync::Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let project = crate::test_helpers::test_project();
        let project_id = project.id;
        store.create_project(&project).await.unwrap();

        seed_notes_with_similar_embeddings(&store, project_id, 20).await;

        let nm = NoteManager::new(store.clone() as std::sync::Arc<dyn GraphStore>, meili);
        let config = SkillDetectionConfig::default();

        let result = detect_skills_pipeline(store.as_ref(), Some(&nm), project_id, &config)
            .await
            .unwrap();

        // MockGraphStore::get_synapse_graph always returns empty, so even
        // after a successful repair the pipeline still sees an empty graph
        // on re-fetch and reports InsufficientData — but it must surface
        // that a repair happened.
        assert_eq!(result.status, ClusterDetectionStatus::InsufficientData);
        assert!(
            result.synapses_repaired > 0,
            "self-heal should have run and created synapses"
        );
        assert!(
            result.message.contains("self-heal repaired"),
            "message should mention the repair: {}",
            result.message
        );
    }

    // ================================================================
    // persist_detected_skills tests
    // ================================================================

    #[tokio::test]
    async fn test_persist_new_skill() {
        use crate::neo4j::mock::MockGraphStore;

        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create notes in the store
        let note1 = make_test_note(
            "00000000-0000-0000-0000-000000000001",
            0.8,
            crate::notes::NoteImportance::High,
            vec!["api", "rest"],
        );
        let note2 = make_test_note(
            "00000000-0000-0000-0000-000000000002",
            0.6,
            crate::notes::NoteImportance::Medium,
            vec!["api", "handler"],
        );
        store.create_note(&note1).await.unwrap();
        store.create_note(&note2).await.unwrap();

        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec![note1.id.to_string(), note2.id.to_string()],
            cohesion: 0.85,
            size: 2,
            label: "api-cluster".into(),
        };
        let outcomes = vec![DeduplicationOutcome::New(candidate)];

        let mut notes_map = HashMap::new();
        notes_map.insert(note1.id.to_string(), note1.clone());
        notes_map.insert(note2.id.to_string(), note2.clone());

        let ids = persist_detected_skills(&store, &outcomes, &notes_map, project_id, 10)
            .await
            .unwrap();
        assert_eq!(ids.len(), 1);

        // Verify skill was created
        let skill = store.get_skill(ids[0]).await.unwrap().unwrap();
        assert_eq!(skill.cohesion, 0.85);
        assert!(skill.energy > 0.0);
    }

    #[tokio::test]
    async fn test_persist_merge_existing_skill() {
        use crate::neo4j::mock::MockGraphStore;

        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create an existing skill
        let mut existing_skill = crate::skills::SkillNode::new(Some(project_id), "existing-skill");
        existing_skill.energy = 0.5;
        existing_skill.cohesion = 0.6;
        let existing_id = existing_skill.id;
        store.create_skill(&existing_skill).await.unwrap();

        // Create note
        let note = make_test_note(
            "00000000-0000-0000-0000-000000000001",
            0.9,
            crate::notes::NoteImportance::Critical,
            vec!["core"],
        );
        store.create_note(&note).await.unwrap();

        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec![note.id.to_string()],
            cohesion: 0.95,
            size: 1,
            label: "updated".into(),
        };
        let outcomes = vec![DeduplicationOutcome::Merge {
            existing_skill_id: existing_id,
            candidate,
            jaccard: 0.9,
        }];

        let mut notes_map = HashMap::new();
        notes_map.insert(note.id.to_string(), note.clone());

        let ids = persist_detected_skills(&store, &outcomes, &notes_map, project_id, 5)
            .await
            .unwrap();
        assert_eq!(ids.len(), 1);
        assert_eq!(ids[0], existing_id);

        // Verify skill was updated
        let updated = store.get_skill(existing_id).await.unwrap().unwrap();
        assert_eq!(updated.cohesion, 0.95);
    }

    #[tokio::test]
    async fn test_persist_merge_missing_skill_skipped() {
        use crate::neo4j::mock::MockGraphStore;

        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Merge with a non-existent skill → should be skipped
        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec![],
            cohesion: 0.5,
            size: 0,
            label: "ghost".into(),
        };
        let outcomes = vec![DeduplicationOutcome::Merge {
            existing_skill_id: Uuid::new_v4(),
            candidate,
            jaccard: 0.8,
        }];
        let notes_map = HashMap::new();

        let ids = persist_detected_skills(&store, &outcomes, &notes_map, project_id, 0)
            .await
            .unwrap();
        assert!(ids.is_empty());
    }

    // ================================================================
    // cluster_to_skill edge cases
    // ================================================================

    #[test]
    fn test_cluster_to_skill_no_notes() {
        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec![],
            cohesion: 0.5,
            size: 0,
            label: "empty".into(),
        };
        let notes: Vec<crate::notes::Note> = vec![];
        let skill = cluster_to_skill(&candidate, &notes, Uuid::nil(), 0);
        // Default energy when no notes
        assert!((skill.energy - 0.5).abs() < 0.01);
        assert_eq!(skill.note_count, 0);
        assert_eq!(skill.coverage, 0);
    }

    #[test]
    fn test_cluster_to_skill_deduplicates_tags() {
        let candidate = SkillCandidate {
            community_id: 0,
            member_note_ids: vec!["a".into(), "b".into()],
            cohesion: 0.7,
            size: 2,
            label: "test".into(),
        };

        let notes = vec![
            make_test_note(
                "00000000-0000-0000-0000-000000000001",
                0.5,
                crate::notes::NoteImportance::Medium,
                vec!["api", "rest"],
            ),
            make_test_note(
                "00000000-0000-0000-0000-000000000002",
                0.5,
                crate::notes::NoteImportance::Medium,
                vec!["api", "handler"],
            ),
        ];

        let skill = cluster_to_skill(&candidate, &notes, Uuid::nil(), 10);
        // "api" should appear only once
        let api_count = skill.tags.iter().filter(|t| *t == "api").count();
        assert_eq!(api_count, 1, "Tags should be deduplicated");
        assert!(skill.tags.contains(&"rest".to_string()));
        assert!(skill.tags.contains(&"handler".to_string()));
    }

    // ================================================================
    // DetectSkillsPipelineResult serde
    // ================================================================

    #[test]
    fn test_pipeline_result_serde() {
        let result = DetectSkillsPipelineResult {
            status: ClusterDetectionStatus::Success,
            skills_detected: 3,
            skills_created: 2,
            skills_updated: 1,
            total_notes: 15,
            total_synapses: 30,
            modularity: 0.75,
            message: "test".into(),
            skill_ids: vec![Uuid::new_v4()],
            anchors_created: 5,
            synapses_repaired: 0,
        };
        let json = serde_json::to_string(&result).unwrap();
        let back: DetectSkillsPipelineResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.skills_detected, 3);
        assert_eq!(back.anchors_created, 5);
    }

    #[test]
    fn test_pipeline_result_serde_default_anchors() {
        // anchors_created has #[serde(default)] — verify deserialization without it
        let json = r#"{"status":"Success","skills_detected":1,"skills_created":1,"skills_updated":0,"total_notes":5,"total_synapses":10,"modularity":0.5,"message":"ok","skill_ids":[]}"#;
        let result: DetectSkillsPipelineResult = serde_json::from_str(json).unwrap();
        assert_eq!(result.anchors_created, 0);
    }

    // ================================================================
    // ClusterDetectionResult serde
    // ================================================================

    #[test]
    fn test_cluster_detection_result_serde() {
        let result = ClusterDetectionResult {
            status: ClusterDetectionStatus::Success,
            candidates: vec![SkillCandidate {
                community_id: 1,
                member_note_ids: vec!["a".into()],
                cohesion: 0.8,
                size: 1,
                label: "test".into(),
            }],
            total_notes: 10,
            total_synapses: 20,
            modularity: 0.65,
            message: "ok".into(),
        };
        let json = serde_json::to_string(&result).unwrap();
        let back: ClusterDetectionResult = serde_json::from_str(&json).unwrap();
        assert_eq!(back.status, ClusterDetectionStatus::Success);
        assert_eq!(back.candidates.len(), 1);
    }

    // ================================================================
    // SkillDetectionConfig serde
    // ================================================================

    #[test]
    fn test_config_serde_roundtrip() {
        let config = SkillDetectionConfig {
            min_synapse_weight: 0.2,
            min_cluster_size: 5,
            min_cohesion: 0.4,
            louvain_resolution: 2.0,
            overlap_threshold: 0.8,
            min_notes_for_detection: 20,
        };
        let json = serde_json::to_string(&config).unwrap();
        let back: SkillDetectionConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.min_synapse_weight, 0.2);
        assert_eq!(back.min_cluster_size, 5);
        assert_eq!(back.louvain_resolution, 2.0);
    }

    // ================================================================
    // build_synapse_graph edge cases
    // ================================================================

    #[test]
    fn test_build_synapse_graph_empty() {
        let edges: Vec<(String, String, f64)> = vec![];
        let graph = build_synapse_graph(&edges, "proj-1");
        assert_eq!(graph.node_count(), 0);
        assert_eq!(graph.edge_count(), 0);
    }

    #[test]
    fn test_build_synapse_graph_self_loop() {
        let edges = vec![("a".to_string(), "a".to_string(), 0.5)];
        let graph = build_synapse_graph(&edges, "proj-1");
        assert_eq!(graph.node_count(), 1); // Only "a"
    }

    // ================================================================
    // filter_weak_members edge cases
    // ================================================================

    #[test]
    fn test_filter_weak_members_empty_input() {
        let result = filter_weak_members(vec![], &[], 3);
        assert!(result.is_empty());
    }

    #[test]
    fn test_filter_weak_members_multiple_clusters() {
        // Two clusters: one strong, one weak
        let edges = vec![
            // Cluster 1: strong
            ("a1".into(), "a2".into(), 0.9),
            ("a1".into(), "a3".into(), 0.8),
            ("a1".into(), "a4".into(), 0.7),
            ("a2".into(), "a3".into(), 0.9),
            ("a2".into(), "a4".into(), 0.8),
            ("a3".into(), "a4".into(), 0.9),
            // Cluster 2: all weak internal connections
            ("b1".into(), "b2".into(), 0.01),
            ("b1".into(), "b3".into(), 0.01),
            ("b1".into(), "b4".into(), 0.01),
            ("b2".into(), "b3".into(), 0.01),
        ];

        let candidates = vec![
            SkillCandidate {
                community_id: 0,
                member_note_ids: vec!["a1".into(), "a2".into(), "a3".into(), "a4".into()],
                cohesion: 0.8,
                size: 4,
                label: "strong".into(),
            },
            SkillCandidate {
                community_id: 1,
                member_note_ids: vec!["b1".into(), "b2".into(), "b3".into(), "b4".into()],
                cohesion: 0.1,
                size: 4,
                label: "weak".into(),
            },
        ];

        let result = filter_weak_members(candidates, &edges, 3);
        // Strong cluster should survive, weak one should be removed
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].label, "strong");
    }
}
