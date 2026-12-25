//! What is known of a project, in numbers: for one project, and for those of a workspace.
use crate::api::handlers::AppError;
use crate::neo4j::traits::*;

use serde::Serialize;
use std::collections::HashMap;
use uuid::Uuid;

// ============================================================================
// Intelligence summary types
// ============================================================================

/// Code layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct CodeLayerSummary {
    pub files: i64,
    pub functions: usize,
    pub communities: usize,
    pub hotspots: Vec<HotspotEntry>,
    pub orphans: usize,
}

/// A single hotspot entry
#[derive(Debug, Clone, Serialize)]
pub struct HotspotEntry {
    pub path: String,
    pub churn_score: f64,
}

/// Knowledge layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct KnowledgeLayerSummary {
    pub notes: usize,
    pub decisions: usize,
    pub stale_count: usize,
    pub types_distribution: HashMap<String, usize>,
}

/// Fabric layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct FabricLayerSummary {
    pub co_changed_pairs: usize,
}

/// Neural layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct NeuralLayerSummary {
    pub active_synapses: i64,
    pub avg_energy: f64,
    pub weak_synapses_ratio: f64,
    pub dead_notes_count: i64,
}

/// Skills layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct SkillsLayerSummary {
    pub total: usize,
    pub active: usize,
    pub emerging: usize,
    pub avg_cohesion: f64,
    pub total_activations: i64,
}

/// Behavioral layer metrics (Pattern Federation)
#[derive(Debug, Clone, Serialize)]
pub struct BehavioralLayerSummary {
    pub protocols: usize,
    pub states: usize,
    pub transitions: usize,
    pub system_protocols: usize,
    pub business_protocols: usize,
    pub skill_linked: usize,
}

/// PM layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct PmLayerSummary {
    pub plans: usize,
    pub tasks: usize,
    pub tasks_completed: usize,
    pub tasks_in_progress: usize,
    pub steps: usize,
    pub milestones: usize,
    pub releases: usize,
    pub completion_rate: f64,
}

/// Chat layer metrics
#[derive(Debug, Clone, Serialize)]
pub struct ChatLayerSummary {
    pub sessions: usize,
    pub total_messages: i64,
    pub total_cost_usd: f64,
    pub discussed_entity_count: usize,
}

/// Full intelligence summary response
#[derive(Debug, Clone, Serialize)]
pub struct IntelligenceSummaryResponse {
    pub code: CodeLayerSummary,
    pub knowledge: KnowledgeLayerSummary,
    pub fabric: FabricLayerSummary,
    pub neural: NeuralLayerSummary,
    pub skills: SkillsLayerSummary,
    pub behavioral: BehavioralLayerSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pm: Option<PmLayerSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat: Option<ChatLayerSummary>,
}

/// Per-project intelligence summary within a workspace
#[derive(Debug, Clone, Serialize)]
pub struct ProjectIntelligenceSummary {
    pub project_id: String,
    pub project_name: String,
    pub project_slug: String,
    pub summary: IntelligenceSummaryResponse,
}

/// Response for GET /api/workspaces/:slug/intelligence/summary
#[derive(Debug, Clone, Serialize)]
pub struct WorkspaceIntelligenceSummaryResponse {
    pub aggregated: IntelligenceSummaryResponse,
    pub per_project: Vec<ProjectIntelligenceSummary>,
}

/// Build intelligence summary metrics for a single project.
///
/// Queries all 6 layers in parallel via tokio::join!.
/// Reused by both project and workspace handlers.
pub async fn build_intelligence_summary(
    neo4j: &dyn GraphStore,
    project_id: Uuid,
) -> Result<IntelligenceSummaryResponse, AppError> {
    let pid = project_id;

    // Build filters outside tokio::join! to avoid temporary lifetime issues
    let note_filters = crate::notes::NoteFilters {
        limit: Some(0),
        ..Default::default()
    };

    // Fire all queries in parallel
    let (
        file_count_res,
        lang_stats_res,
        communities_res,
        hotspots_res,
        orphan_count_res,
        notes_res,
        stale_res,
        co_change_count_res,
        neural_res,
        skills_all_res,
        protocols_res,
        protocol_st_res,
        pm_graph_res,
        chat_graph_res,
    ) = tokio::join!(
        neo4j.count_project_files(pid),
        neo4j.get_language_stats_for_project(pid),
        neo4j.get_project_communities(pid),
        neo4j.get_top_hotspots(pid, 5),
        // Lightweight orphan count — avoids the full health report (and its
        // PageRank/risk distribution fitting) just to read one number.
        neo4j.count_orphan_files(pid),
        neo4j.list_notes(Some(pid), None, &note_filters),
        neo4j.get_notes_needing_review(Some(pid), None),
        // Count co-change pairs instead of pulling up to 100k rows to .len().
        neo4j.count_co_change_pairs(pid, 1),
        neo4j.get_neural_metrics(pid),
        neo4j.list_skills(Some(pid), None, 1000, 0),
        neo4j.list_protocols(Some(pid), None, 10_000, 0),
        // Single aggregate replaces the per-protocol states/transitions N+1.
        neo4j.count_protocol_states_transitions(pid),
        neo4j.get_pm_graph_data(pid, 10_000),
        neo4j.get_chat_graph_data(pid, 100),
    );

    // === Code layer ===
    let file_count = file_count_res.unwrap_or(0);
    let lang_stats = lang_stats_res.unwrap_or_default();
    let function_count: usize = lang_stats.iter().map(|l| l.file_count).sum();
    let communities_list = communities_res.unwrap_or_default();
    let hotspots = hotspots_res.unwrap_or_default();
    // True orphan count (the previous full-health path capped the displayed
    // list at 20; this is the real total).
    let orphan_count = orphan_count_res.unwrap_or(0) as usize;

    let code = CodeLayerSummary {
        files: file_count,
        functions: function_count,
        communities: communities_list.len(),
        hotspots: hotspots
            .iter()
            .map(|h| HotspotEntry {
                path: h.path.clone(),
                churn_score: h.churn_score,
            })
            .collect(),
        orphans: orphan_count,
    };

    // === Knowledge layer ===
    let (_, notes_total) = notes_res.unwrap_or((vec![], 0));
    let stale_notes = stale_res.unwrap_or_default();

    let mut types_distribution = HashMap::new();
    for note in &stale_notes {
        *types_distribution
            .entry(format!("{:?}", note.note_type).to_lowercase())
            .or_insert(0usize) += 1;
    }

    let knowledge = KnowledgeLayerSummary {
        notes: notes_total,
        decisions: 0,
        stale_count: stale_notes.len(),
        types_distribution,
    };

    // === Fabric layer ===
    let fabric = FabricLayerSummary {
        co_changed_pairs: co_change_count_res.unwrap_or(0) as usize,
    };

    // === Neural layer ===
    let neural_metrics = neural_res.ok();

    let neural = NeuralLayerSummary {
        active_synapses: neural_metrics
            .as_ref()
            .map(|m| m.active_synapses)
            .unwrap_or(0),
        avg_energy: neural_metrics.as_ref().map(|m| m.avg_energy).unwrap_or(0.0),
        weak_synapses_ratio: neural_metrics
            .as_ref()
            .map(|m| m.weak_synapses_ratio)
            .unwrap_or(0.0),
        dead_notes_count: neural_metrics
            .as_ref()
            .map(|m| m.dead_notes_count)
            .unwrap_or(0),
    };

    // === Skills layer ===
    let (all_skills, skills_total) = skills_all_res.unwrap_or((vec![], 0));
    let active_count = all_skills
        .iter()
        .filter(|s| s.status == crate::skills::SkillStatus::Active)
        .count();
    let emerging_count = all_skills
        .iter()
        .filter(|s| s.status == crate::skills::SkillStatus::Emerging)
        .count();
    let avg_cohesion = if all_skills.is_empty() {
        0.0
    } else {
        all_skills.iter().map(|s| s.cohesion).sum::<f64>() / all_skills.len() as f64
    };
    let total_activations: i64 = all_skills.iter().map(|s| s.activation_count).sum();

    let skills = SkillsLayerSummary {
        total: skills_total,
        active: active_count,
        emerging: emerging_count,
        avg_cohesion,
        total_activations,
    };

    // === Behavioral layer (Protocol Federation) ===
    let (all_protocols, _protocols_total) = protocols_res.unwrap_or((vec![], 0));

    // States/transitions totals come from a single aggregate query (fired in the
    // parallel join above), replacing the previous per-protocol N+1.
    let (total_states, total_transitions) = protocol_st_res
        .map(|(s, t)| (s as usize, t as usize))
        .unwrap_or((0, 0));

    let system_count = all_protocols
        .iter()
        .filter(|p| p.protocol_category == crate::protocol::ProtocolCategory::System)
        .count();
    let business_count = all_protocols
        .iter()
        .filter(|p| p.protocol_category == crate::protocol::ProtocolCategory::Business)
        .count();
    let skill_linked_count = all_protocols
        .iter()
        .filter(|p| p.skill_id.is_some())
        .count();

    let behavioral = BehavioralLayerSummary {
        protocols: all_protocols.len(),
        states: total_states,
        transitions: total_transitions,
        system_protocols: system_count,
        business_protocols: business_count,
        skill_linked: skill_linked_count,
    };

    // === PM layer ===
    let pm = pm_graph_res.ok().map(|(nodes, _edges)| {
        let plans = nodes.iter().filter(|n| n.node_type == "plan").count();
        let tasks_total = nodes.iter().filter(|n| n.node_type == "task").count();
        let tasks_completed = nodes
            .iter()
            .filter(|n| {
                n.node_type == "task"
                    && n.attributes.get("status").and_then(|v| v.as_str()) == Some("completed")
            })
            .count();
        let tasks_in_progress = nodes
            .iter()
            .filter(|n| {
                n.node_type == "task"
                    && n.attributes.get("status").and_then(|v| v.as_str()) == Some("in_progress")
            })
            .count();
        let steps = nodes.iter().filter(|n| n.node_type == "step").count();
        let milestones = nodes.iter().filter(|n| n.node_type == "milestone").count();
        let releases = nodes.iter().filter(|n| n.node_type == "release").count();
        let completion_rate = if tasks_total > 0 {
            tasks_completed as f64 / tasks_total as f64
        } else {
            0.0
        };
        PmLayerSummary {
            plans,
            tasks: tasks_total,
            tasks_completed,
            tasks_in_progress,
            steps,
            milestones,
            releases,
            completion_rate,
        }
    });

    // === Chat layer ===
    let chat = chat_graph_res.ok().map(|(sessions, discussed)| {
        let total_messages: i64 = sessions.iter().map(|s| s.message_count).sum();
        let total_cost_usd: f64 = sessions.iter().map(|s| s.total_cost_usd).sum();
        let discussed_entities: std::collections::HashSet<_> = discussed
            .iter()
            .map(|d| (&d.entity_type, &d.entity_id))
            .collect();
        ChatLayerSummary {
            sessions: sessions.len(),
            total_messages,
            total_cost_usd,
            discussed_entity_count: discussed_entities.len(),
        }
    });

    Ok(IntelligenceSummaryResponse {
        code,
        knowledge,
        fabric,
        neural,
        skills,
        behavioral,
        pm,
        chat,
    })
}
