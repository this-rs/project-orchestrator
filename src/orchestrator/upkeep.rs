//! What keeps the base up: what is computed again of the code and of the notes, what the search is told again, the
//! skills that come and go, the reports on the health of a project.
//!
//! A person or an agent asks for each (`modules/upkeep.rs`), and so does a protocol (`protocol/executor/system.rs`), by
//! the name that the `admin` tool gives it. It goes to its end when nobody waits for it any more.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use uuid::Uuid;

use super::runner::Orchestrator;
use crate::api::hook_handlers::skill_cache;
use crate::events::GraphEvent;
use crate::graph::models::FabricWeights;
use crate::neo4j::models::{ProjectNode, TransitiveCoChangeConfig};
use crate::neurons::forgetting::DecayPolicy;
use crate::notes::coactivation::coactivation_set;
use crate::notes::{
    CreateNoteRequest, EntityType, Note, NoteFilters, NoteImportance, NoteType,
    ENERGY_HALF_LIFE_DAYS,
};
use crate::pipeline::metrics::LearningMetrics;
use crate::protocol::executor::Keeper;
use crate::protocol::hooks::{spawn_event_triggered_protocols, Driver};
use crate::protocol::seed::seed_prompt_fragments;
use crate::skills::activation::{auto_anchor_notes_for_project, reconstruct_knowledge_links};
use crate::skills::detection::{detect_skill_candidates, ensure_synapse_graph_health};
use crate::skills::evolution::{detect_skill_fission, detect_skill_fusion};
use crate::skills::maintenance::{
    deep_maintenance, run_maintenance_with_tracking, SkillMaintenanceConfig,
};
use crate::skills::{detect_skills_pipeline, SkillDetectionConfig};

/// Something to do for a project, or for the whole base.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Chore {
    // For a project.
    /// Which files its commits touched, read again from git.
    LinkCommits,
    /// The scores of its files and their communities: how central they are, how much they change, what is known of them.
    ScoreFiles,
    /// All that a base that was never kept up lacks: the commits, the decisions, the discussions, the scores.
    Bootstrap,
    /// The notes of files that are built alike are brought closer.
    LinkAlike,
    /// Its notes are linked to those that say something alike.
    LinkNotes,
    /// Its notes are linked to the files that they name.
    AnchorNotes,
    /// The same, for its decisions too, and for what follows from them.
    LinkKnowledge,
    /// The skills that its notes make. `afresh`: those that are there go first.
    DetectSkills {
        afresh: bool,
    },
    /// The skills that should be several, and those that should be one.
    FindFissions,
    FindFusions,
    /// `hourly`, `daily`, `weekly` or `full`.
    KeepSkills(Level),
    /// `full`, and what a project that goes nowhere needs.
    KeepDeeply,
    /// Whether it goes somewhere.
    FindStagnation,
    /// What it learned.
    MeasureLearning,
    /// What nothing is linked to in it.
    AuditGaps,
    /// A note that says how it is, and what changed since the last one.
    ReportHealth,
    /// What the usual protocols tell an agent, where theirs say nothing.
    SeedPrompts,

    // For the whole base.
    /// The search is told every decision again.
    IndexDecisions,
    /// What each decision means, for those of which it was never computed.
    EmbedDecisions,
    /// What each conversation was about.
    LinkDiscussions,
    /// The calls that no code makes: from one project to another, to what the language brings.
    DropCallsBetweenProjects,
    DropCallsToBuiltins,
    /// How sure each call is, where nothing says it.
    RateCalls,
    /// All that was read of the code of every project: it is to be read again.
    ForgetCode,
    /// The notes that nobody confirmed for long are less sure, and those that nobody uses are less lively.
    AgeNotes,
    TireNotes,
    /// The notes are remembered for longer, or no more, as they are used.
    ConsolidateMemory,
    /// The synapses that nobody uses fade: how much of them goes, and below what they go for good. Those of a project when
    /// one is said.
    FadeSynapses {
        by: f64,
        until: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Level {
    Hourly,
    Daily,
    Weekly,
    Full,
}

impl Level {
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "hourly" => Self::Hourly,
            "daily" => Self::Daily,
            "weekly" => Self::Weekly,
            "full" => Self::Full,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hourly => "hourly",
            Self::Daily => "daily",
            Self::Weekly => "weekly",
            Self::Full => "full",
        }
    }
}

impl Chore {
    /// By the name that the `admin` tool gives it, with what follows it in the action of a protocol.
    pub fn named(name: &str, said: &[String]) -> Option<Self> {
        // By its name (`level: 'weekly'`), or by its place (`'weekly'`).
        let word = |place: usize, name: &str| {
            let of = |said: &'_ String| {
                Some(
                    said.strip_prefix(name)?
                        .trim()
                        .strip_prefix(':')?
                        .to_string(),
                )
            };
            let placed = said.get(place).filter(|said| !said.contains(':'));
            let word = said.iter().find_map(of).or(placed.cloned())?;
            Some(word.trim().trim_matches(['\'', '"']).to_string())
        };
        let number = |place: usize, name: &str| word(place, name)?.parse::<f64>().ok();
        Some(match name {
            "backfill_touches" => Self::LinkCommits,
            "update_fabric_scores" => Self::ScoreFiles,
            "bootstrap_knowledge_fabric" => Self::Bootstrap,
            "reinforce_isomorphic" => Self::LinkAlike,
            "backfill_synapses" => Self::LinkNotes,
            "auto_anchor_notes" => Self::AnchorNotes,
            "reconstruct_knowledge" => Self::LinkKnowledge,
            "detect_skills" => Self::DetectSkills { afresh: false },
            "detect_skill_fission" => Self::FindFissions,
            "detect_skill_fusion" => Self::FindFusions,
            "maintain_skills" => {
                let level = word(0, "level").map(|level| Level::named(&level));
                Self::KeepSkills(level.unwrap_or(Some(Level::Daily))?)
            }
            "deep_maintenance" => Self::KeepDeeply,
            "detect_stagnation" => Self::FindStagnation,
            "learning_metrics" => Self::MeasureLearning,
            "audit_gaps" => Self::AuditGaps,
            "persist_health_report" => Self::ReportHealth,
            "seed_prompt_fragments" => Self::SeedPrompts,
            "reindex_decisions" => Self::IndexDecisions,
            "backfill_decision_embeddings" => Self::EmbedDecisions,
            "backfill_discussed" => Self::LinkDiscussions,
            "cleanup_cross_project_calls" => Self::DropCallsBetweenProjects,
            "cleanup_builtin_calls" => Self::DropCallsToBuiltins,
            "migrate_calls_confidence" => Self::RateCalls,
            "cleanup_sync_data" => Self::ForgetCode,
            "update_staleness_scores" => Self::AgeNotes,
            "update_energy_scores" => Self::TireNotes,
            "consolidate_memory" => Self::ConsolidateMemory,
            "decay_synapses" => Self::FadeSynapses {
                by: number(0, "decay_amount").unwrap_or(0.05),
                until: number(1, "prune_threshold").unwrap_or(0.01),
            },
            _ => return None,
        })
    }
}

/// How the notes are linked to those that say something alike: by how many they are taken, how much alike two of them
/// have to be, how many each is linked to.
pub const BATCH: usize = 50;
pub const SAME_IDEA: f64 = 0.75;
pub const MOST_ALIKE: usize = 10;
/// What two skills, or two halves of one, have in common to be taken for one another.
const ALIKE: f64 = 0.5;
/// How much closer the notes of files that are built alike come, and how much livelier they are.
const CLOSER: f64 = 0.05;
const LIVELIER: f64 = 0.1;
/// What is said of a step of the bootstrap that failed: why is in the log of the server.
const STEP_FAILED: &str = "step failed (see server logs)";
/// The tag of the reports on the health of a project, which `modules/overviews.rs` reads.
const HEALTH_CHECK: &str = "health-check";

#[async_trait]
impl Keeper for Orchestrator {
    async fn keep(&self, action: &str, said: &[String], project: Option<Uuid>) -> Result<String> {
        let chore = Chore::named(action, said).context("no such action")?;
        let project = match project {
            Some(id) => Some(
                self.neo4j()
                    .get_project(id)
                    .await?
                    .context("the project is gone")?,
            ),
            None => None,
        };
        let says = self.keep_up(chore, project.as_ref()).await?;
        Ok(format!("{action}: {says}"))
    }
}

impl Orchestrator {
    /// Starts the protocols of a project that wait for this, and drives them to their end.
    pub fn tell_protocols(self: &Arc<Self>, project: Uuid, event: &str) {
        let driver = self.event_emitter.clone().map(|events| Driver {
            events,
            keeper: self.clone(),
        });
        spawn_event_triggered_protocols(self.neo4j_arc(), project, event, driver);
    }

    /// Does it, and says what was done. `project` is needed by what is for one.
    pub async fn keep_up(&self, chore: Chore, project: Option<&ProjectNode>) -> Result<Value> {
        let begun = Instant::now();
        let mut says = self.chore(chore, project).await?;
        if let Some(says) = says.as_object_mut() {
            let lasted = begun.elapsed().as_millis() as u64;
            says.entry("elapsed_ms").or_insert(json!(lasted));
        }
        tracing::info!(
            ?chore,
            project = project.map(|p| p.slug.as_str()),
            "kept up"
        );
        Ok(says)
    }

    async fn chore(&self, chore: Chore, project: Option<&ProjectNode>) -> Result<Value> {
        let store = self.neo4j();
        let its = || project.context("say which project it is for");
        let skills = SkillMaintenanceConfig::default();
        Ok(match chore {
            Chore::LinkCommits => {
                let project = its()?;
                let root = project.expanded_root_path();
                let root = root.context("the project has no root_path: there is no git history")?;
                let read = self.backfill_commit_touches(project.id, Path::new(&root));
                serde_json::to_value(read.await?)?
            }
            Chore::ScoreFiles => self.score_files(its()?.id).await?,
            Chore::Bootstrap => self.bootstrap(its()?).await?,
            Chore::LinkAlike => self.link_alike(its()?.id).await?,
            Chore::LinkNotes => {
                let (project, notes) = (Some(its()?.id), self.note_manager());
                let linked = notes.backfill_synapses(BATCH, SAME_IDEA, MOST_ALIKE, None, project);
                serde_json::to_value(linked.await?)?
            }
            Chore::AnchorNotes => {
                let anchored = auto_anchor_notes_for_project(store, its()?.id).await?;
                json!({
                    "notes_processed": anchored.notes_processed,
                    "anchors_created": anchored.anchors_created,
                    "root_path_resolved": anchored.root_path_resolved,
                })
            }
            Chore::LinkKnowledge => self.link_what_is_known(project).await?,
            Chore::DetectSkills { afresh } => {
                let project = its()?.id;
                self.detect_skills(project, afresh, &skills.detection)
                    .await?
            }
            Chore::FindFissions => {
                let found = detect_skill_fission(store, its()?.id, ALIKE).await?;
                json!({"count": found.len(), "candidates": found})
            }
            Chore::FindFusions => {
                let found = detect_skill_fusion(store, its()?.id, ALIKE).await?;
                json!({"count": found.len(), "candidates": found})
            }
            Chore::KeepSkills(level) => {
                let (project, notes) = (its()?.id, Some(self.note_manager().as_ref()));
                let kept =
                    run_maintenance_with_tracking(store, notes, project, level.name(), &skills);
                let (kept, report) = kept.await?;
                skill_cache().invalidate_project(&project).await;
                let mut says = serde_json::to_value(&kept)?;
                says["elapsed_ms"] = json!(report.duration_ms);
                says["tracking"] = serde_json::to_value(&report)?;
                says
            }
            Chore::KeepDeeply => {
                let (project, notes) = (its()?.id, Some(self.note_manager().as_ref()));
                let kept = deep_maintenance(store, notes, project, &skills).await?;
                skill_cache().invalidate_project(&project).await;
                serde_json::to_value(&kept)?
            }
            Chore::FindStagnation => {
                let found = store.detect_global_stagnation(its()?.id).await?;
                serde_json::to_value(&found)?
            }
            Chore::MeasureLearning => {
                let measured = LearningMetrics::compute(store, its()?.id).await?;
                serde_json::to_value(&measured)?
            }
            Chore::AuditGaps => {
                let mut found = serde_json::to_value(store.audit_knowledge_gaps(its()?.id).await?)?;
                found["relationship_type_counts"] = json!(store.count_relationships().await?);
                found
            }
            Chore::ReportHealth => self.report_health(its()?).await?,
            Chore::SeedPrompts => {
                let seeded = seed_prompt_fragments(store, its()?.id).await?;
                serde_json::to_value(&seeded)?
            }
            Chore::IndexDecisions => {
                let (all, indexed) = self.plan_manager().reindex_decisions().await?;
                json!({"decisions_processed": all, "decisions_indexed": indexed})
            }
            Chore::EmbedDecisions => {
                let (all, embedded) = self.plan_manager().backfill_decision_embeddings().await?;
                json!({"decisions_processed": all, "embeddings_created": embedded})
            }
            Chore::LinkDiscussions => {
                let (sessions, entities, relations) = store.backfill_discussed().await?;
                json!({"sessions_processed": sessions, "entities_found": entities,
                       "relations_created": relations})
            }
            Chore::DropCallsBetweenProjects => {
                json!({"deleted_count": store.cleanup_cross_project_calls().await?})
            }
            Chore::DropCallsToBuiltins => {
                json!({"deleted_count": store.cleanup_builtin_calls().await?})
            }
            Chore::RateCalls => {
                json!({"updated_count": store.migrate_calls_confidence().await?})
            }
            Chore::ForgetCode => {
                let gone = self.cleanup_sync_data().await?;
                let next =
                    "Sync data and Meilisearch code index cleaned. Run sync_project to rebuild.";
                json!({"deleted_count": gone, "message": next})
            }
            Chore::AgeNotes => json!({"notes_updated": store.update_staleness_scores().await?}),
            Chore::TireNotes => {
                let updated = store.update_energy_scores(ENERGY_HALF_LIFE_DAYS).await?;
                json!({"notes_updated": updated})
            }
            Chore::ConsolidateMemory => {
                let (promoted, archived) = store.consolidate_memory().await?;
                json!({"promoted": promoted, "archived": archived})
            }
            Chore::FadeSynapses { by, until } => {
                let policy = DecayPolicy::legacy(by, until);
                // Each project keeps itself up: were they all to fade each time, they would fade as many times.
                let faded = match project {
                    Some(project) => store.decay_project_synapses(project.id, &policy).await?,
                    None => store.decay_synapses(&policy).await?,
                };
                json!({"decayed": faded.decayed, "dormant": faded.dormant, "protected": faded.protected,
                       "archived": faded.archived, "capped": faded.capped})
            }
        })
    }

    fn draw(&self, event: GraphEvent) {
        if let Some(bus) = self.event_bus() {
            bus.emit_graph(event);
        }
    }

    async fn score_files(&self, project: Uuid) -> Result<Value> {
        let (begun, store) = (Instant::now(), self.neo4j());
        let weights = FabricWeights::default();
        let analysis = self.analytics().analyze_fabric_graph(project, &weights);
        let analysis = analysis.await?;
        let churn = store.compute_churn_scores(project).await?;
        store.batch_update_churn_scores(&churn).await?;
        let known = store.compute_knowledge_density(project).await?;
        store.batch_update_knowledge_density(&known).await?;
        // From the two before.
        let risks = store.compute_risk_scores(project).await?;
        store.batch_update_risk_scores(&risks).await?;
        let far = TransitiveCoChangeConfig::default();
        let (depth, least) = (far.max_transitive_depth, far.min_transitive_score);
        let changing = store.compute_co_changed_transitive(project, depth, least);
        let changing = changing.await?;
        let lasted = begun.elapsed().as_millis() as u64;

        let (nodes, communities) = (analysis.metrics.len(), analysis.communities.len());
        let scored = GraphEvent::scores_updated(project.to_string());
        self.draw(scored.with_delta(json!({"nodes_scored": nodes, "duration_ms": lasted})));
        // Who is in which community is not said: the clients ask for it.
        let changed = GraphEvent::community_changed("project", communities, project.to_string());
        self.draw(changed.with_delta(json!({
            "scope": "project", "algorithm": "louvain", "community_count": communities,
            "modularity": analysis.modularity,
        })));
        Ok(json!({
            "nodes_updated": nodes,
            "computation_ms": lasted,
            "fabric_scores_computed": true,
            "communities": communities,
            "components": analysis.components.len(),
            "churn_scores_computed": churn.len(),
            "knowledge_density_computed": known.len(),
            "risk_scores_computed": risks.len(),
            "transitive_co_change_computed": changing,
        }))
    }

    /// Each goes on whatever became of those before: what lacks is less.
    async fn bootstrap(&self, project: &ProjectNode) -> Result<Value> {
        let begun = Instant::now();
        let steps = [
            ("backfill_touches", Chore::LinkCommits),
            ("reindex_decisions", Chore::IndexDecisions),
            ("backfill_decision_embeddings", Chore::EmbedDecisions),
            ("backfill_discussed", Chore::LinkDiscussions),
            ("update_fabric_scores", Chore::ScoreFiles),
        ];
        let (mut completed, mut failed) = (Vec::new(), Vec::new());
        for (step, chore) in steps {
            match Box::pin(self.chore(chore, Some(project))).await {
                Ok(mut says) => {
                    says["step"] = json!(step);
                    completed.push(says);
                }
                Err(error) => {
                    tracing::warn!(step, error = %format!("{error:#}"), "a step of the bootstrap failed");
                    failed.push(json!({"step": step, "error": STEP_FAILED}));
                }
            }
        }
        Ok(json!({
            "steps_completed": completed,
            "steps_failed": failed,
            "total_time_ms": begun.elapsed().as_millis() as u64,
        }))
    }

    async fn link_alike(&self, project: Uuid) -> Result<Value> {
        let store = self.neo4j();
        let groups = store
            .find_isomorphic_groups(&project.to_string(), 2)
            .await?;
        let (mut with_notes, mut reinforced) = (0, 0);
        for group in &groups {
            let mut notes: Vec<Note> = Vec::new();
            for file in &group.members {
                for note in store.get_notes_for_entity(&EntityType::File, file).await? {
                    // The notes of another project may be about this file too.
                    let new = notes.iter().all(|known| known.id != note.id);
                    if new && note.project_id == Some(project) {
                        notes.push(note);
                    }
                }
            }
            if notes.len() < 2 {
                continue;
            }
            for note in &notes {
                store.boost_energy(note.id, LIVELIER).await?;
                let (note, project) = (note.id.to_string(), project.to_string());
                self.draw(GraphEvent::reinforcement(note, LIVELIER, project));
            }
            // Not all of them: a large group would link each of its notes to every other.
            let closest = coactivation_set(&notes);
            reinforced += store.reinforce_synapses(&closest, CLOSER).await?;
            with_notes += 1;
        }
        Ok(json!({
            "isomorphic_groups_found": groups.len(),
            "groups_with_notes": with_notes,
            "synapses_reinforced": reinforced,
            "synapse_boost": CLOSER,
        }))
    }

    /// For this project, or for all of them.
    async fn link_what_is_known(&self, project: Option<&ProjectNode>) -> Result<Value> {
        let store = self.neo4j();
        let projects = match project {
            Some(project) => vec![project.clone()],
            None => store.list_projects().await?,
        };
        let (mut linked, mut failed) = (0, Vec::new());
        let mut sums = [0; 6];
        for each in &projects {
            match reconstruct_knowledge_links(store, each.id).await {
                Ok(did) => {
                    linked += 1;
                    let did = [
                        did.notes_processed,
                        did.notes_linked,
                        did.decisions_processed,
                        did.affects_created,
                        did.semantic_linked,
                        did.project_fallback_linked,
                    ];
                    sums.iter_mut().zip(did).for_each(|(sum, n)| *sum += n);
                }
                Err(error) if project.is_some() => return Err(error),
                Err(error) => {
                    tracing::warn!(project = each.slug, %error, "its knowledge was not linked");
                    failed.push(&each.slug);
                }
            }
        }
        let [notes, notes_linked, decisions, affects, semantic, fallback] = sums;
        Ok(json!({
            "projects_processed": linked,
            "projects_failed": failed,
            "notes_processed": notes,
            "notes_linked": notes_linked,
            "decisions_processed": decisions,
            "affects_created": affects,
            "semantic_linked": semantic,
            "project_fallback_linked": fallback,
        }))
    }

    async fn detect_skills(
        &self,
        project: Uuid,
        afresh: bool,
        config: &SkillDetectionConfig,
    ) -> Result<Value> {
        let (store, notes) = (self.neo4j(), Some(self.note_manager().as_ref()));
        if afresh {
            // Those that are there go when others come: a project whose notes make none any more would be left without.
            let (synapses, _) = ensure_synapse_graph_health(store, notes, project, config).await?;
            let found = detect_skill_candidates(&synapses, &project.to_string(), config);
            if !found.candidates.is_empty() {
                for skill in store.get_skills_for_project(project).await? {
                    store.delete_skill(skill.id).await?;
                }
            }
        }
        let detected = detect_skills_pipeline(store, notes, project, config).await?;
        skill_cache().invalidate_project(&project).await;
        Ok(serde_json::to_value(&detected)?)
    }

    async fn report_health(&self, project: &ProjectNode) -> Result<Value> {
        let store = self.neo4j();
        let code = store.get_code_health_report(project.id, 200).await?;
        let gaps = store.audit_knowledge_gaps(project.id).await?;
        let relationships = store.count_relationships().await?;
        let balance = store.compute_homeostasis(project.id, None).await?;
        let coupling = code.coupling_metrics.as_ref();
        let coupling = coupling.map_or(0.0, |c| c.avg_clustering_coefficient);
        let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
        let report = json!({
            "date": today,
            "project": project.name,
            "health": {
                "god_functions": code.god_functions.len(),
                "orphan_files": code.orphan_files.len(),
                "coupling": code.coupling_metrics,
            },
            "gaps": {
                "total": gaps.total_gaps,
                "orphan_notes": gaps.orphan_notes_total,
                "decisions_without_affects": gaps.decisions_without_affects_total,
                "commits_without_touches": gaps.commits_without_touches_total,
                "skills_without_members": gaps.skills_without_members_total,
            },
            "relationship_types": relationships.len(),
            "pain_score": balance.pain_score,
        });

        // The last one of this project, before this one.
        let asked = NoteFilters {
            tags: Some(vec![HEALTH_CHECK.to_string()]),
            limit: Some(1),
            sort_by: Some("created_at".to_string()),
            sort_order: Some("desc".to_string()),
            ..Default::default()
        };
        let (last, _) = store.list_notes(Some(project.id), None, &asked).await?;
        let said = last.first().and_then(|note| {
            let raw = note.content.split("```json").nth(1)?.split("```").next()?;
            let said: Value = serde_json::from_str(raw.trim()).ok()?;
            Some((note.created_at.format("%Y-%m-%d").to_string(), said))
        });
        let now = [
            ("coupling", coupling),
            ("god_functions", code.god_functions.len() as f64),
            ("orphan_files", code.orphan_files.len() as f64),
            ("total_gaps", gaps.total_gaps as f64),
        ];
        let delta = said.map(|(since, said)| {
            let health = &said["health"];
            let before = [
                &health["coupling"]["avg_clustering_coefficient"],
                &health["god_functions"],
                &health["orphan_files"],
                &said["gaps"]["total"],
            ];
            let before = before.map(|before| before.as_f64().unwrap_or(0.0));
            Delta {
                since,
                metrics: now
                    .iter()
                    .zip(before)
                    .map(|((name, now), then)| (*name, then, *now))
                    .collect(),
            }
        });

        let mut content = format!(
            "## Health Report — {today}\n\n\
             ### Code Health\n- God functions: {}\n- Orphan files: {}\n\n\
             ### Knowledge Gaps\n- Total gaps: {}\n- Orphan notes (no links): {}\n\
             - Decisions without AFFECTS: {}\n- Commits without TOUCHES: {}\n\
             - Skills without members: {}\n\n\
             ### Balance\n- Pain score: {:.2}\n\n\
             ### Raw Data\n```json\n{}\n```",
            code.god_functions.len(),
            code.orphan_files.len(),
            gaps.total_gaps,
            gaps.orphan_notes_total,
            gaps.decisions_without_affects_total,
            gaps.commits_without_touches_total,
            gaps.skills_without_members_total,
            balance.pain_score,
            serde_json::to_string_pretty(&report)?,
        );
        if let Some(delta) = &delta {
            content.push_str(&delta.text());
        }
        let asked = CreateNoteRequest {
            sharing_consent: None,
            project_id: Some(project.id),
            note_type: NoteType::Observation,
            content,
            importance: Some(NoteImportance::Medium),
            scope: None,
            tags: Some(
                [HEALTH_CHECK, "auto-generated", &today]
                    .map(str::to_string)
                    .to_vec(),
            ),
            anchors: None,
            assertion_rule: None,
            run_id: None,
        };
        let note = self
            .note_manager()
            .create_note(asked, "system-inference")
            .await?;
        let about = project.id.to_string();
        store
            .link_note_to_entity(note.id, &EntityType::Project, &about, None, None)
            .await?;
        Ok(json!({
            "note_id": note.id,
            "report": report,
            "delta": delta.map(|delta| delta.told()),
        }))
    }
}

/// What changed since the last report: each figure, as it was and as it is. All of them are better when they are less.
struct Delta {
    since: String,
    metrics: Vec<(&'static str, f64, f64)>,
}

impl Delta {
    fn told(&self) -> Value {
        let metrics = self.metrics.iter();
        let metrics = metrics.map(|(name, then, now)| {
            let says = json!({"previous": then, "current": now});
            (name.to_string(), says)
        });
        json!({
            "previous_date": self.since,
            "metrics": metrics.collect::<serde_json::Map<_, _>>(),
        })
    }

    fn text(&self) -> String {
        let line = |(name, then, now): &(&str, f64, f64)| {
            let changed = match *then {
                0.0 if *now == 0.0 => 0.0,
                0.0 => 100.0,
                then => (now - then) / then * 100.0,
            };
            let way = match changed {
                changed if changed.abs() < 5.0 => "→ Stable",
                changed if changed > 0.0 => "⚠️ Degrading",
                _ => "✅ Improving",
            };
            format!("- {name}: {then} → {now} ({changed:+.1}%) {way}\n")
        };
        let lines: String = self.metrics.iter().map(line).collect();
        format!("\n\n## Δ vs previous ({})\n\n{lines}", self.since)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_protocol_names_a_chore_as_the_admin_tool_does() {
        let named = |name: &str, said: &[&str]| {
            let said: Vec<_> = said.iter().map(|said| said.to_string()).collect();
            Chore::named(name, &said)
        };
        let fade = |by, until| Some(Chore::FadeSynapses { by, until });
        for (said, asked) in [
            (&[][..], fade(0.05, 0.01)),
            (&["0.03", "0.1"], fade(0.03, 0.1)),
            (
                &["prune_threshold: 0.1", "decay_amount: 0.03"],
                fade(0.03, 0.1),
            ),
        ] {
            assert_eq!(named("decay_synapses", said), asked, "{said:?}");
        }
        for (said, level) in [
            (&[][..], Some(Level::Daily)),
            (&["'weekly'"], Some(Level::Weekly)),
            (&["level: \"hourly\""], Some(Level::Hourly)),
            (&["project_id: '…'"], Some(Level::Daily)),
            (&["'yearly'"], None),
        ] {
            let kept = named("maintain_skills", said);
            assert_eq!(kept, level.map(Chore::KeepSkills), "{said:?}");
        }
        assert_eq!(named("dance", &[]), None);
    }
}
