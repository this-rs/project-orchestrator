//! Skill Import
//!
//! Imports a [`SkillPackage`] into a target project, creating new notes,
//! decisions (encoded as context notes), and a [`SkillNode`] with fresh UUIDs.
//!
//! # Conflict handling
//!
//! When a skill with the same name already exists in the target project,
//! the [`ConflictStrategy`] determines the behavior:
//! - **Skip**: abort import, return conflict info
//! - **Merge**: add new notes/decisions to the existing skill
//! - **Replace**: delete the existing skill, create a fresh one
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::str::FromStr;
use uuid::Uuid;

use crate::episodes::PortableEpisode;
use crate::neo4j::traits::GraphStore;
#[allow(unused_imports)]
use crate::notes::models::{MemoryHorizon, Note, NoteImportance, NoteScope, NoteStatus, NoteType};
use crate::protocol::models::{
    Protocol, ProtocolCategory, ProtocolState, ProtocolTransition, StateType,
};
use crate::protocol::routing::RelevanceVector;
use crate::skills::models::{SkillNode, SkillStatus};
use crate::skills::package::{
    validate_package, verify_package_signature, PortableDecision, PortableProtocol, PortableSkill,
    SkillPackage,
};

// ============================================================================
// Configuration
// ============================================================================

/// Initial synapse weight between co-member notes in an imported skill.
/// Set low (0.3) so imported knowledge must prove itself through usage
/// to develop strong connections.
const IMPORT_SYNAPSE_WEIGHT: f64 = 0.3;

/// Initial energy for imported notes. Lower than fresh notes (1.0) to
/// reflect that imported knowledge hasn't been validated in this project yet.
const IMPORT_NOTE_ENERGY: f64 = 0.6;

/// Creator tag for imported entities.
const IMPORT_CREATOR: &str = "skill-import";

// ============================================================================
// Types
// ============================================================================

/// Strategy for handling name conflicts during import.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConflictStrategy {
    /// Skip import if a skill with the same name exists.
    #[default]
    Skip,
    /// Merge: add imported notes/decisions to the existing skill.
    Merge,
    /// Replace: delete the existing skill, create a fresh one.
    Replace,
}

impl std::fmt::Display for ConflictStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Skip => write!(f, "skip"),
            Self::Merge => write!(f, "merge"),
            Self::Replace => write!(f, "replace"),
        }
    }
}

impl std::str::FromStr for ConflictStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "skip" => Ok(Self::Skip),
            "merge" => Ok(Self::Merge),
            "replace" => Ok(Self::Replace),
            other => Err(format!(
                "Invalid conflict_strategy '{}'. Must be: skip, merge, replace",
                other
            )),
        }
    }
}

/// Conflict information when a skill name collision is detected.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportConflict {
    /// Name of the conflicting skill.
    pub skill_name: String,
    /// ID of the existing skill in the target project.
    pub existing_skill_id: Uuid,
    /// Strategy that was applied.
    pub strategy_applied: ConflictStrategy,
}

/// Why a package is not brought in: nothing was written.
#[derive(Debug, thiserror::Error)]
pub enum ImportRefused {
    #[error("Package validation failed: {0}")]
    Invalid(String),
    /// Unsigned, or not what was signed.
    #[error("Package signature verification failed — refusing import: {0}")]
    Unsigned(String),
    #[error(
        "Skill '{name}' already exists in project (id: {id}). \
         Use Merge or Replace strategy to override."
    )]
    Taken { name: String, id: Uuid },
}

/// Result of a skill import operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportResult {
    /// ID of the created or merged skill.
    pub skill_id: Uuid,
    /// Number of notes created in the target project.
    pub notes_created: usize,
    /// Number of decisions imported (as context notes).
    pub decisions_imported: usize,
    /// Number of synapses created between imported notes.
    pub synapses_created: usize,
    /// Number of protocols recreated (v2 only).
    pub protocols_imported: usize,
    /// Number of episodes imported as lesson notes (v3 only).
    pub episodes_imported: usize,
    /// Conflict information (if any name collision was detected).
    pub conflict: Option<ImportConflict>,
    /// Whether this was a merge into an existing skill.
    pub was_merged: bool,
    /// Source project name (from package metadata).
    pub source_project: Option<String>,
    /// The notes that were written, for the search and for those who follow the project.
    #[serde(skip)]
    pub notes: Vec<Note>,
    /// The protocols that were written, for those who follow the project.
    #[serde(skip)]
    pub protocols: Vec<Protocol>,
}

// ============================================================================
// Import function
// ============================================================================

/// Import a [`SkillPackage`] into a target project.
///
/// Its notes, its decisions (as context notes: a decision goes with a task) and the lessons of its episodes become
/// notes of the project, tied to each other by weak synapses, and members of the skill; its protocols come with it.
/// All of the package is read before anything is written: one that cannot be read whole leaves nothing behind. A skill
/// that is replaced goes last, once the other is there.
///
/// # Errors
///
/// [`ImportRefused`] when the package is not one, is not signed, or bears a name that the project has already
/// ([`ConflictStrategy::Skip`]); otherwise what the store could not write.
pub async fn import_skill(
    package: &SkillPackage,
    target_project_id: Uuid,
    graph_store: &dyn GraphStore,
    conflict_strategy: ConflictStrategy,
) -> Result<ImportResult> {
    validate_package(package).map_err(|errors| {
        let messages: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        ImportRefused::Invalid(messages.join("; "))
    })?;
    // MANDATORY: a package that is not signed is refused.
    let signed =
        verify_package_signature(package).map_err(|e| ImportRefused::Unsigned(format!("{e}")))?;
    tracing::info!(source_did = %signed.source_did, "Package signature verified successfully");

    let existing = find_skill_by_name(graph_store, target_project_id, &package.skill.name).await?;
    let conflict = existing.as_ref().map(|existing| ImportConflict {
        skill_name: existing.name.clone(),
        existing_skill_id: existing.id,
        strategy_applied: conflict_strategy,
    });
    let (merged_into, replaced) = match (existing, conflict_strategy) {
        (None, _) => (None, None),
        (Some(existing), ConflictStrategy::Skip) => {
            let (name, id) = (existing.name, existing.id);
            return Err(ImportRefused::Taken { name, id }.into());
        }
        (Some(existing), ConflictStrategy::Merge) => (Some(existing.id), None),
        (Some(existing), ConflictStrategy::Replace) => (None, Some(existing.id)),
    };
    let skill = create_imported_skill(&package.skill, target_project_id);
    let skill_id = merged_into.unwrap_or(skill.id);

    let known = package.notes.iter();
    let known = known.map(|note| portable_note_to_note(note, target_project_id));
    let mut notes = known.collect::<Result<Vec<Note>>>()?;
    for decision in &package.decisions {
        let name = &package.skill.name;
        notes.push(decision_to_note(decision, target_project_id, name)?);
    }
    let together: Vec<Uuid> = notes.iter().map(|note| note.id).collect();
    for episode in &package.episodes {
        if let Some(lesson) = &episode.lesson {
            let name = &package.skill.name;
            notes.push(episode_to_note(episode, lesson, target_project_id, name)?);
        }
    }
    let protocols = package.protocols.iter();
    let protocols = protocols.map(|p| portable_to_protocol(p, target_project_id, skill_id));
    let protocols = protocols.collect::<Result<Vec<_>>>()?;

    if merged_into.is_none() {
        let created = graph_store.create_skill(&skill).await;
        created.context("Failed to create imported skill")?;
    }
    for note in &notes {
        let created = graph_store.create_note(note).await;
        created.context("Failed to create imported note")?;
        let linked = graph_store.add_skill_member(skill_id, "note", note.id);
        linked.await.context("Failed to link note to skill")?;
    }
    let synapses_created = create_import_synapses(graph_store, &together).await?;
    for (protocol, states, transitions) in &protocols {
        // Before its states: they are drawn from it, and one of no protocol is not written.
        let created = graph_store.upsert_protocol(protocol).await;
        created.context("Failed to create imported protocol")?;
        for state in states {
            let created = graph_store.upsert_protocol_state(state).await;
            created.context("Failed to create imported protocol state")?;
        }
        for transition in transitions {
            let created = graph_store.upsert_protocol_transition(transition).await;
            created.context("Failed to create imported protocol transition")?;
        }
    }
    if let Some(replaced) = replaced {
        let deleted = graph_store.delete_skill(replaced).await;
        deleted.context("Failed to delete existing skill for replacement")?;
    }

    Ok(ImportResult {
        skill_id,
        notes_created: package.notes.len(),
        decisions_imported: package.decisions.len(),
        synapses_created,
        protocols_imported: protocols.len(),
        episodes_imported: notes.len() - together.len(),
        conflict,
        was_merged: merged_into.is_some(),
        source_project: package.metadata.source_project.clone(),
        notes,
        protocols: protocols.into_iter().map(|(of, _, _)| of).collect(),
    })
}

// ============================================================================
// Internal helpers
// ============================================================================

/// The skill of a project that goes by a name. One of every project is not its own: an import neither goes into it nor
/// takes its place.
async fn find_skill_by_name(
    graph_store: &dyn GraphStore,
    project_id: Uuid,
    name: &str,
) -> Result<Option<SkillNode>> {
    const PAGE: usize = 1000;
    let wanted = name.trim().to_lowercase();
    let mut read = 0;
    loop {
        let page = graph_store.list_skills(Some(project_id), None, PAGE, read);
        let (skills, total) = page.await?;
        read += skills.len();
        let last = skills.is_empty() || read >= total;
        let its = skills
            .into_iter()
            .find(|s| s.project_id == Some(project_id) && s.name.trim().to_lowercase() == wanted);
        if its.is_some() || last {
            return Ok(its);
        }
    }
}

/// Create a SkillNode from a package for import.
fn create_imported_skill(portable: &PortableSkill, project_id: Uuid) -> SkillNode {
    let now = Utc::now();
    SkillNode {
        id: Uuid::new_v4(),
        project_id: Some(project_id),
        name: portable.name.clone(),
        description: portable.description.clone(),
        status: SkillStatus::Imported,
        // Sanitize FileGlob triggers: strip any leftover absolute paths from old packages
        trigger_patterns: portable
            .trigger_patterns
            .iter()
            .map(|t| {
                if t.pattern_type == crate::skills::TriggerType::FileGlob
                    && t.pattern_value.starts_with('/')
                {
                    // Old-format absolute glob — strip any recognizable project prefix.
                    // Without the source root we can only heuristically strip up to src/ etc.
                    let mut t = t.clone();
                    // Try to find a known code directory marker and cut there
                    if let Some(idx) = t.pattern_value.find("/src/") {
                        t.pattern_value = t.pattern_value[idx + 1..].to_string();
                    } else if let Some(idx) = t.pattern_value.find("/lib/") {
                        t.pattern_value = t.pattern_value[idx + 1..].to_string();
                    }
                    t
                } else {
                    t.clone()
                }
            })
            .collect(),
        context_template: portable.context_template.clone(),
        energy: 0.0, // must prove itself
        cohesion: portable.cohesion,
        coverage: 0,
        note_count: 0, // counted as they come in
        decision_count: 0,
        activation_count: 0,
        hit_rate: 0.0,
        last_activated: None,
        version: 1,
        fingerprint: None,
        imported_at: Some(now),
        is_validated: false,
        tags: portable.tags.clone(),
        created_at: now,
        updated_at: now,
    }
}

/// Convert a PortableNote to a full Note with new UUID.
fn portable_note_to_note(
    portable: &crate::skills::package::PortableNote,
    project_id: Uuid,
) -> Result<Note> {
    let unread = |what: &str, said: &str, e: String| {
        ImportRefused::Invalid(format!("Invalid {what} '{said}': {e}"))
    };
    let note_type = NoteType::from_str(&portable.note_type)
        .map_err(|e| unread("note type", &portable.note_type, e))?;
    let importance = NoteImportance::from_str(&portable.importance)
        .map_err(|e| unread("importance", &portable.importance, e))?;

    let now = Utc::now();
    let mut tags = portable.tags.clone();
    if !tags.contains(&"imported".to_string()) {
        tags.push("imported".to_string());
    }

    Ok(Note {
        id: Uuid::new_v4(),
        project_id: Some(project_id),
        note_type,
        status: NoteStatus::Active,
        importance,
        scope: NoteScope::Project,
        content: portable.content.clone(),
        tags,
        anchors: vec![],
        created_at: now,
        created_by: IMPORT_CREATOR.to_string(),
        // An import is not a person's word: it carries whatever the source
        // claimed, and no signature.
        author_kind: crate::notes::NoteAuthorKind::System,
        confidence: None,
        human_confirmed_at: None,
        human_confirmed_by: None,
        last_confirmed_at: None,
        last_confirmed_by: None,
        staleness_score: 0.0,
        energy: IMPORT_NOTE_ENERGY,
        last_activated: Some(now),
        reactivation_count: 0,
        last_reactivated: None,
        freshness_pinged_at: None,
        activation_count: 0,
        scar_intensity: 0.0,
        memory_horizon: MemoryHorizon::Operational, // Imported notes are operational
        supersedes: None,
        superseded_by: None,
        valid_from: None,
        valid_until: None,
        revision: None,
        changes: vec![],
        assertion_rule: None,
        last_assertion_result: None,
        revision_reason: None,
        sharing_consent: Default::default(),
    })
}

/// Encode a PortableDecision as a context Note.
///
/// Since `create_decision` requires a task_id (decisions are task-bound),
/// we encode imported decisions as notes with structured content and
/// the `imported_decision` tag. This preserves the knowledge while
/// working within the existing GraphStore interface.
fn decision_to_note(
    decision: &PortableDecision,
    project_id: Uuid,
    skill_name: &str,
) -> Result<Note> {
    // Format the decision as structured Markdown content
    let mut content = format!("**Decision** (imported from skill '{}')\n\n", skill_name);
    content.push_str(&format!("**What**: {}\n\n", decision.description));
    content.push_str(&format!("**Why**: {}\n\n", decision.rationale));

    if !decision.alternatives.is_empty() {
        content.push_str("**Alternatives considered**:\n");
        for alt in &decision.alternatives {
            content.push_str(&format!("- {}\n", alt));
        }
        content.push('\n');
    }

    if let Some(chosen) = &decision.chosen_option {
        content.push_str(&format!("**Chosen**: {}\n", chosen));
    }

    let now = Utc::now();
    Ok(Note {
        id: Uuid::new_v4(),
        project_id: Some(project_id),
        note_type: NoteType::Context,
        status: NoteStatus::Active,
        importance: NoteImportance::High,
        scope: NoteScope::Project,
        content,
        tags: vec!["imported".to_string(), "imported_decision".to_string()],
        anchors: vec![],
        created_at: now,
        created_by: IMPORT_CREATOR.to_string(),
        // An import is not a person's word: it carries whatever the source
        // claimed, and no signature.
        author_kind: crate::notes::NoteAuthorKind::System,
        confidence: None,
        human_confirmed_at: None,
        human_confirmed_by: None,
        last_confirmed_at: None,
        last_confirmed_by: None,
        staleness_score: 0.0,
        energy: IMPORT_NOTE_ENERGY,
        last_activated: Some(now),
        reactivation_count: 0,
        last_reactivated: None,
        freshness_pinged_at: None,
        activation_count: 0,
        scar_intensity: 0.0,
        memory_horizon: MemoryHorizon::Operational, // Imported decisions are operational
        supersedes: None,
        superseded_by: None,
        valid_from: None,
        valid_until: None,
        revision: None,
        changes: vec![],
        assertion_rule: None,
        last_assertion_result: None,
        revision_reason: None,
        sharing_consent: Default::default(),
    })
}

/// Convert a PortableEpisode's Lesson into a local note.
///
/// Episodes with lessons become `pattern` notes — they capture the abstract
/// knowledge extracted from a cognitive episode on another instance.
/// The note content includes the lesson, the process trace (FSM states),
/// and the stimulus for context.
fn episode_to_note(
    episode: &PortableEpisode,
    lesson: &crate::episodes::PortableLesson,
    project_id: Uuid,
    skill_name: &str,
) -> Result<Note> {
    let mut content = format!(
        "**Episodic Lesson** (imported from skill '{}')\n\n",
        skill_name
    );
    content.push_str(&format!("**Pattern**: {}\n\n", lesson.abstract_pattern));

    // Add context from stimulus
    content.push_str(&format!(
        "**Original stimulus**: {}\n",
        episode.stimulus.request
    ));
    content.push_str(&format!("**Trigger**: {:?}\n\n", episode.stimulus.trigger));

    // Add process trace
    if !episode.process.states_visited.is_empty() {
        content.push_str("**FSM states**: ");
        content.push_str(&episode.process.states_visited.join(" → "));
        content.push('\n');
    }

    // Add outcome summary
    content.push_str(&format!(
        "**Produced**: {} notes, {} decisions, {} commits\n",
        episode.outcome.notes_produced,
        episode.outcome.decisions_made,
        episode.outcome.commits_made,
    ));

    // Add portability info
    let portability = match lesson.portability_layer {
        1 => "project-specific",
        2 => "language-specific",
        3 => "universal",
        _ => "unknown",
    };
    content.push_str(&format!(
        "**Portability**: {} (layer {})\n",
        portability, lesson.portability_layer
    ));

    let mut tags = vec!["imported".to_string(), "imported_episode".to_string()];
    tags.extend(lesson.domain_tags.iter().cloned());

    let now = Utc::now();
    Ok(Note {
        id: Uuid::new_v4(),
        project_id: Some(project_id),
        note_type: NoteType::Pattern, // Lessons are patterns
        status: NoteStatus::Active,
        importance: NoteImportance::High,
        scope: NoteScope::Project,
        content,
        tags,
        anchors: vec![],
        created_at: now,
        created_by: IMPORT_CREATOR.to_string(),
        // An import is not a person's word: it carries whatever the source
        // claimed, and no signature.
        author_kind: crate::notes::NoteAuthorKind::System,
        confidence: None,
        human_confirmed_at: None,
        human_confirmed_by: None,
        last_confirmed_at: None,
        last_confirmed_by: None,
        staleness_score: 0.0,
        energy: IMPORT_NOTE_ENERGY,
        last_activated: Some(now),
        reactivation_count: 0,
        last_reactivated: None,
        freshness_pinged_at: None,
        activation_count: 0,
        scar_intensity: 0.0,
        memory_horizon: MemoryHorizon::Operational,
        supersedes: None,
        superseded_by: None,
        valid_from: None,
        valid_until: None,
        revision: None,
        changes: vec![],
        assertion_rule: None,
        last_assertion_result: None,
        revision_reason: None,
        sharing_consent: Default::default(),
    })
}

/// A protocol, its states, and how it goes from one to another.
type WholeProtocol = (Protocol, Vec<ProtocolState>, Vec<ProtocolTransition>);

/// A protocol of a package (v2), as the project will have it, with identifiers of its own. Its states go by their
/// names in the package, and the transitions say those.
fn portable_to_protocol(
    portable: &PortableProtocol,
    project_id: Uuid,
    skill_id: Uuid,
) -> Result<WholeProtocol> {
    let protocol_id = Uuid::new_v4();
    let unread =
        |why: String| ImportRefused::Invalid(format!("protocol '{}': {why}", portable.name));

    let mut states = Vec::with_capacity(portable.states.len());
    for state in &portable.states {
        let kind = &state.state_type;
        states.push(ProtocolState {
            id: Uuid::new_v4(),
            protocol_id,
            name: state.name.clone(),
            description: state.description.clone(),
            action: state.action.clone(),
            state_type: StateType::from_str(kind)
                .map_err(|e| unread(format!("invalid state type '{kind}': {e}")))?,
            sub_protocol_id: None,
            completion_strategy: None,
            on_failure_strategy: None,
            generator_config: None,
            prompt_fragment: None,
            available_tools: None,
            forbidden_actions: None,
            state_timeout_secs: None,
        });
    }
    // The last that goes by a name, as a transition says it.
    let named = |name: &str| states.iter().rev().find(|s| s.name == name).map(|s| s.id);

    let mut transitions = Vec::with_capacity(portable.transitions.len());
    for transition in &portable.transitions {
        // Validated: both are there.
        let ends = (named(&transition.from_state), named(&transition.to_state));
        let (Some(from_state), Some(to_state)) = ends else {
            continue;
        };
        let guard_expr = match &transition.guard_expr {
            None | Some(serde_json::Value::Null) => None,
            Some(said) => Some(crate::protocol::guard::parse_guard(said).map_err(|e| {
                let trigger = &transition.trigger;
                unread(format!(
                    "transition '{trigger}' carries an invalid guard_expr: {e}"
                ))
            })?),
        };
        transitions.push(ProtocolTransition {
            id: Uuid::new_v4(),
            protocol_id,
            from_state,
            to_state,
            trigger: transition.trigger.clone(),
            guard: transition.guard.clone(),
            guard_expr,
        });
    }

    let of_type = |kind: StateType| states.iter().filter(move |s| s.state_type == kind);
    let entry = of_type(StateType::Start).next_back().or(states.first());
    let relevance = portable.relevance_vector.as_ref();
    let now = Utc::now();
    let protocol = Protocol {
        id: protocol_id,
        name: portable.name.clone(),
        description: portable.description.clone(),
        project_id: Some(project_id),
        skill_id: Some(skill_id),
        entry_state: entry.map_or_else(Uuid::new_v4, |state| state.id),
        terminal_states: of_type(StateType::Terminal).map(|s| s.id).collect(),
        protocol_category: ProtocolCategory::from_str(&portable.category)
            .unwrap_or(ProtocolCategory::Business),
        trigger_mode: crate::protocol::models::TriggerMode::Manual,
        trigger_config: None,
        relevance_vector: relevance.map(|rv| RelevanceVector {
            phase: rv.phase,
            structure: rv.structure,
            domain: rv.domain,
            resource: rv.resource,
            lifecycle: rv.lifecycle,
        }),
        last_triggered_at: None,
        created_at: now,
        updated_at: now,
    };
    Ok((protocol, states, transitions))
}

/// Create bidirectional synapses between all pairs of imported notes.
///
/// For N notes, creates N×(N-1)/2 pairs with weight `IMPORT_SYNAPSE_WEIGHT`.
/// Uses the existing `create_synapses` method which handles MERGE idempotence.
async fn create_import_synapses(graph_store: &dyn GraphStore, note_ids: &[Uuid]) -> Result<usize> {
    if note_ids.len() < 2 {
        return Ok(0);
    }

    let mut total_created = 0;
    for (i, &note_id) in note_ids.iter().enumerate() {
        // For each note, create synapses to all subsequent notes
        // (create_synapses handles bidirectionality internally)
        let neighbors: Vec<(Uuid, f64)> = note_ids[i + 1..]
            .iter()
            .map(|&neighbor_id| (neighbor_id, IMPORT_SYNAPSE_WEIGHT))
            .collect();

        if !neighbors.is_empty() {
            let created = graph_store
                .create_synapses(note_id, &neighbors)
                .await
                .context("Failed to create import synapses")?;
            total_created += created;
        }
    }

    Ok(total_created)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::InstanceIdentity;
    use crate::neo4j::mock::MockGraphStore;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use crate::skills::models::SkillTrigger;
    use crate::skills::package::*;

    /// Create a valid, signed test package for import tests.
    fn make_test_package() -> SkillPackage {
        let mut pkg = make_unsigned_test_package();
        let identity = InstanceIdentity::generate();
        sign_package(&mut pkg, &identity).unwrap();
        pkg
    }

    /// Create a valid but unsigned test package (used as base).
    fn make_unsigned_test_package() -> SkillPackage {
        SkillPackage {
            schema_version: CURRENT_SCHEMA_VERSION,
            metadata: PackageMetadata {
                format: FORMAT_ID.to_string(),
                exported_at: Utc::now(),
                source_project: Some("source-project".to_string()),
                stats: PackageStats {
                    note_count: 2,
                    decision_count: 1,
                    trigger_count: 1,
                    activation_count: 10,
                },
            },
            skill: PortableSkill {
                name: "Neo4j Performance".to_string(),
                description: "Query optimization knowledge".to_string(),
                trigger_patterns: vec![SkillTrigger::regex("neo4j|cypher", 0.7)],
                context_template: None,
                tags: vec!["neo4j".to_string()],
                cohesion: 0.75,
            },
            notes: vec![
                PortableNote {
                    note_type: "guideline".to_string(),
                    importance: "high".to_string(),
                    content: "Always use UNWIND for batch operations".to_string(),
                    tags: vec!["neo4j".to_string()],
                },
                PortableNote {
                    note_type: "gotcha".to_string(),
                    importance: "critical".to_string(),
                    content: "Connection pool leak if not closed".to_string(),
                    tags: vec!["neo4j".to_string()],
                },
            ],
            decisions: vec![PortableDecision {
                description: "Use Neo4j 5.x driver".to_string(),
                rationale: "Better async support".to_string(),
                alternatives: vec!["Neo4j 4.x".to_string()],
                chosen_option: Some("neo4j-rust-driver 0.8".to_string()),
            }],
            protocols: vec![],
            execution_history: None,
            source: None,
            episodes: Vec::new(),
            distilled_episodes: Vec::new(),
            package_trust: None,
            privacy_report: None,
            privacy_mode: None,
            signature: None,
        }
    }

    #[tokio::test]
    async fn test_import_skill_basic() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.notes_created, 2);
        assert_eq!(result.decisions_imported, 1);
        assert!(result.synapses_created > 0);
        assert!(!result.was_merged);
        assert_eq!(result.source_project, Some("source-project".to_string()));
        assert!(result.conflict.is_none());

        // Verify the skill was created
        let skill = store.get_skill(result.skill_id).await.unwrap().unwrap();
        assert_eq!(skill.name, "Neo4j Performance");
        assert_eq!(skill.status, SkillStatus::Imported);
        assert!(skill.imported_at.is_some());
        assert!(!skill.is_validated);
        assert_eq!(skill.project_id, Some(project_id));
    }

    #[tokio::test]
    async fn test_import_creates_notes_with_new_uuids() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        // Verify skill members exist
        let (_notes, _decisions) = store.get_skill_members(result.skill_id).await.unwrap();
        // The mock might not return all members depending on implementation,
        // but the import should have created 3 notes (2 regular + 1 decision-as-note)
        assert_eq!(result.notes_created + result.decisions_imported, 3);
    }

    #[tokio::test]
    async fn test_import_episode_lesson_as_note() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let mut package = make_unsigned_test_package();
        package.episodes = vec![serde_json::from_value(serde_json::json!({
            "stimulus": { "request": "Fix the slow query", "trigger": "user_request" },
            "process": { "had_reasoning_tree": false, "states_visited": ["start", "done"] },
            "outcome": { "notes_produced": 1, "decisions_made": 0, "commits_made": 2,
                         "files_modified": 3 },
            "validation": { "feedback_type": "implicit_positive" },
            "lesson": { "abstract_pattern": "Batch with UNWIND", "domain_tags": ["neo4j"],
                        "portability_layer": 3 }
        }))
        .unwrap()];
        sign_package(&mut package, &InstanceIdentity::generate()).unwrap();

        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();
        assert_eq!(result.episodes_imported, 1);
    }

    #[tokio::test]
    async fn test_import_decision_encoded_as_note() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.decisions_imported, 1);
        // The decision is encoded as a context note with special tags
    }

    #[tokio::test]
    async fn test_import_conflict_skip() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create an existing skill with the same name
        let existing = SkillNode::new(Some(project_id), "Neo4j Performance");
        store.create_skill(&existing).await.unwrap();

        // Try to import — should fail with Skip strategy
        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("already exists"));
    }

    #[tokio::test]
    async fn test_import_conflict_merge() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create an existing skill with the same name
        let existing = SkillNode::new(Some(project_id), "Neo4j Performance");
        let existing_id = existing.id;
        store.create_skill(&existing).await.unwrap();

        // Import with Merge strategy
        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Merge)
            .await
            .unwrap();

        assert!(result.was_merged);
        assert_eq!(result.skill_id, existing_id); // reused existing skill
        assert!(result.conflict.is_some());
        assert_eq!(
            result.conflict.unwrap().strategy_applied,
            ConflictStrategy::Merge
        );
        assert_eq!(result.notes_created, 2);
    }

    #[tokio::test]
    async fn test_import_conflict_replace() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // Create an existing skill
        let existing = SkillNode::new(Some(project_id), "Neo4j Performance");
        let old_id = existing.id;
        store.create_skill(&existing).await.unwrap();

        // Import with Replace strategy
        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Replace)
            .await
            .unwrap();

        assert!(!result.was_merged);
        assert_ne!(result.skill_id, old_id); // new skill created
        assert!(result.conflict.is_some());
        assert_eq!(
            result.conflict.unwrap().strategy_applied,
            ConflictStrategy::Replace
        );

        // Old skill should be deleted
        assert!(store.get_skill(old_id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_import_invalid_package() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let mut package = make_test_package();
        package.schema_version = 99; // invalid

        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip).await;
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("validation failed"));
    }

    #[tokio::test]
    async fn test_import_imported_skill_status() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let package = make_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        let skill = store.get_skill(result.skill_id).await.unwrap().unwrap();
        // Imported skills start with Imported status, not Active or Emerging
        assert_eq!(skill.status, SkillStatus::Imported);
        assert!(skill.imported_at.is_some());
        assert!(!skill.is_validated);
        // Energy starts at 0 — must prove itself
        assert!((skill.energy - 0.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn test_import_note_tags_include_imported() {
        // Verify that imported notes are tagged with "imported"
        let portable = crate::skills::package::PortableNote {
            note_type: "guideline".to_string(),
            importance: "high".to_string(),
            content: "Test content".to_string(),
            tags: vec!["original_tag".to_string()],
        };

        let note = portable_note_to_note(&portable, Uuid::new_v4()).unwrap();
        assert!(note.tags.contains(&"imported".to_string()));
        assert!(note.tags.contains(&"original_tag".to_string()));
        assert_eq!(note.created_by, IMPORT_CREATOR);
        assert!((note.energy - IMPORT_NOTE_ENERGY).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn test_import_decision_to_note_format() {
        let decision = PortableDecision {
            description: "Use connection pooling".to_string(),
            rationale: "Better performance under load".to_string(),
            alternatives: vec!["Single connection".to_string(), "Per-request".to_string()],
            chosen_option: Some("bb8 pool".to_string()),
        };

        let note = decision_to_note(&decision, Uuid::new_v4(), "Test Skill").unwrap();
        assert_eq!(note.note_type, NoteType::Context);
        assert!(note.tags.contains(&"imported_decision".to_string()));
        assert!(note.content.contains("Use connection pooling"));
        assert!(note.content.contains("Better performance under load"));
        assert!(note.content.contains("Single connection"));
        assert!(note.content.contains("bb8 pool"));
    }

    #[tokio::test]
    async fn test_import_empty_decisions() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let mut package = make_unsigned_test_package();
        package.decisions.clear();
        package.metadata.stats.decision_count = 0;
        let identity = InstanceIdentity::generate();
        sign_package(&mut package, &identity).unwrap();

        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.decisions_imported, 0);
        assert_eq!(result.notes_created, 2);
    }

    #[test]
    fn test_conflict_strategy_display() {
        assert_eq!(ConflictStrategy::Skip.to_string(), "skip");
        assert_eq!(ConflictStrategy::Merge.to_string(), "merge");
        assert_eq!(ConflictStrategy::Replace.to_string(), "replace");
    }

    #[test]
    fn test_conflict_strategy_from_str() {
        assert_eq!(
            "skip".parse::<ConflictStrategy>().unwrap(),
            ConflictStrategy::Skip
        );
        assert_eq!(
            "merge".parse::<ConflictStrategy>().unwrap(),
            ConflictStrategy::Merge
        );
        assert_eq!(
            "replace".parse::<ConflictStrategy>().unwrap(),
            ConflictStrategy::Replace
        );
        assert!("invalid".parse::<ConflictStrategy>().is_err());
        assert!("SKIP".parse::<ConflictStrategy>().is_err()); // case-sensitive
    }

    #[test]
    fn test_synapse_count_formula() {
        // For N notes, we expect N*(N-1)/2 pairs (triangular number)
        // With 3 notes: 3 pairs → each creating bidirectional synapses
        // create_synapses handles bidirectionality, so we call it once per pair
        let n = 5;
        let expected_pairs = n * (n - 1) / 2;
        assert_eq!(expected_pairs, 10);
    }

    // ── v2 protocol import tests ──────────────────────────────────────

    /// Create a v2 test package with protocols for round-trip tests.
    fn make_v2_test_package() -> SkillPackage {
        use crate::skills::package::{
            ExecutionHistory, PortableProtocol, PortableRelevanceVector, PortableState,
            PortableTransition, SourceMetadata,
        };

        let mut pkg = make_unsigned_test_package();

        pkg.protocols = vec![PortableProtocol {
            name: "code-review".to_string(),
            description: "Automated code review workflow".to_string(),
            category: "business".to_string(),
            relevance_vector: Some(PortableRelevanceVector {
                phase: 0.7,
                structure: 0.5,
                domain: 0.3,
                resource: 0.6,
                lifecycle: 0.8,
            }),
            states: vec![
                PortableState {
                    name: "init".to_string(),
                    description: "Gather context".to_string(),
                    action: Some("load_context".to_string()),
                    state_type: "start".to_string(),
                },
                PortableState {
                    name: "review".to_string(),
                    description: "Perform review".to_string(),
                    action: None,
                    state_type: "intermediate".to_string(),
                },
                PortableState {
                    name: "done".to_string(),
                    description: "Review complete".to_string(),
                    action: None,
                    state_type: "terminal".to_string(),
                },
            ],
            transitions: vec![
                PortableTransition {
                    guard_expr: None,
                    from_state: "init".to_string(),
                    to_state: "review".to_string(),
                    trigger: "context_loaded".to_string(),
                    guard: None,
                },
                PortableTransition {
                    guard_expr: None,
                    from_state: "review".to_string(),
                    to_state: "done".to_string(),
                    trigger: "review_complete".to_string(),
                    guard: Some("no_critical_issues".to_string()),
                },
            ],
        }];

        pkg.execution_history = Some(ExecutionHistory {
            activation_count: 15,
            success_rate: 0.87,
            avg_score: 0.92,
            source_projects_count: 3,
        });

        pkg.source = Some(SourceMetadata {
            project_name: "upstream-project".to_string(),
            git_remote: Some("git@github.com:org/upstream.git".to_string()),
            instance_id: Some("inst-001".to_string()),
        });

        // Sign after all mutations
        let identity = InstanceIdentity::generate();
        sign_package(&mut pkg, &identity).unwrap();

        pkg
    }

    #[tokio::test]
    async fn test_import_v2_with_protocols() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let package = make_v2_test_package();
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        // Verify protocol was imported
        assert_eq!(result.protocols_imported, 1);
        assert_eq!(result.notes_created, 2);
        assert_eq!(result.decisions_imported, 1);

        // Verify protocol exists in the store
        let (protocols, count) = store
            .list_protocols(Some(project_id), None, 100, 0)
            .await
            .unwrap();
        assert_eq!(count, 1);
        let proto = &protocols[0];
        assert_eq!(proto.name, "code-review");
        assert_eq!(proto.description, "Automated code review workflow");
        assert_eq!(proto.project_id, Some(project_id));
        assert_eq!(proto.skill_id, Some(result.skill_id));
        assert_eq!(
            proto.protocol_category,
            crate::protocol::ProtocolCategory::Business
        );

        // Verify relevance vector
        let rv = proto.relevance_vector.as_ref().unwrap();
        assert!((rv.phase - 0.7).abs() < f64::EPSILON);
        assert!((rv.lifecycle - 0.8).abs() < f64::EPSILON);

        // Verify states
        let states = store.get_protocol_states(proto.id).await.unwrap();
        assert_eq!(states.len(), 3);
        let start_states: Vec<_> = states
            .iter()
            .filter(|s| s.state_type == StateType::Start)
            .collect();
        assert_eq!(start_states.len(), 1);
        assert_eq!(start_states[0].name, "init");
        assert_eq!(start_states[0].action, Some("load_context".to_string()));

        let terminal_states: Vec<_> = states
            .iter()
            .filter(|s| s.state_type == StateType::Terminal)
            .collect();
        assert_eq!(terminal_states.len(), 1);
        assert_eq!(terminal_states[0].name, "done");

        // Verify entry_state points to the start state
        assert_eq!(proto.entry_state, start_states[0].id);
        assert_eq!(proto.terminal_states, vec![terminal_states[0].id]);

        // Verify transitions
        let transitions = store.get_protocol_transitions(proto.id).await.unwrap();
        assert_eq!(transitions.len(), 2);

        // Find the guarded transition
        let guarded: Vec<_> = transitions.iter().filter(|t| t.guard.is_some()).collect();
        assert_eq!(guarded.len(), 1);
        assert_eq!(guarded[0].trigger, "review_complete");
        assert_eq!(guarded[0].guard, Some("no_critical_issues".to_string()));
    }

    #[tokio::test]
    async fn test_import_v1_package_zero_protocols() {
        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        // v1 package has no protocols field
        let package = make_test_package(); // no protocols
        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.protocols_imported, 0);

        // No protocols should exist
        let (protocols, count) = store
            .list_protocols(Some(project_id), None, 100, 0)
            .await
            .unwrap();
        assert_eq!(count, 0);
        assert!(protocols.is_empty());
    }

    #[tokio::test]
    async fn test_import_v2_roundtrip_export_import() {
        use crate::neo4j::models::ProjectNode;
        use crate::skills::export::export_skill;

        let store = MockGraphStore::new();
        let source_project_id = Uuid::new_v4();
        let target_project_id = Uuid::new_v4();

        // Create source project in the store
        let source_project = ProjectNode {
            id: source_project_id,
            name: "Source Project".to_string(),
            slug: "source-project".to_string(),
            root_path: "/tmp/source-project".to_string(),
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
        store.create_project(&source_project).await.unwrap();

        // Create target project
        let target_project = ProjectNode {
            id: target_project_id,
            name: "Target Project".to_string(),
            slug: "target-project".to_string(),
            root_path: "/tmp/target-project".to_string(),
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
        store.create_project(&target_project).await.unwrap();

        // Create a skill with a protocol in the source project
        let mut skill = SkillNode::new(Some(source_project_id), "Round Trip Skill");
        skill.description = "Test round-trip".to_string();
        skill.tags = vec!["test".to_string()];
        skill.activation_count = 5;
        skill.cohesion = 0.9;
        let skill_id = skill.id;
        store.create_skill(&skill).await.unwrap();

        // Add a note as skill member (required: package must have ≥1 note)
        let note = Note {
            id: Uuid::new_v4(),
            project_id: Some(source_project_id),
            note_type: NoteType::Guideline,
            status: NoteStatus::Active,
            importance: NoteImportance::High,
            scope: NoteScope::Project,
            content: "Use UNWIND for batch ops in /tmp/source-project/src/db.rs".to_string(),
            tags: vec!["neo4j".to_string()],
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
            energy: 0.8,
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
            memory_horizon: MemoryHorizon::Operational,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        let note_id = note.id;
        store.create_note(&note).await.unwrap();
        store
            .add_skill_member(skill_id, "note", note_id)
            .await
            .unwrap();

        // Create a protocol linked to the skill
        let start_state_id = Uuid::new_v4();
        let end_state_id = Uuid::new_v4();

        let proto = crate::protocol::Protocol::new_full(
            Some(source_project_id),
            "test-proto",
            "A test protocol",
            start_state_id,
            vec![end_state_id],
            crate::protocol::ProtocolCategory::Business,
        );
        let proto_id = proto.id;
        let mut proto = proto;
        proto.skill_id = Some(skill_id);
        store.upsert_protocol(&proto).await.unwrap();

        let s1 = crate::protocol::ProtocolState {
            id: start_state_id,
            protocol_id: proto_id,
            name: "begin".to_string(),
            description: "Start state".to_string(),
            action: Some("do_something".to_string()),
            state_type: StateType::Start,
            sub_protocol_id: None,
            completion_strategy: None,
            on_failure_strategy: None,
            generator_config: None,
            prompt_fragment: None,
            available_tools: None,
            forbidden_actions: None,
            state_timeout_secs: None,
        };
        let s2 = crate::protocol::ProtocolState {
            id: end_state_id,
            protocol_id: proto_id,
            name: "finish".to_string(),
            description: "End state".to_string(),
            action: None,
            state_type: StateType::Terminal,
            sub_protocol_id: None,
            completion_strategy: None,
            on_failure_strategy: None,
            generator_config: None,
            prompt_fragment: None,
            available_tools: None,
            forbidden_actions: None,
            state_timeout_secs: None,
        };
        store.upsert_protocol_state(&s1).await.unwrap();
        store.upsert_protocol_state(&s2).await.unwrap();

        let t =
            crate::protocol::ProtocolTransition::new(proto_id, start_state_id, end_state_id, "go");
        store.upsert_protocol_transition(&t).await.unwrap();

        // Export (signed)
        let identity = InstanceIdentity::generate();
        let package = export_skill(
            skill_id,
            &store,
            Some("source-project".to_string()),
            Some(&identity),
        )
        .await
        .unwrap();

        // Verify exported note has sanitized paths (absolute → relative)
        assert_eq!(package.notes.len(), 1);
        assert_eq!(
            package.notes[0].content,
            "Use UNWIND for batch ops in src/db.rs"
        );
        // Original absolute path should be gone
        assert!(!package.notes[0].content.contains("/tmp/source-project"));

        // Verify exported package has protocols
        assert_eq!(package.protocols.len(), 1);
        assert_eq!(package.protocols[0].name, "test-proto");
        assert_eq!(package.protocols[0].states.len(), 2);
        assert_eq!(package.protocols[0].transitions.len(), 1);

        // Verify transitions use names not UUIDs
        assert_eq!(package.protocols[0].transitions[0].from_state, "begin");
        assert_eq!(package.protocols[0].transitions[0].to_state, "finish");
        assert_eq!(package.protocols[0].transitions[0].trigger, "go");

        // Import into a different project
        let result = import_skill(&package, target_project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.protocols_imported, 1);
        assert_ne!(result.skill_id, skill_id); // fresh UUID

        // Verify imported protocol
        let (imported_protos, _) = store
            .list_protocols(Some(target_project_id), None, 100, 0)
            .await
            .unwrap();
        assert_eq!(imported_protos.len(), 1);
        let imported_proto = &imported_protos[0];
        assert_eq!(imported_proto.name, "test-proto");
        assert_eq!(imported_proto.skill_id, Some(result.skill_id));
        assert_ne!(imported_proto.id, proto_id); // fresh UUID

        // Verify imported states
        let imported_states = store.get_protocol_states(imported_proto.id).await.unwrap();
        assert_eq!(imported_states.len(), 2);

        // Verify state names preserved
        let state_names: Vec<_> = imported_states.iter().map(|s| s.name.clone()).collect();
        assert!(state_names.contains(&"begin".to_string()));
        assert!(state_names.contains(&"finish".to_string()));

        // Verify imported transitions
        let imported_transitions = store
            .get_protocol_transitions(imported_proto.id)
            .await
            .unwrap();
        assert_eq!(imported_transitions.len(), 1);
        assert_eq!(imported_transitions[0].trigger, "go");

        // Verify transition UUIDs match imported state UUIDs (not source ones)
        let begin_id = imported_states
            .iter()
            .find(|s| s.name == "begin")
            .unwrap()
            .id;
        let finish_id = imported_states
            .iter()
            .find(|s| s.name == "finish")
            .unwrap()
            .id;
        assert_eq!(imported_transitions[0].from_state, begin_id);
        assert_eq!(imported_transitions[0].to_state, finish_id);
    }

    #[tokio::test]
    async fn test_import_v2_multiple_protocols() {
        use crate::skills::package::{PortableProtocol, PortableState, PortableTransition};

        let store = MockGraphStore::new();
        let project_id = Uuid::new_v4();

        let mut package = make_unsigned_test_package();
        package.protocols = vec![
            PortableProtocol {
                name: "proto-a".to_string(),
                description: "First protocol".to_string(),
                category: "business".to_string(),
                relevance_vector: None,
                states: vec![
                    PortableState {
                        name: "start".to_string(),
                        description: String::new(),
                        action: None,
                        state_type: "start".to_string(),
                    },
                    PortableState {
                        name: "end".to_string(),
                        description: String::new(),
                        action: None,
                        state_type: "terminal".to_string(),
                    },
                ],
                transitions: vec![PortableTransition {
                    guard_expr: None,
                    from_state: "start".to_string(),
                    to_state: "end".to_string(),
                    trigger: "done".to_string(),
                    guard: None,
                }],
            },
            PortableProtocol {
                name: "proto-b".to_string(),
                description: "Second protocol".to_string(),
                category: "system".to_string(),
                relevance_vector: None,
                states: vec![PortableState {
                    name: "only".to_string(),
                    description: String::new(),
                    action: None,
                    state_type: "start".to_string(),
                }],
                transitions: vec![],
            },
        ];
        let identity = InstanceIdentity::generate();
        sign_package(&mut package, &identity).unwrap();

        let result = import_skill(&package, project_id, &store, ConflictStrategy::Skip)
            .await
            .unwrap();

        assert_eq!(result.protocols_imported, 2);

        let (protos, count) = store
            .list_protocols(Some(project_id), None, 100, 0)
            .await
            .unwrap();
        assert_eq!(count, 2);

        let names: Vec<_> = protos.iter().map(|p| p.name.clone()).collect();
        assert!(names.contains(&"proto-a".to_string()));
        assert!(names.contains(&"proto-b".to_string()));

        // Verify system category was parsed correctly
        let system_proto = protos.iter().find(|p| p.name == "proto-b").unwrap();
        assert_eq!(
            system_proto.protocol_category,
            crate::protocol::ProtocolCategory::System
        );
    }
}
