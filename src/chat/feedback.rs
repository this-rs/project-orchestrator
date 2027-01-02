//! Neural Feedback Engine — post-response processing for knowledge reinforcement.
//!
//! After each LLM response, this module:
//! 1. **Entity detection**: Extracts code entities (files, functions, structs) from the response
//! 2. **Auto add_discussed**: Marks detected entities as DISCUSSED in Neo4j (async, non-blocking)
//! 3. **Session dedup cache**: Prevents duplicate DISCUSSED relations within a session
//! 4. **ReasoningTree path tracking**: Tracks followed reasoning paths for reinforcement
//! 5. **Observation detection**: Detects implicit insights and suggests note creation
//!
//! **Performance target:** < 50ms post-response, entirely asynchronous (zero latency added).
//!
//! ## Reinforcement paths
//!
//! There are **two** distinct reinforcement mechanisms. They must NOT be mixed:
//!
//! - **IMPLICIT (Hebbian):** [`ReasoningPathTracker`] records reasoning tree paths during
//!   enrichment (StatusInjectionStage). On session close, [`reinforce_tracked_paths()`]
//!   boosts energy and synapses for all traversed nodes. This is automatic and
//!   requires no user action — "neurons that fire together wire together."
//!
//! - **EXPLICIT (user feedback):** The `POST /api/reason/feedback` REST handler
//!   (in `modules/reasoning.rs`) lets the user explicitly rate a reasoning tree.
//!   It performs its own energy + synapse boost independently.
//!
//! **Do NOT** wire `record_path()` into `modules/reasoning.rs` — that would cause
//! double reinforcement for explicitly-rated trees.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use tokio::sync::Mutex;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::chat::entity_extractor::{extract_entities, validate_entities, ValidatedEntity};
use crate::chat::observation_detector::{detect_observations, DetectedObservation, RfcAccumulator};
use crate::events::EventEmitter;
use crate::meilisearch::SearchStore;
use crate::neo4j::traits::GraphStore;
#[allow(unused_imports)]
use crate::notes::models::{MemoryHorizon, Note, NoteAuthorKind, NoteImportance, NoteType};

// ============================================================================
// Types
// ============================================================================

/// Cache of entities already marked as DISCUSSED in the current session.
/// Prevents redundant Neo4j writes for entities mentioned multiple times.
#[derive(Debug, Clone)]
pub struct SessionDiscussedCache {
    /// Set of (entity_type, entity_id) already processed
    seen: Arc<Mutex<HashSet<(String, String)>>>,
}

impl SessionDiscussedCache {
    pub fn new() -> Self {
        Self {
            seen: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Check if an entity was already processed, and mark it if not.
    /// Returns true if the entity is NEW (not yet seen).
    async fn check_and_mark(&self, entity_type: &str, entity_id: &str) -> bool {
        let mut seen = self.seen.lock().await;
        seen.insert((entity_type.to_string(), entity_id.to_string()))
    }

    /// Get the number of unique entities tracked in this session.
    pub async fn len(&self) -> usize {
        self.seen.lock().await.len()
    }

    /// Check if the cache is empty.
    pub async fn is_empty(&self) -> bool {
        self.seen.lock().await.is_empty()
    }
}

impl Default for SessionDiscussedCache {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// ReasoningTree Path Tracker
// ============================================================================

/// A single tracked reasoning path: (tree_id, node_entity_ids).
type TrackedPath = (Uuid, Vec<Uuid>);

/// Tracks reasoning tree paths followed during a session for auto-reinforcement.
///
/// When the agent follows a ReasoningTree path and the action succeeds,
/// the tracker automatically reinforces the underlying neural connections
/// (boost energy + synapse reinforcement).
#[derive(Debug, Clone)]
pub struct ReasoningPathTracker {
    /// Accumulated paths: Vec<(tree_id, Vec<node_entity_ids>)>
    paths: Arc<Mutex<Vec<TrackedPath>>>,
}

impl ReasoningPathTracker {
    pub fn new() -> Self {
        Self {
            paths: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Record a reasoning tree path that was followed.
    ///
    /// `node_ids` are the entity IDs (note/decision UUIDs) of the
    /// ReasoningTree nodes traversed during the action.
    pub async fn record_path(&self, tree_id: Uuid, node_ids: Vec<Uuid>) {
        if node_ids.is_empty() {
            return;
        }
        let mut paths = self.paths.lock().await;
        paths.push((tree_id, node_ids));
    }

    /// Get the number of tracked paths in this session.
    pub async fn len(&self) -> usize {
        self.paths.lock().await.len()
    }

    /// Check if there are no tracked paths.
    pub async fn is_empty(&self) -> bool {
        self.paths.lock().await.is_empty()
    }

    /// Consume all tracked paths and return them.
    async fn take_all(&self) -> Vec<TrackedPath> {
        let mut paths = self.paths.lock().await;
        std::mem::take(&mut *paths)
    }
}

impl Default for ReasoningPathTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Recursively collect all entity IDs from a ReasoningNode tree that are valid UUIDs.
///
/// Traverses the tree (roots -> children) and parses each `entity_id` with
/// `Uuid::parse_str`. Non-UUID strings (e.g., file paths) are silently filtered out.
/// Results are deduplicated and come in TREE order (each root, then its
/// children, depth first): the reinforcement keeps the first
/// `MAX_COACTIVATION_SET` of them, and that cut must not depend on the order of
/// a hash set.
pub fn collect_node_ids(roots: &[crate::reasoning::models::ReasoningNode]) -> Vec<Uuid> {
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();

    fn walk(
        node: &crate::reasoning::models::ReasoningNode,
        seen: &mut HashSet<Uuid>,
        ordered: &mut Vec<Uuid>,
    ) {
        if let Ok(id) = Uuid::parse_str(&node.entity_id) {
            if seen.insert(id) {
                ordered.push(id);
            }
        }
        for child in &node.children {
            walk(child, seen, ordered);
        }
    }

    for root in roots {
        walk(root, &mut seen, &mut ordered);
    }

    ordered
}

/// Reinforce all tracked reasoning paths after successful actions.
///
/// For each tracked path:
/// - Boost energy of each traversed node (energy_boost = 0.15)
/// - Reinforce synapses between adjacent nodes (synapse_boost = 0.05)
///
/// This is the Hebbian learning rule: "neurons that fire together wire together."
///
/// Only the notes of `project_id` (the session's project) are touched: a
/// tracked id that is a note of another project, a global note, a decision or
/// an unknown id is dropped. Without a project, nothing is reinforced (the
/// tracker is still drained).
pub async fn reinforce_tracked_paths(
    graph: Arc<dyn GraphStore>,
    tracker: &ReasoningPathTracker,
    project_id: Option<Uuid>,
) -> usize {
    let paths = tracker.take_all().await;
    let Some(project_id) = project_id else {
        return 0;
    };
    if paths.is_empty() {
        return 0;
    }

    let energy_boost = 0.15;
    let synapse_boost = 0.05;
    let mut total_reinforced = 0usize;

    for (_tree_id, tracked) in &paths {
        let node_ids =
            &crate::notes::coactivation::note_ids_of_project(graph.as_ref(), tracked, project_id)
                .await;
        // Boost energy for each node
        for node_id in node_ids {
            if let Err(e) = graph.boost_energy(*node_id, energy_boost).await {
                debug!(
                    "[feedback] Failed to boost energy for node {}: {}",
                    node_id, e
                );
            }
        }

        // Reinforce synapses between the nodes of the path, cut like every
        // other co-activation: a tree is up to `max_nodes` notes, and n notes
        // are n × (n − 1) edges. The first ones in tree order are kept (see
        // `collect_node_ids`); the energy boost above reaches them all.
        let wired = crate::notes::coactivation::coactivation_ids(node_ids);
        if wired.len() >= 2 {
            match graph.reinforce_synapses(&wired, synapse_boost).await {
                Ok(count) => {
                    total_reinforced += count;
                    debug!(
                        "[feedback] Reinforced {} synapses for path ({} nodes, {} wired)",
                        count,
                        node_ids.len(),
                        wired.len()
                    );
                }
                Err(e) => {
                    debug!("[feedback] Failed to reinforce synapses: {}", e);
                }
            }
        }
    }

    debug!(
        "[feedback] Reinforced {} paths, {} total synapse boosts",
        paths.len(),
        total_reinforced
    );
    total_reinforced
}

// ============================================================================
// Observation Detection (post-response)
// ============================================================================

/// Detect observations in an LLM response and return any suggestion.
///
/// Returns at most ONE `DetectedObservation` per response.
/// Only returns suggestions with confidence > 0.8.
pub fn detect_response_observations(response_text: &str) -> Option<DetectedObservation> {
    detect_observations(response_text)
}

// ============================================================================
// Auto add_discussed
// ============================================================================

/// Process an LLM response: extract entities and mark them as DISCUSSED.
///
/// This function is designed to be called via `tokio::spawn` so it adds
/// zero latency to the user's response. It:
/// 1. Extracts entities from the response text (regex, ~1ms)
/// 2. Validates them against Neo4j (graph lookups, ~30ms)
/// 3. Filters out already-discussed entities (session cache)
/// 4. Calls add_discussed for new entities (batch Neo4j write, ~10ms)
pub async fn process_response_entities(
    graph: Arc<dyn GraphStore>,
    session_id: Uuid,
    project_id: Option<Uuid>,
    response_text: &str,
    cache: &SessionDiscussedCache,
) -> usize {
    // Step 1: Extract entities from response text
    let extracted = extract_entities(response_text);
    if extracted.is_empty() {
        return 0;
    }

    debug!(
        "[feedback] Extracted {} raw entities from response",
        extracted.len()
    );

    // Step 2: Validate against Neo4j graph
    let validated = validate_entities(extracted, graph.as_ref(), project_id).await;
    if validated.is_empty() {
        debug!("[feedback] No validated entities after graph check");
        return 0;
    }

    // Step 3: Filter out already-discussed entities (session dedup)
    let mut new_entities: Vec<(String, String)> = Vec::new();
    for entity in &validated {
        let entity_type = entity.node_label.clone();
        let entity_id = resolve_entity_id(entity);

        if cache.check_and_mark(&entity_type, &entity_id).await {
            new_entities.push((entity_type, entity_id));
        }
    }

    if new_entities.is_empty() {
        debug!("[feedback] All entities already discussed in this session");
        return 0;
    }

    // Step 4: Batch add_discussed
    let entity_refs: Vec<(String, String)> = new_entities.clone();
    let count = entity_refs.len();

    match graph.add_discussed(session_id, &entity_refs).await {
        Ok(added) => {
            debug!(
                "[feedback] Added {} DISCUSSED relations ({} entities submitted)",
                added, count
            );
            added
        }
        Err(e) => {
            warn!(
                "[feedback] Failed to add DISCUSSED relations: {} — non-blocking",
                e
            );
            0
        }
    }
}

/// Resolve the entity identifier for add_discussed.
///
/// For files, use the file_path. For symbols, use the identifier.
fn resolve_entity_id(entity: &ValidatedEntity) -> String {
    match entity.file_path.as_deref() {
        Some(path) if entity.node_label == "File" => path.to_string(),
        _ => entity.identifier.clone(),
    }
}

// ============================================================================
// RFC Auto-Creation (conversation intelligence)
// ============================================================================

/// Similarity threshold for observation deduplication.
/// If an existing note scores above this, skip creation.
const OBSERVATION_DEDUP_SIMILARITY_THRESHOLD: f64 = 0.85;

/// Maximum number of auto-observed notes per message cycle.
const MAX_AUTO_OBSERVED_PER_CYCLE: usize = 3;

/// Minimum confidence for non-RFC observations to be auto-created.
const NON_RFC_CONFIDENCE_THRESHOLD: f64 = 0.80;

// ============================================================================
// ObservationCategory → NoteType mapping
// ============================================================================

/// Map an observation's category to what a HEURISTIC is allowed to write.
///
/// Returns `(NoteType, NoteImportance, energy, category tag)`.
///
/// Every category lands on `Observation`/`Low`, and that is the whole point: the
/// detector has matched a regex, it has established nothing. Writing
/// `gotcha`/`guideline`/`pattern`/`rfc` made a fragment of prose inherit a claim
/// the detector cannot support — and, through `Note::base_decay_days`, a 180- or
/// 365-day lifetime instead of the 90 days an observation gets. An RFC written
/// this way also skipped the draft → proposed → accepted FSM, because no
/// protocol run ever accompanies it: it is a *candidate*, tagged as such.
fn map_observation(category: &str) -> Option<(NoteType, NoteImportance, f64, &'static str)> {
    let tag = match category {
        "gotcha" => "gotcha-candidate",
        "guideline" => "convention-candidate",
        "pattern" => "pattern-candidate",
        "rfc" => "rfc-candidate",
        _ => return None,
    };
    Some((NoteType::Observation, NoteImportance::Low, 0.2, tag))
}

/// The first `max` characters of `content`, cut at a character boundary.
///
/// The byte slice `&content[..100]` used to panic on any accented text whose
/// 100th byte fell inside a multi-byte character — and the detector's content
/// is French prose, so this was a live panic, not a theoretical one.
fn truncate_chars(content: &str, max: usize) -> String {
    if content.chars().count() <= max {
        return content.to_string();
    }
    let end = content
        .char_indices()
        .nth(max)
        .map(|(i, _)| i)
        .unwrap_or(content.len());
    content[..end].to_string()
}

// ============================================================================
// Deduplication (reusable across all observation types)
// ============================================================================

/// Check whether a similar note already exists in the search index.
///
/// Returns `true` if a duplicate was found (creation should be skipped).
///
/// The probe is the whole extracted excerpt (up to 200 characters), not the
/// third line of it: `lines().nth(2)` fell back to the full content on the
/// one-line contents the detector usually produces, so the probe silently
/// changed shape depending on the input.
async fn deduplicate_observation(
    search: &Arc<dyn SearchStore>,
    content: &str,
    note_type_filter: &str,
) -> bool {
    let probe = truncate_chars(content, 200);
    let search_query = probe.as_str();

    match search
        .search_notes_with_scores(search_query, 3, None, Some(note_type_filter), None, None)
        .await
    {
        Ok(hits) => {
            if let Some(hit) = hits.first() {
                if hit.score > OBSERVATION_DEDUP_SIMILARITY_THRESHOLD {
                    debug!(
                        "[feedback] Observation dedup: found similar note '{}' (score: {:.3}), skipping creation",
                        hit.document.id, hit.score
                    );
                    return true;
                }
            }
            false
        }
        Err(e) => {
            warn!(
                "[feedback] Observation dedup search failed: {} — proceeding with creation",
                e
            );
            false
        }
    }
}

// ============================================================================
// Non-RFC Observation Auto-Creation
// ============================================================================

/// Process a single non-RFC observation: deduplicate, create note, link entities, emit event.
///
/// Returns `true` if a new note was created.
async fn create_observation_note(
    observation: &DetectedObservation,
    graph: &Arc<dyn GraphStore>,
    search: &Arc<dyn SearchStore>,
    project_id: Option<Uuid>,
    session_id: Option<Uuid>,
    event_emitter: Option<&Arc<dyn EventEmitter>>,
) -> bool {
    let Some((note_type, importance, energy, category_tag)) =
        map_observation(&observation.note_type)
    else {
        debug!(
            "[feedback] Unknown observation type '{}', skipping",
            observation.note_type
        );
        return false;
    };

    // Deduplication check
    let note_type_str = note_type.to_string();
    if deduplicate_observation(search, &observation.suggested_content, &note_type_str).await {
        return false;
    }

    // Create the note — FULLY AUTOMATIC, and says so: a heuristic author, an
    // observation, low importance, and no human signature anywhere.
    let author = "system/observation-detector";
    let mut note = Note::new(
        project_id,
        note_type,
        observation.suggested_content.clone(),
        author.to_string(),
    )
    .with_author(NoteAuthorKind::System, author);
    note.importance = importance;
    note.energy = energy;
    note.memory_horizon = MemoryHorizon::Ephemeral;
    note.confidence = Some(observation.confidence);
    note.tags = vec!["auto-observed".to_string(), category_tag.to_string()];

    match graph.create_note(&note).await {
        Ok(()) => {
            debug!(
                "[feedback] Created {} note {} from observation (energy: {}, horizon: ephemeral)",
                observation.note_type, note.id, energy
            );

            // Entity linking: link note to entities discussed in this session
            if let Some(sid) = session_id {
                link_note_to_session_entities(graph, &note, sid, project_id).await;
            }

            // Emit informational WS notification (NOT approval)
            if let Some(emitter) = event_emitter {
                let content_preview = if observation.suggested_content.chars().count() > 100 {
                    format!("{}...", truncate_chars(&observation.suggested_content, 100))
                } else {
                    observation.suggested_content.clone()
                };
                emitter.emit_created(
                    crate::events::EntityType::Note,
                    &note.id.to_string(),
                    serde_json::json!({
                        "event_type": "observation_captured",
                        "note_type": observation.note_type,
                        "category": category_tag,
                        "importance": format!("{}", importance),
                        "content_preview": content_preview,
                        "source": "system/observation-detector",
                        "memory_horizon": "ephemeral",
                        "energy": energy,
                    }),
                    project_id.map(|pid| pid.to_string()),
                );
                debug!(
                    "[feedback] Emitted observation_captured WS event for note {}",
                    note.id
                );
            }

            true
        }
        Err(e) => {
            warn!(
                "[feedback] Failed to create {} note: {} — non-blocking",
                observation.note_type, e
            );
            false
        }
    }
}

/// Link a note to all entities discussed in the current session.
async fn link_note_to_session_entities(
    graph: &Arc<dyn GraphStore>,
    note: &Note,
    session_id: Uuid,
    project_id: Option<Uuid>,
) {
    match graph.get_session_entities(session_id, project_id).await {
        Ok(entities) => {
            for entity in &entities {
                if let Ok(etype) = entity
                    .entity_type
                    .parse::<crate::notes::models::EntityType>()
                {
                    if let Err(e) = graph
                        .link_note_to_entity(note.id, &etype, &entity.entity_id, None, None)
                        .await
                    {
                        debug!(
                            "[feedback] Failed to link note to {}/{}: {}",
                            entity.entity_type, entity.entity_id, e
                        );
                    }
                }
            }
            if !entities.is_empty() {
                debug!(
                    "[feedback] Linked note {} to {} discussed entities",
                    note.id,
                    entities.len()
                );
            }
        }
        Err(e) => {
            debug!(
                "[feedback] Failed to get session entities for linking: {}",
                e
            );
        }
    }
}

/// Process an observation through the RFC accumulator.
///
/// When the accumulator threshold is reached (2+ consecutive RFC observations):
/// 1. Builds RFC content from accumulated context
/// 2. Checks for duplicate RFC notes via search (similarity > 0.85 → skip)
/// 3. Creates the RFC note in the graph store
///
/// Returns `true` if a new RFC note was created.
pub async fn process_rfc_observation(
    observation: Option<&DetectedObservation>,
    accumulator: &Arc<Mutex<RfcAccumulator>>,
    graph: &Arc<dyn GraphStore>,
    search: &Arc<dyn SearchStore>,
    project_id: Option<Uuid>,
    session_id: Option<Uuid>,
    event_emitter: Option<&Arc<dyn EventEmitter>>,
) -> bool {
    let rfc_content = {
        let mut acc = accumulator.lock().await;
        acc.feed(observation)
    };

    let Some(content) = rfc_content else {
        return false;
    };

    debug!("[feedback] RFC accumulator triggered, checking for duplicates");

    // Deduplication via shared helper. The probe is `rfc-candidate`, not `rfc`:
    // the detector no longer writes RFC notes at all (see `map_observation`).
    if deduplicate_observation(search, &content, "observation").await {
        // Reset accumulator after dedup skip to avoid re-triggering
        let mut acc = accumulator.lock().await;
        acc.reset();
        return false;
    }

    // Create the candidate note — an RFC in name only. A real RFC enters through
    // its protocol FSM (draft → proposed → accepted); this one carries the
    // excerpt and the tag, and nothing else claims to be an architectural
    // decision.
    let author = "system/rfc-detector";
    let mut note = Note::new(
        project_id,
        NoteType::Observation,
        content,
        author.to_string(),
    )
    .with_author(NoteAuthorKind::System, author);
    note.importance = NoteImportance::Low;
    note.energy = 0.2;
    note.memory_horizon = MemoryHorizon::Ephemeral;
    note.tags = vec!["auto-observed".to_string(), "rfc-candidate".to_string()];

    match graph.create_note(&note).await {
        Ok(()) => {
            debug!(
                "[feedback] Created RFC note {} from accumulated observations",
                note.id
            );

            // Entity linking via shared helper
            if let Some(sid) = session_id {
                link_note_to_session_entities(graph, &note, sid, project_id).await;
            }

            // Emit WS event: observation_captured
            if let Some(emitter) = event_emitter {
                let content_preview = if note.content.len() > 100 {
                    format!(
                        "{}...",
                        &note.content[..crate::utils::floor_char_boundary(&note.content, 100)]
                    )
                } else {
                    note.content.clone()
                };
                emitter.emit_created(
                    crate::events::EntityType::Note,
                    &note.id.to_string(),
                    serde_json::json!({
                        "event_type": "observation_captured",
                        "note_type": "rfc",
                        "category": "rfc",
                        "importance": "high",
                        "content_preview": content_preview,
                        "source": "system/rfc-detector",
                        "memory_horizon": "ephemeral",
                        "energy": 0.5,
                    }),
                    project_id.map(|pid| pid.to_string()),
                );
                debug!(
                    "[feedback] Emitted observation_captured WS event for RFC note {}",
                    note.id
                );
            }

            // Reset accumulator after successful creation
            let mut acc = accumulator.lock().await;
            acc.reset();
            true
        }
        Err(e) => {
            warn!("[feedback] Failed to create RFC note: {} — non-blocking", e);
            false
        }
    }
}

/// Convenience function to spawn async feedback processing.
///
/// Call this after each LLM response. It spawns a background task
/// that processes entities without blocking the response stream.
pub fn spawn_feedback(
    graph: Arc<dyn GraphStore>,
    session_id: Uuid,
    project_id: Option<Uuid>,
    response_text: String,
    cache: SessionDiscussedCache,
) {
    tokio::spawn(async move {
        let start = tokio::time::Instant::now();
        let count = process_response_entities(
            graph.clone(),
            session_id,
            project_id,
            &response_text,
            &cache,
        )
        .await;
        // The entities the answer CITES (`#kind:uuid`) feed the session's
        // DISCUSSED set too, without the agent calling `add_discussed`: the
        // agent→user direction of references, behind the same switch.
        if crate::refs::flag::from_env() {
            process_cited_refs(graph, session_id, &response_text, &cache).await;
        }
        let elapsed = start.elapsed().as_millis();
        if count > 0 {
            debug!(
                "[feedback] Async feedback completed: {} entities in {}ms",
                count, elapsed
            );
        }
    });
}

/// Spawn async observation processing for ALL categories.
///
/// Detects observations in the response text and:
/// - **RFC**: Feeds to the `RfcAccumulator` (threshold of 2 consecutive observations)
/// - **Non-RFC** (BugResolution, Convention, Gotcha, Pattern): Auto-creates notes
///   immediately with `memory_horizon: ephemeral`, `energy: 0.3`, and `status: active`.
///
/// Rate-limited to max 3 auto-observed notes per message cycle.
/// Includes deduplication: skips creation if a similar note already exists.
pub fn spawn_observation_processing(
    graph: Arc<dyn GraphStore>,
    search: Arc<dyn SearchStore>,
    project_id: Option<Uuid>,
    response_text: String,
    rfc_accumulator: Arc<Mutex<RfcAccumulator>>,
    session_id: Option<Uuid>,
    event_emitter: Option<Arc<dyn EventEmitter>>,
) {
    tokio::spawn(async move {
        let observation = detect_response_observations(&response_text);

        // Track how many notes we create this cycle (rate-limiting)
        let mut notes_created: usize = 0;

        if let Some(ref obs) = observation {
            if obs.note_type == "rfc" {
                // RFC path: use accumulator (threshold = 2 consecutive)
                let rfc_created = process_rfc_observation(
                    Some(obs),
                    &rfc_accumulator,
                    &graph,
                    &search,
                    project_id,
                    session_id,
                    event_emitter.as_ref(),
                )
                .await;
                if rfc_created {
                    notes_created += 1;
                    debug!("[feedback] RFC note auto-created from conversation intelligence");
                }
            } else if obs.confidence >= NON_RFC_CONFIDENCE_THRESHOLD {
                // Non-RFC path: auto-create immediately (no accumulator needed)
                if notes_created < MAX_AUTO_OBSERVED_PER_CYCLE {
                    let created = create_observation_note(
                        obs,
                        &graph,
                        &search,
                        project_id,
                        session_id,
                        event_emitter.as_ref(),
                    )
                    .await;
                    if created {
                        notes_created += 1;
                        debug!(
                            "[feedback] {} note auto-created from observation ({}/{})",
                            obs.note_type, notes_created, MAX_AUTO_OBSERVED_PER_CYCLE
                        );
                    }
                } else {
                    warn!(
                        "[feedback] Rate limit reached ({}/{}), skipping {} observation",
                        notes_created, MAX_AUTO_OBSERVED_PER_CYCLE, obs.note_type
                    );
                }

                // Reset RFC accumulator on non-RFC observation (preserve existing behavior)
                let mut acc = rfc_accumulator.lock().await;
                acc.feed(Some(obs));
            }
        } else {
            // No observation detected — reset RFC accumulator
            process_rfc_observation(
                None,
                &rfc_accumulator,
                &graph,
                &search,
                project_id,
                session_id,
                event_emitter.as_ref(),
            )
            .await;
        }

        if notes_created > 0 {
            debug!(
                "[feedback] Observation processing complete: {} notes created",
                notes_created
            );
        }
    });
}

// ============================================================================
// Tests
// ============================================================================

// ============================================================================
// Auto add_discussed — the entities an answer CITES (`#kind:uuid`)
// ============================================================================

/// The node label a cited kind is stored under, as `add_discussed` groups it.
/// `None` for a kind whose node the DISCUSSED set does not hold (a commit, a
/// file, a workspace...) — nothing to link, and nothing invented.
fn cited_label(kind: crate::refs::RefKind) -> Option<&'static str> {
    use crate::refs::RefKind;
    match kind {
        RefKind::Plan => Some("Plan"),
        RefKind::Task => Some("Task"),
        RefKind::Note | RefKind::Rfc => Some("Note"),
        RefKind::Decision => Some("Decision"),
        _ => None,
    }
}

/// Record the entities an answer CITES (`#kind:uuid`) as DISCUSSED in the
/// session, so a citation feeds the knowledge graph without the agent calling
/// `add_discussed` itself.
///
/// A citation is validated exactly as the interface would draw it: the tokens
/// are read by [`crate::refs::cite::cited_refs`] (one reader, and a token in
/// code is not a citation) and each is resolved through
/// [`AccessPolicy::resolve_checked`](crate::refs::access::AccessPolicy::resolve_checked)
/// — the same door a reference of the user goes through. Only what the session
/// may actually read is recorded: a forged token, an id that names nothing or
/// an entity of another project never reaches the graph. Each cited kind is
/// mapped to its node label and deduplicated through the session cache.
pub async fn process_cited_refs(
    graph: Arc<dyn GraphStore>,
    session_id: Uuid,
    response_text: &str,
    cache: &SessionDiscussedCache,
) -> usize {
    // Nothing to validate, and no reason to read the store, without a token.
    if crate::refs::cite::cited_refs(response_text).is_empty() {
        return 0;
    }
    let source = crate::refs::resolvers::GraphRefSource::new(graph.clone());
    let principal =
        crate::refs::turn::session_principal(graph.as_ref(), &session_id.to_string()).await;
    let guarded = crate::refs::cite::guard_cites(
        &source,
        &crate::refs::access::AccessPolicy::open_instance(),
        &principal,
        response_text,
    )
    .await;

    let mut pairs: Vec<(String, String)> = Vec::new();
    for r in guarded
        .iter()
        .filter(|r| r.status == crate::refs::wire::RefStatus::Ok)
    {
        let Some(label) = cited_label(r.kind) else {
            continue;
        };
        if cache.check_and_mark(label, r.id.as_str()).await {
            pairs.push((label.to_string(), r.id.as_str().to_string()));
        }
    }
    if pairs.is_empty() {
        return 0;
    }
    match graph.add_discussed(session_id, &pairs).await {
        Ok(added) => {
            debug!("[feedback] Cited {} entities recorded as DISCUSSED", added);
            added
        }
        Err(e) => {
            warn!(
                "[feedback] Failed to record cited entities: {} — non-blocking",
                e
            );
            0
        }
    }
}
/// The `cites_resolved` event of one answer, or `None` when it cites nothing.
///
/// The citations of the ANSWER, read with the one reader
/// ([`crate::refs::cite::cited_refs`]: a token in code is not a citation) and
/// each handed to the one door
/// ([`crate::refs::cite::guard_cites`] over
/// [`AccessPolicy::resolve_checked`](crate::refs::access::AccessPolicy::resolve_checked)),
/// so what the interface is told is exactly what the guard decided: an id that
/// names nothing, an entity of another project or an unreadable one comes back
/// `not_found` and carries no label. The caller announces the result; the
/// client draws a chip for an `ok` entry and plain text for anything else —
/// never a link to an entity nobody resolved.
///
/// `None` when the answer cites nothing: an empty event would key nothing.
///
/// A second read of the same citations, next to [`process_cited_refs`]: that one
/// records the DISCUSSED set from a background task that only runs with a memory
/// manager, while this event has to reach the thread whatever the session holds.
/// Both use the same reader and the same door, so the two cannot disagree.
pub async fn cited_refs_event(
    graph: &Arc<dyn GraphStore>,
    session_id: &str,
    answer: &str,
) -> Option<crate::chat::types::ChatEvent> {
    if crate::refs::cite::cited_refs(answer).is_empty() {
        return None;
    }
    let source = crate::refs::resolvers::GraphRefSource::new(graph.clone());
    let principal = crate::refs::turn::session_principal(graph.as_ref(), session_id).await;
    let refs = crate::refs::cite::guard_cites(
        &source,
        &crate::refs::access::AccessPolicy::open_instance(),
        &principal,
        answer,
    )
    .await;
    (!refs.is_empty()).then_some(crate::chat::types::ChatEvent::CitesResolved { refs })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    // ── What a heuristic is allowed to write ─────────────────────────────

    #[test]
    fn every_detected_category_becomes_an_observation() {
        for category in ["gotcha", "guideline", "pattern", "rfc"] {
            let (note_type, importance, energy, tag) =
                map_observation(category).expect("a known category");
            assert_eq!(note_type, NoteType::Observation);
            assert_eq!(importance, NoteImportance::Low);
            assert!(energy <= 0.2, "a heuristic starts cool");
            assert!(
                tag.ends_with("-candidate"),
                "{tag} is a claim, not a note type"
            );
        }
        assert!(map_observation("assertion").is_none(), "unknown is refused");
    }

    #[test]
    fn truncate_chars_cuts_on_a_character_boundary() {
        // 100 bytes falls inside the second 'é' of this accented text: the old
        // `&content[..100]` panicked here.
        let accented = "é".repeat(150);
        let cut = truncate_chars(&accented, 100);
        assert_eq!(cut.chars().count(), 100);
        assert_eq!(truncate_chars("court", 100), "court");
    }

    #[tokio::test]
    async fn a_detected_observation_is_persisted_as_an_unconfirmed_observation() {
        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());

        let obs = DetectedObservation {
            note_type: "gotcha".to_string(),
            confidence: 0.91,
            trigger_pattern: "root cause was".to_string(),
            context_excerpt: "the root cause was a missing bound. Adding it fixed the build."
                .to_string(),
            suggested_content:
                "**Gotcha**: the root cause was a missing bound. Adding it fixed the build."
                    .to_string(),
            importance: "critical".to_string(),
        };

        let created = create_observation_note(&obs, &graph, &search, None, None, None).await;
        assert!(created, "a well-formed observation is persisted");

        let notes = graph
            .list_notes(None, None, &Default::default())
            .await
            .unwrap()
            .0;
        let note = notes.first().expect("one note");
        assert_eq!(note.note_type, NoteType::Observation);
        assert_eq!(note.importance, NoteImportance::Low);
        assert_eq!(note.author_kind, NoteAuthorKind::System);
        assert_eq!(note.confidence, Some(0.91));
        assert!(note.tags.contains(&"auto-observed".to_string()));
        assert!(
            !note.is_human_confirmed(),
            "nobody answered for this note, and the graph says so"
        );
        assert_eq!(
            note.last_confirmed_by, None,
            "the detector does not sign its own note"
        );
    }

    #[tokio::test]
    async fn the_same_observation_twice_creates_one_note() {
        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search_store = Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let search: Arc<dyn SearchStore> = search_store.clone();
        let obs = DetectedObservation {
            note_type: "gotcha".to_string(),
            confidence: 0.9,
            trigger_pattern: "piège".to_string(),
            context_excerpt: "attention à ce piège. il coûte cher.".to_string(),
            suggested_content: "attention à ce piège. il coûte cher.".to_string(),
            importance: "high".to_string(),
        };

        // The dedup probe must not panic on accented text, and must not depend on
        // how many lines the content happens to have.
        assert!(truncate_chars(&obs.suggested_content, 200).chars().count() > 0);
        assert!(create_observation_note(&obs, &graph, &search, None, None, None).await);

        // The note is indexed by the note manager, not by the detector: index it
        // here, the way production does, then the same text must not be captured
        // twice.
        search_store
            .index_note(&crate::meilisearch::indexes::NoteDocument {
                id: Uuid::new_v4().to_string(),
                project_id: String::new(),
                project_slug: String::new(),
                note_type: "observation".to_string(),
                status: "active".to_string(),
                importance: "low".to_string(),
                scope_type: "project".to_string(),
                scope_path: String::new(),
                content: obs.suggested_content.clone(),
                tags: vec!["auto-observed".to_string()],
                anchor_entities: vec![],
                created_at: chrono::Utc::now().timestamp(),
                created_by: "system/observation-detector".to_string(),
                staleness_score: 0.0,
                author_kind: "system".to_string(),
                human_confirmed: false,
                memory_horizon: "ephemeral".to_string(),
            })
            .await
            .unwrap();

        assert!(
            !create_observation_note(&obs, &graph, &search, None, None, None).await,
            "the same observation, already in the index, is a duplicate"
        );
    }

    #[tokio::test]
    async fn test_session_cache_dedup() {
        let cache = SessionDiscussedCache::new();

        // First time → new
        assert!(cache.check_and_mark("File", "src/main.rs").await);
        // Second time → already seen
        assert!(!cache.check_and_mark("File", "src/main.rs").await);
        // Different entity → new
        assert!(cache.check_and_mark("Function", "build_prompt").await);

        assert_eq!(cache.len().await, 2);
    }

    #[tokio::test]
    async fn test_process_empty_response() {
        let cache = SessionDiscussedCache::new();
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let session_id = Uuid::new_v4();

        let count = process_response_entities(mock, session_id, None, "", &cache).await;
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn test_process_no_code_entities() {
        let cache = SessionDiscussedCache::new();
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let session_id = Uuid::new_v4();

        let count = process_response_entities(
            mock,
            session_id,
            None,
            "Bonjour, voici ma réponse sans code.",
            &cache,
        )
        .await;
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn test_process_with_entities_mock() {
        let cache = SessionDiscussedCache::new();
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let session_id = Uuid::new_v4();

        // Response mentioning entities — they won't validate against mock
        // (mock has no files), so count should be 0
        let count = process_response_entities(
            mock,
            session_id,
            None,
            "J'ai modifié `src/chat/manager.rs` et la fonction `build_prompt`",
            &cache,
        )
        .await;
        // Mock has no graph data, so validation filters everything out
        assert_eq!(count, 0);
    }

    // ========================================================================
    // E2E Scenario Tests (TP4.5)
    // ========================================================================

    /// E2E #3: ReasoningTree path tracked → reinforcement triggers
    #[tokio::test]
    async fn test_e2e_reasoning_path_reinforcement() {
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let tracker = ReasoningPathTracker::new();

        // Create notes in mock for reinforcement targets
        use crate::notes::models::{Note, NoteImportance, NoteType};
        let note1_id = Uuid::new_v4();
        let note2_id = Uuid::new_v4();
        let note3_id = Uuid::new_v4();
        let pid = Uuid::new_v4();
        {
            let mut n1 = Note::new(
                Some(pid),
                NoteType::Guideline,
                "Test note 1".into(),
                "test".into(),
            );
            n1.id = note1_id;
            n1.importance = NoteImportance::High;
            n1.energy = 0.5;
            mock.create_note(&n1).await.unwrap();

            let mut n2 = Note::new(
                Some(pid),
                NoteType::Gotcha,
                "Test note 2".into(),
                "test".into(),
            );
            n2.id = note2_id;
            n2.importance = NoteImportance::High;
            n2.energy = 0.3;
            mock.create_note(&n2).await.unwrap();

            let mut n3 = Note::new(
                Some(pid),
                NoteType::Pattern,
                "Test note 3".into(),
                "test".into(),
            );
            n3.id = note3_id;
            n3.importance = NoteImportance::Medium;
            n3.energy = 0.2;
            mock.create_note(&n3).await.unwrap();
        }

        let tree_id = Uuid::new_v4();
        // Record a path with 3 nodes
        tracker
            .record_path(tree_id, vec![note1_id, note2_id, note3_id])
            .await;
        assert_eq!(tracker.len().await, 1);

        // Reinforce
        let reinforced = reinforce_tracked_paths(mock.clone(), &tracker, Some(pid)).await;
        // Mock reinforces synapses between 3 notes → creates up to 3 pairs
        assert!(reinforced > 0);

        // Verify energy was boosted
        let notes = mock.notes.read().await;
        let n1 = notes.get(&note1_id).unwrap();
        assert!(n1.energy > 0.5, "Energy should be boosted from 0.5");
        let n2 = notes.get(&note2_id).unwrap();
        assert!(n2.energy > 0.3, "Energy should be boosted from 0.3");

        // Tracker should be empty after reinforcement (consumed)
        assert_eq!(tracker.len().await, 0);
    }

    /// E2E #4: Response containing observation → suggestion detected
    #[test]
    fn test_e2e_observation_detection_suggestion() {
        let text = "After debugging, the root cause was that the pre-push hook runs both cargo fmt AND clippy. Be careful with this — you need to run both checks locally before pushing.";
        let obs = detect_response_observations(text);
        assert!(obs.is_some(), "Should detect an observation");
        let obs = obs.unwrap();
        assert!(obs.confidence >= 0.80, "Confidence should be >= 0.80");
        assert!(
            obs.note_type == "gotcha",
            "Should suggest a gotcha note, got: {}",
            obs.note_type
        );
    }

    /// E2E #7: Feedback is async — spawn_feedback doesn't block
    #[tokio::test]
    async fn test_e2e_feedback_async_nonblocking() {
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let session_id = Uuid::new_v4();
        let cache = SessionDiscussedCache::new();

        let start = tokio::time::Instant::now();

        // spawn_feedback should return immediately (non-blocking)
        spawn_feedback(
            mock,
            session_id,
            None,
            "I modified `src/chat/manager.rs` and the function `build_prompt`. The root cause was a Sized bound issue.".to_string(),
            cache,
        );

        let elapsed = start.elapsed();
        // spawn_feedback should complete in < 1ms (it just spawns a task)
        assert!(
            elapsed.as_millis() < 10,
            "spawn_feedback should be non-blocking, took {}ms",
            elapsed.as_millis()
        );
    }

    // ========================================================================
    // Original tests
    // ========================================================================

    #[test]
    fn test_resolve_entity_id_file() {
        let entity = ValidatedEntity {
            entity_type: crate::chat::entity_extractor::EntityType::File,
            identifier: "src/main.rs".to_string(),
            source: crate::chat::entity_extractor::ExtractionSource::FilePath,
            node_label: "File".to_string(),
            file_path: Some("src/main.rs".to_string()),
        };
        assert_eq!(resolve_entity_id(&entity), "src/main.rs");
    }

    #[test]
    fn test_resolve_entity_id_function() {
        let entity = ValidatedEntity {
            entity_type: crate::chat::entity_extractor::EntityType::Function,
            identifier: "build_prompt".to_string(),
            source: crate::chat::entity_extractor::ExtractionSource::Backtick,
            node_label: "Function".to_string(),
            file_path: Some("src/chat/prompt.rs".to_string()),
        };
        assert_eq!(resolve_entity_id(&entity), "build_prompt");
    }

    // ========================================================================
    // RFC Auto-Creation Tests (T2.2)
    // ========================================================================

    /// Helper to create an RFC observation
    fn make_rfc_observation(context: &str) -> DetectedObservation {
        DetectedObservation {
            note_type: "rfc".to_string(),
            confidence: 0.85,
            trigger_pattern: "I propose".to_string(),
            context_excerpt: context.to_string(),
            suggested_content: format!("**RFC Proposal**: {}", context),
            importance: "high".to_string(),
        }
    }

    /// Test: RFC accumulator integration — below threshold, no note created
    #[tokio::test]
    async fn test_rfc_processing_below_threshold() {
        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));

        let obs = make_rfc_observation("I propose we restructure the module");
        let created =
            process_rfc_observation(Some(&obs), &accumulator, &graph, &search, None, None, None)
                .await;

        assert!(!created, "Should not create note on first observation");
        let acc = accumulator.lock().await;
        assert_eq!(acc.consecutive_count, 1);
    }

    /// Test: RFC accumulator integration — threshold reached, note created
    #[tokio::test]
    async fn test_rfc_processing_threshold_creates_note() {
        let mock_graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock_graph.clone();
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));

        let obs1 = make_rfc_observation("I propose we restructure the module");
        let obs2 = make_rfc_observation("We should also consider a plugin architecture");

        // First observation — no creation
        let created1 =
            process_rfc_observation(Some(&obs1), &accumulator, &graph, &search, None, None, None)
                .await;
        assert!(!created1);

        // Second observation — threshold reached, note should be created
        let created2 =
            process_rfc_observation(Some(&obs2), &accumulator, &graph, &search, None, None, None)
                .await;
        assert!(created2, "Should create RFC note when threshold is reached");

        // Verify the note was created in the graph store
        let notes = mock_graph.notes.read().await;
        assert_eq!(notes.len(), 1, "Exactly one candidate note should exist");
        let note = notes.values().next().unwrap();
        assert_eq!(
            note.note_type,
            NoteType::Observation,
            "a detected RFC is a candidate: it has no protocol run, so it cannot be an RFC"
        );
        assert_eq!(note.importance, NoteImportance::Low);
        assert_eq!(note.author_kind, crate::notes::NoteAuthorKind::System);
        assert!(note.tags.contains(&"auto-observed".to_string()));
        assert!(note.tags.contains(&"rfc-candidate".to_string()));
        assert!(note.content.contains("## Problem"));
        assert!(note.content.contains("## Proposed Solution"));

        // Accumulator should be reset after creation
        let acc = accumulator.lock().await;
        assert_eq!(acc.consecutive_count, 0);
    }

    /// Test: Non-RFC observation resets accumulator, no note created
    #[tokio::test]
    async fn test_rfc_processing_reset_on_non_rfc() {
        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));

        let rfc_obs = make_rfc_observation("I propose we restructure the module");
        let non_rfc_obs = DetectedObservation {
            note_type: "gotcha".to_string(),
            confidence: 0.90,
            trigger_pattern: "watch out".to_string(),
            context_excerpt: "Watch out for this trap".to_string(),
            suggested_content: "content".to_string(),
            importance: "critical".to_string(),
        };

        // First: RFC observation
        process_rfc_observation(
            Some(&rfc_obs),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;

        // Second: non-RFC observation — resets accumulator
        process_rfc_observation(
            Some(&non_rfc_obs),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;

        let acc = accumulator.lock().await;
        assert_eq!(acc.consecutive_count, 0, "Non-RFC should reset counter");
        drop(acc);

        // Third: RFC again — starts from 1, not threshold
        let created = process_rfc_observation(
            Some(&rfc_obs),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;
        assert!(!created, "Should not create after reset");
    }

    /// Test: None observation resets accumulator
    #[tokio::test]
    async fn test_rfc_processing_none_resets() {
        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));

        let rfc_obs = make_rfc_observation("I propose something");

        process_rfc_observation(
            Some(&rfc_obs),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;
        process_rfc_observation(None, &accumulator, &graph, &search, None, None, None).await;

        let acc = accumulator.lock().await;
        assert_eq!(acc.consecutive_count, 0);
    }

    /// Test: RFC with project_id creates note with correct project
    #[tokio::test]
    async fn test_rfc_processing_with_project_id() {
        let mock_graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock_graph.clone();
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));
        let project_id = Uuid::new_v4();

        let obs = make_rfc_observation("Architectural discussion content");

        // Feed twice to reach threshold
        process_rfc_observation(
            Some(&obs),
            &accumulator,
            &graph,
            &search,
            Some(project_id),
            None,
            None,
        )
        .await;
        let created = process_rfc_observation(
            Some(&obs),
            &accumulator,
            &graph,
            &search,
            Some(project_id),
            None,
            None,
        )
        .await;
        assert!(created);

        let notes = mock_graph.notes.read().await;
        let note = notes.values().next().unwrap();
        assert_eq!(note.project_id, Some(project_id));
    }

    /// The event quotes the note's first 100 bytes. One of the two shifts puts the 100th
    /// inside an `é`.
    #[tokio::test]
    async fn the_event_of_an_accented_note_is_cut_between_two_characters() {
        for shift in ["", "a"] {
            let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
            let search: Arc<dyn SearchStore> =
                Arc::new(crate::meilisearch::mock::MockSearchStore::new());
            let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));
            let bus = crate::events::EventBus::default();
            let mut events = bus.subscribe();
            let emitter: Arc<dyn EventEmitter> = Arc::new(bus);
            let obs = make_rfc_observation(&format!("{shift}{}", "é".repeat(150)));
            let mut created = false;
            for _ in 0..2 {
                created = process_rfc_observation(
                    Some(&obs),
                    &accumulator,
                    &graph,
                    &search,
                    None,
                    None,
                    Some(&emitter),
                )
                .await;
            }
            assert!(created);
            let payload = events.recv().await.unwrap().payload.to_string();
            assert!(payload.contains("é..."), "{payload}");
        }
    }

    /// E2E: Full pipeline — RFC text detected, accumulated, note created
    #[tokio::test]
    async fn test_e2e_rfc_pipeline_full_flow() {
        let mock_graph = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let graph: Arc<dyn GraphStore> = mock_graph.clone();
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let accumulator = Arc::new(Mutex::new(RfcAccumulator::new()));

        // Two consecutive responses with RFC-qualifying text
        let response1 = "I propose we restructure the protocol module to separate the engine from the hooks. This would make testing much easier.";
        let response2 = "We should also consider a plugin architecture for the hooks. The current monolithic approach creates tight coupling between components.";

        // Process first response
        let obs1 = detect_response_observations(response1);
        assert!(obs1.is_some(), "First response should detect RFC pattern");
        let created1 = process_rfc_observation(
            obs1.as_ref(),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;
        assert!(!created1, "First response should not create note yet");

        // Process second response
        let obs2 = detect_response_observations(response2);
        assert!(obs2.is_some(), "Second response should detect RFC pattern");
        let created2 = process_rfc_observation(
            obs2.as_ref(),
            &accumulator,
            &graph,
            &search,
            None,
            None,
            None,
        )
        .await;
        assert!(created2, "Second response should trigger note creation");

        // Verify note content
        let notes = mock_graph.notes.read().await;
        assert_eq!(notes.len(), 1);
        let note = notes.values().next().unwrap();
        assert_eq!(
            note.note_type,
            NoteType::Observation,
            "the detector proposes a candidate; a real RFC enters through its protocol FSM"
        );
        assert!(note
            .content
            .contains("2 consecutive architectural discussions"));
    }

    // ── collect_node_ids tests ───────────────────────────────────────

    #[test]
    fn test_collect_node_ids_filters_non_uuids_and_deduplicates() {
        use crate::reasoning::models::{EntitySource, ReasoningNode};

        let uuid1 = Uuid::new_v4();
        let uuid2 = Uuid::new_v4();
        let uuid3 = Uuid::new_v4();

        // Root with a valid UUID entity_id
        let mut root = ReasoningNode::new(EntitySource::Note, uuid1.to_string(), 0.9, "root note");

        // Child with a valid UUID
        let mut child = ReasoningNode::new(
            EntitySource::Decision,
            uuid2.to_string(),
            0.8,
            "child decision",
        )
        .with_depth(1);

        // Grandchild with a valid UUID
        let grandchild = ReasoningNode::new(
            EntitySource::Skill,
            uuid3.to_string(),
            0.7,
            "grandchild skill",
        )
        .with_depth(2);

        // Child with a file path (not a UUID) — should be filtered out
        let file_child =
            ReasoningNode::new(EntitySource::File, "src/main.rs", 0.6, "file node").with_depth(1);

        // Child with a function name (not a UUID) — should be filtered out
        let func_child = ReasoningNode::new(
            EntitySource::Function,
            "handle_request",
            0.5,
            "function node",
        )
        .with_depth(1);

        child.add_child(grandchild);
        root.add_child(child);
        root.add_child(file_child);
        root.add_child(func_child);

        let ids = collect_node_ids(&[root]);

        // Should have exactly 3 UUIDs (uuid1, uuid2, uuid3), not the file/function strings
        assert_eq!(
            ids,
            vec![uuid1, uuid2, uuid3],
            "tree order: the root, its child, the grandchild"
        );
    }

    // ── E2E tracker + reinforce test ─────────────────────────────────

    #[tokio::test]
    async fn test_tracker_record_and_reinforce_e2e() {
        let tracker = ReasoningPathTracker::new();
        let tree_id = Uuid::new_v4();
        let node1 = Uuid::new_v4();
        let node2 = Uuid::new_v4();
        let node3 = Uuid::new_v4();

        // Record a path
        tracker
            .record_path(tree_id, vec![node1, node2, node3])
            .await;
        assert_eq!(tracker.len().await, 1);

        // Reinforce using mock graph
        // Seed the three notes in one project (reinforcement is per project).
        let mock = crate::neo4j::mock::MockGraphStore::new();
        let pid = Uuid::new_v4();
        for id in [node1, node2, node3] {
            let mut n = crate::notes::models::Note::new(
                Some(pid),
                crate::notes::models::NoteType::Guideline,
                "n".into(),
                "t".into(),
            );
            n.id = id;
            mock.create_note(&n).await.unwrap();
        }
        let graph: Arc<dyn crate::neo4j::traits::GraphStore> = Arc::new(mock);
        let count = reinforce_tracked_paths(graph, &tracker, Some(pid)).await;

        // MockGraphStore's reinforce_synapses creates actual synapse pairs.
        // 3 nodes → C(3,2)=3 pairs × 2 directions = 6 synapses created/reinforced.
        assert_eq!(count, 6);
        // Tracker should be drained after reinforcement
        assert!(tracker.is_empty().await);
    }

    /// A reasoning tree is up to `max_nodes` notes: the path is cut like every
    /// other co-activation (the first ones, in the order tracked), while the
    /// energy boost still reaches every note of the path.
    #[tokio::test]
    async fn test_a_long_tracked_path_wires_a_bounded_set() {
        use crate::notes::coactivation::MAX_COACTIVATION_SET;
        use crate::notes::models::{Note, NoteType};
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let pid = Uuid::new_v4();
        let mut ids = Vec::new();
        for _ in 0..MAX_COACTIVATION_SET + 16 {
            let mut n = Note::new(Some(pid), NoteType::Guideline, "n".into(), "t".into());
            n.energy = 0.3;
            mock.create_note(&n).await.unwrap();
            ids.push(n.id);
        }
        let tracker = ReasoningPathTracker::new();
        tracker.record_path(Uuid::new_v4(), ids.clone()).await;
        let graph: Arc<dyn crate::neo4j::traits::GraphStore> = mock.clone();

        let count = reinforce_tracked_paths(graph, &tracker, Some(pid)).await;

        assert_eq!(
            count,
            MAX_COACTIVATION_SET * (MAX_COACTIVATION_SET - 1),
            "a full set, not the 40 × 39 edges of the whole path"
        );
        for (i, id) in ids.iter().enumerate() {
            let degree = mock.get_synapses(*id).await.unwrap().len();
            let expected = if i < MAX_COACTIVATION_SET {
                MAX_COACTIVATION_SET - 1
            } else {
                0
            };
            assert_eq!(degree, expected, "note {i} of the path");
            assert!(
                mock.get_note(*id).await.unwrap().unwrap().energy > 0.3,
                "every note of the path is still boosted"
            );
        }
    }

    /// T0f-bis: a tracked path warms the notes of the session's project only;
    /// without a project nothing is warmed (the tracker is still drained).
    #[tokio::test]
    async fn test_tracked_paths_touch_only_the_session_project() {
        use crate::notes::models::{Note, NoteType};
        let mock = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let (mine, other) = (Uuid::new_v4(), Uuid::new_v4());
        let mut ids = Vec::new();
        for owner in [Some(mine), Some(mine), Some(other), None] {
            let mut n = Note::new(owner, NoteType::Guideline, "n".into(), "t".into());
            n.energy = 0.3;
            n.last_activated = None;
            mock.create_note(&n).await.unwrap();
            ids.push(n.id);
        }
        let graph: Arc<dyn crate::neo4j::traits::GraphStore> = mock.clone();

        let tracker = ReasoningPathTracker::new();
        tracker.record_path(Uuid::new_v4(), ids.clone()).await;
        assert_eq!(
            reinforce_tracked_paths(graph.clone(), &tracker, None).await,
            0
        );
        assert!(tracker.is_empty().await);
        for id in &ids {
            assert!(mock
                .get_note(*id)
                .await
                .unwrap()
                .unwrap()
                .last_activated
                .is_none());
        }

        tracker.record_path(Uuid::new_v4(), ids.clone()).await;
        // 2 own notes = 1 pair = 2 directed synapses.
        assert_eq!(
            reinforce_tracked_paths(graph, &tracker, Some(mine)).await,
            2
        );
        for id in &ids[..2] {
            assert!(mock.get_note(*id).await.unwrap().unwrap().energy > 0.3);
        }
        for id in &ids[2..] {
            let n = mock.get_note(*id).await.unwrap().unwrap();
            assert!(
                (n.energy - 0.3).abs() < 1e-9,
                "foreign/global note untouched"
            );
            assert!(n.last_activated.is_none());
        }
    }
}

#[cfg(test)]
mod cited_tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::refs::test_support::world;

    #[tokio::test]
    async fn a_cited_entity_is_recorded_without_the_agent_asking() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let text = format!(
            "Le plan #plan:{} et la tâche #task:{} sont liés.",
            w.plan_a.id, w.task_a.id
        );
        let n = process_cited_refs(w.graph.clone(), Uuid::new_v4(), &text, &cache).await;
        assert_eq!(n, 2, "the agent asked for nothing");
        assert_eq!(
            w.graph.discussed_calls.read().await.len(),
            1,
            "one batch write"
        );
    }

    #[tokio::test]
    async fn a_message_without_a_citation_writes_nothing() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let n =
            process_cited_refs(w.graph.clone(), Uuid::new_v4(), "aucun jeton ici", &cache).await;
        assert_eq!(n, 0);
        assert!(w.graph.discussed_calls.read().await.is_empty());
    }

    #[tokio::test]
    async fn a_forged_token_never_reaches_the_graph() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let n = process_cited_refs(
            w.graph.clone(),
            Uuid::new_v4(),
            "#plan:not-a-uuid et #persona:57cf05c9-25b6-495d-ab07-de4b11d64736",
            &cache,
        )
        .await;
        assert_eq!(n, 0);
        assert!(w.graph.discussed_calls.read().await.is_empty());
    }

    #[tokio::test]
    async fn a_citation_of_nothing_never_reaches_the_graph() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let n = process_cited_refs(
            w.graph.clone(),
            Uuid::new_v4(),
            "#plan:57cf05c9-25b6-495d-ab07-de4b11d64736",
            &cache,
        )
        .await;
        assert_eq!(n, 0, "well formed and naming nothing");
        assert!(w.graph.discussed_calls.read().await.is_empty());
    }

    #[tokio::test]
    async fn a_token_in_code_never_reaches_the_graph() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let text = format!("`#plan:{}`", w.plan_a.id);
        let n = process_cited_refs(w.graph.clone(), Uuid::new_v4(), &text, &cache).await;
        assert_eq!(n, 0, "the interface draws no chip there either");
    }

    #[tokio::test]
    async fn the_same_citation_twice_is_recorded_once() {
        let w = world().await;
        let cache = SessionDiscussedCache::new();
        let text = format!("#note:{}", w.note_a.id);
        process_cited_refs(w.graph.clone(), Uuid::new_v4(), &text, &cache).await;
        process_cited_refs(w.graph.clone(), Uuid::new_v4(), &text, &cache).await;
        assert_eq!(
            w.graph.discussed_calls.read().await.len(),
            1,
            "the session cache holds the second back"
        );
    }
}
