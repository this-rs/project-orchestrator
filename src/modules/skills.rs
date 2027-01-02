//! The skills: what the agents of a project know how to do, made of its notes and of its decisions; how one splits, or
//! several become one; and how one goes to another project.
//!
//! - `GET/POST        /api/skills`
//! - `POST            /api/skills/{search,merge,import}`
//! - `GET/PUT/DELETE  /api/skills/{skill_id}`
//! - `GET/POST        /api/skills/{skill_id}/members`
//! - `DELETE          /api/skills/{skill_id}/members/{entity_type}/{entity_id}`
//! - `POST            /api/skills/{skill_id}/{activate,split}`
//! - `GET             /api/skills/{skill_id}/{export,health}`
//!
//! The agents of a project are given its skills from a cache (`skills::cache`): a write here lets go of it.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{HashMap, HashSet};

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{
    add, create, delete, in_a_project, list, read, said, serve, update, within, workspace,
};
use super::{
    Add, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Update, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::DecisionNode;
use crate::neo4j::GraphStore;
use crate::notes::retrieval_ledger::Trigger;
use crate::notes::Note;
use crate::skills::activation::SkillMatch;
use crate::skills::cache::skill_cache;
use crate::skills::detection::{
    detect_skill_candidates, generate_triggers_for_skills, jaccard_similarity, SkillDetectionConfig,
};
use crate::skills::evolution::{
    execute_evolution, SkillEvolution, MAX_MEMBERS_AFTER_MERGE, MIN_MEMBERS_FOR_SPLIT,
};
use crate::skills::validation::{compute_health, enrich_with_project_context};
use crate::skills::{
    export_skill, import_skill, ActivatedSkillContext, ConflictStrategy, ImportRefused,
    ImportResult, SkillCandidate, SkillHealthMetrics, SkillNode, SkillPackage, SkillStatus,
    SkillTrigger, SkillsWanted, TriggerType, MAX_TRIGGER_PATTERN_LEN, REGEX_DFA_SIZE_LIMIT,
    REGEX_SIZE_LIMIT,
};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "skills",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let skills = Router::new()
        .route("/api/skills", get(list::<Skills>).post(create::<Skills>))
        .route(
            "/api/skills/{skill_id}",
            get(read::<Skills>)
                .put(update::<Skills>)
                .delete(delete::<Skills>),
        )
        .with_state(serve(state, Skills(state.clone())));
    let found = Router::new()
        .route("/api/skills/search", post(create::<Found>))
        .with_state(serve(state, Found(state.clone())));
    let members = Router::new()
        .route(
            "/api/skills/{skill_id}/members",
            get(list::<Members>).post(add::<Members>),
        )
        .route(
            "/api/skills/{skill_id}/members/{entity_type}/{entity_id}",
            axum::routing::delete(delete::<Members>),
        )
        .with_state(serve(state, Members(state.clone())));
    let activation = Router::new()
        .route(
            "/api/skills/{skill_id}/activate",
            post(create::<Activation>),
        )
        .with_state(serve(state, Activation(state.clone())));
    let health = Router::new()
        .route("/api/skills/{skill_id}/health", get(read::<Health>))
        .with_state(serve(state, Health(state.clone())));
    let split = Router::new()
        .route("/api/skills/{skill_id}/split", post(create::<Split>))
        .with_state(serve(state, Split(state.clone())));
    let merge = Router::new()
        .route("/api/skills/merge", post(create::<Merge>))
        .with_state(serve(state, Merge(state.clone())));
    let package = Router::new()
        .route("/api/skills/{skill_id}/export", get(read::<Package>))
        .route("/api/skills/import", post(create::<Package>))
        .with_state(serve(state, Package(state.clone())));
    let routes = skills
        .merge(found)
        .merge(members)
        .merge(activation)
        .merge(health)
        .merge(split)
        .merge(merge)
        .merge(package);
    vec![Entity::new("skill", "skills", routes)]
}

fn store(state: &OrchestratorState) -> &dyn GraphStore {
    state.orchestrator.neo4j()
}

fn lost(id: Uuid) -> AppError {
    AppError::NotFound(format!("Skill {id} not found"))
}

/// The skill that a request names.
pub(super) async fn named(store: &dyn GraphStore, id: Uuid) -> Result<SkillNode> {
    store.get_skill(id).await?.ok_or_else(|| lost(id))
}

/// The agents of a project are given its skills as they are now.
pub(super) async fn forget(project: Option<Uuid>) {
    if let Some(project) = project {
        skill_cache().invalidate_project(&project).await;
    }
}

/// What is told of one, to those who follow its project; to everyone when it has none.
fn event(skill: &SkillNode, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Skill, action, skill.id.to_string()).in_project(skill.project_id)
}

/// [`event`], with what it is called.
pub(super) fn told(skill: &SkillNode, action: CrudAction) -> CrudEvent {
    let says = json!({"name": skill.name, "project_id": skill.project_id});
    event(skill, action).with_payload(says)
}

fn went(skill: &SkillNode, to: SkillStatus) -> CrudEvent {
    let says = json!({"old_status": skill.status.to_string(), "new_status": to.to_string()});
    event(skill, CrudAction::StatusChanged).with_payload(says)
}

// ============================================================================
// What they are
// ============================================================================

const MAX_NAME_LEN: usize = 200;
const MAX_DESCRIPTION_LEN: usize = 5000;
const MAX_TAG_LEN: usize = 100;
const MAX_TAGS_COUNT: usize = 50;
const MAX_CONTEXT_TEMPLATE_LEN: usize = 50_000;

/// What a request says of a skill: each part when it is told.
fn check(
    name: Option<&str>,
    description: Option<&str>,
    tags: Option<&[String]>,
    template: Option<&str>,
    triggers: Option<&[SkillTrigger]>,
) -> Result<()> {
    if let Some(name) = name {
        said("name", name)?;
        within("name", name, MAX_NAME_LEN)?;
    }
    if let Some(description) = description {
        within("description", description, MAX_DESCRIPTION_LEN)?;
    }
    let tags = tags.unwrap_or_default();
    let count = tags.len();
    if count > MAX_TAGS_COUNT {
        let why = format!("too many tags ({count} > {MAX_TAGS_COUNT})");
        return Err(AppError::BadRequest(why));
    }
    for (i, tag) in tags.iter().enumerate() {
        within(&format!("tags[{i}]"), tag, MAX_TAG_LEN)?;
    }
    if let Some(template) = template {
        within("context_template", template, MAX_CONTEXT_TEMPLATE_LEN)?;
    }
    for (i, trigger) in triggers.unwrap_or_default().iter().enumerate() {
        can_be_met(trigger)
            .map_err(|why| AppError::BadRequest(format!("trigger_patterns[{i}]: {why}")))?;
    }
    Ok(())
}

/// Whether what makes a skill come up can be read: it is looked for in every call of an agent.
pub(super) fn can_be_met(trigger: &SkillTrigger) -> std::result::Result<(), String> {
    let (pattern, sure) = (&trigger.pattern_value, trigger.confidence_threshold);
    let length = pattern.len();
    if length > MAX_TRIGGER_PATTERN_LEN {
        return Err(format!(
            "pattern too long ({length} > {MAX_TRIGGER_PATTERN_LEN} chars)"
        ));
    }
    if !(0.0..=1.0).contains(&sure) {
        return Err(format!("confidence_threshold must be 0.0-1.0, got {sure}"));
    }
    match trigger.pattern_type {
        TriggerType::Regex => regex::RegexBuilder::new(pattern)
            .case_insensitive(true)
            .size_limit(REGEX_SIZE_LIMIT)
            .dfa_size_limit(REGEX_DFA_SIZE_LIMIT)
            .build()
            .map(|_| ())
            .map_err(|e| format!("invalid regex '{pattern}': {e}")),
        TriggerType::FileGlob => glob::Pattern::new(pattern)
            .map(|_| ())
            .map_err(|e| format!("invalid glob '{pattern}': {e}")),
        TriggerType::McpAction if pattern.trim().is_empty() => {
            Err("mcp_action pattern must not be empty".to_string())
        }
        // A semantic trigger holds a vector: there is nothing to read in it.
        TriggerType::McpAction | TriggerType::Semantic => Ok(()),
    }
}

struct Skills(OrchestratorState);

impl Resource for Skills {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing skills
#[derive(Deserialize)]
struct SkillsListQuery {
    #[serde(flatten)]
    page: PaginationParams,
    /// Its skills come with those of every project. None: only these.
    project_id: Option<Uuid>,
    /// Those of all its projects, when no project is told.
    workspace_slug: Option<String>,
    /// emerging, active, dormant, archived or imported
    status: Option<String>,
    /// What the name, the description or a tag holds
    search: Option<String>,
}

impl List for Skills {
    type Filter = SkillsListQuery;
    type Answer = PaginatedResponse<SkillNode>;

    async fn list(&self, _: (), asked: SkillsListQuery) -> Result<PaginatedResponse<SkillNode>> {
        let page = &asked.page;
        page.validate().map_err(AppError::BadRequest)?;
        let status = asked.status.as_deref().map(str::parse).transpose();
        let status = status.map_err(AppError::BadRequest)?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let store = store(&self.0);
        let projects = match (asked.project_id, &asked.workspace_slug) {
            (Some(project), _) => vec![project],
            (None, Some(slug)) => {
                let workspace = workspace(store, slug).await?;
                let projects = store.list_workspace_projects(workspace.id).await?;
                projects.into_iter().map(|project| project.id).collect()
            }
            (None, None) => vec![],
        };
        let wanted = SkillsWanted {
            projects: &projects,
            status,
            words: asked.search.as_deref().unwrap_or_default().trim(),
            by_status: page.sort_by.as_deref() == Some("status"),
        };
        let (skills, total) = store.list_skills_among(&wanted, limit, offset).await?;
        Ok(PaginatedResponse::new(skills, total, limit, offset))
    }
}

/// Request to create a skill
#[derive(Deserialize)]
struct CreateSkillBody {
    project_id: Uuid,
    name: String,
    description: Option<String>,
    tags: Option<Vec<String>>,
    trigger_patterns: Option<Vec<SkillTrigger>>,
    context_template: Option<String>,
}

impl Create for Skills {
    type Request = CreateSkillBody;
    type Answer = SkillNode;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: CreateSkillBody) -> Result<Written<SkillNode>> {
        check(
            Some(&req.name),
            req.description.as_deref(),
            req.tags.as_deref(),
            req.context_template.as_deref(),
            req.trigger_patterns.as_deref(),
        )?;
        let project = Some(req.project_id);
        in_a_project(store(&self.0), project).await?;
        let skill = SkillNode {
            description: req.description.unwrap_or_default(),
            tags: req.tags.unwrap_or_default(),
            trigger_patterns: req.trigger_patterns.unwrap_or_default(),
            context_template: req.context_template,
            ..SkillNode::new(project, req.name)
        };
        store(&self.0).create_skill(&skill).await?;
        forget(project).await;
        Ok(Written {
            events: vec![told(&skill, CrudAction::Created)],
            answer: skill,
        })
    }
}

impl Read for Skills {
    type Filter = NoFilter;
    type Answer = SkillNode;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<SkillNode> {
        named(store(&self.0), id).await
    }
}

/// Request to change a skill: what is told changes, the rest stays
#[derive(Deserialize)]
struct UpdateSkillBody {
    name: Option<String>,
    description: Option<String>,
    status: Option<String>,
    tags: Option<Vec<String>>,
    trigger_patterns: Option<Vec<SkillTrigger>>,
    context_template: Option<String>,
    energy: Option<f64>,
    cohesion: Option<f64>,
    /// Absent: it stays where it is. `null`: it is of every project. Otherwise, the one that it goes to.
    #[serde(default, deserialize_with = "crate::api::double_option")]
    project_id: Option<Option<Uuid>>,
}

impl Update for Skills {
    type Request = UpdateSkillBody;
    type Answer = SkillNode;

    async fn update(&self, id: Uuid, req: UpdateSkillBody) -> Result<Written<SkillNode>> {
        let store = store(&self.0);
        let before = named(store, id).await?;
        check(
            req.name.as_deref(),
            req.description.as_deref(),
            req.tags.as_deref(),
            req.context_template.as_deref(),
            req.trigger_patterns.as_deref(),
        )?;
        let status = req.status.as_deref().map(str::parse).transpose();
        let status = status
            .map_err(AppError::BadRequest)?
            .unwrap_or(before.status);
        if !before.status.can_transition_to(status) {
            let why = format!("Invalid status transition: {} → {status}", before.status);
            return Err(AppError::BadRequest(why));
        }
        let project = req.project_id.unwrap_or(before.project_id);
        let moved = project != before.project_id;
        if moved {
            in_a_project(store, project).await?;
        }
        let from_0_to_1 = |told: Option<f64>, was: f64| told.map_or(was, |v| v.clamp(0.0, 1.0));
        let left = before.clone();
        let now = SkillNode {
            name: req.name.unwrap_or(before.name),
            description: req.description.unwrap_or(before.description),
            status,
            tags: req.tags.unwrap_or(before.tags),
            trigger_patterns: req.trigger_patterns.unwrap_or(before.trigger_patterns),
            context_template: req.context_template.or(before.context_template),
            energy: from_0_to_1(req.energy, before.energy),
            cohesion: from_0_to_1(req.cohesion, before.cohesion),
            project_id: project,
            updated_at: Utc::now(),
            ..before
        };
        store.update_skill(&now).await?;
        if moved {
            store.rescope_skill(id, project).await?;
            forget(left.project_id).await;
        }
        forget(project).await;

        let mut event = match left.status == status {
            true => told(&now, CrudAction::Updated),
            false => went(&left, status).in_project(project),
        };
        if moved {
            // To everyone: those who follow the project that it leaves have to hear of it as well.
            event = event.in_project(None);
        }
        Ok(Written {
            events: vec![event],
            answer: now,
        })
    }
}

impl Delete for Skills {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        let skill = named(store(&self.0), id).await?;
        if !store(&self.0).delete_skill(id).await? {
            return Err(lost(id));
        }
        forget(skill.project_id).await;
        Ok(event(&skill, CrudAction::Deleted))
    }
}

// ============================================================================
// What each is made of
// ============================================================================

struct Members(OrchestratorState);

impl Resource for Members {
    /// A skill.
    type Parent = Uuid;
    /// A skill, what the member is, and which one.
    type Id = (Uuid, String, Uuid);
}

#[derive(Serialize)]
struct SkillMembers {
    notes: Vec<Note>,
    decisions: Vec<DecisionNode>,
}

/// What a skill is made of: a note, or a decision.
fn member(said: &str) -> Result<EntityType> {
    match said {
        "note" => Ok(EntityType::Note),
        "decision" => Ok(EntityType::Decision),
        _ => {
            let why = "entity_type must be 'note' or 'decision'";
            Err(AppError::BadRequest(why.into()))
        }
    }
}

impl List for Members {
    type Filter = NoFilter;
    type Answer = SkillMembers;

    async fn list(&self, skill: Uuid, _: NoFilter) -> Result<SkillMembers> {
        named(store(&self.0), skill).await?;
        let (notes, decisions) = store(&self.0).get_skill_members(skill).await?;
        Ok(SkillMembers { notes, decisions })
    }
}

/// Request to give a skill what it is made of
#[derive(Deserialize)]
struct AddMemberBody {
    /// `note` or `decision`
    entity_type: String,
    entity_id: Uuid,
}

impl Add for Members {
    type Request = AddMemberBody;
    const ADDED: StatusCode = StatusCode::CREATED;

    async fn add(&self, skill: Uuid, given: AddMemberBody) -> Result<Vec<CrudEvent>> {
        let (said, id) = (&given.entity_type, given.entity_id);
        let kind = member(said)?;
        let store = store(&self.0);
        let skill = named(store, skill).await?;
        let (called, is_there) = match kind {
            EntityType::Decision => ("Decision", store.get_decision(id).await?.is_some()),
            _ => ("Note", store.get_note(id).await?.is_some()),
        };
        if !is_there {
            return Err(AppError::NotFound(format!("{called} {id} not found")));
        }
        store.add_skill_member(skill.id, said, id).await?;
        forget(skill.project_id).await;
        let linked = event(&skill, CrudAction::Linked);
        Ok(vec![linked.with_related(kind, id.to_string())])
    }
}

impl Delete for Members {
    async fn delete(&self, (id, said, member_id): (Uuid, String, Uuid)) -> Result<CrudEvent> {
        let kind = member(&said)?;
        let store = store(&self.0);
        let skill = store.get_skill(id).await?;
        let removed = store.remove_skill_member(id, &said, member_id).await?;
        let Some(skill) = skill.filter(|_| removed) else {
            return Err(AppError::NotFound(format!(
                "Member {member_id} ({said}) not found in skill {id}"
            )));
        };
        forget(skill.project_id).await;
        let unlinked = event(&skill, CrudAction::Unlinked);
        Ok(unlinked.with_related(kind, member_id.to_string()))
    }
}

/// What a skill knows, put together for a question.
struct Activation(OrchestratorState);

impl Resource for Activation {
    /// A skill.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request for what a skill knows
#[derive(Deserialize)]
struct ActivateSkillBody {
    query: String,
}

impl Create for Activation {
    type Request = ActivateSkillBody;
    type Answer = ActivatedSkillContext;

    async fn create(
        &self,
        skill: Uuid,
        asked: ActivateSkillBody,
    ) -> Result<Written<ActivatedSkillContext>> {
        said("query", &asked.query)?;
        named(store(&self.0), skill).await?;
        let known = store(&self.0).activate_skill(skill, &asked.query).await?;
        Ok(Written::quietly(known))
    }
}

/// How a skill does, and where it stands among those of its project.
struct Health(OrchestratorState);

impl Resource for Health {
    type Parent = ();
    /// A skill.
    type Id = Uuid;
}

impl Read for Health {
    type Filter = NoFilter;
    type Answer = SkillHealthMetrics;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<SkillHealthMetrics> {
        let skill = named(store(&self.0), id).await?;
        let mut health = compute_health(&skill, Utc::now());
        if let Some(project) = skill.project_id {
            match store(&self.0).get_live_skills_for_project(project).await {
                Ok(peers) => enrich_with_project_context(&mut health, &peers),
                // How it does is told all the same, without its rank.
                Err(error) => {
                    tracing::warn!(%project, %error, "the skills of a project could not be read")
                }
            }
        }
        Ok(health)
    }
}

// ============================================================================
// Which of them answer a question
// ============================================================================

struct Found(OrchestratorState);

impl Resource for Found {
    type Parent = ();
    type Id = Uuid;
}

/// Request for the skills that answer a question
#[derive(Deserialize)]
struct SearchSkillsBody {
    /// Its skills are ranked with those of every project. None: only these.
    project_id: Option<Uuid>,
    /// The words that an agent would have typed.
    query: String,
    limit: Option<usize>,
}

#[derive(Serialize)]
struct Ranked {
    query: String,
    total: usize,
    items: Vec<RankedSkill>,
}

/// A skill, and why it stands where it does.
#[derive(Serialize)]
struct RankedSkill {
    skill: SkillNode,
    score: f64,
    trigger_score: f64,
    semantic_score: f64,
}

impl From<SkillMatch> for RankedSkill {
    fn from(found: SkillMatch) -> Self {
        Self {
            skill: found.skill,
            score: found.score,
            trigger_score: found.trigger_score,
            semantic_score: found.semantic_score,
        }
    }
}

/// For an agent that does not know which skill it needs: the list says what there is, this says what applies. A skill
/// that nothing matches is last, not left out.
impl Create for Found {
    type Request = SearchSkillsBody;
    type Answer = Ranked;

    async fn create(&self, _: (), asked: SearchSkillsBody) -> Result<Written<Ranked>> {
        let query = asked.query.trim();
        if query.is_empty() {
            return Err(AppError::BadRequest("query must not be empty".into()));
        }
        let limit = asked.limit.unwrap_or(10).clamp(1, 50);
        let by_notes = by_its_notes(&self.0, asked.project_id, query).await;
        let store = store(&self.0);
        let found = store.search_skills_with_affinity(asked.project_id, query, limit, &by_notes);
        let items: Vec<RankedSkill> = found.await?.into_iter().map(Into::into).collect();
        Ok(Written::quietly(Ranked {
            query: query.to_string(),
            total: items.len(),
            items,
        }))
    }
}

/// How much each skill has to say on a question, by the notes that it is made of: a skill of every project, whose name
/// says nothing of the question, is found by what it knows.
///
/// INTENTIONALLY degrading, not a swallowed refusal: this is one more reason to rank a skill, and without it the others
/// rank, which is better than no answer. Classified "légitime" in the API-NONPORTE-MASQUE inventory.
async fn by_its_notes(
    state: &OrchestratorState,
    project: Option<Uuid>,
    query: &str,
) -> HashMap<Uuid, f64> {
    let notes = state.orchestrator.note_manager();
    // `System`: the agent asked for a skill, not for its memory. What reads it is the ranking.
    let hits = notes.semantic_search_notes_with_trigger(
        query,
        project,
        None,
        Some(20),
        None,
        None,
        Trigger::System,
    );
    let mut said = Vec::new();
    for hit in hits.await.unwrap_or_default() {
        let skills = store(state).get_skills_for_note(hit.note.id).await;
        let skills = skills.unwrap_or_default();
        said.push((hit.score, skills.iter().map(|skill| skill.id).collect()));
    }
    affinity(&said)
}

/// What each skill gets from the notes that were found, each with its score and the skills that it is in: the **best**
/// of them, not their sum, which would favour the verbose over the precise; out of the best of all, which is 1, whatever
/// the scale of the search.
fn affinity(found: &[(f64, Vec<Uuid>)]) -> HashMap<Uuid, f64> {
    let best = found.iter().map(|(score, _)| *score).fold(0.0, f64::max);
    let mut affinity = HashMap::new();
    if best <= 0.0 {
        return affinity;
    }
    for (score, skills) in found {
        let share = (score / best).clamp(0.0, 1.0);
        for skill in skills {
            let kept = affinity.entry(*skill).or_insert(0.0_f64);
            *kept = kept.max(share);
        }
    }
    affinity
}

// ============================================================================
// One that becomes several, several that become one
// ============================================================================

/// The project where a skill can grow: one that is of every project has none.
fn grows_in(skill: &SkillNode) -> Result<Uuid> {
    let why = "a transverse skill has no project to evolve within";
    skill
        .project_id
        .ok_or_else(|| AppError::BadRequest(why.into()))
}

struct Split(OrchestratorState);

impl Resource for Split {
    /// A skill.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to split a skill
#[derive(Deserialize)]
struct SplitSkillBody {
    /// The notes of each part. None: they are found, by how the notes of the project hold together.
    sub_clusters: Option<Vec<Vec<String>>>,
}

#[derive(Serialize)]
struct SplitSkill {
    original_skill_id: Uuid,
    archived: bool,
    new_skill_ids: Vec<Uuid>,
    sub_cluster_count: usize,
}

/// Each part is a new skill, with the notes that are told of it and all the decisions; the skill is archived.
impl Create for Split {
    type Request = SplitSkillBody;
    type Answer = SplitSkill;

    async fn create(&self, id: Uuid, req: SplitSkillBody) -> Result<Written<SplitSkill>> {
        let refused = |why: String| Err(AppError::BadRequest(why));
        let store = store(&self.0);
        let skill = named(store, id).await?;
        if skill.status == SkillStatus::Archived {
            return refused("Cannot split an archived skill".into());
        }
        let project = grows_in(&skill)?;
        let (notes, _) = store.get_skill_members(id).await?;
        let notes = notes.into_iter().map(|note| (note.id.to_string(), note));
        let notes: HashMap<String, Note> = notes.collect();
        let count = notes.len();
        if count < MIN_MEMBERS_FOR_SPLIT {
            return refused(format!(
                "Skill has {count} members, minimum {MIN_MEMBERS_FOR_SPLIT} required for split"
            ));
        }
        let candidates = match req.sub_clusters {
            Some(parts) => as_told(&skill, parts, &notes)?,
            None => as_they_hold_together(store, project, &notes).await?,
        };

        let sub_cluster_count = candidates.len();
        let split = SkillEvolution::Split {
            skill_id: id,
            candidates,
        };
        let done = execute_evolution(store, &[split], &notes, project).await?;
        let parts = done.split.into_iter().flat_map(|split| split.new_skill_ids);
        let parts: Vec<Uuid> = parts.collect();
        forget(Some(project)).await;
        give_triggers(&self.0, project, parts.clone());

        let mut events = Vec::with_capacity(parts.len() + 2);
        for part in &parts {
            events.push(told(&named(store, *part).await?, CrudAction::Created));
        }
        events.push(went(&skill, SkillStatus::Archived));
        events.push(event(&skill, CrudAction::Updated).with_payload(json!({
            "action": "split",
            "original_skill_id": id,
            "new_skill_ids": parts,
            "sub_cluster_count": sub_cluster_count,
            "project_id": project,
        })));
        Ok(Written {
            answer: SplitSkill {
                original_skill_id: id,
                archived: true,
                new_skill_ids: parts,
                sub_cluster_count,
            },
            events,
        })
    }
}

/// The parts that a request tells. One that is empty, or that names a note the skill does not have, is refused: what is
/// split cannot be put together again.
fn as_told(
    skill: &SkillNode,
    parts: Vec<Vec<String>>,
    notes: &HashMap<String, Note>,
) -> Result<Vec<SkillCandidate>> {
    let refused = |why: String| Err(AppError::BadRequest(why));
    if parts.len() < 2 {
        return refused("Need at least 2 sub-clusters for split".into());
    }
    let mut candidates = Vec::with_capacity(parts.len());
    for (i, part) in parts.into_iter().enumerate() {
        if part.is_empty() {
            return refused(format!("sub_clusters[{i}] is empty"));
        }
        if let Some(stranger) = part.iter().find(|id| !notes.contains_key(*id)) {
            return refused(format!(
                "sub_clusters[{i}]: note {stranger} is not in skill {}",
                skill.id
            ));
        }
        candidates.push(SkillCandidate {
            community_id: i as u32,
            size: part.len(),
            cohesion: 0.5, // told, not measured
            member_note_ids: part,
            label: format!("{}-part{}", skill.name, i + 1),
        });
    }
    Ok(candidates)
}

/// The parts that the synapses between the notes of the project draw in a skill.
async fn as_they_hold_together(
    store: &dyn GraphStore,
    project: Uuid,
    notes: &HashMap<String, Note>,
) -> Result<Vec<SkillCandidate>> {
    /// Lower than what makes a skill: a part has fewer of its notes.
    const OVERLAP: f64 = 0.3;
    let config = SkillDetectionConfig::default();
    let synapses = store.get_synapse_graph(project, config.min_synapse_weight);
    let found = detect_skill_candidates(&synapses.await?, &project.to_string(), &config);
    let its: Vec<String> = notes.keys().cloned().collect();
    let parts = found.candidates.into_iter();
    let parts = parts.filter(|part| jaccard_similarity(&part.member_note_ids, &its) >= OVERLAP);
    let parts: Vec<SkillCandidate> = parts.collect();
    if parts.len() < 2 {
        let why = "No sub-clusters detected for this skill. \
                   Provide explicit sub_clusters or wait for cluster divergence.";
        return Err(AppError::BadRequest(why.into()));
    }
    Ok(parts)
}

/// Behind the answer, finds in the notes of new skills what makes each of them come up: without it, none is ever given to
/// an agent. The upkeep of the skills does so as well, for those that it makes.
fn give_triggers(state: &OrchestratorState, project: Uuid, skills: Vec<Uuid>) {
    let store = state.orchestrator.neo4j_arc();
    tokio::spawn(async move {
        let given = async {
            let project_node = store.get_project(project).await?;
            let root = project_node.and_then(|p| p.root_path_opt().map(str::to_string));
            generate_triggers_for_skills(store.as_ref(), project, root.as_deref(), &skills).await
        };
        if let Err(error) = given.await {
            tracing::warn!(%project, %error, "the triggers of the parts of a skill could not be found");
        }
        forget(Some(project)).await;
    });
}

struct Merge(OrchestratorState);

impl Resource for Merge {
    type Parent = ();
    type Id = Uuid;
}

/// Request to make one skill of several
#[derive(Deserialize)]
struct MergeSkillsBody {
    skill_ids: Vec<Uuid>,
}

#[derive(Serialize)]
struct MergedSkills {
    survivor_id: Option<Uuid>,
    absorbed_ids: Vec<Uuid>,
    total_merged: usize,
}

/// The one that has the most energy takes what the others know; they are archived.
impl Create for Merge {
    type Request = MergeSkillsBody;
    type Answer = MergedSkills;

    async fn create(&self, _: (), req: MergeSkillsBody) -> Result<Written<MergedSkills>> {
        let refused = |why: String| Err(AppError::BadRequest(why));
        // One that is named twice is one: merged with itself, it would lose all that it holds.
        let mut seen = HashSet::new();
        let mut skill_ids = req.skill_ids;
        skill_ids.retain(|id| seen.insert(*id));
        if skill_ids.len() < 2 {
            return refused("Need at least 2 skill IDs to merge".into());
        }

        let store = store(&self.0);
        let mut skills: Vec<SkillNode> = Vec::with_capacity(skill_ids.len());
        let mut member_note_ids = Vec::new();
        for id in &skill_ids {
            let skill = named(store, *id).await?;
            if skill.status == SkillStatus::Archived {
                return refused(format!("Skill {id} is archived"));
            }
            if skills.iter().any(|s| s.project_id != skill.project_id) {
                return refused("Cannot merge skills from different projects".into());
            }
            let (notes, _) = store.get_skill_members(*id).await?;
            member_note_ids.extend(notes.iter().map(|note| note.id.to_string()));
            skills.push(skill);
        }
        let project = grows_in(&skills[0])?;
        let count = member_note_ids.len();
        if count > MAX_MEMBERS_AFTER_MERGE {
            return refused(format!(
                "Combined {count} members exceeds maximum {MAX_MEMBERS_AFTER_MERGE} for merge"
            ));
        }

        let merge = SkillEvolution::Merge {
            skill_ids,
            candidate: SkillCandidate {
                community_id: 0,
                size: count,
                cohesion: 0.5, // told, not measured
                member_note_ids,
                label: "merged".to_string(),
            },
        };
        let done = execute_evolution(store, &[merge], &HashMap::new(), project).await?;
        forget(Some(project)).await;

        let survivor_id = done.merged.first().map(|merged| merged.survivor_id);
        let absorbed_ids: Vec<Uuid> = done
            .merged
            .iter()
            .map(|merged| merged.absorbed_id)
            .collect();
        let total_merged = absorbed_ids.len();
        let is = |id: Uuid| move |skill: &&SkillNode| skill.id == id;
        let mut events = Vec::with_capacity(total_merged + 1);
        for absorbed in &absorbed_ids {
            let absorbed = skills.iter().find(is(*absorbed));
            events.extend(absorbed.map(|skill| went(skill, SkillStatus::Archived)));
        }
        let survivor = survivor_id.and_then(|id| skills.iter().find(is(id)));
        events.extend(survivor.map(|skill| {
            event(skill, CrudAction::Updated).with_payload(json!({
                "action": "merge",
                "survivor_id": skill.id,
                "absorbed_ids": absorbed_ids,
                "total_merged": total_merged,
                "project_id": project,
            }))
        }));
        Ok(Written {
            answer: MergedSkills {
                survivor_id,
                absorbed_ids,
                total_merged,
            },
            events,
        })
    }
}

// ============================================================================
// From a project to another
// ============================================================================

/// What a skill is and what it knows, signed by the server that it leaves.
struct Package(OrchestratorState);

impl Resource for Package {
    type Parent = ();
    /// A skill.
    type Id = Uuid;
}

/// Query parameters for taking a skill out
#[derive(Deserialize)]
struct ExportQuery {
    /// What the project that it comes from is called.
    source_project_name: Option<String>,
}

impl Read for Package {
    type Filter = ExportQuery;
    type Answer = SkillPackage;

    async fn read(&self, id: Uuid, from: ExportQuery) -> Result<SkillPackage> {
        named(store(&self.0), id).await?;
        packed(&self.0, id, from.source_project_name).await
    }
}

/// A skill as it leaves this server, which signs it.
pub(super) async fn packed(
    state: &OrchestratorState,
    skill: Uuid,
    from: Option<String>,
) -> Result<SkillPackage> {
    let package = export_skill(skill, store(state), from, state.identity.as_deref());
    Ok(package.await?)
}

/// Request to bring a package to a project
#[derive(Deserialize)]
struct ImportSkillBody {
    project_id: Uuid,
    package: SkillPackage,
    /// When the project has a skill of this name: `skip`, which refuses and is what is done when nothing is told,
    /// `merge` or `replace`.
    #[serde(default)]
    conflict_strategy: Option<String>,
}

impl Create for Package {
    type Request = ImportSkillBody;
    type Answer = ImportResult;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: ImportSkillBody) -> Result<Written<ImportResult>> {
        let strategy = req.conflict_strategy.as_deref();
        bring(&self.0, req.project_id, &req.package, strategy).await
    }
}

/// Brings a package to a project: its agents have one more skill, the search finds the notes that come with it, those who
/// follow the project see all of it, and the protocols that wait for an import start.
pub(super) async fn bring(
    state: &OrchestratorState,
    project: Uuid,
    package: &SkillPackage,
    strategy: Option<&str>,
) -> Result<Written<ImportResult>> {
    let strategy = strategy.map(str::parse::<ConflictStrategy>).transpose();
    let strategy = strategy.map_err(AppError::BadRequest)?.unwrap_or_default();
    let store = store(state);
    in_a_project(store, Some(project)).await?;
    let brought = import_skill(package, project, store, strategy).await;
    let mut brought = brought.map_err(not_brought)?;
    forget(Some(project)).await;
    let notes = std::mem::take(&mut brought.notes);
    state.orchestrator.note_manager().introduce(notes).await;

    let skill = named(store, brought.skill_id).await?;
    let mut events = Vec::with_capacity(brought.protocols.len() + 2);
    match &brought.conflict {
        Some(_) if brought.was_merged => events.push(told(&skill, CrudAction::Updated)),
        Some(replaced) => {
            let id = replaced.existing_skill_id.to_string();
            let gone = CrudEvent::new(EntityType::Skill, CrudAction::Deleted, id);
            events.extend([
                gone.in_project(Some(project)),
                told(&skill, CrudAction::Created),
            ]);
        }
        None => events.push(told(&skill, CrudAction::Created)),
    }
    events.extend(brought.protocols.iter().map(|protocol| {
        let id = protocol.id.to_string();
        let says = json!({
            "name": protocol.name,
            "project_id": project,
            "category": protocol.protocol_category.to_string(),
            "skill_id": skill.id,
        });
        let created = CrudEvent::new(EntityType::Protocol, CrudAction::Created, id);
        created.with_payload(says).in_project(Some(project))
    }));
    state.orchestrator.tell_protocols(project, "post_import");
    Ok(Written {
        answer: brought,
        events,
    })
}

/// Whoever brings a package has to know why it does not come in.
fn not_brought(error: anyhow::Error) -> AppError {
    match error.downcast::<ImportRefused>() {
        Ok(taken @ ImportRefused::Taken { .. }) => AppError::Conflict(taken.to_string()),
        Ok(refused) => AppError::BadRequest(refused.to_string()),
        Err(error) => AppError::Internal(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A skill that speaks at length does not come before one that says the right thing.
    #[test]
    fn a_skill_is_worth_the_best_of_its_notes() {
        let [verbose, precise, silent] = [(); 3].map(|()| Uuid::new_v4());
        let said = [
            (10.0, vec![precise, verbose]),
            (5.0, vec![verbose]),
            (4.0, vec![verbose, silent]),
        ];
        let worth = affinity(&said);
        let of = |skill: Uuid| worth[&skill];
        assert_eq!((of(precise), of(verbose), of(silent)), (1.0, 1.0, 0.4));

        assert!(affinity(&[]).is_empty());
        assert!(affinity(&[(0.0, vec![precise])]).is_empty());
        assert!(affinity(&[(3.0, vec![])]).is_empty());
    }
}
