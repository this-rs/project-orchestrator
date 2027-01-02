//! The personas: what each knows and uses, who it takes after, and how it goes to another project.
//!
//! - `GET/POST        /api/personas`
//! - `GET             /api/personas/global`
//! - `GET             /api/personas/find-for-file`
//! - `GET             /api/personas/learning-health`
//! - `POST            /api/personas/import`
//! - `POST            /api/personas/auto-build`
//! - `POST            /api/personas/maintain`
//! - `POST            /api/personas/detect`
//! - `GET/PUT/DELETE  /api/personas/{persona_id}`
//! - `GET             /api/personas/{persona_id}/subgraph`
//! - `GET             /api/personas/{persona_id}/export`
//! - `POST            /api/personas/{persona_id}/activate`
//! - `POST/DELETE     /api/personas/{persona_id}/{files,functions}`
//! - `POST/DELETE     /api/personas/{persona_id}/{notes,decisions}/{id}`
//! - `POST/DELETE     /api/personas/{persona_id}/{skills,protocols,extends,feature-graphs}/{id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::{
    act, add, create, delete, list, read, remove, run, said, serve, there, update, within,
    workspace, Thing,
};
use super::{
    Act, Add, Create, Delete, Domain, Entity, List, NoFilter, Read, Remove, Resource, Result, Run,
    Served, Update, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{double_option, PaginatedResponse, PaginationParams};
use crate::chat::skill_hook::{PersonaFileIndex, PersonaMatchSource, SkillActivationHook};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::analytics::LearningHealthReport;
use crate::neo4j::models::{
    DecisionNode, DecisionStatus, Knows, PersonaImportResult, PersonaNode, PersonaOrigin,
    PersonaPackage, PersonaPackageSource, PersonaStatus, PersonaSubgraph, PersonaWeightedRelation,
    PersonasWanted, PortablePersona, PortablePersonaDecision, PortablePersonaNote,
};
use crate::neo4j::persona::PersonaProposal;
use crate::neo4j::GraphStore;
use crate::notes::models::{Note, NoteImportance, NoteType};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "personas",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let personas = Router::new()
        .route(
            "/api/personas",
            get(list::<Personas>).post(create::<Personas>),
        )
        .route(
            "/api/personas/{persona_id}",
            get(read::<Personas>)
                .put(update::<Personas>)
                .delete(delete::<Personas>),
        )
        .with_state(serve(state, Personas(store())));
    let import = Router::new()
        .route("/api/personas/import", post(import))
        .with_state(serve(state, Import(state.clone())));
    let global = Router::new()
        .route("/api/personas/global", get(list::<Global>))
        .with_state(serve(state, Global(store())));
    let of_file = Router::new()
        .route("/api/personas/find-for-file", get(list::<ForFile>))
        .with_state(serve(state, ForFile(store())));
    let from_code = Router::new()
        .route("/api/personas/auto-build", post(create::<FromCode>))
        .route("/api/personas/detect", post(run::<FromCode>))
        .with_state(serve(state, FromCode(store())));
    let upkeep = Router::new()
        .route("/api/personas/maintain", post(run::<Upkeep>))
        .route("/api/personas/learning-health", get(read::<Upkeep>))
        .with_state(serve(state, Upkeep(store())));
    let whole = Router::new()
        .route(
            "/api/personas/{persona_id}/subgraph",
            get(read::<ItsSubgraph>),
        )
        .with_state(serve(state, ItsSubgraph(store())));
    let package = Router::new()
        .route("/api/personas/{persona_id}/export", get(read::<Package>))
        .with_state(serve(state, Package(store())));
    let activation = Router::new()
        .route(
            "/api/personas/{persona_id}/activate",
            post(act::<Activation>),
        )
        .with_state(serve(state, Activation(store())));
    let files = Router::new()
        .route(
            "/api/personas/{persona_id}/files",
            post(add::<Files>).delete(remove::<Files>),
        )
        .with_state(serve(state, Files(store())));
    let functions = Router::new()
        .route(
            "/api/personas/{persona_id}/functions",
            post(add::<Functions>).delete(remove::<Functions>),
        )
        .with_state(serve(state, Functions(store())));
    let notes = Router::new()
        .route(
            "/api/personas/{persona_id}/notes/{note_id}",
            post(add::<Uses>).delete(delete::<Uses>),
        )
        .with_state(serve(state, Uses(store(), Used::Note)));
    let decisions = Router::new()
        .route(
            "/api/personas/{persona_id}/decisions/{decision_id}",
            post(add::<Uses>).delete(delete::<Uses>),
        )
        .with_state(serve(state, Uses(store(), Used::Decision)));
    let skills = Router::new()
        .route(
            "/api/personas/{persona_id}/skills/{skill_id}",
            post(act::<Link>).delete(delete::<Link>),
        )
        .with_state(serve(state, Link(store(), To::Skill)));
    let protocols = Router::new()
        .route(
            "/api/personas/{persona_id}/protocols/{protocol_id}",
            post(act::<Link>).delete(delete::<Link>),
        )
        .with_state(serve(state, Link(store(), To::Protocol)));
    let parents = Router::new()
        .route(
            "/api/personas/{persona_id}/extends/{parent_persona_id}",
            post(act::<Link>).delete(delete::<Link>),
        )
        .with_state(serve(state, Link(store(), To::Parent)));
    let scope = Router::new()
        .route(
            "/api/personas/{persona_id}/feature-graphs/{feature_graph_id}",
            post(act::<Link>).delete(delete::<Link>),
        )
        .with_state(serve(state, Link(store(), To::FeatureGraph)));
    let routes = personas
        .merge(import)
        .merge(global)
        .merge(of_file)
        .merge(from_code)
        .merge(upkeep)
        .merge(whole)
        .merge(package)
        .merge(activation)
        .merge(files)
        .merge(functions)
        .merge(notes)
        .merge(decisions)
        .merge(skills)
        .merge(protocols)
        .merge(parents)
        .merge(scope);
    vec![Entity::new("persona", "personas", routes)]
}

fn event(persona: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Persona, action, persona.to_string())
}

fn made(persona: &PersonaNode) -> CrudEvent {
    let told = event(persona.id, CrudAction::Created).with_payload(json!({
        "name": persona.name,
        "project_id": persona.project_id,
        "origin": format!("{:?}", persona.origin),
    }));
    told.in_project(persona.project_id)
}

/// The persona that a path names.
async fn named(store: &dyn GraphStore, id: Uuid) -> Result<PersonaNode> {
    let found = store.get_persona(id).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Persona {id} not found")))
}

/// One that nobody has used yet.
fn new_persona(project: Option<Uuid>, name: String, origin: PersonaOrigin) -> PersonaNode {
    PersonaNode {
        id: Uuid::new_v4(),
        project_id: project,
        name,
        description: String::new(),
        status: PersonaStatus::Emerging,
        complexity_default: None,
        timeout_secs: None,
        max_cost_usd: None,
        model_preference: None,
        system_prompt_override: None,
        energy: 0.5,
        cohesion: 0.0,
        activation_count: 0,
        success_rate: 0.0,
        avg_duration_secs: 0.0,
        last_activated: None,
        energy_boost_accumulated: 0.0,
        energy_history: vec![],
        origin,
        created_at: Utc::now(),
        updated_at: None,
    }
}

// ============================================================================
// What they are
// ============================================================================

const MAX_NAME_LEN: usize = 200;
const MAX_DESCRIPTION_LEN: usize = 10_000;
const MAX_SYSTEM_PROMPT_LEN: usize = 50_000;

/// What a request says of a persona in words.
fn check(name: Option<&str>, description: Option<&str>, prompt: Option<&str>) -> Result<()> {
    if let Some(name) = name {
        said("name", name)?;
        within("name", name, MAX_NAME_LEN)?;
    }
    if let Some(description) = description {
        within("description", description, MAX_DESCRIPTION_LEN)?;
    }
    if let Some(prompt) = prompt {
        within("system_prompt_override", prompt, MAX_SYSTEM_PROMPT_LEN)?;
    }
    Ok(())
}

struct Personas(Arc<dyn GraphStore>);

impl Resource for Personas {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for listing personas: those of a project, or those of the projects of a workspace and of none
#[derive(Deserialize)]
struct Wanted {
    project_id: Option<Uuid>,
    workspace_slug: Option<String>,
    status: Option<String>,
    /// `knows`: with how much each knows.
    with: Option<String>,
    /// `search` is in the name or in the description; `sort_by=status` puts first those that serve.
    #[serde(flatten)]
    page: PaginationParams,
    search: Option<String>,
}

/// A persona in a list.
#[derive(Serialize)]
struct Listed {
    #[serde(flatten)]
    persona: PersonaNode,
    #[serde(skip_serializing_if = "Option::is_none")]
    knows: Option<Knows>,
}

impl List for Personas {
    type Filter = Wanted;
    type Answer = PaginatedResponse<Listed>;

    async fn list(&self, _: (), wanted: Wanted) -> Result<PaginatedResponse<Listed>> {
        let page = &wanted.page;
        page.validate().map_err(AppError::BadRequest)?;
        let status = wanted.status.as_deref().map(str::parse).transpose();
        let status = status.map_err(AppError::BadRequest)?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let store = &*self.0;
        let projects = match (wanted.project_id, &wanted.workspace_slug) {
            (Some(project), _) => vec![project],
            (None, Some(slug)) => {
                let workspace = workspace(store, slug).await?;
                let projects = store.list_workspace_projects(workspace.id).await?;
                projects.into_iter().map(|project| project.id).collect()
            }
            (None, None) => {
                let why = "project_id or workspace_slug is required";
                return Err(AppError::BadRequest(why.into()));
            }
        };
        let among = PersonasWanted {
            projects: &projects,
            global: wanted.project_id.is_none(),
            status,
            words: wanted.search.as_deref().unwrap_or_default().trim(),
            by_status: page.sort_by.as_deref() == Some("status"),
        };
        let (personas, total) = store.list_personas_among(&among, limit, offset).await?;
        let mut known = match wanted.with.as_deref() {
            Some("knows") => {
                let ids: Vec<Uuid> = personas.iter().map(|persona| persona.id).collect();
                store.what_personas_know(&ids).await?
            }
            _ => HashMap::new(),
        };
        let listed = personas.into_iter().map(|persona| Listed {
            knows: known.remove(&persona.id),
            persona,
        });
        Ok(PaginatedResponse::new(
            listed.collect(),
            total,
            limit,
            offset,
        ))
    }
}

/// Request to create a persona
#[derive(Deserialize)]
struct CreatePersonaBody {
    /// None: for all the projects.
    project_id: Option<Uuid>,
    name: String,
    #[serde(default)]
    description: String,
    complexity_default: Option<String>,
    timeout_secs: Option<u64>,
    max_cost_usd: Option<f64>,
    model_preference: Option<String>,
    system_prompt_override: Option<String>,
    origin: Option<String>,
}

impl Create for Personas {
    type Request = CreatePersonaBody;
    type Answer = PersonaNode;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: CreatePersonaBody) -> Result<Written<PersonaNode>> {
        let prompt = req.system_prompt_override.as_deref();
        check(Some(&req.name), Some(&req.description), prompt)?;
        let origin = req.origin.as_deref().map(str::parse).transpose();
        let origin = origin.map_err(AppError::BadRequest)?;
        let persona = PersonaNode {
            description: req.description,
            complexity_default: req.complexity_default,
            timeout_secs: req.timeout_secs,
            max_cost_usd: req.max_cost_usd,
            model_preference: req.model_preference,
            system_prompt_override: req.system_prompt_override,
            ..new_persona(
                req.project_id,
                req.name,
                origin.unwrap_or(PersonaOrigin::Manual),
            )
        };
        self.0.create_persona(&persona).await?;
        Ok(Written {
            events: vec![made(&persona)],
            answer: persona,
        })
    }
}

impl Read for Personas {
    type Filter = NoFilter;
    type Answer = PersonaNode;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<PersonaNode> {
        named(&*self.0, id).await
    }
}

/// Request to change a persona: what is told changes, the rest stays. How it works can be told `null`: it goes back to
/// what is usual
#[derive(Deserialize)]
struct UpdatePersonaBody {
    name: Option<String>,
    description: Option<String>,
    status: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    complexity_default: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    timeout_secs: Option<Option<u64>>,
    #[serde(default, deserialize_with = "double_option")]
    max_cost_usd: Option<Option<f64>>,
    #[serde(default, deserialize_with = "double_option")]
    model_preference: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    system_prompt_override: Option<Option<String>>,
    energy: Option<f64>,
    cohesion: Option<f64>,
}

impl Update for Personas {
    type Request = UpdatePersonaBody;
    type Answer = PersonaNode;

    async fn update(&self, id: Uuid, req: UpdatePersonaBody) -> Result<Written<PersonaNode>> {
        let before = named(&*self.0, id).await?;
        let (name, description) = (req.name.as_deref(), req.description.as_deref());
        let prompt = req.system_prompt_override.as_ref();
        check(name, description, prompt.and_then(Option::as_deref))?;
        let status = req.status.as_deref().map(str::parse).transpose();
        let status = status.map_err(AppError::BadRequest)?;
        let from_0_to_1 = |told: Option<f64>, was: f64| told.map_or(was, |v| v.clamp(0.0, 1.0));
        let now = PersonaNode {
            name: req.name.unwrap_or(before.name),
            description: req.description.unwrap_or(before.description),
            status: status.unwrap_or(before.status),
            complexity_default: req.complexity_default.unwrap_or(before.complexity_default),
            timeout_secs: req.timeout_secs.unwrap_or(before.timeout_secs),
            max_cost_usd: req.max_cost_usd.unwrap_or(before.max_cost_usd),
            model_preference: req.model_preference.unwrap_or(before.model_preference),
            system_prompt_override: req
                .system_prompt_override
                .unwrap_or(before.system_prompt_override),
            energy: from_0_to_1(req.energy, before.energy),
            cohesion: from_0_to_1(req.cohesion, before.cohesion),
            updated_at: Some(Utc::now()),
            ..before
        };
        self.0.update_persona(&now).await?;

        let told = match before.status == now.status {
            true => event(id, CrudAction::Updated).with_payload(json!({
                "name": now.name, "energy": now.energy, "cohesion": now.cohesion,
            })),
            false => event(id, CrudAction::StatusChanged).with_payload(json!({
                "old_status": format!("{:?}", before.status),
                "new_status": format!("{:?}", now.status),
            })),
        };
        Ok(Written {
            events: vec![told.in_project(now.project_id)],
            answer: now,
        })
    }
}

impl Delete for Personas {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        match self.0.delete_persona(id).await? {
            true => Ok(event(id, CrudAction::Deleted)),
            false => Err(AppError::NotFound(format!("Persona {id} not found"))),
        }
    }
}

/// Those that are of no project.
struct Global(Arc<dyn GraphStore>);

impl Resource for Global {
    type Parent = ();
    type Id = Uuid;
}

impl List for Global {
    type Filter = NoFilter;
    type Answer = Vec<PersonaNode>;

    async fn list(&self, _: (), _: NoFilter) -> Result<Vec<PersonaNode>> {
        Ok(self.0.list_global_personas().await?)
    }
}

// ============================================================================
// What they know, what they use, who they take after
// ============================================================================

/// All of it.
struct ItsSubgraph(Arc<dyn GraphStore>);

impl Resource for ItsSubgraph {
    type Parent = ();
    /// A persona.
    type Id = Uuid;
}

impl Read for ItsSubgraph {
    type Filter = NoFilter;
    type Answer = PersonaSubgraph;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<PersonaSubgraph> {
        named(&*self.0, id).await?;
        Ok(self.0.get_persona_subgraph(id).await?)
    }
}

fn linked(persona: Uuid, kind: EntityType, id: &str) -> CrudEvent {
    event(persona, CrudAction::Linked).with_related(kind, id)
}

fn unlinked(persona: Uuid, kind: EntityType, id: &str) -> CrudEvent {
    event(persona, CrudAction::Unlinked).with_related(kind, id)
}

fn whole() -> f64 {
    1.0
}

/// The files that a persona knows.
struct Files(Arc<dyn GraphStore>);

impl Resource for Files {
    /// A persona.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to say that a persona knows a file, or no longer does
#[derive(Deserialize)]
struct KnownFile {
    file_path: String,
    /// How well, from 0 to 1.
    #[serde(default = "whole")]
    weight: f64,
}

impl Add for Files {
    type Request = KnownFile;

    async fn add(&self, persona: Uuid, known: KnownFile) -> Result<Vec<CrudEvent>> {
        let (path, weight) = (&known.file_path, known.weight.clamp(0.0, 1.0));
        said("file_path", path)?;
        there(&*self.0, &[(Thing::Persona, persona)]).await?;
        self.0.add_persona_file(persona, path, weight).await?;
        Ok(vec![linked(persona, EntityType::Resource, path)])
    }
}

impl Remove for Files {
    type Request = KnownFile;

    async fn remove(&self, persona: Uuid, known: KnownFile) -> Result<CrudEvent> {
        let path = &known.file_path;
        self.0.remove_persona_file(persona, path).await?;
        Ok(unlinked(persona, EntityType::Resource, path))
    }
}

/// The functions that a persona knows.
struct Functions(Arc<dyn GraphStore>);

impl Resource for Functions {
    /// A persona.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to say that a persona knows a function, or no longer does
#[derive(Deserialize)]
struct KnownFunction {
    function_name: String,
    /// How well, from 0 to 1.
    #[serde(default = "whole")]
    weight: f64,
}

impl Add for Functions {
    type Request = KnownFunction;

    async fn add(&self, persona: Uuid, known: KnownFunction) -> Result<Vec<CrudEvent>> {
        let (name, weight) = (&known.function_name, known.weight.clamp(0.0, 1.0));
        said("function_name", name)?;
        there(&*self.0, &[(Thing::Persona, persona)]).await?;
        self.0.add_persona_function(persona, name, weight).await?;
        Ok(vec![linked(persona, EntityType::Resource, name)])
    }
}

impl Remove for Functions {
    type Request = KnownFunction;

    async fn remove(&self, persona: Uuid, known: KnownFunction) -> Result<CrudEvent> {
        let name = &known.function_name;
        self.0.remove_persona_function(persona, name).await?;
        Ok(unlinked(persona, EntityType::Resource, name))
    }
}

/// What a persona uses: how much counts.
struct Uses(Arc<dyn GraphStore>, Used);

#[derive(Clone, Copy)]
enum Used {
    Note,
    Decision,
}

impl Resource for Uses {
    /// The persona, and what it uses.
    type Parent = (Uuid, Uuid);
    type Id = (Uuid, Uuid);
}

#[derive(Deserialize)]
struct HowMuch {
    #[serde(default = "whole")]
    weight: f64,
}

impl Uses {
    fn kind(&self) -> EntityType {
        match self.1 {
            Used::Note => EntityType::Note,
            Used::Decision => EntityType::Decision,
        }
    }
}

impl Add for Uses {
    type Request = HowMuch;

    async fn add(&self, (persona, id): (Uuid, Uuid), req: HowMuch) -> Result<Vec<CrudEvent>> {
        let weight = req.weight.clamp(0.0, 1.0);
        let used = match self.1 {
            Used::Note => Thing::Note,
            Used::Decision => Thing::Decision,
        };
        there(&*self.0, &[(Thing::Persona, persona), (used, id)]).await?;
        match self.1 {
            Used::Note => self.0.add_persona_note(persona, id, weight).await?,
            Used::Decision => self.0.add_persona_decision(persona, id, weight).await?,
        }
        Ok(vec![linked(persona, self.kind(), &id.to_string())])
    }
}

impl Delete for Uses {
    async fn delete(&self, (persona, id): (Uuid, Uuid)) -> Result<CrudEvent> {
        match self.1 {
            Used::Note => self.0.remove_persona_note(persona, id).await?,
            Used::Decision => self.0.remove_persona_decision(persona, id).await?,
        }
        Ok(unlinked(persona, self.kind(), &id.to_string()))
    }
}

/// What a persona is linked to, and that is all there is to say.
struct Link(Arc<dyn GraphStore>, To);

#[derive(Clone, Copy)]
enum To {
    Skill,
    Protocol,
    /// The persona that it takes after.
    Parent,
    /// The part of the code that it is for: one at most.
    FeatureGraph,
}

impl Resource for Link {
    type Parent = ();
    /// The persona, and what it is linked to.
    type Id = (Uuid, Uuid);
}

impl Link {
    fn kind(&self) -> EntityType {
        match self.1 {
            To::Skill => EntityType::Skill,
            To::Protocol => EntityType::Protocol,
            To::Parent => EntityType::Persona,
            To::FeatureGraph => EntityType::FeatureGraph,
        }
    }
}

impl Act for Link {
    type Answer = StatusCode;

    async fn act(&self, (persona, id): (Uuid, Uuid)) -> Result<Written<StatusCode>> {
        let store = &self.0;
        let to = match self.1 {
            To::Skill => Thing::Skill,
            To::Protocol => Thing::Protocol,
            To::Parent => Thing::Persona,
            To::FeatureGraph => Thing::FeatureGraph,
        };
        there(&**store, &[(Thing::Persona, persona), (to, id)]).await?;
        match self.1 {
            To::Skill => store.add_persona_skill(persona, id).await?,
            To::Protocol => store.add_persona_protocol(persona, id).await?,
            To::Parent if persona == id => {
                let never = "A persona cannot extend itself";
                return Err(AppError::BadRequest(never.into()));
            }
            To::Parent => store.add_persona_extends(persona, id).await?,
            To::FeatureGraph => store.set_persona_feature_graph(persona, id).await?,
        }
        Ok(Written {
            answer: StatusCode::NO_CONTENT,
            events: vec![linked(persona, self.kind(), &id.to_string())],
        })
    }
}

impl Delete for Link {
    async fn delete(&self, (persona, id): (Uuid, Uuid)) -> Result<CrudEvent> {
        let store = &self.0;
        match self.1 {
            To::Skill => store.remove_persona_skill(persona, id).await?,
            To::Protocol => store.remove_persona_protocol(persona, id).await?,
            To::Parent => store.remove_persona_extends(persona, id).await?,
            To::FeatureGraph => store.remove_persona_feature_graph(persona).await?,
        }
        Ok(unlinked(persona, self.kind(), &id.to_string()))
    }
}

/// Who knows a file.
struct ForFile(Arc<dyn GraphStore>);

impl Resource for ForFile {
    type Parent = ();
    type Id = Uuid;
}

/// Query parameters for the personas that know a file
#[derive(Deserialize)]
struct FindForFileQuery {
    file_path: String,
    project_id: Uuid,
}

#[derive(Serialize)]
struct PersonaMatch {
    persona: PersonaNode,
    weight: f64,
}

/// The ones that know the file, or that are for the part of the code where it is. When there is none, the one that knows
/// two files or more of its directory: a hook that gives a persona to an agent goes the same way.
impl List for ForFile {
    type Filter = FindForFileQuery;
    type Answer = Vec<PersonaMatch>;

    async fn list(&self, _: (), of: FindForFileQuery) -> Result<Vec<PersonaMatch>> {
        let (path, project) = (&of.file_path, of.project_id);
        let known = self.0.find_personas_for_file(path, project).await?;
        if !known.is_empty() {
            let known = known.into_iter();
            return Ok(known
                .map(|(persona, weight)| PersonaMatch { persona, weight })
                .collect());
        }

        let mut entries: HashMap<_, Vec<_>> = HashMap::new();
        for (persona, path, weight) in self.0.get_all_persona_knows(project).await? {
            let knows = (
                persona.id,
                persona.name,
                weight,
                PersonaMatchSource::DirectKnows,
            );
            entries.entry(path).or_default().push(knows);
        }
        let index = PersonaFileIndex {
            dir_index: SkillActivationHook::build_dir_index(&entries),
            entries,
            loaded_at: Instant::now(),
        };
        let near = SkillActivationHook::directory_prefix_match(&index, path, 2);
        let Some((id, _, weight)) = near else {
            return Ok(Vec::new());
        };
        let persona = self.0.get_persona(id).await?;
        let near = persona.map(|persona| PersonaMatch { persona, weight });
        Ok(near.into_iter().collect())
    }
}

// ============================================================================
// What an agent is given of one
// ============================================================================

struct Activation(Arc<dyn GraphStore>);

impl Resource for Activation {
    type Parent = ();
    /// A persona.
    type Id = Uuid;
}

#[derive(Serialize)]
struct PersonaActivation {
    persona_id: Uuid,
    persona_name: String,
    /// To be put in a system prompt.
    rendered_context: String,
    notes_count: usize,
    decisions_count: usize,
    files: Vec<String>,
    functions: Vec<String>,
}

/// The notes and the decisions that a persona uses, as they are now, each with its weight. What is gone is left out.
async fn used(
    store: &dyn GraphStore,
    by: &PersonaSubgraph,
) -> Result<(Vec<(Note, f64)>, Vec<(DecisionNode, f64)>)> {
    let (mut notes, mut decisions) = (Vec::new(), Vec::new());
    for uses in &by.notes {
        if let Ok(id) = uses.entity_id.parse() {
            let note = store.get_note(id).await?;
            notes.extend(note.map(|note| (note, uses.weight)));
        }
    }
    for uses in &by.decisions {
        if let Ok(id) = uses.entity_id.parse() {
            let decision = store.get_decision(id).await?;
            decisions.extend(decision.map(|decision| (decision, uses.weight)));
        }
    }
    Ok((notes, decisions))
}

/// A part of a prompt, when there is something to say.
fn section(title: &str, lines: impl IntoIterator<Item = String>) -> String {
    let lines: String = lines
        .into_iter()
        .map(|line| format!("- {line}\n"))
        .collect();
    match lines.is_empty() {
        true => String::new(),
        false => format!("## {title}\n{lines}\n"),
    }
}

impl Act for Activation {
    type Answer = Json<PersonaActivation>;

    async fn act(&self, id: Uuid) -> Result<Written<Json<PersonaActivation>>> {
        let persona = named(&*self.0, id).await?;
        let subgraph = self.0.get_persona_subgraph(id).await?;
        let (notes, decisions) = used(&*self.0, &subgraph).await?;
        let known = |of: Vec<PersonaWeightedRelation>| -> Vec<String> {
            of.into_iter().map(|known| known.entity_id).collect()
        };
        let (files, functions) = (known(subgraph.files), known(subgraph.functions));

        let mut context = format!("# Persona: {}\n", persona.name);
        if !persona.description.is_empty() {
            context += &format!("{}\n", persona.description);
        }
        context.push('\n');
        if let Some(prompt) = &persona.system_prompt_override {
            context += &format!("## System Prompt Override\n{prompt}\n\n");
        }
        context += &section("Known Files", files.iter().cloned());
        context += &section("Known Functions", functions.iter().cloned());
        let of_note = |(note, weight): &(Note, f64)| {
            let (kind, importance) = (&note.note_type, &note.importance);
            format!("[{kind} | {importance} | w={weight:.1}] {}", note.content)
        };
        context += &section("Notes", notes.iter().map(of_note));
        let of_decision = |(decision, weight): &(DecisionNode, f64)| {
            let chosen = decision.chosen_option.as_deref().unwrap_or("n/a");
            let (what, why) = (&decision.description, &decision.rationale);
            format!("[decision | w={weight:.1}] {what} — rationale: {why} — chosen: {chosen}")
        };
        context += &section("Decisions", decisions.iter().map(of_decision));

        let answer = Json(PersonaActivation {
            persona_id: id,
            persona_name: persona.name.clone(),
            rendered_context: context,
            notes_count: notes.len(),
            decisions_count: decisions.len(),
            files,
            functions,
        });
        // The agent has it all the same when it cannot be counted.
        let counted = PersonaNode {
            activation_count: persona.activation_count + 1,
            last_activated: Some(Utc::now()),
            updated_at: Some(Utc::now()),
            ..persona
        };
        if let Err(error) = self.0.update_persona(&counted).await {
            tracing::warn!(persona = %id, %error, "An activation of a persona is not counted");
        }
        Ok(Written {
            answer,
            events: Vec::new(),
        })
    }
}

// ============================================================================
// From one project to another
// ============================================================================

struct Package(Arc<dyn GraphStore>);

impl Resource for Package {
    type Parent = ();
    /// A persona.
    type Id = Uuid;
}

/// Query parameters for the package of a persona
#[derive(Deserialize)]
struct ExportPersonaQuery {
    source_project_name: Option<String>,
}

/// What it uses goes with it, in full, and the names of its skills. The files and the functions that it knows are of its
/// project: they stay.
impl Read for Package {
    type Filter = ExportPersonaQuery;
    type Answer = PersonaPackage;

    async fn read(&self, id: Uuid, from: ExportPersonaQuery) -> Result<PersonaPackage> {
        let persona = named(&*self.0, id).await?;
        let subgraph = self.0.get_persona_subgraph(id).await?;
        let (notes, decisions) = used(&*self.0, &subgraph).await?;
        let mut skill_names = Vec::new();
        for masters in &subgraph.skills {
            if let Ok(id) = masters.entity_id.parse() {
                let skill = self.0.get_skill(id).await?;
                skill_names.extend(skill.map(|skill| skill.name));
            }
        }
        let notes = notes.into_iter().map(|(note, weight)| PortablePersonaNote {
            note_type: note.note_type.to_string(),
            content: note.content,
            importance: note.importance.to_string(),
            tags: note.tags,
            weight,
        });
        let decisions = decisions.into_iter();
        let decisions = decisions.map(|(decision, weight)| PortablePersonaDecision {
            description: decision.description,
            rationale: decision.rationale,
            chosen_option: decision.chosen_option.unwrap_or_default(),
            weight,
        });
        Ok(PersonaPackage {
            schema_version: 1,
            persona: PortablePersona {
                name: persona.name,
                description: persona.description,
                complexity_default: persona.complexity_default,
                timeout_secs: persona.timeout_secs,
                max_cost_usd: persona.max_cost_usd,
                model_preference: persona.model_preference,
                system_prompt_override: persona.system_prompt_override,
                energy: persona.energy,
                cohesion: persona.cohesion,
                activation_count: persona.activation_count,
                success_rate: persona.success_rate,
            },
            notes: notes.collect(),
            decisions: decisions.collect(),
            skill_names,
            source: Some(PersonaPackageSource {
                project_name: from.source_project_name,
                exported_at: Utc::now(),
            }),
        })
    }
}

struct Import(OrchestratorState);

/// Request to bring a package to a project
#[derive(Deserialize)]
struct ImportPersonaBody {
    project_id: Uuid,
    package: PersonaPackage,
    /// When the project has a persona of this name: `skip` answers that one, and is what is done when nothing is told;
    /// `replace` deletes it first; anything else makes a second one.
    conflict_strategy: Option<String>,
}

/// `POST` of a package: 201 when it makes a persona, 200 when there is one already. What the persona knows is found by
/// the search, as if it had been written here.
async fn import(
    State(served): State<Served<Import>>,
    Json(req): Json<ImportPersonaBody>,
) -> Result<(StatusCode, Json<PersonaImportResult>)> {
    let orchestrator = &served.resource.0.orchestrator;
    let store = orchestrator.neo4j();
    let (project, package) = (req.project_id, req.package);
    let Some(home) = store.get_project(project).await? else {
        return Err(AppError::NotFound(format!("Project {project} not found")));
    };
    let (there, _) = store.list_personas(project, None, 1000, 0).await?;
    let same = there.into_iter().find(|p| p.name == package.persona.name);
    if let Some(same) = same {
        match req.conflict_strategy.as_deref().unwrap_or("skip") {
            "skip" => {
                let there = PersonaImportResult {
                    persona_id: same.id,
                    persona_name: same.name,
                    notes_imported: 0,
                    decisions_imported: 0,
                    skills_linked: 0,
                };
                return Ok((StatusCode::OK, Json(there)));
            }
            "replace" => {
                store.delete_persona(same.id).await?;
                served.tell([event(same.id, CrudAction::Deleted)]);
            }
            _ => {}
        }
    }

    let of = package.persona;
    let persona = PersonaNode {
        description: of.description,
        complexity_default: of.complexity_default,
        timeout_secs: of.timeout_secs,
        max_cost_usd: of.max_cost_usd,
        model_preference: of.model_preference,
        system_prompt_override: of.system_prompt_override,
        energy: of.energy,
        cohesion: of.cohesion,
        ..new_persona(Some(project), of.name, PersonaOrigin::Imported)
    };
    store.create_persona(&persona).await?;
    served.tell([made(&persona)]);

    let mut brought = PersonaImportResult {
        persona_id: persona.id,
        persona_name: persona.name,
        notes_imported: 0,
        decisions_imported: 0,
        skills_linked: 0,
    };
    let mut notes = Vec::with_capacity(package.notes.len());
    for note in package.notes {
        let kind = note.note_type.parse().unwrap_or(NoteType::Observation);
        let by = "persona-import".to_string();
        let mut made = Note::new(Some(project), kind, note.content, by);
        made.importance = note.importance.parse().unwrap_or(NoteImportance::Medium);
        made.tags = note.tags;
        store.create_note(&made).await?;
        store
            .add_persona_note(persona.id, made.id, note.weight)
            .await?;
        brought.notes_imported += 1;
        notes.push(made);
    }
    orchestrator.note_manager().introduce(notes).await;
    for decision in package.decisions {
        let made = DecisionNode {
            id: Uuid::new_v4(),
            description: decision.description,
            rationale: decision.rationale,
            alternatives: vec![],
            chosen_option: Some(decision.chosen_option),
            decided_by: "persona-import".to_string(),
            decided_at: Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        store.create_decision_global(&made, Some(project)).await?;
        store
            .add_persona_decision(persona.id, made.id, decision.weight)
            .await?;
        served.tell(orchestrator.plan_manager().introduce(&made, &home).await);
        brought.decisions_imported += 1;
    }
    // Those of the project that go by the same name.
    let (skills, _) = store.list_skills(Some(project), None, 1000, 0).await?;
    for name in &package.skill_names {
        if let Some(skill) = skills.iter().find(|skill| skill.name == *name) {
            store.add_persona_skill(persona.id, skill.id).await?;
            brought.skills_linked += 1;
        }
    }
    Ok((StatusCode::CREATED, Json(brought)))
}

// ============================================================================
// From the code of a project
// ============================================================================

struct FromCode(Arc<dyn GraphStore>);

impl Resource for FromCode {
    type Parent = ();
    type Id = Uuid;
}

/// Request to make a persona of a part of the code
#[derive(Deserialize)]
struct AutoBuildPersonaBody {
    project_id: Uuid,
    name: String,
    #[serde(default)]
    description: String,
    /// The files whose path has all that is between the `*`, whatever the case.
    file_pattern: Option<String>,
    /// A function: it, and those that it calls.
    entry_function: Option<String>,
    /// How far the calls are followed: 3 when it is not told.
    depth: Option<usize>,
    /// Files that the analysis of the code put together, as `/api/personas/detect` proposes them.
    community_id: Option<i64>,
}

impl Create for FromCode {
    type Request = AutoBuildPersonaBody;
    type Answer = PersonaNode;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: AutoBuildPersonaBody) -> Result<Written<PersonaNode>> {
        check(Some(&req.name), Some(&req.description), None)?;
        let (pattern, entry) = (req.file_pattern.as_deref(), req.entry_function.as_deref());
        if pattern.is_none() && entry.is_none() && req.community_id.is_none() {
            let why = "at least one of file_pattern, entry_function or community_id is required";
            return Err(AppError::BadRequest(why.into()));
        }
        let project = req.project_id;
        let of_community = match req.community_id {
            None => vec![],
            Some(id) => {
                let files = self.0.get_community_files(project, id).await?;
                if files.is_empty() {
                    let why = format!("the project has no community {id}");
                    return Err(AppError::NotFound(why));
                }
                files
            }
        };
        let described = match req.description.is_empty() {
            true => {
                let from = pattern.map(|p| format!(" from pattern '{p}'"));
                let and = entry.map(|f| format!(" + entry '{f}'"));
                let of = req.community_id.map(|id| format!(" of community {id}"));
                let all = [of, from, and].into_iter().flatten();
                format!("Auto-built persona{}", all.collect::<String>())
            }
            false => req.description,
        };
        let persona = PersonaNode {
            description: described,
            ..new_persona(Some(project), req.name, PersonaOrigin::AutoBuild)
        };
        self.0.create_persona(&persona).await?;

        for path in of_community {
            self.0.add_persona_file(persona.id, &path, 1.0).await?;
        }
        if let Some(pattern) = pattern {
            let pattern = pattern.to_lowercase();
            let has_it = |path: &str| {
                let path = path.to_lowercase();
                pattern.split('*').all(|part| path.contains(part))
            };
            for path in self.0.get_project_file_paths(project).await? {
                if has_it(&path) {
                    self.0.add_persona_file(persona.id, &path, 1.0).await?;
                }
            }
        }
        if let Some(entry) = entry {
            let depth = req.depth.unwrap_or(3) as u32;
            for called in self.0.get_callees(entry, depth).await? {
                self.0
                    .add_persona_function(persona.id, &called.name, 0.8)
                    .await?;
            }
            self.0.add_persona_function(persona.id, entry, 1.0).await?;
        }
        Ok(Written {
            events: vec![made(&persona)],
            answer: persona,
        })
    }
}

/// Query parameters of what is done for a whole project
#[derive(Deserialize)]
struct OfProject {
    project_id: Uuid,
}

/// The personas that the communities of the code suggest. None is made.
#[derive(Serialize)]
struct Proposals {
    proposals: Vec<PersonaProposal>,
    count: usize,
    project_id: Uuid,
}

impl Run for FromCode {
    type Filter = OfProject;
    type Answer = Proposals;

    async fn run(&self, _: (), of: OfProject) -> Result<Proposals> {
        let proposals = self.0.detect_personas(of.project_id).await?;
        Ok(Proposals {
            count: proposals.len(),
            proposals,
            project_id: of.project_id,
        })
    }
}

/// What the personas of a project know fades when nobody uses it: this makes it so, and says how they are.
struct Upkeep(Arc<dyn GraphStore>);

impl Resource for Upkeep {
    type Parent = ();
    type Id = ();
}

impl Run for Upkeep {
    type Filter = OfProject;
    type Answer = Value;

    async fn run(&self, _: (), of: OfProject) -> Result<Value> {
        let project = of.project_id;
        let (decayed, pruned, updated) = self.0.maintain_personas(project).await?;
        Ok(json!({
            "decayed": decayed, "pruned": pruned, "cohesion_updated": updated, "project_id": project,
        }))
    }
}

/// Query parameters for the health of the personas of a project: one or the other
#[derive(Deserialize)]
struct WhichProject {
    project_id: Option<Uuid>,
    project_slug: Option<String>,
}

impl Read for Upkeep {
    type Filter = WhichProject;
    type Answer = LearningHealthReport;

    async fn read(&self, _: (), of: WhichProject) -> Result<LearningHealthReport> {
        let project = match (of.project_id, of.project_slug) {
            (Some(id), _) => id,
            (None, Some(slug)) => {
                let found = self.0.get_project_by_slug(&slug).await?;
                let lost = || AppError::NotFound(format!("Project not found: {slug}"));
                found.ok_or_else(lost)?.id
            }
            (None, None) => {
                let why = "Either project_id or project_slug is required";
                return Err(AppError::BadRequest(why.into()));
            }
        };
        Ok(self.0.get_learning_health(project).await?)
    }
}
