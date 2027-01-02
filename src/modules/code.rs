//! What the code says: what is searched in it, what a file holds and what is linked to it, who calls a function, what a
//! type implements, and how it is all laid out.
//!
//! - `GET   /api/code/search`
//! - `GET   /api/projects/{slug}/code/search`
//! - `POST  /api/code/similar`
//! - `GET   /api/code/symbols/{*file_path}`
//! - `GET   /api/code/dependencies/{*file_path}`
//! - `GET   /api/code/references`
//! - `GET   /api/code/callgraph`
//! - `GET   /api/code/trait-impls`
//! - `GET   /api/code/type-traits`
//! - `GET   /api/code/impl-blocks`
//! - `GET   /api/code/class-hierarchy`
//! - `GET   /api/code/subclasses`
//! - `GET   /api/code/interface-implementors`
//! - `GET   /api/code/architecture`
//! - `GET   /api/projects/{slug}/code/map`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{BTreeMap, BTreeSet};

use axum::extract::{Path, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::future::try_join_all;
use po_contract::code::CodeMap;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use uuid::Uuid;

use super::projects::project;
use super::{workspace, Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::algorithms::into_ranked;
use crate::graph::cpu::run_cpu;
use crate::graph::layout::{LanguageStats, Layout, ModuleInfo};
use crate::graph::map::{self, Known};
use crate::graph::models::RankedList;
use crate::meilisearch::indexes::{CodeDocument, SearchHit};
use crate::neo4j::models::*;
use crate::neo4j::GraphStore;
use crate::orchestrator::Orchestrator;
use crate::parser::SupportedLanguage;
use crate::skills::project_resolver::graph_file_path;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "code",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let found = Router::new()
        .route("/api/code/search", get(search))
        .route("/api/projects/{slug}/code/search", get(search_in_project))
        .route("/api/code/similar", post(similar))
        .with_state(state.clone());
    let files = Router::new()
        .route("/api/code/symbols/{*file_path}", get(symbols))
        .route("/api/code/dependencies/{*file_path}", get(dependencies))
        .with_state(state.clone());
    let functions = Router::new()
        .route("/api/code/references", get(references))
        .route("/api/code/callgraph", get(calls))
        .with_state(state.clone());
    let types = Router::new()
        .route("/api/code/trait-impls", get(implementors))
        .route("/api/code/type-traits", get(traits))
        .route("/api/code/impl-blocks", get(impl_blocks))
        .route("/api/code/class-hierarchy", get(hierarchy))
        .route("/api/code/subclasses", get(subclasses))
        .route(
            "/api/code/interface-implementors",
            get(interface_implementors),
        )
        .with_state(state.clone());
    let layout = Router::new()
        .route("/api/code/architecture", get(architecture))
        .route("/api/projects/{slug}/code/map", get(from_above))
        .with_state(state.clone());
    vec![
        Entity::new("code_found", "codes_found", found),
        Entity::new("code_file", "code_files", files),
        Entity::new("code_function", "code_functions", functions),
        Entity::new("code_type", "code_types", types),
        Entity::new("code_layout", "code_layouts", layout),
    ]
}

pub(super) type Server = State<OrchestratorState>;
pub(super) type Answer<T> = Result<Json<T>>;

/// The project that a request names, if it names one.
pub(super) async fn asked(
    store: &dyn GraphStore,
    slug: &Option<String>,
) -> Result<Option<ProjectNode>> {
    match slug {
        Some(slug) => Ok(Some(project(store, slug).await?)),
        None => Ok(None),
    }
}

/// The projects that a request is about: one, those of a workspace, or, when it names neither, all of them: `None`.
async fn part(
    store: &dyn GraphStore,
    project_slug: &Option<String>,
    workspace_slug: &Option<String>,
) -> Result<Option<Vec<ProjectNode>>> {
    if let Some(project) = asked(store, project_slug).await? {
        return Ok(Some(vec![project]));
    }
    let Some(slug) = workspace_slug else {
        return Ok(None);
    };
    let workspace = workspace(store, slug).await?;
    Ok(Some(store.list_workspace_projects(workspace.id).await?))
}

/// A path as the graph keeps it: from the directory of its project, when it does not start from the root.
pub(super) async fn kept_at(
    code: &Orchestrator,
    project: &ProjectNode,
    path: &str,
) -> Result<String> {
    let policy = code.path_policy(project.id).await?;
    let root = project.expanded_root_path();
    Ok(graph_file_path(path, root.as_deref(), &policy))
}

/// The code that an answer keeps: that of a project, when the request names one.
struct Scope(Option<String>);

impl Scope {
    async fn of(code: &Orchestrator, slug: &Option<String>) -> Result<Self> {
        let Some(project) = asked(code.neo4j(), slug).await? else {
            return Ok(Self(None));
        };
        let policy = code.path_policy(project.id).await?;
        let root = policy.stored_root().trim_end_matches('/');
        Ok(Self(Some(format!("{root}/"))))
    }

    fn has(&self, path: &str) -> bool {
        self.0.as_ref().is_none_or(|root| path.starts_with(root))
    }

    /// Whether it keeps what says its `path`. What is of no file is of no project: it is kept.
    fn keeps(&self, said: &Value) -> bool {
        said["path"].as_str().is_none_or(|path| self.has(path))
    }
}

// ============================================================================
// What is searched
// ============================================================================

#[derive(Deserialize)]
struct Wanted {
    /// What is searched, by either name.
    query: Option<String>,
    q: Option<String>,
    /// 10 when it is not said, [`MOST_FOUND`] at most.
    limit: Option<usize>,
    language: Option<String>,
    /// In one project; when it is not said, in those of a workspace; when that is not either, everywhere.
    project_slug: Option<String>,
    workspace_slug: Option<String>,
    /// Under this directory, from the root or from that of the project.
    path_prefix: Option<String>,
}

const MOST_FOUND: usize = 100;

/// What answers the best, in these projects or everywhere.
async fn look(
    code: &Orchestrator,
    wanted: &Wanted,
    within: Option<Vec<ProjectNode>>,
) -> Result<Vec<SearchHit<CodeDocument>>> {
    let index = code.meili();
    let limit = wanted.limit.unwrap_or(10).min(MOST_FOUND);
    let missing = || AppError::BadRequest("missing field `query`: what is searched".to_string());
    let query = wanted.query.as_deref().or(wanted.q.as_deref());
    let (query, language) = (query.ok_or_else(missing)?, wanted.language.as_deref());
    let under = wanted.path_prefix.as_deref();
    let Some(projects) = within else {
        let everywhere = index.search_code_with_scores(query, limit, language, None, under);
        return Ok(everywhere.await?);
    };
    let in_each = projects.iter().map(|project| async move {
        let under = match under {
            Some(under) => Some(kept_at(code, project, under).await?),
            None => None,
        };
        let (slug, under) = (Some(project.slug.as_str()), under.as_deref());
        let found = index.search_code_with_scores(query, limit, language, slug, under);
        Result::Ok(found.await?)
    });
    let mut hits = try_join_all(in_each).await?.concat();
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(limit);
    Ok(hits)
}

#[derive(Serialize)]
struct Found {
    hits: Vec<SearchHit<CodeDocument>>,
    /// The same, with how far each is from the next.
    ranked: RankedList<CodeDocument>,
}

async fn search(State(state): Server, Query(wanted): Query<Wanted>) -> Answer<Found> {
    let code = &state.orchestrator;
    let within = part(code.neo4j(), &wanted.project_slug, &wanted.workspace_slug).await?;
    let hits = look(code, &wanted, within).await?;
    let scored: Vec<_> = hits.iter().map(|h| (h.document.clone(), h.score)).collect();
    let total = scored.len();
    let ranked = into_ranked(scored, total);
    Ok(Json(Found { hits, ranked }))
}

/// `GET /api/projects/{slug}/code/search`: the files alone.
async fn search_in_project(
    State(state): Server,
    Path(slug): Path<String>,
    Query(wanted): Query<Wanted>,
) -> Answer<Vec<CodeDocument>> {
    let code = &state.orchestrator;
    let within = Some(vec![project(code.neo4j(), &slug).await?]);
    let hits = look(code, &wanted, within).await?;
    Ok(Json(hits.into_iter().map(|hit| hit.document).collect()))
}

#[derive(Deserialize)]
struct Snippet {
    #[serde(alias = "code_snippet")]
    snippet: String,
    limit: Option<usize>,
    project_slug: Option<String>,
}

#[derive(Serialize)]
struct SimilarCode {
    path: String,
    /// The search knows files, not lines.
    line_start: u32,
    line_end: u32,
    /// The beginning of what the file says of itself.
    snippet: String,
    similarity: f64,
}

async fn similar(State(state): Server, Json(given): Json<Snippet>) -> Answer<Vec<SimilarCode>> {
    let project = asked(state.orchestrator.neo4j(), &given.project_slug).await?;
    let (slug, limit) = (
        project.map(|project| project.slug),
        given.limit.unwrap_or(5),
    );
    let index = state.orchestrator.meili();
    let hits = index.search_code_with_scores(&given.snippet, limit, None, slug.as_deref(), None);
    let similar = hits.await?.into_iter().map(|hit| SimilarCode {
        path: hit.document.path,
        line_start: 0,
        line_end: 0,
        snippet: hit.document.docstrings.chars().take(300).collect(),
        similarity: hit.score,
    });
    Ok(Json(similar.collect()))
}

// ============================================================================
// A file
// ============================================================================

#[derive(Deserialize)]
struct Whose {
    /// A path that does not start from the root is from the directory of this project.
    project_slug: Option<String>,
}

/// How many files are listed when a path names several.
const MOST_LISTED: usize = 6;

/// The file of the graph that a request names. In this order:
///
/// 1. for a path that does not start from the root, the file at this path in the directory of `project`;
/// 2. the file at the path as it is written;
/// 3. for a path that does not start from the root, the one file whose path ends with it, in `project` when it is
///    given. When several do, the answer is a 400 that lists them.
///
/// A file of 1 or 2 is of `project`, when it is given: with a directory inside that of another project, a path from the
/// outer one can name a file of the inner one. The answer is a 404 otherwise. To say that nothing depends on a file
/// that the graph does not have would be believed.
pub(super) async fn file_named(
    store: &dyn GraphStore,
    path: &str,
    project: Option<(Uuid, &str)>,
) -> Result<String> {
    let relative = !path.starts_with('/');
    let project_id = project.map(|(id, _)| id);
    let mut candidates: Vec<String> = Vec::new();
    if let (true, Some((_, root))) = (relative, project) {
        let expanded = crate::expand_tilde(root);
        candidates.push(format!("{}/{path}", expanded.trim_end_matches('/')));
    }
    candidates.push(path.to_string());

    let mut outside_project = false;
    for candidate in &candidates {
        if store.get_file(candidate).await?.is_none() {
            continue;
        }
        match project_id {
            Some(id) if !store.project_contains_file(id, candidate).await? => {
                outside_project = true;
            }
            _ => return Ok(candidate.clone()),
        }
    }

    if relative {
        let suffix = format!("/{}", path.trim_start_matches("./"));
        // One more than what is listed, to know whether the list is cut. The project is asked to the store: its files
        // could be after the first ones of the others.
        let most = MOST_LISTED + 1;
        let mut matches: Vec<String> = match project_id {
            Some(id) => {
                let of_project = store.find_project_files_by_path_suffix(id, &suffix, most);
                of_project.await?
            }
            None => {
                let anywhere = store.find_files_by_path_suffix(&suffix, most).await?;
                anywhere.into_iter().map(|(path, _)| path).collect()
            }
        };
        matches.sort();
        matches.dedup();
        match matches.len() {
            0 => {}
            1 => return Ok(matches.remove(0)),
            _ => {
                let cut = matches.len() > MOST_LISTED;
                matches.truncate(MOST_LISTED);
                return Err(AppError::BadRequest(format!(
                    "ambiguous target '{path}': it names several files of the graph ({}{}). \
                     Pass an absolute path, or project_slug with a path relative to the project root.",
                    matches.join(", "),
                    if cut { " (and others)" } else { "" }
                )));
            }
        }
    }

    if outside_project {
        return Err(AppError::NotFound(format!(
            "file not found in graph for this project: '{path}' is a file of the graph, but not of \
             this project (it lies under another project's root, or belongs to another project)."
        )));
    }
    Err(AppError::NotFound(format!(
        "file not found in graph: '{path}' (looked up as {}). Pass an absolute path, or \
         project_slug with a path relative to the project root; sync the project if the file is new.",
        candidates.join(", ")
    )))
}

async fn file(code: &Orchestrator, path: &str, whose: &Whose) -> Result<String> {
    let store = code.neo4j();
    let project = asked(store, &whose.project_slug).await?;
    let of = project.as_ref().map(|p| (p.id, p.root_path.as_str()));
    file_named(store, path, of).await
}

#[derive(Serialize)]
struct Symbols {
    path: String,
    language: String,
    functions: Vec<FunctionSummaryNode>,
    structs: Vec<StructSummaryNode>,
    traits: Vec<String>,
    enums: Vec<String>,
    imports: Vec<String>,
}

async fn symbols(
    State(state): Server,
    Path(path): Path<String>,
    Query(whose): Query<Whose>,
) -> Answer<Symbols> {
    let store = state.orchestrator.neo4j();
    let path = file(&state.orchestrator, &path, &whose).await?;
    let (language, functions, structs, names, imports) = tokio::try_join!(
        store.get_file_language(&path),
        store.get_file_functions_summary(&path),
        store.get_file_structs_summary(&path),
        store.get_file_symbol_names(&path),
        store.get_file_import_paths_list(&path),
    )?;
    Ok(Json(Symbols {
        path,
        language: language.unwrap_or_default(),
        functions,
        structs,
        traits: names.traits,
        enums: names.enums,
        imports,
    }))
}

#[derive(Serialize)]
struct Dependencies {
    imports: Vec<FileImportNode>,
    /// Those that import it themselves.
    imported_by: Vec<FileImportNode>,
    /// Those that a change to it may reach, three imports away at most.
    impact_radius: Vec<String>,
}

async fn dependencies(
    State(state): Server,
    Path(path): Path<String>,
    Query(whose): Query<Whose>,
) -> Answer<Dependencies> {
    let store = state.orchestrator.neo4j();
    let path = file(&state.orchestrator, &path, &whose).await?;
    let (imports, importers, impact_radius) = tokio::try_join!(
        store.get_file_direct_imports(&path),
        store.find_dependent_files(&path, 1, None),
        store.find_dependent_files(&path, 3, None),
    )?;
    let importer = |path: String| {
        let extension = path.rsplit_once('.').map_or("", |(_, extension)| extension);
        let language = SupportedLanguage::from_extension(extension);
        let language = language
            .map_or("", |language| language.as_str())
            .to_string();
        FileImportNode { path, language }
    };
    Ok(Json(Dependencies {
        imports,
        imported_by: importers.into_iter().map(importer).collect(),
        impact_radius,
    }))
}

// ============================================================================
// A function, or a symbol
// ============================================================================

#[derive(Deserialize)]
struct Symbol {
    symbol: String,
    limit: Option<usize>,
    project_slug: Option<String>,
}

#[derive(Serialize)]
struct References {
    references: Vec<SymbolReferenceNode>,
    /// The same, those that say the most first: a call, then an import of it, then one of the file that has it.
    ranked: RankedList<SymbolReferenceNode>,
}

async fn references(State(state): Server, Query(of): Query<Symbol>) -> Answer<References> {
    let store = state.orchestrator.neo4j();
    let project = asked(store, &of.project_slug)
        .await?
        .map(|project| project.id);
    let limit = of.limit.unwrap_or(20);
    let references = store.find_symbol_references(&of.symbol, limit, project);
    let references = references.await?;
    let says = |reference: &SymbolReferenceNode| match reference.reference_type.as_str() {
        "call" => 1.0,
        "import" => 0.7,
        _ => 0.3,
    };
    let scored: Vec<_> = references.iter().map(|r| (r.clone(), says(r))).collect();
    let total = scored.len();
    let ranked = into_ranked(scored, total);
    Ok(Json(References { references, ranked }))
}

/// Beyond, the ways through the calls are more than can be followed.
const FARTHEST: u32 = 5;

#[derive(Deserialize)]
struct Function {
    function: String,
    /// How many calls away: 2 when it is not said, [`FARTHEST`] at most.
    depth: Option<u32>,
    /// `callers`, `callees` or `both`.
    direction: Option<String>,
    project_slug: Option<String>,
}

#[derive(Serialize)]
struct Call {
    name: String,
    file_path: String,
    /// How sure the analysis is of it, and why.
    confidence: f64,
    reason: String,
}

#[derive(Default, Serialize)]
struct Calls {
    name: String,
    /// The first of the places where a function of this name is.
    file_path: String,
    line: u32,
    defined_in: Vec<FunctionPlaceNode>,
    depth: u32,
    callers: Vec<String>,
    callees: Vec<String>,
    /// Those that are one call away.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    caller_details: Vec<Call>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    callee_details: Vec<Call>,
}

/// Where the functions of this name are: one place at least. To say that nothing calls a function that the graph does not
/// have would be believed.
pub(super) async fn functions_named(
    store: &dyn GraphStore,
    name: &str,
    project: Option<&ProjectNode>,
) -> Result<Vec<FunctionPlaceNode>> {
    let places = store.find_functions(name, project.map(|p| p.id)).await?;
    if places.is_empty() {
        let of = project.map(|project| format!(" of project '{}'", project.slug));
        let why = format!("No function '{name}' in the code{}", of.unwrap_or_default());
        return Err(AppError::NotFound(why));
    }
    Ok(places)
}

async fn calls(State(state): Server, Query(of): Query<Function>) -> Answer<Calls> {
    let store = state.orchestrator.neo4j();
    let (callers, callees) = match of.direction.as_deref().unwrap_or("both") {
        "callers" => (true, false),
        "callees" => (false, true),
        "both" => (true, true),
        other => {
            let why = format!("Unknown direction '{other}': callers, callees or both");
            return Err(AppError::BadRequest(why));
        }
    };
    let project = asked(store, &of.project_slug).await?;
    let name = of.function;
    let defined_in = functions_named(store, &name, project.as_ref()).await?;
    let project = project.map(|project| project.id);
    let first = defined_in[0].clone();
    let depth = of.depth.unwrap_or(2).clamp(1, FARTHEST);
    let sure = |found: Vec<(String, String, f64, String)>| {
        let call = |(name, file_path, confidence, reason)| Call {
            name,
            file_path,
            confidence,
            reason,
        };
        found.into_iter().map(call).collect()
    };
    let names = |functions: Vec<(String, String)>| {
        let names = functions.into_iter().map(|(name, _)| name);
        names.collect()
    };
    let mut calls = Calls {
        file_path: first.file_path,
        line: first.line,
        defined_in,
        depth,
        ..Default::default()
    };
    if callers {
        let all = store.get_function_callers_by_name(&name, depth, project);
        calls.callers = names(all.await?);
        calls.caller_details = sure(store.get_callers_with_confidence(&name, project).await?);
    }
    if callees {
        let all = store.get_function_callees_by_name(&name, depth, project);
        calls.callees = names(all.await?);
        calls.callee_details = sure(store.get_callees_with_confidence(&name, project).await?);
    }
    calls.name = name;
    Ok(Json(calls))
}

// ============================================================================
// A type
// ============================================================================

#[derive(Deserialize)]
struct OfTrait {
    trait_name: String,
    project_slug: Option<String>,
}

async fn implementors(State(state): Server, Query(of): Query<OfTrait>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let says = store.get_trait_info(&of.trait_name).await?;
    let (is_external, source) = says.map_or((false, None), |says| (says.is_external, says.source));
    let mut implementors = store
        .get_trait_implementors_detailed(&of.trait_name)
        .await?;
    implementors.retain(|implementor| scope.has(&implementor.file_path));
    Ok(Json(json!({
        "trait_name": of.trait_name,
        "is_external": is_external,
        "source": source,
        "implementors": implementors,
    })))
}

#[derive(Deserialize)]
struct OfType {
    type_name: String,
    project_slug: Option<String>,
    /// How far the hierarchy goes, up and down: 10 when it is not said, 20 at most.
    max_depth: Option<u32>,
}

async fn traits(State(state): Server, Query(of): Query<OfType>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let mut traits = store.get_type_trait_implementations(&of.type_name).await?;
    // A trait says where it is, and not whose type implements it: the blocks do.
    let blocks = store.get_type_impl_blocks_detailed(&of.type_name).await?;
    let here = blocks
        .into_iter()
        .filter(|block| scope.has(&block.file_path));
    let here: BTreeSet<String> = here.filter_map(|block| block.trait_name).collect();
    let mut told = BTreeSet::new();
    traits.retain(|t| {
        let implemented = scope.0.is_none() || here.contains(&t.name);
        implemented && told.insert((t.name.clone(), t.file_path.clone()))
    });
    Ok(Json(json!({"type_name": of.type_name, "traits": traits})))
}

async fn impl_blocks(State(state): Server, Query(of): Query<OfType>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let mut blocks = store.get_type_impl_blocks_detailed(&of.type_name).await?;
    blocks.retain(|block| scope.has(&block.file_path));
    Ok(Json(
        json!({"type_name": of.type_name, "impl_blocks": blocks}),
    ))
}

async fn hierarchy(State(state): Server, Query(of): Query<OfType>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let depth = of.max_depth.unwrap_or(10).clamp(1, 20);
    let mut hierarchy = store.get_class_hierarchy(&of.type_name, depth).await?;
    for side in ["parents", "children"] {
        if let Some(types) = hierarchy[side].as_array_mut() {
            types.retain(|said| scope.keeps(said));
        }
    }
    Ok(Json(hierarchy))
}

#[derive(Deserialize)]
struct OfClass {
    class_name: String,
    project_slug: Option<String>,
}

async fn subclasses(State(state): Server, Query(of): Query<OfClass>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let mut subclasses = store.find_subclasses(&of.class_name).await?;
    subclasses.retain(|said| scope.keeps(said));
    let total = subclasses.len();
    Ok(Json(json!({
        "class_name": of.class_name, "subclasses": subclasses, "total": total,
    })))
}

#[derive(Deserialize)]
struct OfInterface {
    interface_name: String,
    project_slug: Option<String>,
}

async fn interface_implementors(
    State(state): Server,
    Query(of): Query<OfInterface>,
) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let scope = Scope::of(&state.orchestrator, &of.project_slug).await?;
    let mut implementors = store
        .find_interface_implementors(&of.interface_name)
        .await?;
    implementors.retain(|said| scope.keeps(said));
    let total = implementors.len();
    Ok(Json(json!({
        "interface_name": of.interface_name, "implementors": implementors, "total": total,
    })))
}

// ============================================================================
// How it is laid out
// ============================================================================

#[derive(Deserialize)]
struct Part {
    /// One project; when it is not said, those of a workspace; when that is not either, all of them.
    project_slug: Option<String>,
    workspace_slug: Option<String>,
}

/// How many of the files that the others lean on the most are shown.
const KEY_FILES: usize = 10;

#[derive(Serialize)]
struct Architecture {
    total_files: usize,
    languages: Vec<LanguageStats>,
    modules: Vec<ModuleInfo>,
    key_files: Vec<ConnectedFileNode>,
    /// The first of those that nothing is linked to, of `total_orphan_files`.
    orphan_files: Vec<String>,
    total_orphan_files: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    communities: Vec<Community>,
}

/// Files that go together, as the analysis of the code finds them.
#[derive(Serialize)]
struct Community {
    id: i64,
    label: String,
    file_count: usize,
    key_files: Vec<String>,
}

async fn architecture(State(state): Server, Query(of): Query<Part>) -> Answer<Architecture> {
    let code = &state.orchestrator;
    let store = code.neo4j();
    let projects = part(store, &of.project_slug, &of.workspace_slug).await?;
    let mut layout = Layout::default();
    let (mut key_files, mut communities) = (Vec::new(), Vec::new());
    if let Some(projects) = &projects {
        for project in projects {
            let files = store.describe_files(Some(project.id)).await?;
            let policy = code.path_policy(project.id).await?;
            let name = (projects.len() > 1).then_some(project.slug.as_str());
            layout.add(&files, policy.stored_root(), name);
            let its = store.get_most_connected_files_for_project(project.id, KEY_FILES);
            key_files.extend(its.await?);
            communities.extend(store.get_project_communities(project.id).await?);
        }
        // The ranks of two projects do not compare: how many files lean on each does.
        if projects.len() > 1 {
            key_files.sort_by_key(|file| std::cmp::Reverse(file.dependents));
            key_files.truncate(KEY_FILES);
        }
    } else {
        let mut files: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for file in store.describe_files(None).await? {
            files.entry(file.project_id).or_default().push(file);
        }
        for project in store.list_projects().await? {
            if let Some(files) = files.remove(&Some(project.id)) {
                let policy = code.path_policy(project.id).await?;
                layout.add(&files, policy.stored_root(), Some(&project.slug));
            }
        }
        // Those of no project.
        for files in files.values() {
            layout.add(files, "", None);
        }
        key_files = store.get_most_connected_files_detailed(KEY_FILES).await?;
    }
    let (orphan_files, total_orphan_files) = layout.alone();
    let community = |row: CommunityRow| Community {
        id: row.community_id,
        label: row.community_label,
        file_count: row.file_count,
        key_files: row.key_files,
    };
    Ok(Json(Architecture {
        total_files: layout.total_files(),
        languages: layout.languages(),
        modules: layout.modules(),
        key_files,
        orphan_files,
        total_orphan_files,
        communities: communities.into_iter().map(community).collect(),
    }))
}

#[derive(Deserialize)]
struct Place {
    /// From the directory of the project; when it is not said, all of it.
    #[serde(default)]
    folder: String,
}

/// `GET /api/projects/{slug}/code/map`: a folder seen from above.
async fn from_above(
    State(state): Server,
    Path(slug): Path<String>,
    Query(of): Query<Place>,
) -> Answer<CodeMap> {
    seen_from_above(&state, &slug, of.folder).await.map(Json)
}

/// A folder of a project, from its root; empty for all of it.
pub(super) async fn seen_from_above(
    state: &OrchestratorState,
    slug: &str,
    folder: String,
) -> Result<CodeMap> {
    let code = &state.orchestrator;
    let store = code.neo4j();
    let id = project(store, slug).await?.id;
    let files = store.describe_files(Some(id)).await?;
    let (counted, imports, policy) = futures::try_join!(
        store.get_top_hotspots(id, files.len().max(1)),
        store.get_project_import_edges(id),
        code.path_policy(id),
    )?;
    let commits: Vec<_> = counted
        .into_iter()
        .map(|it| (it.path, it.commit_count))
        .collect();
    let seen = run_cpu(move || {
        let known = Known {
            files: &files,
            commits: &commits,
            imports: &imports,
            root: policy.stored_root(),
        };
        map::map(&known, &folder).ok_or(folder)
    });
    let nowhere = |folder| AppError::NotFound(format!("No folder {folder} in {slug}"));
    seen.await?.map_err(nowhere)
}
