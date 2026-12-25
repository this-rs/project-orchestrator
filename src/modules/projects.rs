//! The projects: what each is, its plans, and what is found in its code.
//!
//! - `GET/POST          /api/projects`
//! - `GET/PATCH/DELETE  /api/projects/{slug}`
//! - `GET               /api/projects/{slug}/plans`
//! - `GET               /api/projects/{slug}/code/search`
//! - `GET/PUT           /api/projects/{slug}/scaffolding`
//!
//! Its code is read by `indexing`, and the watcher takes up the directory of a project that is made or moved: it hears
//! the events of this domain (`orchestrator::watcher`).
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::path::Path as FilePath;
use std::sync::Arc;

use anyhow::Context;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use chrono::Utc;
use futures::{stream, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map};
use uuid::Uuid;

use super::{change, create, list, read, said, serve};
use super::{
    Change, Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Served, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{double_option, PaginatedResponse, PaginationParams, SearchFilter, StatusFilter};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::meilisearch::indexes::CodeDocument;
use crate::meilisearch::SearchStore;
use crate::neo4j::models::{PlanNode, ProjectNode, ProjectProfile, ScaffoldingLevel};
use crate::neo4j::GraphStore;
use crate::orchestrator::Orchestrator;
use crate::protocol::seed_runner::ensure_default_protocols;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "projects",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let projects = Router::new()
        .route(
            "/api/projects",
            get(list::<Projects>).post(create::<Projects>),
        )
        .route(
            "/api/projects/{slug}",
            get(read::<Projects>)
                .patch(change::<Projects>)
                .delete(delete),
        )
        .with_state(serve(state, Projects(state.orchestrator.clone())));
    let plans = Router::new()
        .route("/api/projects/{slug}/plans", get(list::<Plans>))
        .with_state(serve(state, Plans(store())));
    let code = Router::new()
        .route("/api/projects/{slug}/code/search", get(list::<Code>))
        .with_state(serve(
            state,
            Code {
                store: store(),
                search: state.orchestrator.meili_arc(),
            },
        ));
    let help = Router::new()
        .route(
            "/api/projects/{slug}/scaffolding",
            get(read::<Scaffolding>).put(set_scaffolding),
        )
        .with_state(serve(state, Scaffolding(store())));
    let routes = projects.merge(plans).merge(code).merge(help);
    vec![Entity::new("project", "projects", routes)]
}

/// The project that a path names.
pub(super) async fn project(store: &dyn GraphStore, slug: &str) -> Result<ProjectNode> {
    let found = store.get_project_by_slug(slug).await?;
    found.ok_or_else(|| AppError::NotFound(format!("Project '{slug}' not found")))
}

fn event(project: Uuid, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::Project, action, project.to_string())
}

// ============================================================================
// Projects
// ============================================================================

struct Projects(Arc<Orchestrator>);

impl Resource for Projects {
    type Parent = ();
    /// Its slug.
    type Id = String;
}

#[derive(Serialize)]
struct ProjectResponse {
    id: Uuid,
    name: String,
    slug: String,
    /// `null` when the project has no code.
    root_path: Option<String>,
    profile: ProjectProfile,
    description: Option<String>,
    created_at: String,
    last_synced: Option<String>,
    file_count: i64,
    plan_count: i64,
}

impl ProjectResponse {
    /// What cannot be counted is an error: shown as zero, it would hide a hole.
    async fn counted(store: &dyn GraphStore, project: ProjectNode) -> Result<Self> {
        let files = store.count_project_files(project.id).await?;
        let plans = store.count_project_plans(project.id).await?;
        Ok(Self::of(project, files, plans))
    }

    fn of(project: ProjectNode, file_count: i64, plan_count: i64) -> Self {
        Self {
            id: project.id,
            root_path: project.root_path_opt().map(str::to_string),
            name: project.name,
            slug: project.slug,
            profile: project.profile,
            description: project.description,
            created_at: project.created_at.to_rfc3339(),
            last_synced: project.last_synced.map(|at| at.to_rfc3339()),
            file_count,
            plan_count,
        }
    }
}

/// Query parameters for listing projects
#[derive(Deserialize)]
struct Wanted {
    #[serde(flatten)]
    page: PaginationParams,
    #[serde(flatten)]
    words: SearchFilter,
}

impl List for Projects {
    type Filter = Wanted;
    type Answer = PaginatedResponse<ProjectResponse>;

    async fn list(&self, _: (), wanted: Wanted) -> Result<PaginatedResponse<ProjectResponse>> {
        let page = &wanted.page;
        page.validate().map_err(AppError::BadRequest)?;
        let (limit, offset) = (page.validated_limit(), page.offset);
        let store = self.0.neo4j();
        let (words, by) = (wanted.words.search.as_deref(), page.sort_by.as_deref());
        let listed = store.list_projects_filtered(words, limit, offset, by, &page.sort_order);
        let (found, total) = listed.await?;
        let counted = stream::iter(found).map(|project| ProjectResponse::counted(store, project));
        let items = counted.buffered(8).try_collect().await?;
        Ok(PaginatedResponse::new(items, total, limit, offset))
    }
}

impl Read for Projects {
    type Filter = NoFilter;
    type Answer = ProjectResponse;

    async fn read(&self, slug: String, _: NoFilter) -> Result<ProjectResponse> {
        let store = self.0.neo4j();
        ProjectResponse::counted(store, project(store, &slug).await?).await
    }
}

/// Request to create a project
#[derive(Deserialize)]
struct CreateProjectRequest {
    name: String,
    /// That of the name, when nothing is said.
    slug: Option<String>,
    /// Where its code is: a `work` project has none.
    root_path: Option<String>,
    description: Option<String>,
    /// `software` when it does not say, or `work`
    #[serde(default)]
    profile: Option<ProjectProfile>,
}

impl Create for Projects {
    type Request = CreateProjectRequest;
    type Answer = ProjectResponse;

    async fn create(&self, _: (), req: CreateProjectRequest) -> Result<Written<ProjectResponse>> {
        said("name", &req.name)?;
        let slug = match req.slug {
            Some(slug) => in_a_path(slug)?,
            None => slug_of(&req.name)?,
        };
        let root_path = whole_path("root_path", req.root_path.as_deref().unwrap_or_default())?;
        let store = self.0.neo4j();
        let taken = || {
            let why = format!("Project with slug '{slug}' already exists");
            AppError::BadRequest(why)
        };
        if store.get_project_by_slug(&slug).await?.is_some() {
            return Err(taken());
        }
        let project = ProjectNode {
            id: Uuid::new_v4(),
            name: req.name,
            slug: slug.clone(),
            root_path,
            description: req.description,
            created_at: Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: true,
            profile: req.profile.unwrap_or_default(),
        };
        if let Err(refused) = store.create_project(&project).await {
            // Asked for twice at once: one of them has it.
            return match store.get_project_by_slug(&slug).await? {
                Some(_) => Err(taken()),
                None => Err(refused.into()),
            };
        }
        // Those that a conversation goes by: a project is of use without them.
        let (store, id) = (self.0.neo4j_arc(), project.id);
        tokio::spawn(async move {
            if let Err(error) = ensure_default_protocols(store.as_ref(), id).await {
                tracing::warn!(project = %id, %error, "a new project has no protocols");
            }
        });
        let told = event(id, CrudAction::Created).with_payload(json!({
            "name": project.name, "slug": project.slug, "root_path": project.root_path,
            "profile": project.profile,
        }));
        Ok(Written {
            events: vec![told],
            answer: ProjectResponse::of(project, 0, 0),
        })
    }
}

/// Request to update a project: what it does not say stays
#[derive(Deserialize)]
struct UpdateProjectRequest {
    name: Option<String>,
    /// `null` for none.
    #[serde(default, deserialize_with = "double_option")]
    description: Option<Option<String>>,
    /// Empty for none.
    root_path: Option<String>,
    profile: Option<ProjectProfile>,
}

impl Change for Projects {
    type Request = UpdateProjectRequest;

    async fn change(&self, slug: String, req: UpdateProjectRequest) -> Result<Vec<CrudEvent>> {
        let store = self.0.neo4j();
        let id = project(store, &slug).await?.id;
        if let Some(name) = &req.name {
            said("name", name)?;
        }
        let root_path = req.root_path.as_deref();
        let root_path = root_path
            .map(|path| whole_path("root_path", path))
            .transpose()?;
        let mut says = Map::new();
        let fields = [
            ("name", req.name.as_ref().map(|name| json!(name))),
            ("description", req.description.as_ref().map(|d| json!(d))),
            ("root_path", root_path.as_ref().map(|path| json!(path))),
            ("profile", req.profile.map(|profile| json!(profile))),
        ];
        for (field, now) in fields {
            says.extend(now.map(|now| (field.to_string(), now)));
        }
        let moved = root_path.is_some();
        store
            .update_project(id, req.name, req.description, root_path, req.profile)
            .await?;
        if moved {
            self.0.forget_paths(id).await;
        }
        Ok(vec![
            event(id, CrudAction::Updated).with_payload(says.into())
        ])
    }
}

/// `DELETE`. It goes to its end when nobody waits for it any more: half of a project is of no use, and it can last, since
/// it waits for its code to be read.
async fn delete(
    State(served): State<Served<Projects>>,
    Path(slug): Path<String>,
) -> Result<StatusCode> {
    let project = project(served.resource.0.neo4j(), &slug).await?;
    let deletion = tokio::spawn(async move {
        served.resource.0.delete_project(&project).await?;
        let gone = event(project.id, CrudAction::Deleted);
        served.tell([gone.with_payload(json!({ "slug": project.slug }))]);
        anyhow::Ok(())
    });
    deletion
        .await
        .context("the deletion of a project stopped")??;
    Ok(StatusCode::NO_CONTENT)
}

/// The slug that a name gives.
fn slug_of(name: &str) -> Result<String> {
    let kept = |c: char| if c.is_alphanumeric() { c } else { '-' };
    let name: String = name.to_lowercase().chars().map(kept).collect();
    let words: Vec<_> = name.split('-').filter(|word| !word.is_empty()).collect();
    match words.is_empty() {
        true => Err(AppError::BadRequest(
            "this name gives no slug: say one (`slug`)".into(),
        )),
        false => Ok(words.join("-")),
    }
}

/// Refuses a slug that a path cannot name: nobody could reach the project.
fn in_a_path(slug: String) -> Result<String> {
    let lost = |c: char| c.is_whitespace() || c.is_control() || "/\\?#%".contains(c);
    match slug.is_empty() || slug.contains(lost) {
        true => Err(AppError::BadRequest(format!(
            "Invalid slug '{slug}': it is a part of a path, without spaces, '/', '\\', '?', '#' or '%'"
        ))),
        false => Ok(slug),
    }
}

/// The path that a request says, whole: empty for none. Nothing has to be there yet.
pub(super) fn whole_path(what: &str, said: &str) -> Result<String> {
    let said = said.trim();
    let whole = crate::expand_tilde(said);
    match said.is_empty() || FilePath::new(&whole).is_absolute() {
        true => Ok(whole),
        // It would be read from where the server runs, which whoever asks knows nothing of.
        false => Err(AppError::BadRequest(format!(
            "{what} must be a whole path, from the root or from `~`: '{said}' is not"
        ))),
    }
}

// ============================================================================
// Its plans, and its code
// ============================================================================

/// The plans of a project.
struct Plans(Arc<dyn GraphStore>);

impl Resource for Plans {
    /// The slug of a project.
    type Parent = String;
    type Id = Uuid;
}

/// Query parameters for the plans of a project
#[derive(Deserialize)]
struct PlansWanted {
    #[serde(flatten)]
    page: PaginationParams,
    #[serde(flatten)]
    status: StatusFilter,
}

impl List for Plans {
    type Filter = PlansWanted;
    type Answer = PaginatedResponse<PlanNode>;

    /// The most urgent first.
    async fn list(&self, slug: String, wanted: PlansWanted) -> Result<Self::Answer> {
        let id = project(&*self.0, &slug).await?.id;
        let (limit, offset) = (wanted.page.validated_limit(), wanted.page.offset);
        let status = wanted.status.to_vec();
        let listed = self.0.list_plans_for_project(id, status, limit, offset);
        let (plans, total) = listed.await?;
        Ok(PaginatedResponse::new(plans, total, limit, offset))
    }
}

/// The files of a project, by what they say.
struct Code {
    store: Arc<dyn GraphStore>,
    search: Arc<dyn SearchStore>,
}

impl Resource for Code {
    /// The slug of a project.
    type Parent = String;
    type Id = ();
}

/// Query parameters for searching the code of a project
#[derive(Deserialize)]
struct CodeWanted {
    q: String,
    limit: Option<usize>,
    language: Option<String>,
}

impl List for Code {
    type Filter = CodeWanted;
    type Answer = Vec<CodeDocument>;

    async fn list(&self, slug: String, wanted: CodeWanted) -> Result<Vec<CodeDocument>> {
        project(&*self.store, &slug).await?;
        let limit = wanted.limit.unwrap_or(10).min(100);
        let (language, here) = (wanted.language.as_deref(), Some(slug.as_str()));
        let search = &self.search;
        let found = search.search_code_in_project(&wanted.q, limit, language, here);
        Ok(found.await?)
    }
}

// ============================================================================
// How much the agents are helped
// ============================================================================

/// How finely the tasks of a project are cut for its agents: from what they succeeded in, unless someone says it.
struct Scaffolding(Arc<dyn GraphStore>);

impl Resource for Scaffolding {
    type Parent = ();
    /// The slug of a project.
    type Id = String;
}

impl Read for Scaffolding {
    type Filter = NoFilter;
    type Answer = ScaffoldingLevel;

    async fn read(&self, slug: String, _: NoFilter) -> Result<ScaffoldingLevel> {
        let project = project(&*self.0, &slug).await?;
        let set = project.scaffolding_override;
        Ok(self.0.compute_scaffolding_level(project.id, set).await?)
    }
}

/// Request to set the scaffolding of a project
#[derive(Deserialize)]
struct SetScaffoldingRequest {
    /// From 0 to 4; none to have it computed again.
    level: Option<u8>,
}

/// `PUT`.
async fn set_scaffolding(
    State(served): State<Served<Scaffolding>>,
    Path(slug): Path<String>,
    Json(req): Json<SetScaffoldingRequest>,
) -> Result<Json<ScaffoldingLevel>> {
    let store = &served.resource.0;
    let id = project(&**store, &slug).await?.id;
    if req.level.is_some_and(|level| level > 4) {
        let why = "Scaffolding level must be 0-4";
        return Err(AppError::BadRequest(why.into()));
    }
    store.set_scaffolding_override(id, req.level).await?;
    Ok(Json(store.compute_scaffolding_level(id, req.level).await?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_name_gives() {
        for (name, slug) in [
            ("My Project", "my-project"),
            ("Test  Project!", "test-project"),
            ("embryon-neural", "embryon-neural"),
            ("Équipe 12", "équipe-12"),
        ] {
            assert_eq!(slug_of(name).ok().as_deref(), Some(slug), "{name}");
        }
        assert!(slug_of("!!!").is_err());
    }

    #[test]
    fn what_can_be_a_slug_and_a_directory() {
        for slug in ["this.rs", "My_Slug", "équipe", "a"] {
            assert!(in_a_path(slug.into()).is_ok(), "{slug}");
        }
        for slug in ["", "a/b", "a b", "50%", "why?", "c#"] {
            assert!(in_a_path(slug.into()).is_err(), "{slug}");
        }
        for (said, whole) in [
            ("", Some("")),
            ("  ", Some("")),
            (" /a/b ", Some("/a/b")),
            ("a", None),
            (".", None),
        ] {
            assert_eq!(whole_path("path", said).ok().as_deref(), whole, "{said}");
        }
    }
}
