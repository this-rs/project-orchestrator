//! The registry: the skills that a server shows to the others, with what each is worth, and how one comes from there to a
//! project. A server that knows another (`registry.remote_url`) shows what is there too.
//!
//! - `POST  /api/registry/publish`
//! - `GET   /api/registry/search`
//! - `GET   /api/registry/{id}`
//! - `POST  /api/registry/{id}/import`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::Router;
use serde::Deserialize;
use uuid::Uuid;

use super::skills::{bring, named, packed};
use super::{create, list, read, serve};
use super::{Create, Domain, Entity, List, NoFilter, Read, Resource, Result, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::api::{PaginatedResponse, PaginationParams};
use crate::skills::registry::{
    build_published_skill, get_remote_published_skill, merge_search_results,
    search_remote_registry, PublishedSkill, PublishedSkillSummary,
};
use crate::skills::ImportResult;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "registry",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let published = Router::new()
        .route("/api/registry/publish", post(create::<Published>))
        .route("/api/registry/search", get(list::<Published>))
        .route("/api/registry/{id}", get(read::<Published>))
        .with_state(serve(state, Published(state.clone())));
    let import = Router::new()
        .route("/api/registry/{id}/import", post(create::<Import>))
        .with_state(serve(state, Import(state.clone())));
    vec![Entity::new(
        "published_skill",
        "published_skills",
        published.merge(import),
    )]
}

struct Published(OrchestratorState);

impl Resource for Published {
    type Parent = ();
    type Id = Uuid;
}

/// Request to show a skill of a project
#[derive(Deserialize)]
struct PublishBody {
    skill_id: Uuid,
    /// The project of the skill: it is not shown for another.
    project_id: Uuid,
    /// What the project is called there: its name when nothing is told.
    source_project_name: Option<String>,
}

impl Create for Published {
    type Request = PublishBody;
    type Answer = PublishedSkillSummary;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, _: (), req: PublishBody) -> Result<Written<PublishedSkillSummary>> {
        let (id, project) = (req.skill_id, req.project_id);
        let store = self.0.orchestrator.neo4j();
        let skill = named(store, id).await?;
        if skill.project_id != Some(project) {
            return Err(AppError::BadRequest(format!(
                "Skill {id} does not belong to project {project}"
            )));
        }
        let from = match req.source_project_name {
            Some(name) => name,
            None => store
                .get_project(project)
                .await?
                .map_or_else(|| "unknown".to_string(), |project| project.name),
        };
        let package = packed(&self.0, id, Some(from.clone())).await?;
        let published = build_published_skill(&skill, package, from, None);
        store.upsert_published_skill(&published).await?;
        Ok(Written::quietly((&published).into()))
    }
}

/// Query parameters for searching the published skills
#[derive(Deserialize)]
struct RegistrySearchQuery {
    /// Words of the name or of the description
    query: Option<String>,
    /// From 0 to 1
    min_trust: Option<f64>,
    /// Comma-separated: those that have them all
    tags: Option<String>,
    #[serde(flatten)]
    page: PaginationParams,
}

impl List for Published {
    type Filter = RegistrySearchQuery;
    type Answer = PaginatedResponse<PublishedSkillSummary>;

    async fn list(
        &self,
        _: (),
        asked: RegistrySearchQuery,
    ) -> Result<PaginatedResponse<PublishedSkillSummary>> {
        let (limit, offset) = (asked.page.validated_limit(), asked.page.offset);
        let each = |tags: String| -> Vec<String> {
            let tags = tags.split(',').map(str::trim);
            tags.filter(|tag| !tag.is_empty())
                .map(str::to_string)
                .collect()
        };
        let tags = asked.tags.map(each);
        let (words, trust, tags) = (asked.query.as_deref(), asked.min_trust, tags.as_deref());

        let store = self.0.orchestrator.neo4j();
        let here = store.search_published_skills(words, trust, tags, limit, offset);
        let (here, mut total) = here.await?;
        let mut items: Vec<PublishedSkillSummary> = here.iter().map(Into::into).collect();
        if let Some(there) = &self.0.registry_remote_url {
            match search_remote_registry(there, words, trust, tags, limit, offset).await {
                Ok((theirs, count)) => {
                    items = merge_search_results(items, theirs);
                    items.truncate(limit);
                    total += count;
                }
                // The other server may not answer: what is here is shown all the same.
                Err(error) => tracing::warn!(%error, "the remote registry could not be searched"),
            }
        }
        Ok(PaginatedResponse::new(items, total, limit, offset))
    }
}

impl Read for Published {
    type Filter = NoFilter;
    type Answer = PublishedSkill;

    async fn read(&self, id: Uuid, _: NoFilter) -> Result<PublishedSkill> {
        let published = self.0.orchestrator.neo4j().get_published_skill(id).await?;
        published.ok_or_else(|| lost(id, ""))
    }
}

fn lost(id: Uuid, why: &str) -> AppError {
    AppError::NotFound(format!("Published skill {id} not found{why}"))
}

struct Import(OrchestratorState);

impl Resource for Import {
    /// A published skill.
    type Parent = Uuid;
    type Id = Uuid;
}

/// Request to bring a published skill to a project
#[derive(Deserialize)]
struct ImportFromRegistryBody {
    project_id: Uuid,
    /// When the project has a skill of this name: `skip`, which refuses and is what is done when nothing is told,
    /// `merge` or `replace`.
    conflict_strategy: Option<String>,
    /// A locally reviewed package must never fall back to a remote lookup.
    #[serde(default)]
    local_only: bool,
}

impl Create for Import {
    type Request = ImportFromRegistryBody;
    type Answer = ImportResult;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, id: Uuid, req: ImportFromRegistryBody) -> Result<Written<ImportResult>> {
        let store = self.0.orchestrator.neo4j();
        let here = store.get_published_skill(id).await?;
        let is_here = here.is_some();
        let remote = self
            .0
            .registry_remote_url
            .as_ref()
            .filter(|_| !req.local_only);
        let published = match (here, remote) {
            (Some(published), _) => published,
            (None, Some(there)) => get_remote_published_skill(there, id)
                .await
                .map_err(|why| lost(id, &format!(" locally or remotely: {why}")))?,
            (None, None) => return Err(lost(id, "")),
        };
        let strategy = req.conflict_strategy.as_deref();
        let brought = bring(&self.0, req.project_id, &published.package, strategy).await?;
        // The other server counts its own.
        if is_here {
            if let Err(error) = store.increment_published_skill_imports(id).await {
                tracing::warn!(published = %id, %error, "an import could not be counted");
            }
        }
        Ok(brought)
    }
}
