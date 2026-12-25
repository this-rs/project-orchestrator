//! What keeps the base up, when a person or an agent asks for it. `orchestrator/upkeep.rs` does it, for a protocol too.
//!
//! - `POST   /api/admin/{update-fabric-scores,bootstrap-knowledge-fabric,reinforce-isomorphic}`
//! - `POST   /api/admin/{auto-anchor-notes,reconstruct-knowledge}`
//! - `POST   /api/admin/{detect-skills,detect-skill-fission,detect-skill-fusion,skill-maintenance}`
//! - `POST   /api/admin/{audit-gaps,persist-health-report}`
//! - `POST   /api/admin/{deep-maintenance,seed-prompt-fragments}/{project_id}`
//! - `GET    /api/admin/{detect-stagnation,learning-metrics}/{project_id}`
//! - `POST   /api/projects/{project_slug}/backfill-touches`
//! - `POST   /api/admin/{reindex-decisions,backfill-decision-embeddings,backfill-decision-project-slugs}`
//! - `POST   /api/admin/backfill-discussed`
//! - `POST   /api/admin/{cleanup-cross-project-calls,cleanup-builtin-calls,migrate-calls-confidence}`
//! - `POST   /api/admin/cleanup-sync-data`
//! - `GET    /api/meilisearch/stats`, `DELETE /api/meilisearch/orphans`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::Context;
use axum::extract::{Path, State};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::projects::project;
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::neo4j::models::ProjectNode;
use crate::orchestrator::upkeep::{Chore, Level};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "upkeep",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let project = Router::new()
        .route("/api/admin/update-fabric-scores", post(score_files))
        .route("/api/admin/bootstrap-knowledge-fabric", post(bootstrap))
        .route("/api/admin/reinforce-isomorphic", post(link_alike))
        .route("/api/admin/auto-anchor-notes", post(anchor_notes))
        .route("/api/admin/reconstruct-knowledge", post(link_knowledge))
        .route("/api/admin/detect-skills", post(detect_skills))
        .route("/api/admin/detect-skill-fission", post(find_fissions))
        .route("/api/admin/detect-skill-fusion", post(find_fusions))
        .route("/api/admin/skill-maintenance", post(keep_skills))
        .route("/api/admin/audit-gaps", post(audit_gaps))
        .route("/api/admin/persist-health-report", post(report_health))
        .route(
            "/api/admin/deep-maintenance/{project_id}",
            post(keep_deeply),
        )
        .route(
            "/api/admin/seed-prompt-fragments/{project_id}",
            post(seed_prompts),
        )
        .route(
            "/api/admin/detect-stagnation/{project_id}",
            get(find_stagnation),
        )
        .route(
            "/api/admin/learning-metrics/{project_id}",
            get(measure_learning),
        )
        .route(
            "/api/projects/{project_slug}/backfill-touches",
            post(link_commits),
        )
        .with_state(state.clone());
    let base = Router::new()
        .route("/api/admin/reindex-decisions", post(index_decisions))
        .route(
            "/api/admin/backfill-decision-embeddings",
            post(embed_decisions),
        )
        .route(
            "/api/admin/backfill-decision-project-slugs",
            post(say_whose_decisions),
        )
        .route("/api/admin/backfill-discussed", post(link_discussions))
        .route(
            "/api/admin/cleanup-cross-project-calls",
            post(drop_calls_between_projects),
        )
        .route(
            "/api/admin/cleanup-builtin-calls",
            post(drop_calls_to_builtins),
        )
        .route("/api/admin/migrate-calls-confidence", post(rate_calls))
        .route("/api/admin/cleanup-sync-data", post(forget_code))
        .with_state(state.clone());
    let index = Router::new()
        .route("/api/meilisearch/stats", get(count_indexed))
        .route("/api/meilisearch/orphans", delete(drop_orphans))
        .with_state(state.clone());
    vec![
        Entity::new("project_upkeep", "project_upkeeps", project),
        Entity::new("base_upkeep", "base_upkeeps", base),
        Entity::new("search_index", "search_indexes", index),
    ]
}

type Server = State<OrchestratorState>;
type Answer = Result<Json<Value>>;

/// Has it done, and says what was. It goes to its end when nobody waits for it any more: some last for minutes, and half
/// of one is of no use.
async fn done(state: &OrchestratorState, chore: Chore, project: Option<ProjectNode>) -> Answer {
    let orchestrator = state.orchestrator.clone();
    let did = tokio::spawn(async move { orchestrator.keep_up(chore, project.as_ref()).await });
    let says = did.await.context("it did not go to its end")??;
    Ok(Json(says))
}

// ============================================================================
// For a project
// ============================================================================

#[derive(Deserialize)]
struct OnProject {
    project_id: Uuid,
}

async fn done_for(state: &OrchestratorState, project: Uuid, chore: Chore) -> Answer {
    let found = state.orchestrator.neo4j().get_project(project).await?;
    let missing = || AppError::NotFound(format!("Project {project} not found"));
    done(state, chore, Some(found.ok_or_else(missing)?)).await
}

async fn score_files(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::ScoreFiles).await
}

async fn bootstrap(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::Bootstrap).await
}

async fn link_alike(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::LinkAlike).await
}

async fn anchor_notes(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::AnchorNotes).await
}

#[derive(Deserialize)]
struct OnSome {
    /// All the projects, when it is not said.
    project_id: Option<Uuid>,
}

async fn link_knowledge(State(state): Server, Json(on): Json<OnSome>) -> Answer {
    match on.project_id {
        Some(project) => done_for(&state, project, Chore::LinkKnowledge).await,
        None => done(&state, Chore::LinkKnowledge, None).await,
    }
}

#[derive(Deserialize)]
struct Detection {
    project_id: Uuid,
    /// The skills that are there go first, when others are found.
    #[serde(default)]
    force: bool,
}

async fn detect_skills(State(state): Server, Json(asked): Json<Detection>) -> Answer {
    let chore = Chore::DetectSkills {
        afresh: asked.force,
    };
    done_for(&state, asked.project_id, chore).await
}

async fn find_fissions(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::FindFissions).await
}

async fn find_fusions(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::FindFusions).await
}

#[derive(Deserialize)]
struct SkillUpkeep {
    project_id: Uuid,
    /// `daily`, when it is not said.
    level: Option<String>,
}

async fn keep_skills(State(state): Server, Json(asked): Json<SkillUpkeep>) -> Answer {
    let said = asked.level.as_deref().unwrap_or("daily");
    let unknown = || {
        let levels = "hourly, daily, weekly, full";
        let why = format!("Invalid maintenance level: '{said}'. Expected: {levels}");
        AppError::BadRequest(why)
    };
    let level = Level::named(said).ok_or_else(unknown)?;
    done_for(&state, asked.project_id, Chore::KeepSkills(level)).await
}

async fn audit_gaps(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::AuditGaps).await
}

async fn report_health(State(state): Server, Json(on): Json<OnProject>) -> Answer {
    done_for(&state, on.project_id, Chore::ReportHealth).await
}

async fn keep_deeply(State(state): Server, Path(project): Path<Uuid>) -> Answer {
    done_for(&state, project, Chore::KeepDeeply).await
}

async fn seed_prompts(State(state): Server, Path(project): Path<Uuid>) -> Answer {
    done_for(&state, project, Chore::SeedPrompts).await
}

async fn find_stagnation(State(state): Server, Path(project): Path<Uuid>) -> Answer {
    done_for(&state, project, Chore::FindStagnation).await
}

async fn measure_learning(State(state): Server, Path(project): Path<Uuid>) -> Answer {
    done_for(&state, project, Chore::MeasureLearning).await
}

async fn link_commits(State(state): Server, Path(slug): Path<String>) -> Answer {
    let project = project(state.orchestrator.neo4j(), &slug).await?;
    if project.expanded_root_path().is_none() {
        let why = format!("Project '{slug}' has no root_path: there is no git history to backfill");
        return Err(AppError::BadRequest(why));
    }
    done(&state, Chore::LinkCommits, Some(project)).await
}

// ============================================================================
// For the whole base
// ============================================================================

async fn index_decisions(State(state): Server) -> Answer {
    done(&state, Chore::IndexDecisions, None).await
}

/// The search is told the project of each decision with all the rest.
async fn say_whose_decisions(State(state): Server) -> Answer {
    let Json(says) = done(&state, Chore::IndexDecisions, None).await?;
    let (all, told) = (&says["decisions_processed"], &says["decisions_indexed"]);
    Ok(Json(
        json!({"decisions_processed": all, "decisions_updated": told}),
    ))
}

async fn embed_decisions(State(state): Server) -> Answer {
    done(&state, Chore::EmbedDecisions, None).await
}

async fn link_discussions(State(state): Server) -> Answer {
    done(&state, Chore::LinkDiscussions, None).await
}

async fn drop_calls_between_projects(State(state): Server) -> Answer {
    done(&state, Chore::DropCallsBetweenProjects, None).await
}

async fn drop_calls_to_builtins(State(state): Server) -> Answer {
    done(&state, Chore::DropCallsToBuiltins, None).await
}

async fn rate_calls(State(state): Server) -> Answer {
    done(&state, Chore::RateCalls, None).await
}

async fn forget_code(State(state): Server) -> Answer {
    done(&state, Chore::ForgetCode, None).await
}

// ============================================================================
// What the search knows of the code
// ============================================================================

async fn count_indexed(State(state): Server) -> Answer {
    let known = state.orchestrator.meili().get_code_stats().await?;
    let says = json!({"code_documents": known.total_documents, "is_indexing": known.is_indexing});
    Ok(Json(says))
}

/// Those of no project: nobody finds them.
async fn drop_orphans(State(state): Server) -> Answer {
    let search = state.orchestrator.meili();
    search.delete_orphan_code_documents().await?;
    Ok(Json(
        json!({"success": true, "message": "Orphan documents deleted"}),
    ))
}
