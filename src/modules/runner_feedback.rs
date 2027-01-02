//! What the runs taught: the patterns that come back in what they left behind, and the RFCs that come out of them.
//!
//! - `POST  /api/admin/{analyze-runner-feedback,generate-feedback-rfcs,apply-feedback-rfc}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use axum::routing::post;
use axum::Router;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{create, run, serve, Create, Domain, Entity, Resource, Result, Run, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::runner::feedback_analyzer::{AppliedProtocol, FeedbackAnalyzer, FeedbackReport};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "runner_feedback",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let analyzer = || FeedbackAnalyzer::new(state.orchestrator.neo4j_arc());
    let patterns = Router::new()
        .route("/api/admin/analyze-runner-feedback", post(run::<Patterns>))
        .with_state(serve(state, Patterns(analyzer())));
    let proposals = Router::new()
        .route(
            "/api/admin/generate-feedback-rfcs",
            post(create::<Proposals>),
        )
        .with_state(serve(state, Proposals(analyzer())));
    let accepted = Router::new()
        .route("/api/admin/apply-feedback-rfc", post(create::<Accepted>))
        .with_state(serve(state, Accepted(analyzer())));
    let routes = patterns.merge(proposals).merge(accepted);
    vec![Entity::new("runner_feedback", "runner_feedbacks", routes)]
}

/// The patterns that come back in the notes of the runs.
struct Patterns(FeedbackAnalyzer);

impl Resource for Patterns {
    type Parent = ();
    type Id = ();
}

/// Query parameters for the patterns
#[derive(Deserialize)]
struct AnalyzeRunnerFeedbackQuery {
    /// Absent: those of every project.
    project_id: Option<Uuid>,
}

impl Run for Patterns {
    type Filter = AnalyzeRunnerFeedbackQuery;
    type Answer = FeedbackReport;

    async fn run(&self, _: (), asked: AnalyzeRunnerFeedbackQuery) -> Result<FeedbackReport> {
        Ok(self.0.analyze_runner_feedback(asked.project_id).await?)
    }
}

/// An RFC for each pattern that something can be done about.
struct Proposals(FeedbackAnalyzer);

impl Resource for Proposals {
    type Parent = ();
    type Id = ();
}

/// Request to propose
#[derive(Deserialize)]
struct GenerateFeedbackRfcsBody {
    project_id: Uuid,
}

/// What was proposed
#[derive(Serialize)]
struct Proposed {
    actionable_patterns: usize,
    rfcs_created: usize,
    rfc_ids: Vec<Uuid>,
}

impl Create for Proposals {
    type Request = GenerateFeedbackRfcsBody;
    type Answer = Proposed;

    async fn create(&self, _: (), body: GenerateFeedbackRfcsBody) -> Result<Written<Proposed>> {
        let project = body.project_id;
        let report = self.0.analyze_runner_feedback(Some(project)).await?;
        let rfc_ids = self.0.generate_rfc_proposals(project, &report).await?;
        Ok(Written::quietly(Proposed {
            actionable_patterns: report.actionable_count,
            rfcs_created: rfc_ids.len(),
            rfc_ids,
        }))
    }
}

/// An RFC that was accepted: the protocol that it asks for, ready to be composed.
struct Accepted(FeedbackAnalyzer);

impl Resource for Accepted {
    type Parent = ();
    type Id = ();
}

/// Request to apply one
#[derive(Deserialize)]
struct ApplyFeedbackRfcBody {
    rfc_note_id: Uuid,
    project_id: Uuid,
}

impl Create for Accepted {
    type Request = ApplyFeedbackRfcBody;
    type Answer = AppliedProtocol;

    async fn create(&self, _: (), body: ApplyFeedbackRfcBody) -> Result<Written<AppliedProtocol>> {
        let applied = self.0.apply_accepted_rfc(body.rfc_note_id, body.project_id);
        let lost = "RFC note not found or not a valid runner-feedback RFC";
        let lost = || AppError::NotFound(lost.into());
        applied.await?.map(Written::quietly).ok_or_else(lost)
    }
}
