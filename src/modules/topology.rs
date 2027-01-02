//! The rules that the code of a project is held to: which parts of it must not lean on which, and how much.
//!
//! - `GET       /api/code/topology/check`
//! - `POST      /api/code/topology/check-file`
//! - `GET/POST  /api/code/topology/rules`
//! - `DELETE    /api/code/topology/rules/{rule_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Query, State};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::{Answer, Server};
use super::projects::project;
use super::{act, create, list, serve};
use super::{Act, Create, Domain, Entity, List, Resource, Result, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::models::{TopologyCheckResult, TopologyRule, TopologyRuleType, TopologySeverity};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "topology",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let checks = Router::new()
        .route("/api/code/topology/check", get(check))
        .route("/api/code/topology/check-file", post(check_file))
        .with_state(state.clone());
    let rules = Router::new()
        .route(
            "/api/code/topology/rules",
            get(list::<Rules>).post(create::<Rules>),
        )
        .route("/api/code/topology/rules/{rule_id}", delete(act::<Rules>))
        .with_state(serve(state, Rules(state.orchestrator.neo4j_arc())));
    vec![
        Entity::new("topology_check", "topology_checks", checks),
        Entity::new("topology_rule", "topology_rules", rules),
    ]
}

// ============================================================================
// The rules
// ============================================================================

struct Rules(Arc<dyn GraphStore>);

impl Resource for Rules {
    type Parent = ();
    type Id = String;
}

#[derive(Deserialize)]
struct Of {
    project_slug: String,
}

impl List for Rules {
    type Filter = Of;
    type Answer = Value;

    async fn list(&self, (): (), of: Of) -> Result<Value> {
        let project = project(self.0.as_ref(), &of.project_slug).await?;
        let rules = self.0.list_topology_rules(&project.id.to_string()).await?;
        let total = rules.len();
        Ok(json!({"rules": rules, "total": total}))
    }
}

#[derive(Deserialize)]
struct NewRule {
    project_slug: String,
    /// `must_not_import`, `must_not_call`, `max_distance`, `max_fan_out` or `no_circular`.
    rule_type: String,
    /// The files that it is about, as a glob from the directory of the project: `src/neo4j/**`.
    source_pattern: String,
    /// Those that they must not lean on: all of them when it is not said.
    target_pattern: Option<String>,
    threshold: Option<u32>,
    /// `error`, when it is not said, or `warning`.
    severity: Option<String>,
    description: String,
}

fn event(rule: &str, action: CrudAction, project: String) -> CrudEvent {
    CrudEvent::new(EntityType::TopologyRule, action, rule).with_project_id(project)
}

impl Create for Rules {
    type Request = NewRule;
    type Answer = TopologyRule;

    async fn create(&self, (): (), new: NewRule) -> Result<Written<TopologyRule>> {
        let project = project(self.0.as_ref(), &new.project_slug).await?;
        let rule_type = TopologyRuleType::from_str_loose(&new.rule_type).ok_or_else(|| {
            AppError::BadRequest(format!(
                "Invalid rule_type: {}. Valid: must_not_import, must_not_call, max_distance, max_fan_out, no_circular",
                new.rule_type
            ))
        })?;
        let severity = new.severity.as_deref().unwrap_or("error");
        let severity = TopologySeverity::from_str_loose(severity).ok_or_else(|| {
            AppError::BadRequest("Invalid severity. Valid: error, warning".to_string())
        })?;
        let rule = TopologyRule {
            id: Uuid::new_v4().to_string(),
            project_id: project.id.to_string(),
            rule_type,
            source_pattern: new.source_pattern,
            target_pattern: new.target_pattern,
            threshold: new.threshold,
            severity,
            description: new.description,
        };
        self.0.create_topology_rule(&rule).await?;
        let told = event(&rule.id, CrudAction::Created, rule.project_id.clone());
        let told = told.with_payload(json!({
            "project_id": rule.project_id,
            "rule_type": format!("{:?}", rule.rule_type),
            "source_pattern": rule.source_pattern,
            "target_pattern": rule.target_pattern,
        }));
        Ok(Written {
            answer: rule,
            events: vec![told],
        })
    }
}

/// It goes.
impl Act for Rules {
    type Answer = Json<Value>;

    async fn act(&self, id: String) -> Result<Written<Json<Value>>> {
        let project = self.0.delete_topology_rule(&id).await?;
        let project =
            project.ok_or_else(|| AppError::NotFound(format!("Topology rule '{id}' not found")))?;
        Ok(Written {
            answer: Json(json!({"deleted": true})),
            events: vec![event(&id, CrudAction::Deleted, project)],
        })
    }
}

// ============================================================================
// What breaks them
// ============================================================================

/// The breaches of every rule of a project, the worst first.
async fn check(State(state): Server, Query(of): Query<Of>) -> Answer<TopologyCheckResult> {
    let start = Instant::now();
    let store = state.orchestrator.neo4j();
    let project_id = project(store, &of.project_slug).await?.id.to_string();
    let rules = store.list_topology_rules(&project_id).await?;
    let violations = store.check_topology_rules(&project_id).await?;
    let errors = violations
        .iter()
        .filter(|v| v.severity == TopologySeverity::Error);
    let error_count = errors.count();
    Ok(Json(TopologyCheckResult {
        project_id,
        rules_checked: rules.len(),
        error_count,
        warning_count: violations.len() - error_count,
        violations,
        timing_ms: start.elapsed().as_millis() as u64,
    }))
}

#[derive(Deserialize)]
struct NewImports {
    project_slug: String,
    file_path: String,
    new_imports: Vec<String>,
}

/// Which rules a file would break with these imports, before it is written.
async fn check_file(State(state): Server, Json(of): Json<NewImports>) -> Answer<Value> {
    let store = state.orchestrator.neo4j();
    let project = project(store, &of.project_slug).await?.id.to_string();
    let violations = store.check_file_topology(&project, &of.file_path, &of.new_imports);
    let violations = violations.await?;
    Ok(Json(json!({
        "file_path": of.file_path,
        "violation_count": violations.len(),
        "has_violations": !violations.is_empty(),
        "violations": violations,
    })))
}
