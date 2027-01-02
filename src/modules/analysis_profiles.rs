//! How much each type of link weighs in an analysis of the code.
//!
//! - `GET/POST    /api/analysis-profiles`
//! - `GET/DELETE  /api/analysis-profiles/{profile_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashMap;
use std::sync::Arc;

use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use serde::Deserialize;
use uuid::Uuid;

use super::{create, delete, list, read, serve};
use super::{Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::models::{builtin_profiles, AnalysisProfile, FusionWeights};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "analysis_profiles",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route(
            "/api/analysis-profiles",
            get(list::<Profiles>).post(create::<Profiles>),
        )
        .route(
            "/api/analysis-profiles/{profile_id}",
            get(read::<Profiles>).delete(delete::<Profiles>),
        )
        .with_state(serve(state, Profiles(state.orchestrator.neo4j_arc())));
    vec![Entity::new("analysis_profile", "analysis_profiles", routes)]
}

/// The profile of this name, or of this identifier: one that PO comes with, one of everyone, or one of the project.
pub(super) async fn profile(
    store: &dyn GraphStore,
    named: &str,
    project: Option<Uuid>,
) -> Result<AnalysisProfile> {
    let is_it = |profile: &AnalysisProfile| profile.name == named || profile.id == named;
    if let Some(profile) = builtin_profiles().into_iter().find(is_it) {
        return Ok(profile);
    }
    let project = project.map(|id| id.to_string());
    let listed = store.list_analysis_profiles(project.as_deref()).await?;
    let found = listed.into_iter().find(is_it);
    found.ok_or_else(|| AppError::NotFound(format!("Analysis profile '{named}' not found")))
}

struct Profiles(Arc<dyn GraphStore>);

impl Resource for Profiles {
    type Parent = ();
    /// Those that PO comes with have a name for an identifier.
    type Id = String;
}

#[derive(Debug, Deserialize)]
pub struct ListProfilesQuery {
    pub project_id: Option<String>,
}

impl List for Profiles {
    type Filter = ListProfilesQuery;
    type Answer = Vec<AnalysisProfile>;

    /// Those of a project and of everyone, or of everyone alone.
    async fn list(&self, (): (), asked: ListProfilesQuery) -> Result<Self::Answer> {
        let project = asked.project_id.as_deref();
        Ok(self.0.list_analysis_profiles(project).await?)
    }
}

impl Read for Profiles {
    type Filter = NoFilter;
    type Answer = AnalysisProfile;

    async fn read(&self, id: String, _: NoFilter) -> Result<AnalysisProfile> {
        let found = self.0.get_analysis_profile(&id).await?;
        found.ok_or_else(|| AppError::NotFound(format!("Analysis profile '{id}' not found")))
    }
}

#[derive(Debug, Deserialize)]
pub struct CreateProfileBody {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Project scope — None = global profile
    #[serde(default)]
    pub project_id: Option<String>,
    /// Edge type weights (e.g. {"IMPORTS": 0.8, "CALLS": 0.5})
    #[serde(default)]
    pub edge_weights: HashMap<String, f64>,
    /// Fusion weights for multi-signal analysis
    #[serde(default)]
    pub fusion_weights: Option<FusionWeights>,
}

impl CreateProfileBody {
    fn check(&self) -> std::result::Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("name cannot be empty".to_string());
        }
        if self.name.len() > 200 {
            return Err("name must be 200 characters or less".to_string());
        }
        if let Some((key, weight)) = self.edge_weights.iter().find(|(_, weight)| **weight < 0.0) {
            return Err(format!(
                "edge weight for '{key}' must be non-negative, got {weight}"
            ));
        }
        self.fusion_weights
            .as_ref()
            .map_or(Ok(()), |w| w.validate())
    }
}

impl Create for Profiles {
    type Request = CreateProfileBody;
    type Answer = AnalysisProfile;
    const CREATED: StatusCode = StatusCode::CREATED;

    async fn create(&self, (): (), body: CreateProfileBody) -> Result<Written<AnalysisProfile>> {
        body.check().map_err(AppError::BadRequest)?;
        let profile = AnalysisProfile {
            id: Uuid::new_v4().to_string(),
            project_id: body.project_id,
            name: body.name,
            description: body.description,
            edge_weights: body.edge_weights,
            fusion_weights: body.fusion_weights.unwrap_or_default(),
            is_builtin: false, // User-created profiles are never built-in
        };
        self.0.create_analysis_profile(&profile).await?;
        let mut event = CrudEvent::new(
            EntityType::AnalysisProfile,
            CrudAction::Created,
            &*profile.id,
        )
        .with_payload(serde_json::json!({
            "name": profile.name,
            "project_id": profile.project_id,
        }));
        if let Some(project) = &profile.project_id {
            event = event.with_project_id(project);
        }
        Ok(Written {
            answer: profile,
            events: vec![event],
        })
    }
}

impl Delete for Profiles {
    /// One that PO comes with is refused.
    async fn delete(&self, id: String) -> Result<CrudEvent> {
        let deleted = self.0.delete_analysis_profile(&id).await;
        deleted.map_err(|e| {
            let msg = e.to_string();
            if msg.contains("Cannot delete built-in") {
                AppError::BadRequest(msg)
            } else {
                AppError::Internal(e)
            }
        })?;
        Ok(CrudEvent::new(
            EntityType::AnalysisProfile,
            CrudAction::Deleted,
            id,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;
    use serde_json::json;

    #[test]
    fn test_create_profile_body_deserialization_minimal() {
        let json = json!({"name": "debug"});
        let body: CreateProfileBody = serde_json::from_value(json).unwrap();
        assert_eq!(body.name, "debug");
        assert!(body.description.is_none());
        assert!(body.project_id.is_none());
        assert!(body.edge_weights.is_empty());
        assert!(body.fusion_weights.is_none());
    }

    #[test]
    fn test_create_profile_body_deserialization_full() {
        let json = json!({
            "name": "security",
            "description": "Security-focused profile",
            "project_id": "abc-123",
            "edge_weights": {"IMPORTS": 0.8, "CALLS": 0.5, "AFFECTS": 1.0}
        });
        let body: CreateProfileBody = serde_json::from_value(json).unwrap();
        assert_eq!(body.name, "security");
        assert_eq!(
            body.description.as_deref(),
            Some("Security-focused profile")
        );
        assert_eq!(body.project_id.as_deref(), Some("abc-123"));
        assert_eq!(body.edge_weights.len(), 3);
        assert_eq!(body.edge_weights["IMPORTS"], 0.8);
    }

    #[test]
    fn test_list_profiles_query_deserialization() {
        let json = json!({"project_id": "proj-1"});
        let query: ListProfilesQuery = serde_json::from_value(json).unwrap();
        assert_eq!(query.project_id.as_deref(), Some("proj-1"));
    }

    #[test]
    fn test_list_profiles_query_empty() {
        let json = json!({});
        let query: ListProfilesQuery = serde_json::from_value(json).unwrap();
        assert!(query.project_id.is_none());
    }

    #[test]
    fn test_create_profile_body_edge_weights_empty_default() {
        let json = json!({"name": "test"});
        let body: CreateProfileBody = serde_json::from_value(json).unwrap();
        assert!(body.edge_weights.is_empty());
    }

    #[test]
    fn test_create_profile_body_with_zero_weight() {
        let json = json!({
            "name": "minimal",
            "edge_weights": {"IMPORTS": 0.0}
        });
        let body: CreateProfileBody = serde_json::from_value(json).unwrap();
        assert_eq!(body.edge_weights["IMPORTS"], 0.0);
    }
}
