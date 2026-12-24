//! The constraints of a plan: what its tasks must respect.
//!
//! - `GET/POST          /api/plans/{plan_id}/constraints`
//! - `GET/PATCH/DELETE  /api/constraints/{constraint_id}`
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::routing::get;
use axum::Router;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use super::{change, create, delete, list, read, serve};
use super::{
    Change, Create, Delete, Domain, Entity, List, NoFilter, Read, Resource, Result, Written,
};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::{ConstraintNode, ConstraintType};
use crate::neo4j::GraphStore;
use crate::plan::models::AddConstraintRequest;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "constraints",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route(
            "/api/plans/{plan_id}/constraints",
            get(list::<Constraints>).post(create::<Constraints>),
        )
        .route(
            "/api/constraints/{constraint_id}",
            get(read::<Constraints>)
                .patch(change::<Constraints>)
                .delete(delete::<Constraints>),
        )
        .with_state(serve(state, Constraints(state.orchestrator.neo4j_arc())));
    vec![Entity::new("constraint", "constraints", routes)]
}

struct Constraints(Arc<dyn GraphStore>);

impl Constraints {
    fn event(id: Uuid, action: CrudAction) -> CrudEvent {
        CrudEvent::new(EntityType::Constraint, action, id.to_string())
    }
}

impl Resource for Constraints {
    /// A plan.
    type Parent = Uuid;
    type Id = Uuid;
}

impl List for Constraints {
    type Filter = NoFilter;
    type Answer = Vec<ConstraintNode>;

    async fn list(&self, plan_id: Uuid, _: NoFilter) -> Result<Self::Answer> {
        Ok(self.0.get_plan_constraints(plan_id).await?)
    }
}

impl Read for Constraints {
    type Answer = ConstraintNode;

    async fn read(&self, id: Uuid) -> Result<ConstraintNode> {
        let found = self.0.get_constraint(id).await?;
        found.ok_or_else(|| AppError::NotFound("Constraint not found".into()))
    }
}

impl Create for Constraints {
    type Request = AddConstraintRequest;
    type Answer = ConstraintNode;

    async fn create(
        &self,
        plan_id: Uuid,
        req: AddConstraintRequest,
    ) -> Result<Written<ConstraintNode>> {
        let constraint = ConstraintNode::new(req.constraint_type, req.description, req.enforced_by);
        let written = self.0.create_constraint(plan_id, &constraint).await;
        written.map_err(|e| {
            if e.to_string().contains("not found in Neo4j") {
                AppError::NotFound(format!("Plan {plan_id} not found"))
            } else {
                AppError::Internal(e)
            }
        })?;
        let kind = constraint.constraint_type.to_string();
        Ok(Written {
            event: Self::event(constraint.id, CrudAction::Created)
                .with_payload(json!({"plan_id": plan_id, "constraint_type": kind})),
            answer: constraint,
        })
    }
}

/// Request to update a constraint
#[derive(Deserialize)]
pub struct UpdateConstraintRequest {
    pub description: Option<String>,
    pub constraint_type: Option<ConstraintType>,
    pub enforced_by: Option<String>,
}

impl Change for Constraints {
    type Request = UpdateConstraintRequest;

    async fn change(&self, id: Uuid, req: UpdateConstraintRequest) -> Result<CrudEvent> {
        self.0
            .update_constraint(id, req.description, req.constraint_type, req.enforced_by)
            .await?;
        Ok(Self::event(id, CrudAction::Updated).with_payload(json!({"constraint_id": id})))
    }
}

impl Delete for Constraints {
    async fn delete(&self, id: Uuid) -> Result<CrudEvent> {
        self.0.delete_constraint(id).await?;
        Ok(Self::event(id, CrudAction::Deleted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn test_update_constraint_request_with_enum() {
        let json = r#"{"constraint_type":"performance","description":"Must be fast"}"#;
        let req: UpdateConstraintRequest = serde_json::from_str(json).unwrap();
        assert_eq!(
            req.constraint_type,
            Some(crate::neo4j::models::ConstraintType::Performance)
        );
        assert_eq!(req.description, Some("Must be fast".to_string()));
        assert_eq!(req.enforced_by, None);
    }

    #[test]
    fn test_update_constraint_request_all_enum_variants() {
        for variant in ["performance", "security", "style", "compatibility", "other"] {
            let json = format!(r#"{{"constraint_type":"{}"}}"#, variant);
            let req: UpdateConstraintRequest = serde_json::from_str(&json).unwrap();
            assert!(
                req.constraint_type.is_some(),
                "Failed to parse constraint_type: {}",
                variant
            );
        }
    }

    #[test]
    fn test_update_constraint_request_empty() {
        let json = r#"{}"#;
        let req: UpdateConstraintRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.description, None);
        assert_eq!(req.constraint_type, None);
        assert_eq!(req.enforced_by, None);
    }
}
