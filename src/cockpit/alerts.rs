//! What the server asks somebody to look at. An alert is raised here, and seen here: it is kept once, whatever the times
//! it is met, and what is told of it is told under the id that it has.

use anyhow::Result;
use serde_json::{json, Value};

use crate::events::{CrudAction, CrudEvent, EntityType, EventEmitter};
use crate::neo4j::models::AlertNode;
use crate::neo4j::GraphStore;

/// Raises an alert, and tells it when somebody may listen: that it is new, or that it was met again. `says` is what it
/// adds to its type.
pub async fn raise(
    store: &dyn GraphStore,
    bus: Option<&dyn EventEmitter>,
    alert: &AlertNode,
    says: Value,
) -> Result<AlertNode> {
    let kept = store.create_alert(alert).await?;
    let Some(bus) = bus else {
        return Ok(kept);
    };
    let mut told = json!({"alert_type": kept.alert_type});
    if let (Value::Object(told), Value::Object(says)) = (&mut told, says) {
        told.extend(says);
    }
    let action = match kept.occurrence_count {
        0 | 1 => CrudAction::Created,
        _ => CrudAction::Updated,
    };
    tell(bus, &kept, action, told);
    Ok(kept)
}

/// Somebody has seen it: who. The first one who said so stays the one who did.
pub async fn see(
    store: &dyn GraphStore,
    bus: &dyn EventEmitter,
    alert: AlertNode,
    who: String,
) -> Result<String> {
    if let Some(first) = alert.acknowledged_by.clone().filter(|_| alert.acknowledged) {
        return Ok(first);
    }
    store.acknowledge_alert(alert.id, &who).await?;
    let told = json!({"acknowledged": true, "acknowledged_by": who});
    tell(bus, &alert, CrudAction::Updated, told);
    Ok(who)
}

fn tell(bus: &dyn EventEmitter, alert: &AlertNode, action: CrudAction, says: Value) {
    let event = CrudEvent::new(EntityType::Alert, action, alert.id.to_string()).with_payload(says);
    bus.emit(match alert.project_id {
        Some(project) => event.with_project_id(project.to_string()),
        None => event,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventBus;
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::models::AlertSeverity;
    use uuid::Uuid;

    #[tokio::test]
    async fn an_alert_met_again_is_told_under_the_name_that_it_has() {
        let (store, bus) = (MockGraphStore::new(), EventBus::default());
        let mut heard = bus.subscribe();
        let project = Uuid::new_v4();
        let behind = |commits: usize| {
            let says = format!("{commits} commit(s) behind");
            let kind = "git_drift".to_string();
            let severity = AlertSeverity::Warning;
            AlertNode::new_for_subject(kind, severity, says, Some(project), "behind-origin")
        };
        let mut raised = async |commits: usize| {
            let says = json!({"commits_behind": commits});
            let kept = raise(&store, Some(&bus), &behind(commits), says).await;
            let told = heard.try_recv().unwrap();
            assert_eq!(told.entity_id, kept.as_ref().unwrap().id.to_string());
            assert_eq!(told.project_id, Some(project.to_string()));
            let expected = json!({"alert_type": "git_drift", "commits_behind": commits});
            assert_eq!(told.payload, expected);
            (kept.unwrap(), told.action)
        };
        let (first, new) = raised(3).await;
        let (again, known) = raised(5).await;
        assert_eq!((new, known), (CrudAction::Created, CrudAction::Updated));
        assert_eq!((again.id, again.occurrence_count), (first.id, 2));
        assert_eq!(again.message, "5 commit(s) behind");

        // Nobody listens yet: it is kept all the same.
        let quiet = raise(&store, None, &behind(7), json!({})).await.unwrap();
        assert_eq!((quiet.id, quiet.occurrence_count), (first.id, 3));
        assert!(heard.try_recv().is_err());
    }
}
