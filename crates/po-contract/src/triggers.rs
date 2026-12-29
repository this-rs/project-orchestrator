//! What makes a protocol start by itself: an event of PO, and what is asked of it.

use chrono::{DateTime, Utc};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::events::{CrudAction, EntityType};

/// A trigger: `GET /api/event-triggers`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerSeen {
    pub id: Uuid,
    pub name: String,
    pub enabled: bool,
    pub protocol_id: Uuid,
    /// What the protocol is called. None: it is gone, and nothing starts any more.
    #[serde(default)]
    pub protocol_name: Option<String>,
    #[serde(flatten)]
    pub waits_for: WaitsFor,
    /// How long it does not answer after it did, in seconds.
    #[serde(default)]
    pub cooldown_secs: u32,
    /// Only what happens in this project. None: in all of them.
    #[serde(default)]
    pub project_scope: Option<Uuid>,
    pub updated_at: DateTime<Utc>,
}

/// The event that it answers to. What is not said is whatever it is.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WaitsFor {
    /// The kind of what it happens to, by its word in [`EntityType`].
    #[serde(default)]
    pub entity_type_pattern: Option<String>,
    /// What happens to it, by its word in [`CrudAction`].
    #[serde(default)]
    pub action_pattern: Option<String>,
    /// What the event has to say: a value for each name, or one of several.
    #[serde(default)]
    pub payload_conditions: Option<Value>,
}

impl WaitsFor {
    /// What the event has to say, by name. What is kept in another shape asks for nothing.
    pub fn conditions(&self) -> impl Iterator<Item = (&String, &Value)> {
        let all = self.payload_conditions.as_ref().and_then(Value::as_object);
        all.into_iter().flatten()
    }

    /// Whether PO has events of that name. One that was written with a word of its own waits for ever, and nothing says it.
    pub fn is_known(&self) -> bool {
        fn is<T: DeserializeOwned>(word: &Option<String>) -> bool {
            let word = word.as_deref();
            word.is_none_or(|word| serde_json::from_value::<T>(word.into()).is_ok())
        }
        is::<EntityType>(&self.entity_type_pattern) && is::<CrudAction>(&self.action_pattern)
    }
}

/// To write one: `POST /api/event-triggers`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NewTrigger {
    pub protocol_id: Uuid,
    #[serde(flatten)]
    pub says: TriggerSays,
}

/// All that one can say of it, and change: `PUT /api/event-triggers/{id}`, where `null` takes away.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TriggerSays {
    pub name: String,
    #[serde(flatten)]
    pub waits_for: WaitsFor,
    pub cooldown_secs: u32,
    pub project_scope: Option<Uuid>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_what_po_tells_can_be_waited_for() {
        let waits = |kind: Option<&str>, action: Option<&str>| WaitsFor {
            entity_type_pattern: kind.map(str::to_string),
            action_pattern: action.map(str::to_string),
            payload_conditions: None,
        };
        assert!(waits(None, None).is_known());
        assert!(waits(Some("task"), Some("status_changed")).is_known());
        assert!(!waits(Some("Task"), None).is_known());
        assert!(!waits(Some("task"), Some("StatusChanged")).is_known());
    }

    #[test]
    fn what_is_taken_away_is_said() {
        let says = TriggerSays {
            name: "a".into(),
            waits_for: WaitsFor {
                entity_type_pattern: Some("task".into()),
                ..Default::default()
            },
            cooldown_secs: 0,
            project_scope: None,
        };
        let expected = json!({"name": "a", "entity_type_pattern": "task", "action_pattern": null,
            "payload_conditions": null, "cooldown_secs": 0, "project_scope": null});
        assert_eq!(json!(says), expected);
    }
}
