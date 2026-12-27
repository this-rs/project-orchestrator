//! The fields used by the project catalogs. Details have the same top-level
//! fields as list items, plus the states, transitions or code entities.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Heading {
    pub id: Uuid,
    pub project_id: Option<Uuid>,
    pub name: String,
    pub description: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct SkillSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub status: String,
    pub energy: f64,
    pub activation_count: i64,
    pub note_count: i64,
    pub decision_count: i64,
    pub version: i64,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct PersonaSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub status: String,
    pub energy: f64,
    pub activation_count: i64,
    pub model_preference: Option<String>,
    pub origin: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ProtocolSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub protocol_category: String,
    pub trigger_mode: String,
    pub skill_id: Option<Uuid>,
    #[serde(default)]
    pub states: Vec<StateSeen>,
    #[serde(default)]
    pub transitions: Vec<TransitionSeen>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct StateSeen {
    pub id: Uuid,
    pub name: String,
    pub state_type: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct TransitionSeen {
    pub from_state: Uuid,
    pub to_state: Uuid,
    pub trigger: String,
    pub guard: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct FeatureGraphsSeen {
    pub feature_graphs: Vec<FeatureGraphSeen>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct FeatureGraphSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub entity_count: Option<i64>,
    pub entry_function: Option<String>,
    #[serde(default)]
    pub entities: Vec<EntitySeen>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct EntitySeen {
    pub entity_type: String,
    pub entity_id: String,
    pub name: Option<String>,
    pub role: Option<String>,
    pub file_path: Option<String>,
    pub signature: Option<String>,
}

/// Editing must omit project_id. Sending null promotes a skill or protocol to global.
#[derive(Debug, Serialize)]
pub struct Rename {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Serialize)]
pub struct NewInProject {
    pub project_id: Uuid,
    #[serde(flatten)]
    pub fields: Rename,
}

/// The initial transition refers to the states by name. GET returns UUIDs instead.
#[derive(Debug, Serialize)]
pub struct NewProtocol {
    #[serde(flatten)]
    pub protocol: NewInProject,
    states: [NewState; 2],
    transitions: [NewTransition; 1],
}

#[derive(Debug, Serialize)]
struct NewState {
    name: &'static str,
    state_type: &'static str,
}

#[derive(Debug, Serialize)]
struct NewTransition {
    from_state: &'static str,
    to_state: &'static str,
    trigger: String,
}

impl NewProtocol {
    pub fn with_trigger(protocol: NewInProject, trigger: String) -> Self {
        Self {
            protocol,
            states: [
                NewState {
                    name: "start",
                    state_type: "start",
                },
                NewState {
                    name: "done",
                    state_type: "terminal",
                },
            ],
            transitions: [NewTransition {
                from_state: "start",
                to_state: "done",
                trigger,
            }],
        }
    }
}

#[derive(Debug, Serialize)]
pub struct IncludeEntity {
    pub entity_type: String,
    pub entity_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn only_creation_sets_project_and_initial_transition_targets_named_states() {
        let fields = Rename {
            name: "release".into(),
            description: "Ship".into(),
        };
        assert_eq!(
            to_value(&fields).unwrap(),
            json!({"name":"release","description":"Ship"})
        );
        let project_id = Uuid::from_u128(11);
        let create = NewInProject { project_id, fields };
        let request = to_value(NewProtocol::with_trigger(create, "ship".into())).unwrap();
        assert_eq!(request["project_id"], json!(project_id));
        assert_eq!(request["name"], "release");
        assert_eq!(request["states"][0]["state_type"], "start");
        assert_eq!(request["states"][1]["state_type"], "terminal");
        assert_eq!(
            request["transitions"][0]["from_state"],
            request["states"][0]["name"]
        );
        assert_eq!(
            request["transitions"][0]["to_state"],
            request["states"][1]["name"]
        );
        assert_eq!(request["transitions"][0]["trigger"], "ship");
    }

    #[test]
    fn graph_list_envelope_and_flat_detail_decode_with_optional_fields_missing() {
        let mut graph = json!({
            "id": Uuid::from_u128(1), "project_id": Uuid::from_u128(2),
            "name": "sync", "created_at": "2026-01-01T00:00:00Z"
        });
        let page: FeatureGraphsSeen =
            from_value(json!({"feature_graphs":[graph], "count":1})).unwrap();
        graph["entities"] = json!([{"entity_id":"src/main.rs","entity_type":"file"}]);
        let detail: FeatureGraphSeen = from_value(graph).unwrap();
        assert_eq!(page.feature_graphs[0].heading, detail.heading);
        assert!(page.feature_graphs[0].entities.is_empty());
        assert_eq!(detail.entities[0].entity_id, "src/main.rs");
    }
}
