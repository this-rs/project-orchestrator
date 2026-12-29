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

#[derive(Debug, Serialize)]
pub struct IncludeEntity {
    pub entity_type: String,
    pub entity_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json};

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
