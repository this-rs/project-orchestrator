//! The features of a project: for each, the part of its code that makes it.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::catalog::Heading;

/// A feature graph, as the screens read it in a list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureGraphSeen {
    #[serde(flatten)]
    pub heading: Heading,
    pub entity_count: Option<i64>,
    /// The function that it was built from. None: somebody composed it.
    pub entry_function: Option<String>,
    /// How many calls away it goes.
    pub build_depth: Option<u32>,
}

/// `GET /api/feature-graphs/{id}`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureGraphWhole {
    #[serde(flatten)]
    pub graph: FeatureGraphSeen,
    #[serde(default)]
    pub entities: Vec<EntitySeen>,
    #[serde(default)]
    pub relations: Vec<RelationSeen>,
}

/// Something of the code that makes the feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntitySeen {
    /// `File`, `Function`, `Struct`, `Trait` or `Enum`.
    pub entity_type: String,
    /// The path of a file, the name of the rest.
    pub entity_id: String,
    pub name: Option<String>,
    /// `entry_point`, `core_logic`, `api_surface`, `data_model`, `trait_contract` or `support`.
    pub role: Option<String>,
    /// From 0 to 1, once the code was analysed.
    pub importance_score: Option<f64>,
    /// Where it is written.
    pub file_path: Option<String>,
    pub docstring: Option<String>,
    pub signature: Option<String>,
    pub line_start: Option<u32>,
    pub visibility: Option<String>,
}

/// What one of them does to another: `CALLS`, `IMPORTS`, `IMPLEMENTS_TRAIT`, `IMPLEMENTS_FOR`, `EXTENDS`, `IMPLEMENTS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationSeen {
    pub source_type: String,
    pub source_id: String,
    pub target_type: String,
    pub target_id: String,
    pub relation_type: String,
}

/// `GET /api/feature-graphs/{id}/statistics`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureMeasured {
    pub entity_count: usize,
    pub role_breakdown: HashMap<String, usize>,
    /// The relations between what it includes.
    pub internal_edge_count: usize,
    /// Those that go out of it.
    pub external_edge_count: usize,
    /// Of all the relations that there could be inside, the part that there is.
    pub cohesion: f64,
    /// Of all the relations of what it includes, the part that goes out.
    pub coupling: f64,
    pub avg_importance: Option<f64>,
}

/// `GET /api/feature-graphs/{id}/overlapping`: those that share something with it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeaturesNear {
    pub overlapping: Vec<FeatureNear>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureNear {
    pub id: Uuid,
    pub name: String,
    pub entity_count: usize,
    pub shared_count: usize,
    /// Of the smaller of the two, the part that is in both.
    pub overlap_ratio: f64,
}

/// `POST /api/feature-graphs/{id}/entities`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncludeEntity {
    pub entity_type: String,
    pub entity_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// `POST /api/feature-graphs/auto-build`: what a function calls, what calls it, and where all that is written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureAround {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub project_id: Uuid,
    pub entry_function: String,
    pub depth: u32,
    /// Besides the calls: `imports`, `implements_trait`, `implements_for`.
    pub include_relations: Vec<String>,
    /// To stay in the part of the code that the function is of.
    pub filter_community: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn what_was_never_analysed_is_read_too() {
        let graph = json!({
            "id": Uuid::from_u128(1), "project_id": Uuid::from_u128(2), "name": "sync",
            "created_at": "2026-01-01T00:00:00Z",
            "entities": [{"entity_id": "src/main.rs", "entity_type": "File"}],
        });
        let whole: FeatureGraphWhole = from_value(graph).unwrap();
        assert_eq!(whole.entities[0].entity_id, "src/main.rs");
        assert!(whole.relations.is_empty() && whole.graph.entry_function.is_none());
    }

    #[test]
    fn a_role_that_is_not_chosen_is_not_told() {
        let include = IncludeEntity {
            entity_type: "file".into(),
            entity_id: "src/main.rs".into(),
            role: None,
        };
        assert_eq!(
            to_value(include).unwrap(),
            json!({"entity_type": "file", "entity_id": "src/main.rs"})
        );
    }
}
