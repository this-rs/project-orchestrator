//! Only fields displayed in the explorer. No model vectors or node attributes
//! cross the boundary into the UI's retained graph.
use serde::Deserialize;
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Drawing {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Node {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub label: String,
    pub layer: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Edge {
    pub source: String,
    pub target: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub layer: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Projection {
    pub points: Vec<Point>,
    pub synapses: Vec<Synapse>,
    pub method: String,
    pub dimensions: usize,
    pub point_limit: usize,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Point {
    pub id: Uuid,
    pub x: f64,
    pub y: f64,
    pub content_preview: String,
    pub importance: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Synapse {
    pub source: Uuid,
    pub target: Uuid,
    pub weight: f64,
}
