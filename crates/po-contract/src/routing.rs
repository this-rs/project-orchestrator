//! The router that learns from the conversations: what it follows, and what it found.
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Routing {
    pub enabled: bool,
    pub mode: Mode,
    pub collecting: bool,
    /// Whether a trained model is there. Without one, it only looks at the nearest conversations, whatever `mode` says.
    pub policy_ready: bool,
    pub cpu_guard_paused: bool,
    pub metrics: Metrics,
}

/// Where it looks for the way to take.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// In the conversations that are the nearest.
    NN,
    /// In a trained model, then in those.
    Full,
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NN => "nn",
            Self::Full => "full",
        })
    }
}

impl FromStr for Mode {
    type Err = ();

    fn from_str(said: &str) -> Result<Self, ()> {
        let all = [Self::NN, Self::Full];
        all.into_iter().find(|it| it.to_string() == said).ok_or(())
    }
}

/// Since the server started.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Metrics {
    pub total_queries: u64,
    pub hits: u64,
    pub cache_hits: u64,
    pub avg_similarity: f64,
    pub avg_reward: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RoutingFollows {
    pub config: RoutingConfig,
}

/// What it follows, of what a screen shows.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RoutingConfig {
    pub enabled: bool,
    pub mode: Mode,
    pub inference: Inference,
    pub collection: Collection,
    pub nn: Nearest,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Inference {
    /// What a message waits for its answer, at most.
    pub timeout_ms: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Collection {
    pub enabled: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Nearest {
    pub top_k: usize,
    /// From 0 to 1.
    pub min_similarity: f32,
    pub max_route_age_days: u32,
}

/// What changes: what is not said does not.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SetRouting {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<Mode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inference_timeout_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collection_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nn_top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nn_min_similarity: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nn_max_route_age_days: Option<u32>,
}
