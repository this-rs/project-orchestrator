//! What the router that learns from the trajectories does, and what it is told to do: from now on, until the server stops.
//! What it does when it starts is in the configuration.
//!
//! - `GET   /api/neural-routing/status`
//! - `GET   /api/neural-routing/config`, `PUT /api/neural-routing/config`
//! - `POST  /api/neural-routing/enable`, `/disable`
//! - `PUT   /api/neural-routing/mode`

use std::sync::{Arc, PoisonError};

use axum::extract::State;
use axum::routing::{get, post, put};
use axum::{Json, Router};
use neural_routing_runtime::config::{CollectionConfig, NeuralRoutingConfig, RoutingMode};
use neural_routing_runtime::TrajectoryCollector;
use serde::Deserialize;
use serde_json::{json, Value};

use super::code::{Answer, Server};
use super::{Domain, Entity, Result};
use crate::api::handlers::{AppError, OrchestratorState};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "neural_routing",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let router = Router::new()
        .route("/api/neural-routing/status", get(status))
        .route("/api/neural-routing/config", get(config).put(set))
        .route("/api/neural-routing/enable", post(enable))
        .route("/api/neural-routing/disable", post(disable))
        .route("/api/neural-routing/mode", put(set_mode))
        .with_state(state.clone());
    vec![Entity::new("neural_routing", "neural_routings", router)]
}

async fn status(State(state): Server) -> Json<Value> {
    let router = state.neural_router.read().await;
    let config = router.config();
    Json(json!({
        "enabled": config.enabled,
        "mode": config.mode,
        "policy_ready": router.policy_ready(),
        "cpu_guard_paused": router.cpu_guard().is_paused(),
        "collecting": collector(&state).is_some_and(|it| it.is_enabled()),
        "metrics": router.nn_router().metrics().snapshot(),
    }))
}

async fn config(State(state): Server) -> Json<Value> {
    let router = state.neural_router.read().await;
    Json(json!({"config": router.config()}))
}

async fn enable(State(state): Server) -> Answer<Value> {
    let on = Change {
        enabled: Some(true),
        ..Default::default()
    };
    follow(&state, on, "Neural routing enabled").await
}

async fn disable(State(state): Server) -> Answer<Value> {
    let off = Change {
        enabled: Some(false),
        ..Default::default()
    };
    follow(&state, off, "Neural routing disabled").await
}

#[derive(Deserialize)]
struct Mode {
    mode: String,
}

async fn set_mode(State(state): Server, Json(to): Json<Mode>) -> Answer<Value> {
    let done = format!("Neural routing mode set to '{}'", to.mode);
    let change = Change {
        mode: Some(to.mode),
        ..Default::default()
    };
    follow(&state, change, &done).await
}

async fn set(State(state): Server, Json(change): Json<Change>) -> Answer<Value> {
    follow(&state, change, "Neural routing configuration updated").await
}

// ============================================================================
// What it is told
// ============================================================================

/// What it does not say does not change.
#[derive(Default, Deserialize)]
struct Change {
    enabled: Option<bool>,
    /// `nn`, or `full`.
    mode: Option<String>,
    inference_timeout_ms: Option<u64>,
    nn_fallback: Option<bool>,
    collection_enabled: Option<bool>,
    collection_buffer_size: Option<usize>,
    nn_top_k: Option<usize>,
    nn_min_similarity: Option<f32>,
    nn_max_route_age_days: Option<u32>,
}

impl Change {
    fn apply(&self, to: &mut NeuralRoutingConfig) -> Result<()> {
        if let Some(mode) = &self.mode {
            to.mode = match mode.as_str() {
                "nn" => RoutingMode::NN,
                "full" => RoutingMode::Full,
                other => {
                    let why = format!("Invalid mode '{other}': expected 'nn' or 'full'");
                    return Err(AppError::BadRequest(why));
                }
            };
        }
        let at_least_one = [
            ("inference_timeout_ms", self.inference_timeout_ms),
            (
                "collection_buffer_size",
                self.collection_buffer_size.map(|n| n as u64),
            ),
            ("nn_top_k", self.nn_top_k.map(|n| n as u64)),
            (
                "nn_max_route_age_days",
                self.nn_max_route_age_days.map(u64::from),
            ),
        ];
        if let Some((name, _)) = at_least_one.iter().find(|(_, n)| *n == Some(0)) {
            return Err(AppError::BadRequest(format!("{name} must be at least 1")));
        }
        if self
            .nn_min_similarity
            .is_some_and(|s| !(0.0..=1.0).contains(&s))
        {
            let why = "nn_min_similarity must be between 0 and 1";
            return Err(AppError::BadRequest(why.into()));
        }
        set_to(&mut to.enabled, self.enabled);
        set_to(&mut to.inference.timeout_ms, self.inference_timeout_ms);
        set_to(&mut to.inference.nn_fallback, self.nn_fallback);
        set_to(&mut to.collection.enabled, self.collection_enabled);
        set_to(&mut to.collection.buffer_size, self.collection_buffer_size);
        set_to(&mut to.nn.top_k, self.nn_top_k);
        set_to(&mut to.nn.min_similarity, self.nn_min_similarity);
        set_to(&mut to.nn.max_route_age_days, self.nn_max_route_age_days);
        Ok(())
    }

    /// Whether what the conversations do is collected from now on, when the change says something of it: as it says, or
    /// as it was asked before when the router starts again. It stops with the router.
    fn collects(&self, now: &NeuralRoutingConfig) -> Option<bool> {
        let with_the_router = self.enabled.map(|on| on && now.collection.enabled);
        self.collection_enabled.or(with_the_router)
    }
}

fn set_to<T>(setting: &mut T, to: Option<T>) {
    if let Some(to) = to {
        *setting = to;
    }
}

/// The router, the conversations that ask it, and what is collected of them follow the change together.
async fn follow(state: &OrchestratorState, change: Change, done: &str) -> Answer<Value> {
    let mut router = state.neural_router.write().await;
    let mut config = router.config().clone();
    change.apply(&mut config)?;
    router.update_config(config.clone());
    if let Some(chats) = &state.chat_manager {
        chats.set_neural_routing_enabled(config.enabled);
    }
    if let Some(on) = change.collects(&config) {
        collect(state, &config.collection, on);
    }
    tracing::info!("{done}");
    Ok(Json(json!({"ok": true, "message": done})))
}

fn collector(state: &OrchestratorState) -> Option<Arc<TrajectoryCollector>> {
    let collector = state.trajectory_collector.read();
    collector.unwrap_or_else(PoisonError::into_inner).clone()
}

fn collect(state: &OrchestratorState, how: &CollectionConfig, on: bool) {
    if let Some(collector) = collector(state) {
        return collector.set_enabled(on);
    }
    // A server that started without one has none until it is asked for.
    let Some(store) = state.trajectory_store.clone().filter(|_| on) else {
        return;
    };
    let how = CollectionConfig {
        enabled: true,
        ..how.clone()
    };
    let (collector, _) = TrajectoryCollector::new(store, &how, None);
    let collector = Arc::new(collector);
    if let Some(chats) = &state.chat_manager {
        chats.set_trajectory_collector(collector.clone());
    }
    let kept = state.trajectory_collector.write();
    *kept.unwrap_or_else(PoisonError::into_inner) = Some(collector);
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::{mock_app_state_with_graph, server_state_with_chat};

    /// A server that started without the router: the conversations ask it once it is on.
    #[tokio::test]
    async fn the_conversations_follow_the_router() {
        let graph = Arc::new(MockGraphStore::new());
        let search = mock_app_state_with_graph(graph.clone()).meili.clone();
        let config = crate::chat::config::ChatConfig::default();
        let chats = crate::chat::ChatManager::new_without_memory(graph.clone(), search, config);
        let chats = Arc::new(chats);
        let state = server_state_with_chat(chats.clone(), graph).await;
        let asked = || chats.neural_routing_enabled.load(Ordering::Relaxed);
        assert!(!asked());
        let _ = enable(State(state.clone())).await.unwrap();
        assert!(asked());
        let _ = disable(State(state)).await.unwrap();
        assert!(!asked());
    }
}
