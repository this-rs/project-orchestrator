//! The features of a project, which follow its code: built again each time it was read, and proposed when it has none.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::future::Future;
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use dashmap::DashMap;
use serde_json::json;
use tokio::sync::Mutex;
use uuid::Uuid;

use super::runner::{FeatureGraphProposal, Orchestrator};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::FeatureGraphNode;

/// How many are made of the functions that are linked the most, when no model proposes any.
const BY_DEFAULT: usize = 10;

type Proposed = Vec<FeatureGraphProposal>;

/// Whose turn it is, for each project.
static TURNS: LazyLock<DashMap<Uuid, Arc<Mutex<()>>>> = LazyLock::new(DashMap::new);

/// What the clients hear of a feature: where it is, and its name.
pub fn event(graph: &FeatureGraphNode, action: CrudAction) -> CrudEvent {
    let says = json!({"name": graph.name, "project_id": graph.project_id});
    CrudEvent::new(EntityType::FeatureGraph, action, graph.id.to_string())
        .with_payload(says)
        .in_project(Some(graph.project_id))
}

impl Orchestrator {
    /// Once the code of a project was read, and analysed: a feature stays in the community of its function.
    pub(super) async fn follow_with_features(&self, project: Uuid) {
        let proposed = Self::propose_feature_graphs_with_llm(self.neo4j(), project);
        self.follow(project, proposed).await;
    }

    /// One at a time: two readings of a new project that end together would each find it without features, ask a model, and
    /// build the same ones.
    async fn follow(&self, project: Uuid, proposed: impl Future<Output = Proposed>) {
        let turn = TURNS.entry(project).or_default().clone();
        let _mine = turn.lock().await;
        if let Err(error) = self.build_features_again(project, proposed).await {
            tracing::warn!(%project, %error, "its features do not follow its code");
        }
    }

    async fn build_features_again(
        &self,
        project: Uuid,
        proposed: impl Future<Output = Proposed>,
    ) -> Result<()> {
        let store = self.neo4j();
        let there = store.list_feature_graphs(Some(project)).await?;
        if there.is_empty() {
            if self.build_features(project, proposed.await).await == 0 {
                let linked = store.get_top_entry_functions(project, BY_DEFAULT).await?;
                let proposed = linked.into_iter().map(FeatureGraphProposal::of_function);
                self.build_features(project, proposed.collect()).await;
            }
            return Ok(());
        }
        // Those that someone made by hand are theirs.
        for graph in there.iter().filter(|graph| graph.entry_function.is_some()) {
            match store.refresh_feature_graph(graph.id).await {
                Ok(_) => self.emit(event(graph, CrudAction::Updated)),
                // Its function is gone, most often: it stays as it was.
                Err(error) => {
                    tracing::warn!(feature = graph.name, %error, "a feature was not built again")
                }
            }
        }
        Ok(())
    }

    /// Builds those that can be, and says how many.
    async fn build_features(&self, project: Uuid, proposed: Proposed) -> usize {
        let store = self.neo4j();
        let mut built = 0;
        for asked in proposed {
            let (function, depth) = (&asked.entry_function, asked.depth);
            let (says, follows) = (
                asked.description.as_deref(),
                asked.include_relations.as_deref(),
            );
            let feature = store
                .auto_build_feature_graph(
                    &asked.name,
                    says,
                    project,
                    function,
                    depth,
                    follows,
                    None,
                )
                .await;
            match feature {
                Ok(Some(feature)) => {
                    tracing::info!(
                        feature = asked.name,
                        entities = feature.entities.len(),
                        "a feature is built"
                    );
                    self.emit(event(&feature.graph, CrudAction::Created));
                    built += 1;
                }
                Ok(None) => {
                    tracing::info!(
                        feature = asked.name,
                        function,
                        "a feature is proposed around no function"
                    )
                }
                Err(error) => {
                    tracing::warn!(feature = asked.name, %error, "a feature was not built")
                }
            }
        }
        built
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::{mock_app_state_with_graph, test_project};

    /// It is read when it is created, and again when somebody asks for it at once.
    #[tokio::test]
    async fn a_project_that_is_read_twice_at_once_has_each_feature_once() {
        let (graph, project) = a_project().await;
        let state = mock_app_state_with_graph(graph.clone());
        let orchestrator = Orchestrator::new(state).await.unwrap();
        // The model that is asked takes a while.
        let proposed = || async {
            tokio::task::yield_now().await;
            let around = |name: &str| FeatureGraphProposal::of_function(name.into());
            ["run", "stop"].map(around).to_vec()
        };
        let follow = || orchestrator.follow(project.id, proposed());
        tokio::join!(follow(), follow());
        let features = graph.list_feature_graphs(Some(project.id)).await.unwrap();
        let mut names: Vec<&str> = features.iter().map(|it| it.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["run", "stop"]);
    }

    /// Two functions, `run` and `stop`, and no feature.
    async fn a_project() -> (Arc<MockGraphStore>, crate::neo4j::models::ProjectNode) {
        let graph = Arc::new(MockGraphStore::new());
        let project = test_project();
        graph.create_project(&project).await.unwrap();
        for (name, line) in [("run", 1), ("stop", 9)] {
            let function = serde_json::from_value(json!({
                "name": name, "visibility": "public", "params": [], "return_type": null, "generics": [],
                "is_async": false, "is_unsafe": false, "complexity": 1, "file_path": "src/a.rs",
                "line_start": line, "line_end": line, "docstring": null,
            }));
            graph.upsert_function(&function.unwrap()).await.unwrap();
        }
        (graph, project)
    }

    #[tokio::test]
    async fn the_features_of_a_project_follow_its_code() {
        let (graph, project) = a_project().await;
        let bus = Arc::new(crate::events::HybridEmitter::new(Arc::new(
            crate::events::EventBus::default(),
        )));
        let mut heard = bus.subscribe();
        let state = mock_app_state_with_graph(graph.clone());
        let orchestrator = Orchestrator::with_event_bus(state, bus).await.unwrap();

        // Around the functions that are there; a model may name another.
        let proposed = ["run", "gone"].map(|name| FeatureGraphProposal::of_function(name.into()));
        let built = orchestrator.build_features(project.id, proposed.to_vec());
        assert_eq!(built.await, 1);
        let by_hand = FeatureGraphNode {
            id: Uuid::new_v4(),
            name: "by hand".into(),
            entry_function: None,
            ..graph.list_feature_graphs(None).await.unwrap().remove(0)
        };
        graph.create_feature_graph(&by_hand).await.unwrap();

        // The code changes: `run` calls `stop` now.
        let mut calls = graph.call_relationships.write().await;
        calls.insert("run".into(), vec!["stop".into()]);
        drop(calls);
        orchestrator.follow_with_features(project.id).await;
        let features = graph.list_feature_graphs(Some(project.id)).await.unwrap();
        assert_eq!(features.len(), 2);
        let of = |name: &str| features.iter().find(|f| f.name == name).unwrap();
        let of_run = graph.get_feature_graph_detail(of("run").id).await.unwrap();
        let included = of_run.unwrap().entities.into_iter().map(|e| e.entity_id);
        assert_eq!(included.collect::<Vec<_>>(), ["run", "stop", "src/a.rs"]);
        assert_eq!(of("by hand").entity_count, Some(0));

        let told = std::iter::from_fn(|| heard.try_recv().ok());
        let told = told.filter(|e| e.entity_type == EntityType::FeatureGraph);
        let told: Vec<_> = told
            .map(|e| (e.action, e.entity_id, e.project_id))
            .collect();
        let run = |action| {
            (
                action,
                of("run").id.to_string(),
                Some(project.id.to_string()),
            )
        };
        assert_eq!(told, [run(CrudAction::Created), run(CrudAction::Updated)]);
    }
}
