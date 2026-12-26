//! What a test of the obrain backend does to its base: open it, stop it, open it again, hurt it.
#![cfg(feature = "obrain-backend")]

use std::path::Path;
use std::sync::Arc;

use obrain_common::types::NodeId;
use obrain_engine::ObrainDB;
use project_orchestrator::meilisearch::SearchStore;
use project_orchestrator::obrain::{
    etiquettes, Creation, ObrainGraphStore, MARQUEUR_PO, SCHEMA_PO,
};
use project_orchestrator::orchestrator::Orchestrator;
use project_orchestrator::{AppState, Config};

use super::code_graph::CodeBase;

pub async fn open(path: &Path) -> ObrainGraphStore {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || ObrainGraphStore::open(path, Creation::Permise))
        .await
        .unwrap()
        .unwrap()
}

/// Closes the store and opens its base again.
pub async fn reopened(store: ObrainGraphStore, path: &Path) -> ObrainGraphStore {
    store.close().await.unwrap();
    drop(store);
    open(path).await
}

/// Closes the store, whatever the application still does with it, and opens its base again.
pub async fn again(store: &ObrainGraphStore, path: &Path) -> ObrainGraphStore {
    store.close().await.unwrap();
    open(path).await
}

/// Works straight on the base of a store, as a migration would, then opens it again.
pub async fn hurt(
    store: ObrainGraphStore,
    path: &Path,
    f: impl FnOnce(&ObrainDB) + Send + 'static,
) -> ObrainGraphStore {
    store.close().await.unwrap();
    drop(store);
    let base = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let db = ObrainDB::open(&base).unwrap();
        f(&db);
        db.commit_wal().unwrap();
        db.close().unwrap();
        std::fs::write(base.join(MARQUEUR_PO), SCHEMA_PO).unwrap();
    })
    .await
    .unwrap();
    open(path).await
}

/// The node of `label` whose `key` is this.
pub fn node_of(db: &ObrainDB, label: &str, key: &str, value: &str) -> NodeId {
    let is = |n: &NodeId| {
        let found = db.get_node(*n).and_then(|n| n.get_property(key).cloned());
        found.is_some_and(|v| v.as_str() == Some(value))
    };
    let mut nodes = etiquettes::noeuds(db, label).into_iter();
    nodes.find(is).expect("the node is on disk")
}

/// The application on this store and this search.
pub async fn application(
    store: Arc<ObrainGraphStore>,
    search: Arc<dyn SearchStore>,
) -> Orchestrator {
    let dir = tempfile::tempdir().unwrap();
    let yaml = dir.path().join("config.yaml");
    let settings = "storage:\n  backend: memory\nembeddings:\n  provider: disabled\n";
    std::fs::write(&yaml, settings).unwrap();
    let mut config = Config::from_yaml_and_env(Some(&yaml)).unwrap();
    config.storage_backend = "memory".into();
    config.embedding_provider = Some("disabled".into());
    let mut state = AppState::new(config).await.unwrap();
    (state.neo4j, state.meili) = (store, search);
    Orchestrator::new(state).await.unwrap()
}

pub fn refused<T: std::fmt::Debug>(r: anyhow::Result<T>, word: &str) {
    let err = r.expect_err("this must refuse, not answer without what it could not read");
    assert!(format!("{err:#}").contains(word), "{err:#}");
}

pub fn nothing_unread(s: &ObrainGraphStore) {
    let report = &s.rapport_d_ouverture().en_quarantaine;
    assert!(report.is_empty(), "{report:?}");
}

/// A new base that holds the small code base of `code_graph.rs`.
pub async fn written(path: &Path) -> (ObrainGraphStore, CodeBase) {
    let store = open(path).await;
    let base = CodeBase::new();
    base.write(&store).await.unwrap();
    (store, base)
}
