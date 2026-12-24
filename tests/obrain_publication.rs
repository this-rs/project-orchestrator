//! A PO that dies while it copies its source into an obrain base (`storage::migrate`): no start serves what it
//! leaves, none deletes it, and each says where it is.
#![cfg(feature = "obrain-backend")]
mod common;

use std::path::Path;

use common::code_graph::a_project;
use common::on_obrain::open;
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::storage::migrate::{
    run_startup_migration, MigrationRequest, Migrator, PerTypeCounts, ReadOnlyGate, StartupOutcome,
    COPY_SUFFIX,
};
use project_orchestrator::storage::StorageBackend;
use project_orchestrator::Config;

/// Where the child works, and what it leaves when it dies.
const DIR: &str = "PO_TEST_PUBLICATION_DIR";
const LEAVES: &str = "PO_TEST_PUBLICATION_LEAVES";

/// Gives two projects to a real base, and dies once it has made what it is to leave.
struct Source {
    leaves: Option<String>,
}

impl Source {
    fn made(&self, what: &str) {
        if self.leaves.as_deref() == Some(what) {
            std::process::abort();
        }
    }
}

fn held() -> PerTypeCounts {
    PerTypeCounts {
        nodes: [("Project".to_string(), 2)].into(),
        ..Default::default()
    }
}

#[async_trait::async_trait]
impl Migrator for Source {
    async fn source_counts(&self) -> anyhow::Result<PerTypeCounts> {
        Ok(held())
    }
    async fn copy(&self, dest: &Path) -> anyhow::Result<()> {
        let store = open(dest).await;
        store.create_project(&a_project("one", "/one")).await?;
        self.made("half a copy");
        store.create_project(&a_project("two", "/two")).await?;
        store.close().await
    }
    async fn target_counts(&self, _dest: &Path) -> anyhow::Result<PerTypeCounts> {
        self.made("a copy that nobody verified");
        Ok(held())
    }
    async fn complete(&self, _dest: &Path) -> anyhow::Result<()> {
        self.made("a copy without its marker");
        Ok(())
    }
}

/// PO started to leave its source for `base`.
async fn copied(base: &Path, source: &Source) -> anyhow::Result<StartupOutcome> {
    let request = MigrationRequest {
        source: "default".into(),
        target: "obrain".into(),
        rollback: false,
        disposable: false,
        configured_dest: Some(base.to_path_buf()),
    };
    let gate = ReadOnlyGate::new();
    let held = gate.enter();
    run_startup_migration(&request, source, &held).await
}

/// PO started on `base` itself, which it may create.
async fn served(settings: &Path, base: &Path) -> anyhow::Result<StorageBackend> {
    let yaml = settings.join("config.yaml");
    std::fs::write(&yaml, "setup_completed: true\n").unwrap();
    let mut config = Config::from_yaml_and_env(Some(&yaml)).unwrap();
    config.storage_backend = "obrain".into();
    config.storage_obrain_path = Some(base.to_str().unwrap().to_owned());
    config.storage_obrain_create = true;
    config.storage_migration.from = None;
    StorageBackend::from_config(&config).await
}

#[tokio::test]
async fn a_copy_that_a_death_cut_is_never_served() {
    if let Ok(dir) = std::env::var(DIR) {
        let leaves = std::env::var(LEAVES).ok();
        let _ = copied(&Path::new(&dir).join("base"), &Source { leaves }).await;
        unreachable!("it dies before");
    }
    let settings = tempfile::tempdir().unwrap();
    for leaves in [
        "half a copy",
        "a copy that nobody verified",
        "a copy without its marker",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base");
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["a_copy_that_a_death_cut_is_never_served", "--exact"])
            .env(DIR, dir.path())
            .env(LEAVES, leaves)
            .output()
            .unwrap();
        assert!(child.status.code().is_none(), "it was to die: {child:?}");

        let left = dir.path().join(format!(".base{COPY_SUFFIX}"));
        let names_it = |said: &str| assert!(said.contains(left.to_str().unwrap()), "{said}");
        let alive = Source { leaves: None };
        for _ in 0..2 {
            assert!(left.is_dir() && !base.exists(), "{leaves}");
            let refused = served(settings.path(), &base).await.err();
            names_it(&format!("{:#}", refused.expect("not even an empty base")));
            let stayed = copied(&base, &alive).await.unwrap();
            let StartupOutcome::StayOnSource { reason } = stayed else {
                panic!("{leaves}: {stayed:?}");
            };
            names_it(&reason);
        }

        std::fs::remove_dir_all(&left).unwrap();
        let whole = copied(&base, &alive).await.unwrap();
        assert!(
            matches!(whole, StartupOutcome::ServeTarget { .. }),
            "{leaves}: {whole:?}"
        );
        let backend = served(settings.path(), &base).await.unwrap();
        let projects = backend.graph.list_projects().await.unwrap();
        assert_eq!(projects.len(), 2, "{leaves}");
    }
}
