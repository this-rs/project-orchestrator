//! D03 (appui G7-REPRO): a direct start (`backend=obrain`, no migration) must not serve a
//! target whose publication is unfinished — a `.<dest>.po-staging-*` sibling or a
//! `.<dest>.po-publish-pending` witness left by `storage::publish`.
//!
//! Throwaway witness: the "unfinished" state is fabricated on disk with the publication
//! module's own naming (`prefixe_staging`, `chemin_temoin`); it is not the result of a
//! killed real publication.
#![cfg(feature = "obrain-backend")]

use std::path::{Path, PathBuf};
use std::time::Duration;

use project_orchestrator::obrain::{Creation, ObrainGraphStore};
use project_orchestrator::storage::publish::{chemin_temoin, prefixe_staging};
use project_orchestrator::storage::StorageBackend;
use project_orchestrator::Config;

fn config(dir: &Path, base: &Path) -> Config {
    let yaml = dir.join("d03-config.yaml");
    std::fs::write(&yaml, "setup_completed: true\n").unwrap();
    let mut c = Config::from_yaml_and_env(Some(&yaml)).unwrap();
    c.storage_backend = "obrain".into();
    c.storage_obrain_path = Some(base.to_str().unwrap().to_owned());
    c.storage_obrain_create = false;
    c.storage_migration.from = None;
    c.storage_migration.rollback = false;
    c.storage_migration.disposable = false;
    c.neo4j_uri = "127.0.0.1:0".into();
    c.neo4j_user.clear();
    c.neo4j_password.clear();
    c
}

async fn make_base(base: &Path) {
    let p = base.to_owned();
    let s = tokio::task::spawn_blocking(move || ObrainGraphStore::open(p, Creation::Permise))
        .await
        .unwrap()
        .unwrap();
    s.close().await.unwrap();
}

async fn start(c: &Config) -> anyhow::Result<StorageBackend> {
    tokio::time::timeout(Duration::from_secs(10), StorageBackend::from_config(c))
        .await
        .expect("the factory did not complete")
}

/// Sorted (relative path, size) listing: any create/delete/resize shows up.
fn snapshot(root: &Path) -> Vec<(PathBuf, u64)> {
    fn walk(d: &Path, root: &Path, out: &mut Vec<(PathBuf, u64)>) {
        let Ok(rd) = std::fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let m = e.metadata().unwrap();
            out.push((e.path().strip_prefix(root).unwrap().to_owned(), m.len()));
            if m.is_dir() {
                walk(&e.path(), root, out);
            }
        }
    }
    let mut v = vec![];
    walk(root, root, &mut v);
    v.sort();
    v
}

#[tokio::test]
async fn direct_start_refuses_unfinished_staging_then_reopens_once_gone() {
    let dir = tempfile::tempdir().unwrap();
    let parent = std::fs::canonicalize(dir.path()).unwrap();
    let base = parent.join("target");
    // The config file lives OUTSIDE the watched directory: the snapshots must see only the
    // refusal's own effects.
    let cfg_dir = tempfile::tempdir().unwrap();
    make_base(&base).await;

    // Unfinished publication #1: a staging sibling.
    let mut name = prefixe_staging(&base);
    name.extend_from_slice(b"abc123");
    let staging = parent.join(String::from_utf8(name).unwrap());
    std::fs::create_dir(&staging).unwrap();
    std::fs::write(staging.join("half-copied"), b"x").unwrap();

    let before = snapshot(&parent);
    let err = match start(&config(cfg_dir.path(), &base)).await {
        Ok(_) => panic!("a target with an unfinished staging must not be served"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        err.contains("publication inachevée"),
        "named refusal: {err}"
    );
    assert!(
        err.contains(&staging.display().to_string()),
        "names the trace: {err}"
    );
    assert_eq!(snapshot(&parent), before, "the refusal mutated disk");

    // Unfinished publication #2: only the pending witness.
    std::fs::remove_dir_all(&staging).unwrap();
    std::fs::write(chemin_temoin(&base), b"{}").unwrap();
    let before = snapshot(&parent);
    let err = match start(&config(cfg_dir.path(), &base)).await {
        Ok(_) => panic!("a target with a pending witness must not be served"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        err.contains("publication inachevée"),
        "named refusal: {err}"
    );
    assert_eq!(snapshot(&parent), before, "the refusal mutated disk");

    // Reopening: no trace left -> served as before.
    std::fs::remove_file(chemin_temoin(&base)).unwrap();
    let ok = start(&config(cfg_dir.path(), &base)).await;
    assert!(ok.is_ok(), "clean target must reopen: {:?}", ok.err());
}
