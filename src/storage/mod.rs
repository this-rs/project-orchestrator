//! Storage backend factory.
//!
//! `AppState` no longer builds the concrete storage implementations itself: it
//! asks this module for a [`StorageBackend`], selected by configuration
//! (`storage.backend`). This module is the only place in the repository allowed
//! to call `Neo4jClient::new` and `MeiliClient::new`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod migrate;
#[cfg(feature = "obrain-backend")]
pub mod migrator;
/// Fail-closed publication components (protocol v6 + v6.1 + v6.2). NOT wired into startup.
/// `renameat_with` (RENAME_EXCL / RENAME_NOREPLACE) exists only on Linux and Apple targets.
#[cfg(all(
    feature = "obrain-backend",
    any(target_os = "linux", target_vendor = "apple")
))]
pub mod publish;

use std::sync::Arc;

use anyhow::{bail, Result};

use crate::meilisearch::{MeiliClient, SearchStore};
use crate::neo4j::{GraphStore, Neo4jClient, StoreCapabilities};
use crate::Config;

/// Identifier of the storage backend built by default — the implementation
/// shipped today. An unknown `storage.backend` is a startup error, so an
/// operator typo fails loudly instead of silently building another engine.
pub const DEFAULT_BACKEND: &str = "default";

/// Identifier of the in-memory backend — the graph and search mock stores
/// shipped for tests (`src/neo4j/mock.rs`, `src/meilisearch/mock.rs`), selected
/// via `storage.backend = "memory"` (or `STORAGE_BACKEND=memory`). Ephemeral:
/// everything is lost at shutdown, so it is deliberately never advertised as a
/// production mode.
pub const MEMORY_BACKEND: &str = "memory";

/// Identifier of the obrain backend — the stores on an embedded obrain
/// base (`src/obrain/`), selected via `storage.backend = "obrain"` (or
/// `STORAGE_BACKEND=obrain`) and built only with the `obrain-backend` feature.
pub const OBRAIN_BACKEND: &str = "obrain";

/// The assembled storage pieces of the application.
pub struct StorageBackend {
    /// Knowledge-graph store.
    pub graph: Arc<dyn GraphStore>,
    /// Full-text search store.
    pub search: Arc<dyn SearchStore>,
    /// Trajectory store (neural-routing persistence).
    pub trajectories: Arc<dyn neural_routing_runtime::TrajectoryStore>,
    /// What the built graph store actually supports.
    pub capabilities: StoreCapabilities,
}

/// Which storage backend to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendKind {
    /// The default backend — the adapters in use today.
    Default,
    /// The in-memory backend — the mock graph/search stores. Ephemeral: no
    /// external service is touched, and nothing survives a restart.
    Memory,
    /// The obrain backend — an embedded obrain base, PO as its single writer.
    Obrain,
}

/// What [`StorageBackend::resolve_kind`] chose: the backend, the configuration
/// to build it with (its obrain path is the verified target), the scratch
/// directory of a disposable run (owned by the store that serves it), the
/// read-only scope, held until the backend is built, and the trace of a rollback
/// that was reported, which goes once the backend is built.
struct Chosen {
    kind: BackendKind,
    config: Config,
    scratch: Option<tempfile::TempDir>,
    read_only: Option<migrate::ReadOnlyScope>,
    reported: Option<std::path::PathBuf>,
}

/// Resolve the backend to build from its configuration value. Pure selection:
/// the construction itself lives in [`StorageBackend::from_config`].
fn select_backend(storage_backend: &str) -> Result<BackendKind> {
    match storage_backend {
        DEFAULT_BACKEND => Ok(BackendKind::Default),
        MEMORY_BACKEND => Ok(BackendKind::Memory),
        OBRAIN_BACKEND => Ok(BackendKind::Obrain),
        other => bail!(
            "unknown storage backend '{other}'; accepted values: \
             ['{DEFAULT_BACKEND}', '{MEMORY_BACKEND}', '{OBRAIN_BACKEND}']"
        ),
    }
}

/// The directory of the obrain base, when the configuration names one.
fn obrain_dir(config: &Config) -> Option<std::path::PathBuf> {
    let path = config.storage_obrain_path.as_deref()?.trim();
    (!path.is_empty()).then(|| std::path::PathBuf::from(crate::expand_tilde(path)))
}

/// Refuse to serve `path` while a publication of it is unfinished (D03): a staging
/// sibling, or the pending witness, is a state `storage::publish` has not closed.
/// Read-only: nothing is created, moved or removed, and the target is not opened.
#[cfg(feature = "obrain-backend")]
fn refuse_unfinished_publication(path: &std::path::Path) -> Result<()> {
    let absolute = std::path::absolute(path)?;
    // A missing parent has no sibling to scan; the open decides about the base itself.
    if absolute.parent().is_none_or(|p| !p.is_dir()) {
        return Ok(());
    }
    let traces = publish::scanner_traces(&absolute)
        .map_err(|e| anyhow::anyhow!("storage backend 'obrain': publication scan failed: {e}"))?;
    if traces.stagings.is_empty() && !traces.temoin && !traces.temoin_tmp {
        return Ok(());
    }
    let stagings: Vec<String> = traces
        .stagings
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    bail!(
        "storage backend 'obrain': publication inachevée at {} — refusing to serve it \
         (stagings: [{}], pending witness: {}, temporary witness: {}); nothing was opened \
         or modified. Resolve the publication first.",
        absolute.display(),
        stagings.join(", "),
        traces.temoin,
        traces.temoin_tmp
    )
}

impl StorageBackend {
    /// Build the storage backend selected by `config.storage_backend`.
    ///
    /// This is the single selection point: a new backend is added here, never
    /// in `AppState`.
    pub async fn from_config(config: &Config) -> Result<Self> {
        // With the obrain engine compiled in, the real Neo4j → obrain copy is
        // wired (`migrator`); without it a migration request fails closed.
        #[cfg(feature = "obrain-backend")]
        {
            let migrator = migrator::Neo4jToObrain::from_config(config);
            Self::from_config_with(config, &migrator).await
        }
        #[cfg(not(feature = "obrain-backend"))]
        {
            Self::from_config_with(config, &migrate::NoMigrator).await
        }
    }

    /// [`Self::from_config`] with the data-copy seam injected (the migrator
    /// lives outside this repository). Raises the PROCESS gate during a
    /// migration.
    pub async fn from_config_with(
        config: &Config,
        migrator: &dyn migrate::Migrator,
    ) -> Result<Self> {
        Self::from_config_in(config, migrator, migrate::process_gate()).await
    }

    /// [`Self::from_config_with`] on an explicit read-only gate (tests use a
    /// private one, so they never raise the gate other tests' routers read).
    pub async fn from_config_in(
        config: &Config,
        migrator: &dyn migrate::Migrator,
        gate: &migrate::ReadOnlyGate,
    ) -> Result<Self> {
        // The gate is held until the chosen backend is BUILT: `start_server`
        // creates every route and background writer after `AppState::new`
        // returns, so nothing can write while a migration runs.
        let chosen = Self::resolve_kind(config, migrator, gate).await?;
        // Refuse an unproved return to the default (Neo4j) backend BEFORE the
        // factory builds it. Kept before the match so the arm below stays the
        // exact `BackendKind::Default => Self::default_backend(` form the
        // migration gate (G3) tripwire looks for — the check is a refusal that
        // runs first, not a change to which backend the default builds.
        if matches!(chosen.kind, BackendKind::Default) {
            if let Some(path) = obrain_dir(&chosen.config) {
                migrate::verifier_retour_default(&path)?;
            }
        }
        // Nor an obrain base that was given back: the writes are in Neo4j since then.
        if matches!(chosen.kind, BackendKind::Obrain) {
            if let Some(path) = obrain_dir(&chosen.config) {
                migrate::refuse_returned(&path)?;
            }
        }
        let built = match chosen.kind {
            BackendKind::Default => Self::default_backend(&chosen.config).await,
            BackendKind::Memory => Self::memory_backend(&chosen.config).await,
            BackendKind::Obrain => Self::obrain_backend(&chosen.config, chosen.scratch).await,
        };
        if let Some(trace) = chosen.reported.filter(|_| built.is_ok()) {
            if let Err(e) = std::fs::remove_file(&trace) {
                tracing::warn!(trace = %trace.display(), "storage: this trace stays, and is reported again: {e}");
            }
        }
        drop(chosen.read_only);
        built
    }

    /// Decide which backend to build, running the startup migration first when
    /// one is configured (`storage.migration.from`). See
    /// [`migrate::run_startup_migration`] for the rules; in short:
    ///
    /// - the migration is `default` → `obrain` (any other target is a
    ///   named refusal: copying into an in-memory store makes no sense);
    /// - `obrain` → `default` is the way back ([`migrate::run_return`]): it gives
    ///   the whole base to an empty Neo4j, once, or refuses to start;
    /// - a target already migrated (its marker) is served without a copy;
    /// - a rollback can stay on the source when the configured target has no
    ///   unresolved authority or rollback trace;
    /// - a disposable run that fails refuses to start;
    /// - a non-disposable verification failure stays on the source, by name.
    async fn resolve_kind(
        config: &Config,
        migrator: &dyn migrate::Migrator,
        gate: &migrate::ReadOnlyGate,
    ) -> Result<Chosen> {
        let requested = select_backend(&config.storage_backend)?;
        let mig = &config.storage_migration;
        // A disposable environment is a migrated COPY. Without an executable
        // migration (default -> obrain) there is no copy to mount: starting on
        // the configured backend instead would open the REAL source with writes
        // allowed, which is exactly what "disposable" promises never to do.
        if mig.disposable {
            let executable = requested == BackendKind::Obrain
                && match mig.from.as_deref() {
                    Some(from) => select_backend(from)? == BackendKind::Default,
                    None => false,
                };
            if !executable {
                bail!(
                    "storage.migration.disposable is set, but there is no migration to mount a \
                     copy from: it needs storage.backend = '{OBRAIN_BACKEND}' and \
                     storage.migration.from = '{DEFAULT_BACKEND}' (got backend = '{}', from = {:?}). \
                     Refusing to start: a disposable environment never runs on the real source",
                    config.storage_backend,
                    mig.from
                );
            }
        }
        let plain = |kind| Chosen {
            kind,
            config: config.clone(),
            scratch: None,
            read_only: None,
            reported: None,
        };

        let Some(from) = mig.from.as_deref() else {
            // No migration configured. The rollback still re-selects the
            // source (it never touches its data).
            if mig.rollback && requested != BackendKind::Default {
                // Only an obrain target that already HOLDS data can lose writes
                // here: a migrated one (its marker) or one written directly. The
                // rollback leaves no trace without `from`, so refuse that case.
                // An empty or absent target has nothing to lose.
                let held = match requested == BackendKind::Obrain {
                    false => None,
                    true => {
                        obrain_dir(config).and_then(|dir| match migrate::holds_anything(&dir) {
                            Ok(false) => None,
                            Ok(true) => Some(format!("{} is not empty", dir.display())),
                            Err(e) => Some(format!("{e:#}")),
                        })
                    }
                };
                if let Some(why) = held {
                    bail!(
                        "storage.migration.rollback: the obrain target holds data ({why}), and \
                         without storage.migration.from = '{DEFAULT_BACKEND}' the rollback leaves no \
                         trace: writes made on obrain would vanish silently. Set from to roll back"
                    );
                }
                tracing::error!(
                    requested = ?requested,
                    "storage: rollback demanded by configuration — staying on the source \
                     backend ('default'); writes made on the requested backend are not visible \
                     there"
                );
                return Ok(plain(BackendKind::Default));
            }
            return Ok(plain(requested));
        };
        let source = select_backend(from)?;
        if source == BackendKind::Obrain && requested == BackendKind::Default {
            if mig.rollback {
                bail!(
                    "storage.migration.rollback stays on the source as it was; the way back \
                     (storage.migration.from = '{OBRAIN_BACKEND}') gives it all that was written \
                     since: ask for one of the two"
                );
            }
            let Some(base) = obrain_dir(config) else {
                bail!("storage way back refused: storage.obrain_path does not name the base to give back");
            };
            #[cfg(feature = "obrain-backend")]
            refuse_unfinished_publication(&base)?;
            let scope = gate.enter();
            migrate::run_return(&base, migrator, &scope).await?;
            tracing::info!(base = %base.display(),
                "storage: Neo4j was given all that the obrain base held — serving it");
            return Ok(Chosen {
                read_only: Some(scope),
                ..plain(requested)
            });
        }
        if source != BackendKind::Default {
            bail!(
                "storage.migration.from = '{from}' with storage.backend = '{}': a migration goes \
                 from '{DEFAULT_BACKEND}' to '{OBRAIN_BACKEND}', or back",
                config.storage_backend
            );
        }
        if requested == BackendKind::Default {
            return Ok(plain(requested));
        }
        if requested != BackendKind::Obrain {
            bail!(
                "storage.migration.from = '{from}' with storage.backend = '{}': a migration only \
                 targets '{OBRAIN_BACKEND}' (a copy into '{}' would be verified, then lost)",
                config.storage_backend,
                config.storage_backend
            );
        }

        // Read-only BEFORE the source is read, held until the backend is built.
        let scope = gate.enter();
        let request = migrate::MigrationRequest {
            source: from.to_string(),
            target: config.storage_backend.clone(),
            rollback: mig.rollback,
            disposable: mig.disposable,
            configured_dest: obrain_dir(config),
        };
        match migrate::run_startup_migration(&request, migrator, &scope).await? {
            migrate::StartupOutcome::ServeTarget {
                dest,
                already_migrated,
                after_rollback,
                scratch,
            } => {
                if let Some(since) = &after_rollback {
                    tracing::error!(since = %since, target = %dest.display(),
                        "storage: serving the migrated target again after a rollback — every write \
                         made on the source (Neo4j) since the rollback is NOT in this target and is \
                         left behind; the target is not refreshed (migrate again by emptying it)");
                }
                let mut built = config.clone();
                built.storage_obrain_path = Some(dest.display().to_string());
                if already_migrated {
                    tracing::info!(target = %dest.display(),
                        "storage: target already migrated and verified (marker present) — serving it, no copy");
                } else {
                    tracing::info!(target = %dest.display(), disposable = mig.disposable,
                        "storage: per-type verification passed — switching to the target");
                }
                Ok(Chosen {
                    kind: BackendKind::Obrain,
                    config: built,
                    scratch,
                    read_only: Some(scope),
                    reported: after_rollback.map(|_| dest.join(migrate::ROLLBACK_MARKER)),
                })
            }
            migrate::StartupOutcome::StayOnSource { reason } => {
                if mig.rollback {
                    tracing::error!(%reason, "storage: staying on the source backend");
                } else {
                    tracing::warn!(%reason, "storage: staying on the source backend");
                }
                Ok(Chosen {
                    kind: BackendKind::Default,
                    config: config.clone(),
                    scratch: None,
                    read_only: Some(scope),
                    reported: None,
                })
            }
        }
    }

    /// The default backend: the graph and search adapters in use today.
    async fn default_backend(config: &Config) -> Result<Self> {
        let graph: Arc<dyn GraphStore> = Arc::new(
            Neo4jClient::new(
                &config.neo4j_uri,
                &config.neo4j_user,
                &config.neo4j_password,
            )
            .await?,
        );
        let search: Arc<dyn SearchStore> =
            Arc::new(MeiliClient::new(&config.meilisearch_url, &config.meilisearch_key).await?);

        // Trajectory store — the adapter owns its pool and its schema.
        let nr_store = crate::neo4j::trajectory::open(
            &config.neo4j_uri,
            &config.neo4j_user,
            &config.neo4j_password,
        )
        .await?;

        let capabilities = graph.capabilities();

        Ok(Self {
            graph,
            search,
            trajectories: nr_store.clone(),
            capabilities,
        })
    }

    /// The in-memory backend: the mock graph/search stores, no Neo4j client, no
    /// Meilisearch client, no Neo4j trajectory store. Nothing is persisted —
    /// the startup line says so, loud enough that nobody mistakes it for a
    /// production mode.
    ///
    /// Only compiled when the mock stores are: `cfg(test)` (unit tests) or the
    /// `mock-store` feature (integration test targets, and any dev build that
    /// wants to run PO without external services).
    #[cfg(any(test, feature = "mock-store"))]
    async fn memory_backend(_config: &Config) -> Result<Self> {
        tracing::warn!(
            "storage backend: memory — ephemeral, all data is lost at shutdown (not a production mode)"
        );

        let graph: Arc<dyn GraphStore> = Arc::new(crate::neo4j::mock::MockGraphStore::new());
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());

        let capabilities = graph.capabilities();

        Ok(Self {
            graph,
            search,
            // No trajectory persistence: neural routing still initializes, it
            // just sees an empty store (consistent with "lost at shutdown").
            trajectories: Arc::new(NoopTrajectoryStore),
            capabilities,
        })
    }

    /// Without the mock stores compiled in, `memory` cannot be built. The value
    /// is *known* (so it is not the "unknown backend" error), but it needs a
    /// build that carries the in-memory stores.
    #[cfg(not(any(test, feature = "mock-store")))]
    async fn memory_backend(_config: &Config) -> Result<Self> {
        bail!(
            "storage backend 'memory' needs the in-memory stores, which are only compiled \
             for test builds (the `mock-store` feature); build with `--features mock-store`"
        )
    }

    /// The obrain backend: the graph, the search and the trajectories on one embedded
    /// obrain base, no Neo4j client, no Meilisearch client.
    ///
    /// The base directory comes from `storage.obrain_path` (or
    /// `STORAGE_OBRAIN_PATH`) and has NO default: without it the backend
    /// refuses to start instead of guessing a location. It must be absolute and
    /// hold a base; creating one needs `storage.obrain_create: true`. Opening takes obrain's
    /// exclusive lock on the directory — PO is the single writer of the base.
    #[cfg(feature = "obrain-backend")]
    async fn obrain_backend(config: &Config, scratch: Option<tempfile::TempDir>) -> Result<Self> {
        use crate::obrain::{Creation, ObrainGraphStore, RapportOuverture};

        let Some(path) = config
            .storage_obrain_path
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
        else {
            bail!(
                "storage backend '{OBRAIN_BACKEND}' needs the directory of the obrain base: set \
                 `storage.obrain_path` in config.yaml (nested under `storage:`) or \
                 STORAGE_OBRAIN_PATH; there is no default location"
            );
        };
        let path = std::path::PathBuf::from(crate::expand_tilde(path));

        // Fail closed on an unfinished publication (D03): a direct start never serves a
        // target whose staging or pending witness is still beside it. A disposable run
        // mounts its own scratch copy, never the configured target. Read-only scan.
        if scratch.is_none() {
            refuse_unfinished_publication(&path)?;
        }

        // obrain opens synchronously (mmap, WAL replay, index rebuild).
        // Creating a base is a decision, not a side effect of a typo: see
        // `storage.obrain_create`.
        let creation = if config.storage_obrain_create {
            Creation::Permise
        } else {
            Creation::Interdite
        };
        // A disposable run's scratch copy is owned by its store: removed when
        // the store is dropped, never left behind.
        let store = tokio::task::spawn_blocking(move || match scratch {
            Some(dir) => ObrainGraphStore::open_disposable(dir),
            None => ObrainGraphStore::open(path, creation),
        })
        .await??;

        let rapport = store.rapport_d_ouverture();
        if *rapport != RapportOuverture::default() {
            tracing::warn!(
                ?rapport,
                "obrain base repaired at open (interrupted writes) — quarantined nodes, if any, \
                 are left untouched and ignored"
            );
        }
        tracing::warn!(
            path = %store.chemin().display(),
            "storage backend: obrain (not a production mode)"
        );
        match store.semer_les_profils().await {
            Ok(0) => {}
            Ok(written) => tracing::info!(written, "obrain: built-in analysis profiles written"),
            // As on Neo4j: PO starts without them.
            Err(e) => tracing::warn!("obrain: built-in analysis profiles not written: {e:#}"),
        }

        let search: Arc<dyn SearchStore> = Arc::new(store.recherche());
        let trajectories = Arc::new(store.trajectoires());
        let graph: Arc<dyn GraphStore> = Arc::new(store);
        let capabilities = graph.capabilities();

        Ok(Self {
            graph,
            search,
            trajectories,
            capabilities,
        })
    }

    /// Without the feature, `obrain` cannot be built. The value is *known* (so
    /// it is not the "unknown backend" error), but this binary does not carry
    /// the obrain engine.
    #[cfg(not(feature = "obrain-backend"))]
    async fn obrain_backend(_config: &Config, _scratch: Option<tempfile::TempDir>) -> Result<Self> {
        bail!(
            "storage backend '{OBRAIN_BACKEND}' is not compiled into this binary: the obrain \
             engine is behind the `obrain-backend` feature; build with `--features obrain-backend`"
        )
    }
}

/// A no-op trajectory store for the memory backend: trajectories are not
/// persisted, matching "everything is lost at shutdown". Neural routing still
/// initializes against it; reads answer empty, writes are dropped.
#[cfg(any(test, feature = "mock-store"))]
struct NoopTrajectoryStore;

#[cfg(any(test, feature = "mock-store"))]
#[async_trait::async_trait]
impl neural_routing_runtime::TrajectoryStore for NoopTrajectoryStore {
    async fn store_trajectory(
        &self,
        _t: &neural_routing_runtime::Trajectory,
    ) -> neural_routing_runtime::routing_error::Result<()> {
        Ok(())
    }

    async fn get_trajectory(
        &self,
        _id: &uuid::Uuid,
    ) -> neural_routing_runtime::routing_error::Result<Option<neural_routing_runtime::Trajectory>>
    {
        Ok(None)
    }

    async fn list_trajectories(
        &self,
        _filter: &neural_routing_runtime::TrajectoryFilter,
    ) -> neural_routing_runtime::routing_error::Result<Vec<neural_routing_runtime::Trajectory>>
    {
        Ok(vec![])
    }

    async fn search_similar(
        &self,
        _embedding: &[f32],
        _top_k: usize,
        _min_sim: f32,
    ) -> neural_routing_runtime::routing_error::Result<Vec<(neural_routing_runtime::Trajectory, f64)>>
    {
        Ok(vec![])
    }

    async fn get_stats(
        &self,
    ) -> neural_routing_runtime::routing_error::Result<neural_routing_runtime::TrajectoryStats>
    {
        Ok(neural_routing_runtime::TrajectoryStats {
            total_count: 0,
            avg_reward: 0.0,
            avg_step_count: 0.0,
            avg_duration_ms: 0.0,
            reward_distribution: Default::default(),
        })
    }

    async fn count(&self) -> neural_routing_runtime::routing_error::Result<usize> {
        Ok(0)
    }

    async fn delete_trajectory(
        &self,
        _id: &uuid::Uuid,
    ) -> neural_routing_runtime::routing_error::Result<bool> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn default_backend_is_selected_for_the_default_value() {
        assert_eq!(
            select_backend(DEFAULT_BACKEND).unwrap(),
            BackendKind::Default
        );
    }

    #[test]
    fn memory_backend_is_selected_for_the_memory_value() {
        assert_eq!(select_backend(MEMORY_BACKEND).unwrap(), BackendKind::Memory);
    }

    #[test]
    fn obrain_backend_is_selected_for_the_obrain_value() {
        assert_eq!(select_backend(OBRAIN_BACKEND).unwrap(), BackendKind::Obrain);
    }

    #[test]
    fn unknown_backend_value_names_the_value_and_the_accepted_values() {
        let err = select_backend("mystery").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("mystery"),
            "error must name the rejected value: {msg}"
        );
        assert!(
            msg.contains(DEFAULT_BACKEND)
                && msg.contains(MEMORY_BACKEND)
                && msg.contains(OBRAIN_BACKEND),
            "error must name the accepted values: {msg}"
        );
    }

    // ── Startup migration through the real factory ───────────────────────

    use super::migrate::{Migrator, PerTypeCounts, ReadOnlyGate, DONE_MARKER};

    /// Source counts fixed; the "copy" writes them (minus `lose` Project nodes)
    /// into `dest` and `target_counts` reads them back from there. Asserts it
    /// runs under ITS gate (a private one: the process gate is never raised).
    struct Scripted {
        gate: ReadOnlyGate,
        lose: usize,
        copied: std::sync::atomic::AtomicBool,
        given_back: std::sync::atomic::AtomicUsize,
    }
    fn data() -> PerTypeCounts {
        PerTypeCounts {
            nodes: [("Project".to_string(), 3usize), ("Note".to_string(), 7)].into(),
            relationships: [("LINKED_TO".to_string(), 4usize)].into(),
        }
    }
    #[async_trait::async_trait]
    impl Migrator for Scripted {
        async fn source_counts(&self) -> Result<PerTypeCounts> {
            assert!(self.gate.is_read_only());
            Ok(data())
        }
        async fn copy(&self, dest: &std::path::Path) -> Result<()> {
            assert!(self.gate.is_read_only());
            self.copied.store(true, std::sync::atomic::Ordering::SeqCst);
            let mut c = data();
            *c.nodes.get_mut("Project").unwrap() -= self.lose;
            std::fs::write(
                dest.join("n.json"),
                serde_json::to_string(&(c.nodes, c.relationships))?,
            )?;
            Ok(())
        }
        async fn target_counts(&self, dest: &std::path::Path) -> Result<PerTypeCounts> {
            let (nodes, relationships) =
                serde_json::from_str(&std::fs::read_to_string(dest.join("n.json"))?)?;
            Ok(PerTypeCounts {
                nodes,
                relationships,
            })
        }
        async fn give_back(&self, _: &std::path::Path) -> Result<migrate::GivenBack> {
            assert!(self.gate.is_read_only());
            self.given_back
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(migrate::GivenBack {
                counts: data(),
                to: "here".into(),
            })
        }
        async fn was_given_here(&self, to: &serde_json::Value) -> Result<()> {
            anyhow::ensure!(to == "here", "{to}");
            Ok(())
        }
    }
    fn scripted(gate: &ReadOnlyGate, lose: usize) -> Scripted {
        Scripted {
            gate: gate.clone(),
            lose,
            copied: Default::default(),
            given_back: Default::default(),
        }
    }

    fn migrating_config(target: &str, dir: &std::path::Path) -> Config {
        let file = dir.join("config.yaml");
        std::fs::write(&file, "setup_completed: true\n").unwrap();
        let mut c = crate::config_for_test(&file);
        c.storage_backend = target.to_string();
        c.storage_obrain_path = Some(dir.join("target").display().to_string());
        c.storage_migration = crate::StorageMigrationConfig {
            rollback: false,
            disposable: false,
            from: Some("default".to_string()),
        };
        c
    }

    /// From obrain to the default backend: all that was written comes along, and the default serves.
    #[tokio::test]
    async fn the_way_back_is_the_migration_from_obrain_to_the_default() {
        let (gate, dir) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let mut config = migrating_config(DEFAULT_BACKEND, dir.path());
        config.storage_migration.from = Some(OBRAIN_BACKEND.to_string());
        let base = dir.path().join("target");
        std::fs::create_dir(&base).unwrap();
        std::fs::write(base.join("substrate.meta"), "a base").unwrap();
        let script = scripted(&gate, 0);
        let given = || script.given_back.load(std::sync::atomic::Ordering::SeqCst);
        for _ in 0..2 {
            let chosen = StorageBackend::resolve_kind(&config, &script, &gate);
            let chosen = chosen.await.unwrap();
            assert_eq!(chosen.kind, BackendKind::Default);
            assert!(gate.is_read_only(), "until Neo4j is served");
            drop(chosen);
            assert_eq!((given(), gate.is_read_only()), (1, false));
        }
        assert!(base.join(migrate::RETURNED_MARKER).exists());

        // The default serves without asking for it again; obrain does not serve that base.
        config.storage_migration.from = None;
        let chosen = StorageBackend::resolve_kind(&config, &script, &gate);
        assert_eq!(chosen.await.unwrap().kind, BackendKind::Default);
        config.storage_backend = OBRAIN_BACKEND.to_string();
        for from in [None, Some(DEFAULT_BACKEND.to_string())] {
            std::fs::write(
                base.join(DONE_MARKER),
                r#"{"version": 2, "nodes": {}, "relationships": {}}"#,
            )
            .unwrap();
            config.storage_migration.from = from;
            let refused = StorageBackend::from_config_in(&config, &script, &gate).await;
            let refused = refused.err().unwrap().to_string();
            assert!(refused.contains("given back to Neo4j"), "{refused}");
        }
    }

    /// The warning that writes stayed on the source goes with the first start that serves the target, not with
    /// one that fails.
    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn the_trace_of_a_rollback_goes_once_obrain_is_served() {
        use crate::obrain::{Creation, ObrainGraphStore};
        let (gate, dir) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let config = migrating_config(OBRAIN_BACKEND, dir.path());
        let base = dir.path().join("target");
        std::fs::create_dir(&base).unwrap();
        let trace = base.join(migrate::ROLLBACK_MARKER);
        let marker = base.join(DONE_MARKER);
        let mark = || {
            std::fs::write(&trace, "2026-11-29T00:00:00Z").unwrap();
            std::fs::write(
                &marker,
                r#"{"version": 2, "nodes": {}, "relationships": {}}"#,
            )
            .unwrap();
        };
        mark();
        let script = scripted(&gate, 0);
        let start = || StorageBackend::from_config_in(&config, &script, &gate);
        assert!(start().await.is_err(), "there is no base in it");
        assert!(trace.exists());

        std::fs::remove_file(&trace).unwrap();
        std::fs::remove_file(&marker).unwrap();
        let store = ObrainGraphStore::open(&base, Creation::Permise).unwrap();
        store.close().await.unwrap();
        drop(store);
        mark();
        start().await.unwrap();
        assert!(!trace.exists());
    }

    /// PO comes with analysis profiles: a base has them as soon as it is served, as this version has them, and
    /// keeps its own.
    #[cfg(feature = "obrain-backend")]
    #[tokio::test]
    async fn obrain_serves_the_profiles_that_po_comes_with() {
        use crate::graph::models::{builtin_profiles, AnalysisProfile};
        let dir = tempfile::tempdir().unwrap();
        let mut config = migrating_config(OBRAIN_BACKEND, dir.path());
        config.storage_migration.from = None;
        config.storage_obrain_create = true;
        let said = |profiles: &[AnalysisProfile]| {
            let said = profiles
                .iter()
                .map(|p| serde_json::to_value(p).unwrap().to_string());
            said.collect::<std::collections::BTreeSet<_>>()
        };
        let mut expected = builtin_profiles();
        for start in 0..2 {
            let backend = StorageBackend::from_config(&config).await.unwrap();
            let profiles = backend.graph.list_analysis_profiles(None).await.unwrap();
            assert_eq!(profiles.len(), expected.len(), "start {start}");
            assert_eq!(said(&profiles), said(&expected), "start {start}");
            if start == 0 {
                // One as an older version of PO had it, and one of someone.
                let older = AnalysisProfile {
                    description: Some("as it was".to_string()),
                    ..expected[1].clone()
                };
                let mine = AnalysisProfile {
                    id: "mine".to_string(),
                    is_builtin: false,
                    ..expected[0].clone()
                };
                for profile in [&older, &mine] {
                    backend
                        .graph
                        .create_analysis_profile(profile)
                        .await
                        .unwrap();
                }
                expected.push(mine);
            }
        }
    }

    #[tokio::test]
    async fn a_way_back_that_says_two_things_or_names_no_base_is_refused() {
        let (gate, dir) = (ReadOnlyGate::new(), tempfile::tempdir().unwrap());
        let mut both = migrating_config(DEFAULT_BACKEND, dir.path());
        both.storage_migration.from = Some(OBRAIN_BACKEND.to_string());
        let mut nameless = both.clone();
        nameless.storage_obrain_path = None;
        both.storage_migration.rollback = true;
        let mut elsewhere = migrating_config(MEMORY_BACKEND, dir.path());
        elsewhere.storage_migration.from = Some(OBRAIN_BACKEND.to_string());
        let script = scripted(&gate, 0);
        for (config, why) in [
            (both, "ask for one of the two"),
            (nameless, "does not name the base"),
            (elsewhere, "or back"),
        ] {
            let refused = StorageBackend::resolve_kind(&config, &script, &gate).await;
            let refused = refused.err().unwrap().to_string();
            assert!(refused.contains(why), "{refused}");
        }
        assert_eq!(
            script.given_back.load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    async fn adresse_du_banc(config: &mut Config) -> tokio::net::TcpListener {
        let ecoute = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let adresse = ecoute.local_addr().unwrap();
        config.neo4j_uri = format!("bolt://{adresse}");
        config.neo4j_user = "fixture".into();
        config.neo4j_password = "fixture".into();
        config.meilisearch_url = format!("http://{adresse}");
        config.meilisearch_key = "fixture".into();
        ecoute
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    async fn refuser_avant_connexion(
        config: &Config,
        ecoute: &tokio::net::TcpListener,
        motif: &str,
    ) {
        let verdict = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                biased;
                arrivee = ecoute.accept() => panic!("la fabrique a atteint la sentinelle TCP: {arrivee:?}"),
                verdict = StorageBackend::from_config(config) => verdict,
            }
        })
        .await
        .expect("la décision locale doit achever avant le délai");
        let erreur = verdict.map(drop).unwrap_err();
        let message = format!("{erreur:#}");
        assert!(
            message.contains("storage rollback refused") && message.contains(motif),
            "{message}"
        );
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[tokio::test(flavor = "current_thread")]
    async fn g10_from_config_refuse_une_migration_avant_le_tcp() {
        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("target");
        std::fs::create_dir(&cible).unwrap();
        let done = cible.join(DONE_MARKER);
        let contenu =
            br#"{"version":2,"source":"default","target":"obrain","nodes":{},"relationships":{}}"#;
        std::fs::write(&done, contenu).unwrap();
        let mut config = migrating_config(DEFAULT_BACKEND, dir.path());
        let ecoute = adresse_du_banc(&mut config).await;

        config.storage_migration.from = None;
        refuser_avant_connexion(&config, &ecoute, DONE_MARKER).await;
        config.storage_migration.from = Some(DEFAULT_BACKEND.into());
        refuser_avant_connexion(&config, &ecoute, DONE_MARKER).await;
        config.storage_backend = OBRAIN_BACKEND.into();
        config.storage_migration.rollback = true;
        refuser_avant_connexion(&config, &ecoute, DONE_MARKER).await;
        assert_eq!(std::fs::read(&done).unwrap(), contenu);
        assert!(!cible.join(migrate::ROLLBACK_MARKER).exists());
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[tokio::test(flavor = "current_thread")]
    async fn g10_from_config_refuse_les_traces_incertaines_avant_le_tcp() {
        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("target");
        std::fs::create_dir(&cible).unwrap();
        let mut config = migrating_config(DEFAULT_BACKEND, dir.path());
        config.storage_migration.from = None;
        let ecoute = adresse_du_banc(&mut config).await;
        let trace = cible.join(migrate::ROLLBACK_MARKER);
        for contenu in [
            b"2026-11-29T00:00:00Z".as_slice(),
            br#"{"phase":"PREPARE"}"#,
            &[0xff],
        ] {
            std::fs::write(&trace, contenu).unwrap();
            refuser_avant_connexion(&config, &ecoute, "état de rollback non réconcilié").await;
            assert_eq!(std::fs::read(&trace).unwrap(), contenu);
        }
        std::fs::remove_file(&trace).unwrap();
        std::os::unix::fs::symlink("absent", &trace).unwrap();
        refuser_avant_connexion(&config, &ecoute, "lien symbolique").await;
        assert_eq!(
            std::fs::read_link(&trace).unwrap().as_path(),
            std::path::Path::new("absent")
        );
        std::fs::remove_file(&trace).unwrap();

        let attestation = dir.path().join(".target.po-publish-attested");
        std::fs::write(&attestation, b"fixture de trace").unwrap();
        refuser_avant_connexion(&config, &ecoute, "trace de publication").await;
        assert_eq!(std::fs::read(attestation).unwrap(), b"fixture de trace");
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[tokio::test(flavor = "current_thread")]
    async fn g10_from_config_legacy_vierge_atteint_la_sentinelle_tcp() {
        let dir = tempfile::tempdir().unwrap();
        let cible = dir.path().join("target");
        let mut config = migrating_config(DEFAULT_BACKEND, dir.path());
        config.storage_migration.from = None;
        let chemin = config.storage_obrain_path.take();
        // Positive control: the actual constructor does try the loopback host.
        // Neither this test nor the listener implements a backend protocol.
        for (i, chemin) in [None, chemin.clone(), chemin].into_iter().enumerate() {
            if i == 2 {
                std::fs::create_dir(&cible).unwrap();
            }
            config.storage_obrain_path = chemin;
            let ecoute = adresse_du_banc(&mut config).await;
            let client = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                tokio::select! {
                    biased;
                    arrivee = ecoute.accept() => arrivee.unwrap(),
                    verdict = StorageBackend::from_config(&config) => panic!("le legacy vierge doit atteindre la sentinelle : {:?}", verdict.map(drop)),
                }
            })
            .await
            .expect("aucune connexion à la sentinelle locale");
            assert!(client.1.ip().is_loopback());
            if i == 2 {
                assert!(std::fs::read_dir(&cible).unwrap().next().is_none());
            } else {
                assert!(!cible.exists());
            }
        }
    }

    #[tokio::test]
    async fn the_factory_switches_to_the_verified_target_path_and_holds_the_gate() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let config = migrating_config(OBRAIN_BACKEND, dir.path());
        let m = scripted(&gate, 0);
        let chosen = StorageBackend::resolve_kind(&config, &m, &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Obrain);
        assert_eq!(
            chosen.config.storage_obrain_path,
            Some(dir.path().join("target").display().to_string()),
            "the backend is built on the path that was verified"
        );
        assert!(m.copied.load(std::sync::atomic::Ordering::SeqCst));
        assert!(dir.path().join("target").join(DONE_MARKER).is_file());
        assert!(
            chosen.read_only.is_some() && gate.is_read_only(),
            "still read-only until the backend is built"
        );
        drop(chosen);
        assert!(!gate.is_read_only());
    }

    /// Regression (MEDIUM): a migration into `memory` used to be accepted —
    /// verified, then served from an empty in-memory store.
    #[tokio::test]
    async fn a_migration_only_targets_obrain() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let config = migrating_config(MEMORY_BACKEND, dir.path());
        let m = scripted(&gate, 0);
        let err = StorageBackend::resolve_kind(&config, &m, &gate)
            .await
            .err()
            .expect("a memory target is refused")
            .to_string();
        assert!(
            err.contains("only") && err.contains(OBRAIN_BACKEND),
            "{err}"
        );
        assert!(!m.copied.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!gate.is_read_only());
    }

    #[tokio::test]
    async fn a_parity_gap_keeps_the_source_and_the_gate_is_released() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let config = migrating_config(OBRAIN_BACKEND, dir.path());
        let chosen = StorageBackend::resolve_kind(&config, &scripted(&gate, 1), &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Default, "a gap must never flip");
        drop(chosen);
        assert!(!gate.is_read_only());
    }

    #[tokio::test]
    async fn without_a_migrator_the_factory_stays_on_the_source() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let config = migrating_config(OBRAIN_BACKEND, dir.path());
        let chosen = StorageBackend::resolve_kind(&config, &migrate::NoMigrator, &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Default);
    }

    #[tokio::test]
    async fn rollback_by_configuration_selects_the_source_without_copying() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let mut config = migrating_config(OBRAIN_BACKEND, dir.path());
        config.storage_migration.rollback = true;
        let m = scripted(&gate, 0);
        let chosen = StorageBackend::resolve_kind(&config, &m, &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Default);
        assert!(
            !m.copied.load(std::sync::atomic::Ordering::SeqCst),
            "rollback copies nothing"
        );
    }

    #[tokio::test]
    async fn rollback_without_from_refuses_a_non_empty_obrain_target() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::create_dir_all(&target).unwrap();
        let mut config = migrating_config(OBRAIN_BACKEND, dir.path());
        config.storage_migration.from = None;
        config.storage_migration.rollback = true;
        // Empty target: nothing can be lost, the rollback serves the source.
        let chosen = StorageBackend::resolve_kind(&config, &migrate::NoMigrator, &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Default);
        // Written directly (no marker, data present): same loss, so it refuses.
        std::fs::write(target.join("data"), b"x").unwrap();
        assert!(
            StorageBackend::resolve_kind(&config, &migrate::NoMigrator, &gate)
                .await
                .is_err()
        );
        std::fs::remove_file(target.join("data")).unwrap();
        // Migrated: the rollback would leave no trace, so it refuses.
        std::fs::write(target.join(migrate::DONE_MARKER), b"{}").unwrap();
        let err = StorageBackend::resolve_kind(&config, &migrate::NoMigrator, &gate)
            .await
            .err()
            .expect("a migrated target refuses a rollback without from")
            .to_string();
        assert!(err.contains("leaves no trace"), "{err}");
    }

    #[tokio::test]
    async fn a_failed_disposable_run_refuses_to_start_instead_of_serving_the_source() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let mut config = migrating_config(OBRAIN_BACKEND, dir.path());
        config.storage_migration.disposable = true;
        for m in [&scripted(&gate, 1) as &dyn Migrator, &migrate::NoMigrator] {
            let err = StorageBackend::resolve_kind(&config, m, &gate)
                .await
                .err()
                .expect("a failed disposable run never starts")
                .to_string();
            assert!(err.contains("disposable environment refused"), "{err}");
        }
        config.storage_migration.rollback = true;
        assert!(
            StorageBackend::resolve_kind(&config, &scripted(&gate, 0), &gate)
                .await
                .is_err()
        );
        assert!(!gate.is_read_only());
    }

    #[tokio::test]
    async fn disposable_mounts_a_migrated_copy_never_the_configured_target() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        let mut config = migrating_config(OBRAIN_BACKEND, dir.path());
        config.storage_migration.disposable = true;
        let m = scripted(&gate, 0);
        let chosen = StorageBackend::resolve_kind(&config, &m, &gate)
            .await
            .unwrap();
        assert_eq!(chosen.kind, BackendKind::Obrain);
        let scratch = chosen.config.storage_obrain_path.clone().unwrap();
        assert_eq!(
            Some(std::path::Path::new(&scratch)),
            chosen.scratch.as_ref().map(|d| d.path()),
            "the backend is built on the scratch that was verified"
        );
        assert!(std::path::Path::new(&scratch).join("n.json").exists());
        assert!(
            !dir.path().join("target").exists(),
            "configured target untouched"
        );
        drop(chosen);
        assert!(
            !std::path::Path::new(&scratch).exists(),
            "the scratch is removed with its owner"
        );
    }

    /// Regression: `disposable` without an executable migration used to be
    /// ignored — `backend: default` (or no `from`) started on the REAL Neo4j
    /// with writes open, the very thing a disposable environment never does.
    #[tokio::test]
    async fn disposable_without_an_executable_migration_refuses_to_start() {
        let gate = ReadOnlyGate::new();
        let dir = tempfile::tempdir().unwrap();
        // backend = default, `from` set (the old `requested == Default` branch).
        let mut config = migrating_config(DEFAULT_BACKEND, dir.path());
        config.storage_migration.disposable = true;
        // `from` absent, backend obrain (the old `plain(requested)` branch).
        let mut no_from = migrating_config(OBRAIN_BACKEND, dir.path());
        no_from.storage_migration.disposable = true;
        no_from.storage_migration.from = None;
        // `from` absent, backend default: nothing at all to copy.
        let mut bare = migrating_config(DEFAULT_BACKEND, dir.path());
        bare.storage_migration.disposable = true;
        bare.storage_migration.from = None;
        // with a rollback too.
        let mut rolled = no_from.clone();
        rolled.storage_migration.rollback = true;
        for (name, c) in [
            ("default + from", &config),
            ("obrain, no from", &no_from),
            ("default, no from", &bare),
            ("rollback, no from", &rolled),
        ] {
            let err = StorageBackend::resolve_kind(c, &scripted(&gate, 0), &gate)
                .await
                .err()
                .unwrap_or_else(|| panic!("{name}: must refuse"))
                .to_string();
            assert!(
                err.contains("storage.migration.disposable")
                    && err.contains("never runs on the real source"),
                "{name}: {err}"
            );
        }
        assert!(!gate.is_read_only());
    }
}
