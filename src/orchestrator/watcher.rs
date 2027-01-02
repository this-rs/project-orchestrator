//! File watcher for auto-syncing code changes
//!
//! This module watches directories for file changes and automatically
//! updates Neo4j and Meilisearch when files are modified.
//!
//! ## Multi-project support
//!
//! The watcher maintains a map of `root_path -> (project_id, project_slug)`
//! to resolve which project a changed file belongs to. When a file change is
//! detected, the watcher finds the longest matching root_path prefix to
//! determine the correct project context for syncing.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use anyhow::{Context, Result};
use notify::{Config, Event, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, RwLock};
use tokio::time::Instant;
use uuid::Uuid;

/// Number of files above which we switch to a full project sync
/// instead of syncing files individually. Full sync is more efficient
/// for bulk changes (e.g., git checkout) because it uses WalkDir +
/// batch UNWIND in a single pass instead of N individual sync_file calls.
const BULK_SYNC_THRESHOLD: usize = 50;

/// Quiet period (in seconds) before flushing collected file events.
/// After the last file event, we wait this long before syncing.
/// This allows bulk operations (git checkout, git pull, branch switch)
/// to complete before we start syncing.
const SYNC_DEBOUNCE_SECS: u64 = 3;

use super::Orchestrator;
use crate::events::{CrudAction, CrudEvent, EntityType as EventEntityType};

/// Kind of file system event propagated through the watcher channel.
///
/// The `notify` crate provides fine-grained `EventKind` variants, but the
/// watcher only needs to distinguish "file changed" from "file deleted" for
/// its sync logic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WatchEventKind {
    /// File was created or modified — needs (re-)sync.
    Changed,
    /// File was removed — needs cleanup from Neo4j + Meilisearch.
    Deleted,
}

/// Changes only. inotify also tells of each file that is opened, and a sync reads them all: each one would
/// start the next.
fn watch_config() -> Config {
    Config::default()
        .with_poll_interval(Duration::from_secs(2))
        .with_event_kinds(notify::EventKindMask::CORE)
}

/// What the background task is told of the directories that it watches.
#[derive(Debug)]
enum Directory {
    Added(PathBuf),
    Left(PathBuf),
}

/// Project context resolved from a file path
#[derive(Debug, Clone)]
struct ProjectContext {
    project_id: Uuid,
    project_slug: String,
}

/// File watcher that auto-syncs changes to the knowledge base.
///
/// Supports watching multiple projects simultaneously. Each registered project
/// has its `root_path` mapped to a `(project_id, project_slug)` pair. When a
/// file change is detected, the watcher resolves the project by finding the
/// longest matching root_path prefix.
pub struct FileWatcher {
    orchestrator: Arc<Orchestrator>,
    watched_paths: Arc<RwLock<HashSet<PathBuf>>>,
    /// Maps canonicalized root_path -> project context
    project_map: Arc<RwLock<HashMap<PathBuf, ProjectContext>>>,
    stop_tx: Option<mpsc::Sender<()>>,
    /// To the background task, for the directories that come and go while it
    /// runs. None if it hasn't been started yet.
    directories_tx: Option<mpsc::Sender<Directory>>,
}

impl FileWatcher {
    /// Create a new file watcher
    pub fn new(orchestrator: Arc<Orchestrator>) -> Self {
        Self {
            orchestrator,
            watched_paths: Arc::new(RwLock::new(HashSet::new())),
            project_map: Arc::new(RwLock::new(HashMap::new())),
            stop_tx: None,
            directories_tx: None,
        }
    }

    /// Register a project for watching.
    ///
    /// Associates a root_path with a project context. The path is canonicalized
    /// and added to the watch list. If the watcher is already running, the new
    /// path is dynamically added to the underlying notify watcher via channel.
    pub async fn register_project(
        &mut self,
        root_path: &Path,
        project_id: Uuid,
        slug: String,
    ) -> Result<()> {
        let canonical = root_path
            .canonicalize()
            .context("Failed to canonicalize project root_path")?;

        // Add to project map
        {
            let mut pm = self.project_map.write().await;
            pm.insert(
                canonical.clone(),
                ProjectContext {
                    project_id,
                    project_slug: slug.clone(),
                },
            );
        }

        self.begin(canonical.clone()).await;
        tracing::info!(
            "Registered project '{}' ({}) for watching: {}",
            slug,
            project_id,
            canonical.display()
        );
        Ok(())
    }

    /// Watches a directory: at once when the background task runs, from its
    /// start otherwise.
    async fn begin(&self, path: PathBuf) {
        let is_new = self.watched_paths.write().await.insert(path.clone());
        if is_new {
            self.tell(Directory::Added(path)).await;
        }
    }

    /// Leaves a directory. The system goes on telling of one that is inside
    /// another, or that holds one: what nobody waits for is dropped when it
    /// comes ([`is_watched`]).
    async fn end(&self, path: &Path) {
        let mut watched = self.watched_paths.write().await;
        watched.remove(path);
        let apart = |other: &PathBuf| !other.starts_with(path) && !path.starts_with(other);
        let apart = watched.iter().all(apart);
        drop(watched);
        if apart {
            self.tell(Directory::Left(path.to_path_buf())).await;
        }
    }

    async fn tell(&self, change: Directory) {
        let Some(tx) = &self.directories_tx else {
            return;
        };
        if let Err(lost) = tx.send(change).await {
            tracing::warn!("The file watcher does not listen any more: {:?}", lost.0);
        }
    }

    /// Unregister a project from watching.
    ///
    /// Removes the project from the project map **and** from `watched_paths`.
    pub async fn unregister_project(&self, project_id: Uuid) {
        let mut pm = self.project_map.write().await;

        // Collect the paths belonging to this project before removing them.
        let paths_to_remove: Vec<PathBuf> = pm
            .iter()
            .filter(|(_, ctx)| ctx.project_id == project_id)
            .map(|(path, _)| path.clone())
            .collect();

        let removed = paths_to_remove.len();
        pm.retain(|_, ctx| ctx.project_id != project_id);
        drop(pm);

        // Also remove from watched_paths so watch_status reflects reality.
        if removed > 0 {
            for path in &paths_to_remove {
                self.end(path).await;
            }
            tracing::info!(
                "Unregistered project {} from watcher ({} paths removed)",
                project_id,
                removed
            );
        }
    }

    /// Watches a directory of no project: `register_project()` is for that of
    /// one.
    pub async fn watch(&mut self, path: &Path) -> Result<()> {
        let path = path.canonicalize().context("Failed to canonicalize path")?;
        tracing::info!("Now watching: {}", path.display());
        self.begin(path).await;
        Ok(())
    }

    /// Start the watcher background task.
    ///
    /// Spawns a background tokio task that:
    /// 1. Creates a `notify::RecommendedWatcher` for filesystem events
    /// 2. Watches all currently registered paths recursively
    /// 3. Listens for the directories that come and go via `directories_rx`
    /// 4. **Collects** file change events per project in a debounce window
    /// 5. After a quiet period (`SYNC_DEBOUNCE_SECS`), flushes collected events:
    ///    - If < `BULK_SYNC_THRESHOLD` files → sync each file individually
    ///    - If >= `BULK_SYNC_THRESHOLD` files → full project sync (more efficient)
    /// 6. Triggers the analytics debouncer once per project per flush
    ///
    /// This **project-level debounce** is critical for bulk operations like
    /// `git checkout` where 100+ files change simultaneously. Instead of
    /// 100 sequential sync_file calls (each with Neo4j writes), we collect
    /// all changes and sync them in one batch.
    ///
    /// Safe to call with 0 registered projects — the watcher will be ready
    /// to accept new paths dynamically via `register_project()`.
    pub async fn start(&mut self) -> Result<()> {
        if self.stop_tx.is_some() {
            return Ok(()); // Already running
        }

        let (stop_tx, mut stop_rx) = mpsc::channel::<()>(1);
        let (event_tx, mut event_rx) = mpsc::channel::<(PathBuf, WatchEventKind)>(500);
        let (directories_tx, mut directories_rx) = mpsc::channel::<Directory>(32);

        self.stop_tx = Some(stop_tx);
        self.directories_tx = Some(directories_tx);

        let watched_paths = self.watched_paths.clone();
        let project_map = self.project_map.clone();
        let orchestrator = self.orchestrator.clone();

        // Spawn the file system watcher
        tokio::spawn(async move {
            let rt = tokio::runtime::Handle::current();
            let event_tx_clone = event_tx.clone();

            let mut watcher = match RecommendedWatcher::new(
                move |res: Result<Event, notify::Error>| {
                    if let Ok(event) = res {
                        let kind = match event.kind {
                            notify::EventKind::Remove(_) => WatchEventKind::Deleted,
                            _ => WatchEventKind::Changed,
                        };
                        for path in event.paths {
                            let _ = rt.block_on(async {
                                event_tx_clone.send((path, kind.clone())).await
                            });
                        }
                    }
                },
                watch_config(),
            ) {
                Ok(w) => w,
                Err(e) => {
                    tracing::error!("Failed to create watcher: {}", e);
                    return;
                }
            };

            // Watch all currently registered paths
            let paths = watched_paths.read().await;
            for path in paths.iter() {
                if let Err(e) = watcher.watch(path, RecursiveMode::Recursive) {
                    tracing::error!("Failed to watch {}: {}", path.display(), e);
                }
            }
            drop(paths);

            // ── Project-level sync debounce ──────────────────────────────
            //
            // Instead of syncing each file immediately (old: 500ms sleep +
            // sync_file per event), we collect events per project and flush
            // after a quiet period. This transforms 100 sequential syncs
            // into 1 batch sync for bulk operations like git checkout.
            //
            // pending_files: project_id → (project_context, set of changed file paths)
            let mut pending_files: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
                HashMap::new();
            // pending_deletions: project_id → (project_context, set of deleted file paths)
            let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
                HashMap::new();
            // Files with no project association
            let mut pending_orphans: HashSet<PathBuf> = HashSet::new();
            let mut pending_orphan_deletions: HashSet<PathBuf> = HashSet::new();
            let mut has_pending = false;

            // Flush timer — starts far in the future, reset on each event
            let flush_sleep = tokio::time::sleep_until(Instant::now() + Duration::from_secs(86400));
            tokio::pin!(flush_sleep);

            // Keep watcher alive until stop signal
            loop {
                tokio::select! {
                    _ = stop_rx.recv() => {
                        tracing::info!("File watcher stopping");
                        // Flush any remaining pending files before stopping
                        if has_pending {
                            flush_pending_files(
                                &mut pending_files,
                                &mut pending_deletions,
                                &mut pending_orphans,
                                &mut pending_orphan_deletions,
                                &orchestrator,
                                &project_map,
                            ).await;
                        }
                        break;
                    }

                    Some(change) = directories_rx.recv() => {
                        let done = match &change {
                            Directory::Added(path) => watcher.watch(path, RecursiveMode::Recursive),
                            Directory::Left(path) => watcher.unwatch(path),
                        };
                        match done {
                            Ok(()) => tracing::info!("File watcher: {:?}", change),
                            Err(e) => tracing::warn!("File watcher: {:?} failed: {}", change, e),
                        }
                    }

                    // ── Collect file events into pending map ─────────────
                    Some((path, event_kind)) = event_rx.recv() => {
                        if !should_sync_file(&path) {
                            continue;
                        }

                        let ctx = resolve_project(&path, &project_map).await;
                        if ctx.is_none() && !is_watched(&path, &watched_paths).await {
                            continue;
                        }
                        route_watch_event(
                            path,
                            event_kind,
                            ctx,
                            &mut pending_files,
                            &mut pending_deletions,
                            &mut pending_orphans,
                            &mut pending_orphan_deletions,
                        );

                        // Reset the debounce timer
                        has_pending = true;
                        flush_sleep.as_mut().reset(
                            Instant::now() + Duration::from_secs(SYNC_DEBOUNCE_SECS)
                        );
                    }

                    // ── Flush after quiet period ─────────────────────────
                    _ = &mut flush_sleep, if has_pending => {
                        flush_pending_files(
                            &mut pending_files,
                            &mut pending_deletions,
                            &mut pending_orphans,
                            &mut pending_orphan_deletions,
                            &orchestrator,
                            &project_map,
                        ).await;
                        has_pending = false;
                        // Reset timer far in the future
                        flush_sleep.as_mut().reset(
                            Instant::now() + Duration::from_secs(86400)
                        );
                    }
                }
            }
        });

        let paths = self.watched_paths.read().await;
        let projects = self.project_map.read().await;
        tracing::info!(
            "File watcher started ({} paths, {} projects, debounce={}s, bulk_threshold={})",
            paths.len(),
            projects.len(),
            SYNC_DEBOUNCE_SECS,
            BULK_SYNC_THRESHOLD,
        );
        Ok(())
    }

    /// Stop the watcher and clear all state.
    ///
    /// Sends the stop signal to the background task **and** clears
    /// `watched_paths` and `project_map` so that `watch_status` correctly
    /// reports an empty state after stopping.
    pub async fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(()).await;
        }
        self.directories_tx = None;

        // Clear all state so watch_status reflects reality
        self.watched_paths.write().await.clear();
        self.project_map.write().await.clear();
    }

    /// Get currently watched paths
    pub async fn watched_paths(&self) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = self.watched_paths.read().await.iter().cloned().collect();
        paths.sort_unstable();
        paths
    }

    /// Get the number of registered projects
    pub async fn registered_project_count(&self) -> usize {
        self.project_map.read().await.len()
    }

    /// Get registered project IDs and their root paths
    pub async fn registered_projects(&self) -> Vec<(Uuid, String, PathBuf)> {
        self.project_map
            .read()
            .await
            .iter()
            .map(|(path, ctx)| (ctx.project_id, ctx.project_slug.clone(), path.clone()))
            .collect()
    }
}

/// Flush all pending file events collected during the debounce window.
///
/// For each project with pending files:
/// - If >= `BULK_SYNC_THRESHOLD` files → run a full `sync_directory_for_project`
///   (more efficient: single WalkDir + batch UNWIND, plus stale file cleanup)
/// - If < threshold → sync each file individually
/// - Trigger the analytics debouncer once per project
///
/// For pending deletions: remove each file from Neo4j and Meilisearch.
///
/// Orphan files (no project association) are synced/deleted individually.
async fn flush_pending_files(
    pending_files: &mut HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)>,
    pending_deletions: &mut HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)>,
    pending_orphans: &mut HashSet<PathBuf>,
    pending_orphan_deletions: &mut HashSet<PathBuf>,
    orchestrator: &Arc<super::Orchestrator>,
    project_map: &Arc<RwLock<HashMap<PathBuf, ProjectContext>>>,
) {
    let batch = std::mem::take(pending_files);
    let deletions = std::mem::take(pending_deletions);
    let orphans = std::mem::take(pending_orphans);
    let orphan_deletions = std::mem::take(pending_orphan_deletions);

    let total_files: usize = batch.values().map(|(_, files)| files.len()).sum();
    let total_deletions: usize = deletions.values().map(|(_, files)| files.len()).sum();
    let total_projects = batch.len();

    if total_files > 0 || total_deletions > 0 {
        tracing::info!(
            "Sync debounce: flushing {} changed + {} deleted files across {} project(s)",
            total_files,
            total_deletions,
            total_projects.max(deletions.len()),
        );
    }

    // ── Handle changed files ─────────────────────────────────────────
    for (pid, (ctx, files)) in batch {
        let file_count = files.len();

        if file_count >= BULK_SYNC_THRESHOLD {
            // ── Bulk change detected → full project sync ─────────
            tracing::info!(
                "Bulk change detected ({} files) for project '{}' — switching to full project sync",
                file_count,
                ctx.project_slug,
            );

            // Find the project root_path from the project_map
            let root_path = {
                let pm = project_map.read().await;
                pm.iter()
                    .find(|(_, c)| c.project_id == pid)
                    .map(|(path, _)| path.clone())
            };

            if let Some(root) = root_path {
                match orchestrator
                    .sync_directory_for_project(&root, Some(pid), Some(&ctx.project_slug))
                    .await
                {
                    Ok(result) => {
                        tracing::info!(
                            "Bulk sync complete for '{}': {} synced, {} skipped, {} deleted, {} errors",
                            ctx.project_slug,
                            result.files_synced,
                            result.files_skipped,
                            result.files_deleted,
                            result.errors,
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Bulk sync failed for project '{}': {}",
                            ctx.project_slug,
                            e
                        );
                    }
                }
            } else {
                tracing::warn!(
                    "Cannot run bulk sync for project '{}' — root_path not found in project_map",
                    ctx.project_slug,
                );
            }
        } else {
            // ── Incremental sync → sync each changed file ────────
            tracing::info!(
                "Syncing {} changed file(s) for project '{}'",
                file_count,
                ctx.project_slug,
            );

            let mut synced = 0usize;
            let mut skipped = 0usize;
            let mut errors = 0usize;

            for path in &files {
                match orchestrator
                    .sync_file_for_project(path, Some(pid), Some(&ctx.project_slug))
                    .await
                {
                    Ok(true) => synced += 1,
                    Ok(false) => skipped += 1,
                    Err(e) => {
                        tracing::warn!("Failed to sync {}: {}", path.display(), e);
                        errors += 1;
                    }
                }
            }

            if synced > 0 || errors > 0 {
                tracing::info!(
                    "Incremental sync for '{}': {} synced, {} unchanged, {} errors",
                    ctx.project_slug,
                    synced,
                    skipped,
                    errors,
                );
            }
        }

        // Invalidate GraIL computed properties on changed files + neighbors
        {
            let invalidation_paths = match orchestrator.path_policy(pid).await {
                Ok(policy) => stored_paths(&policy, &files),
                Err(e) => {
                    tracing::warn!(
                        "Cannot read the path policy of '{}': {} — invalidation skipped",
                        ctx.project_slug,
                        e
                    );
                    Vec::new()
                }
            };
            match orchestrator
                .neo4j()
                .invalidate_computed_properties(pid, &invalidation_paths)
                .await
            {
                Ok(stale_count) if stale_count > 0 => {
                    tracing::info!(
                        stale_count,
                        project = %ctx.project_slug,
                        "Invalidated GraIL computed properties after file sync"
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(
                        project = %ctx.project_slug,
                        "Failed to invalidate computed properties: {}", e
                    );
                }
            }
        }

        // Trigger analytics debouncer once per project (will be further
        // debounced by the AnalyticsDebouncer's own quiet period)
        orchestrator.analytics_debouncer().trigger(pid);

        // The notes and the decisions may speak of what was just read.
        let orchestrator = orchestrator.clone();
        tokio::spawn(async move { orchestrator.link_knowledge_in_turn(pid).await });
    }

    // ── Handle deleted files ─────────────────────────────────────────
    for (pid, (ctx, files)) in deletions {
        let file_count = files.len();
        tracing::info!(
            "Deleting {} file(s) from graph for project '{}'",
            file_count,
            ctx.project_slug,
        );

        let mut deleted = 0usize;
        let mut errors = 0usize;

        // The watcher hands over REAL paths (it canonicalizes the roots it
        // watches) while the graph holds the project's vocabulary: a lookup in
        // the wrong form deletes nothing and would count as a success.
        let policy = match orchestrator.path_policy(pid).await {
            Ok(policy) => policy,
            Err(e) => {
                tracing::warn!(
                    "Cannot read the path policy of '{}': {} — {} deletion(s) skipped",
                    ctx.project_slug,
                    e,
                    file_count
                );
                continue;
            }
        };

        for path_str in stored_paths(&policy, &files) {
            if let Err(e) = orchestrator.delete_indexed_file(&path_str, false).await {
                tracing::warn!("Failed to delete {} from Neo4j: {}", path_str, e);
                errors += 1;
                continue;
            }

            deleted += 1;
        }

        if deleted > 0 || errors > 0 {
            tracing::info!(
                "Deletion complete for '{}': {} deleted, {} errors",
                ctx.project_slug,
                deleted,
                errors,
            );
        }

        // Invalidate GraIL computed properties on deleted files + neighbors
        {
            let deletion_paths = stored_paths(&policy, &files);
            match orchestrator
                .neo4j()
                .invalidate_computed_properties(pid, &deletion_paths)
                .await
            {
                Ok(stale_count) if stale_count > 0 => {
                    tracing::info!(
                        stale_count,
                        project = %ctx.project_slug,
                        "Invalidated GraIL computed properties after file deletion"
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(
                        project = %ctx.project_slug,
                        "Failed to invalidate computed properties after deletion: {}", e
                    );
                }
            }
        }

        // Trigger analytics debouncer (graph changed)
        orchestrator.analytics_debouncer().trigger(pid);

        // What speaks of the deleted files may now be anchored to others.
        let orchestrator = orchestrator.clone();
        tokio::spawn(async move { orchestrator.link_knowledge_in_turn(pid).await });
    }

    // Sync orphan files (no project association) individually
    if !orphans.is_empty() {
        tracing::debug!("Syncing {} orphan file(s) (no project)", orphans.len());
        for path in &orphans {
            if let Err(e) = orchestrator.sync_file_for_project(path, None, None).await {
                tracing::warn!("Failed to sync orphan {}: {}", path.display(), e);
            }
        }
    }

    // Delete orphan files (no project association) individually
    if !orphan_deletions.is_empty() {
        tracing::debug!(
            "Deleting {} orphan file(s) from graph (no project)",
            orphan_deletions.len()
        );
        // No project: the canonical form, like the orphan syncs.
        let none = crate::neo4j::file_uid::PathPolicy::none();
        for path_str in stored_paths(&none, &orphan_deletions) {
            if let Err(e) = orchestrator.delete_indexed_file(&path_str, true).await {
                tracing::warn!("Failed to delete orphan {} from Neo4j: {}", path_str, e);
            }
        }
    }
}

/// The stored form of each path, for the project `policy` describes.
///
/// Every exit of the watcher toward the graph (sync, deletion, GraIL
/// invalidation of changed and deleted files, orphan deletion) goes through
/// here: notify hands over REAL paths (the watched roots are canonicalized),
/// and a lookup in the other vocabulary finds nothing — a deletion counted as a
/// success, computed properties left "fresh" after an edit.
fn stored_paths<'a>(
    policy: &crate::neo4j::file_uid::PathPolicy,
    files: impl IntoIterator<Item = &'a PathBuf>,
) -> Vec<String> {
    files
        .into_iter()
        .map(|p| policy.stored(&super::runner::normalize_path(&p.to_string_lossy())))
        .collect()
}

/// Resolve which project a file belongs to by finding the longest matching
/// root_path prefix in the project map.
///
/// Uses longest prefix match to handle nested projects correctly. For example,
/// if project A has root `/projects/mono` and project B has root
/// `/projects/mono/packages/web`, a file at `/projects/mono/packages/web/src/app.ts`
/// will resolve to project B (more specific match).
async fn resolve_project(
    file_path: &Path,
    project_map: &Arc<RwLock<HashMap<PathBuf, ProjectContext>>>,
) -> Option<ProjectContext> {
    let pm = project_map.read().await;

    pm.iter()
        .filter(|(root, _)| file_path.starts_with(root))
        .max_by_key(|(root, _)| root.components().count())
        .map(|(_, ctx)| ctx.clone())
}

/// Whether somebody still asks for what happens to a file. The system can tell
/// of a directory that was left: read then, the files of its project would be
/// written as those of no project.
async fn is_watched(file: &Path, watched_paths: &RwLock<HashSet<PathBuf>>) -> bool {
    let watched = watched_paths.read().await;
    watched.iter().any(|root| file.starts_with(root))
}

/// Route one watcher event into the pending debounce collections.
fn route_watch_event(
    path: PathBuf,
    event_kind: WatchEventKind,
    ctx: Option<ProjectContext>,
    pending_files: &mut HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)>,
    pending_deletions: &mut HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)>,
    pending_orphans: &mut HashSet<PathBuf>,
    pending_orphan_deletions: &mut HashSet<PathBuf>,
) {
    // A "changed" event for a path that no longer exists is how a rename
    // reports its old name: treat it as a deletion so the stale file is purged.
    let event_kind = if event_kind == WatchEventKind::Changed && !path.exists() {
        WatchEventKind::Deleted
    } else {
        event_kind
    };

    match event_kind {
        WatchEventKind::Deleted => {
            // For deletions we do NOT check path.exists() (the file is gone).
            if let Some(ctx) = ctx {
                let project_id = ctx.project_id;
                let path_clone = path.clone();
                pending_deletions
                    .entry(project_id)
                    .or_insert_with(|| (ctx, HashSet::new()))
                    .1
                    .insert(path);
                // Avoid syncing a deleted file
                if let Some((_, files)) = pending_files.get_mut(&project_id) {
                    files.remove(&path_clone);
                }
            } else {
                let path_clone = path.clone();
                pending_orphan_deletions.insert(path);
                pending_orphans.remove(&path_clone);
            }
        }
        WatchEventKind::Changed => {
            // The file exists again (recreated / atomic save): cancel any
            // pending deletion so it is not erased from the graph.
            if let Some(ctx) = ctx {
                if let Some((_, dels)) = pending_deletions.get_mut(&ctx.project_id) {
                    dels.remove(&path);
                }
                pending_files
                    .entry(ctx.project_id)
                    .or_insert_with(|| (ctx, HashSet::new()))
                    .1
                    .insert(path);
            } else {
                pending_orphan_deletions.remove(&path);
                pending_orphans.insert(path);
            }
        }
    }
}

/// Check if a file should be synced based on extension and path
///
/// Supports every extension known to `SupportedLanguage::from_extension`.
fn should_sync_file(path: &Path) -> bool {
    // Delegate to the parser's extension table (case-insensitive) so the
    // watcher can never drift from the languages the sync engine supports.
    let supported = path
        .extension()
        .and_then(|e| e.to_str())
        .and_then(crate::parser::SupportedLanguage::from_extension)
        .is_some();
    if !supported {
        return false;
    }

    let path_str = path.to_string_lossy();

    // Skip ignored directories (shared constant with runner.rs)
    if super::should_ignore_path(&path_str) {
        return false;
    }

    true
}

// ============================================================================
// Event-driven watcher bridge
// ============================================================================

/// Spawn a background task that listens to CrudEvents and automatically
/// registers/unregisters projects on the FileWatcher.
///
/// This decouples the watcher from individual handlers (API, MCP, NATS).
/// Whatever creates, changes or deletes a project tells of it, and the
/// bridge reacts accordingly.
///
/// Pattern follows `HybridEmitter::start_nats_bridge()` in `events/hybrid.rs`.
pub fn spawn_project_watcher_bridge(
    watcher: Arc<RwLock<FileWatcher>>,
    mut event_rx: tokio::sync::broadcast::Receiver<CrudEvent>,
    orchestrator: Arc<super::Orchestrator>,
) {
    tokio::spawn(async move {
        tracing::info!("Project watcher bridge started — listening for project CRUD events");

        loop {
            match event_rx.recv().await {
                Ok(event) => {
                    if event.entity_type != EventEntityType::Project {
                        continue;
                    }
                    match event.action {
                        CrudAction::Created | CrudAction::Updated => {
                            take_up(&watcher, &orchestrator, &event).await;
                        }
                        CrudAction::Deleted => {
                            handle_project_deleted(&watcher, &event).await;
                        }
                        _ => {} // Linked/Unlinked — not relevant for watcher
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    tracing::warn!(
                        "Project watcher bridge: lagged by {} events, some projects may not be auto-registered",
                        n
                    );
                    // Continue processing — bridge will catch up
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    tracing::info!("Project watcher bridge: event bus closed, stopping");
                    break;
                }
            }
        }
    });
}

/// A project was made, or it went to another directory: what is there is watched, and read.
async fn take_up(
    watcher: &Arc<RwLock<FileWatcher>>,
    orchestrator: &Arc<super::Orchestrator>,
    event: &CrudEvent,
) {
    // Nothing is said of its directory: it is where it was.
    if event.payload.get("root_path").is_none() {
        return;
    }
    let Ok(project_id) = event.entity_id.parse::<Uuid>() else {
        tracing::warn!(id = event.entity_id, "Watcher bridge: not a project");
        return;
    };
    let project = match orchestrator.neo4j().get_project(project_id).await {
        Ok(Some(project)) => project,
        Ok(None) => {
            tracing::debug!(%project_id, "Watcher bridge: the project is gone already");
            return;
        }
        Err(error) => {
            tracing::warn!(%project_id, %error, "Watcher bridge: the project could not be read");
            return;
        }
    };
    watcher.read().await.unregister_project(project_id).await;
    let root = project.expanded_root_path().map(PathBuf::from);
    let Some(root) = root.filter(|root| root.is_dir()) else {
        tracing::debug!(
            project = project.slug,
            "Watcher bridge: no directory to watch"
        );
        return;
    };
    if project.watch_enabled {
        let slug = project.slug.clone();
        let mut watcher = watcher.write().await;
        if let Err(error) = watcher.register_project(&root, project_id, slug).await {
            tracing::warn!(project = project.slug, %error, "Watcher bridge: the project is not watched");
        }
    }
    orchestrator.index_project(project, root, false);
}

/// Handle a Project::Deleted event — unregister from the watcher.
async fn handle_project_deleted(watcher: &Arc<RwLock<FileWatcher>>, event: &CrudEvent) {
    let project_id = match event.entity_id.parse::<Uuid>() {
        Ok(id) => id,
        Err(_) => {
            tracing::warn!(
                "Watcher bridge: invalid project UUID in Deleted event: {}",
                event.entity_id
            );
            return;
        }
    };

    let w = watcher.read().await;
    w.unregister_project(project_id).await;
    tracing::info!(
        "Watcher bridge: unregistered project {} on delete",
        project_id
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Les quatre sorties du watcher vers le graphe (sync, suppression, deux
    /// invalidations GraIL) passent par `stored_paths` : le watcher livre des
    /// chemins RÉELS (il canonicalise les racines qu'il surveille), le graphe
    /// tient le vocabulaire du projet — une recherche dans la mauvaise forme ne
    /// trouve rien et compte un succès.
    #[cfg(unix)]
    #[test]
    fn the_watcher_hands_the_graph_the_stored_form_of_every_path() {
        use crate::neo4j::file_uid::PathPolicy;
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        std::fs::create_dir_all(real.join("src")).unwrap();
        std::fs::write(real.join("src/a.rs"), "fn a() {}").unwrap();
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let declared = link.to_string_lossy().to_string();
        // What notify hands over: the real path (the watched root is canonical),
        // for a file that still exists and for one that is already gone.
        let real_root = real.canonicalize().unwrap();
        let real_file = real_root.join("src/a.rs");
        let files = vec![real_file.clone(), real_root.join("src/./gone.rs")];

        let marked = PathPolicy::new(&declared, "", true);
        assert_eq!(
            stored_paths(&marked, &files),
            vec![
                format!("{declared}/src/a.rs"),
                format!("{declared}/src/gone.rs")
            ],
            "a marked project is looked up in the declared form, deleted files included"
        );
        let unmarked = PathPolicy::new(&declared, "", false);
        assert_eq!(
            stored_paths(&unmarked, &files)[0],
            real_file.display().to_string(),
            "an unmarked project keeps the canonical form"
        );
        assert_eq!(
            stored_paths(&PathPolicy::none(), &[link.join("src/a.rs")])[0],
            real_file.display().to_string(),
            "no project: the canonical form, like the orphan syncs"
        );
    }
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    // ── route_watch_event regression tests ────────────────────────────

    type Pending = HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)>;

    fn test_ctx() -> ProjectContext {
        ProjectContext {
            project_id: Uuid::new_v4(),
            project_slug: "route".to_string(),
        }
    }

    #[test]
    fn test_changed_after_deleted_cancels_pending_deletion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recreated.rs");
        std::fs::write(&path, "fn a() {}").unwrap();
        let ctx = test_ctx();
        let (mut files, mut dels): (Pending, Pending) = (HashMap::new(), HashMap::new());
        let (mut orph, mut orph_del) = (HashSet::new(), HashSet::new());

        route_watch_event(
            path.clone(),
            WatchEventKind::Deleted,
            Some(ctx.clone()),
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );
        route_watch_event(
            path.clone(),
            WatchEventKind::Changed,
            Some(ctx.clone()),
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );

        assert!(dels.get(&ctx.project_id).is_none_or(|(_, s)| s.is_empty()));
        assert!(files[&ctx.project_id].1.contains(&path));
    }

    #[test]
    fn test_orphan_changed_after_deleted_cancels_pending_deletion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("orphan.rs");
        std::fs::write(&path, "fn a() {}").unwrap();
        let (mut files, mut dels): (Pending, Pending) = (HashMap::new(), HashMap::new());
        let (mut orph, mut orph_del) = (HashSet::new(), HashSet::new());

        route_watch_event(
            path.clone(),
            WatchEventKind::Deleted,
            None,
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );
        route_watch_event(
            path.clone(),
            WatchEventKind::Changed,
            None,
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );

        assert!(orph_del.is_empty());
        assert!(orph.contains(&path));
    }

    #[test]
    fn test_changed_on_missing_path_is_treated_as_deletion() {
        // Rename: the old path is reported as a modify event, but is gone.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old_name.rs");
        let ctx = test_ctx();
        let (mut files, mut dels): (Pending, Pending) = (HashMap::new(), HashMap::new());
        let (mut orph, mut orph_del) = (HashSet::new(), HashSet::new());

        route_watch_event(
            path.clone(),
            WatchEventKind::Changed,
            Some(ctx.clone()),
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );
        assert!(dels[&ctx.project_id].1.contains(&path));
        assert!(files.is_empty());

        route_watch_event(
            path.clone(),
            WatchEventKind::Changed,
            None,
            &mut files,
            &mut dels,
            &mut orph,
            &mut orph_del,
        );
        assert!(orph_del.contains(&path));
    }

    #[test]
    fn test_should_sync_file_extensions_and_case() {
        for p in [
            "/p/a.cs",
            "/p/A.RS",
            "/p/a.scala",
            "/p/a.zig",
            "/p/a.hh",
            "/p/a.dart",
            "/p/a.tf",
        ] {
            assert!(should_sync_file(Path::new(p)), "{p} should be synced");
        }
        assert!(!should_sync_file(Path::new("/p/a.txt")));
    }

    // ── should_sync_file tests (unchanged) ────────────────────────────

    #[test]
    fn test_should_sync_rust_files() {
        assert!(should_sync_file(Path::new("/project/src/main.rs")));
        assert!(should_sync_file(Path::new("/project/src/lib.rs")));
        assert!(should_sync_file(Path::new("/project/tests/test.rs")));
    }

    #[test]
    fn test_should_sync_typescript_files() {
        assert!(should_sync_file(Path::new("/project/src/index.ts")));
        assert!(should_sync_file(Path::new("/project/components/App.tsx")));
    }

    #[test]
    fn test_should_sync_javascript_files() {
        assert!(should_sync_file(Path::new("/project/lib/utils.js")));
        assert!(should_sync_file(Path::new(
            "/project/components/Button.jsx"
        )));
    }

    #[test]
    fn test_should_sync_python_files() {
        assert!(should_sync_file(Path::new("/project/app.py")));
        assert!(should_sync_file(Path::new("/project/src/main.py")));
    }

    #[test]
    fn test_should_sync_go_files() {
        assert!(should_sync_file(Path::new("/project/main.go")));
        assert!(should_sync_file(Path::new("/project/pkg/handler.go")));
    }

    #[test]
    fn test_should_sync_java_files() {
        assert!(should_sync_file(Path::new("/project/src/Main.java")));
    }

    #[test]
    fn test_should_sync_c_cpp_files() {
        assert!(should_sync_file(Path::new("/project/src/main.c")));
        assert!(should_sync_file(Path::new("/project/include/header.h")));
        assert!(should_sync_file(Path::new("/project/src/app.cpp")));
        assert!(should_sync_file(Path::new("/project/src/lib.cc")));
        assert!(should_sync_file(Path::new("/project/src/util.cxx")));
        assert!(should_sync_file(Path::new("/project/include/types.hpp")));
        assert!(should_sync_file(Path::new("/project/include/utils.hxx")));
    }

    #[test]
    fn test_should_sync_ruby_files() {
        assert!(should_sync_file(Path::new("/project/app.rb")));
    }

    #[test]
    fn test_should_sync_php_files() {
        assert!(should_sync_file(Path::new("/project/index.php")));
    }

    #[test]
    fn test_should_sync_kotlin_files() {
        assert!(should_sync_file(Path::new("/project/src/Main.kt")));
        assert!(should_sync_file(Path::new("/project/build.gradle.kts")));
    }

    #[test]
    fn test_should_sync_swift_files() {
        assert!(should_sync_file(Path::new("/project/Sources/App.swift")));
    }

    #[test]
    fn test_should_sync_bash_files() {
        assert!(should_sync_file(Path::new("/project/scripts/deploy.sh")));
        assert!(should_sync_file(Path::new("/project/scripts/setup.bash")));
    }

    #[test]
    fn test_should_not_sync_unsupported_extensions() {
        assert!(!should_sync_file(Path::new("/project/README.md")));
        assert!(!should_sync_file(Path::new("/project/config.json")));
        assert!(!should_sync_file(Path::new("/project/style.css")));
        assert!(!should_sync_file(Path::new("/project/data.yaml")));
        assert!(!should_sync_file(Path::new("/project/image.png")));
    }

    #[test]
    fn test_should_not_sync_node_modules() {
        assert!(!should_sync_file(Path::new(
            "/project/node_modules/lib/index.js"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/node_modules/package/src/utils.ts"
        )));
    }

    #[test]
    fn test_should_not_sync_target_directory() {
        assert!(!should_sync_file(Path::new(
            "/project/target/debug/main.rs"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/target/release/lib.rs"
        )));
    }

    #[test]
    fn test_should_not_sync_git_directory() {
        assert!(!should_sync_file(Path::new(
            "/project/.git/hooks/pre-commit"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/.git/objects/pack/file.rs"
        )));
    }

    #[test]
    fn test_should_not_sync_pycache() {
        assert!(!should_sync_file(Path::new(
            "/project/__pycache__/module.cpython-311.pyc"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/src/__pycache__/utils.py"
        )));
    }

    #[test]
    fn test_should_not_sync_dist_build_directories() {
        assert!(!should_sync_file(Path::new("/project/dist/bundle.js")));
        assert!(!should_sync_file(Path::new("/project/build/output.js")));
    }

    #[test]
    fn test_should_not_sync_vendor_directory() {
        assert!(!should_sync_file(Path::new(
            "/project/vendor/github.com/lib/pq/conn.go"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/vendor/bundle/ruby/3.0.0/gems/lib.rb"
        )));
    }

    #[test]
    fn test_should_not_sync_next_nuxt_directories() {
        assert!(!should_sync_file(Path::new(
            "/project/.next/server/chunks/main.js"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/.nuxt/dist/server/index.js"
        )));
    }

    #[test]
    fn test_should_not_sync_coverage_cache_directories() {
        assert!(!should_sync_file(Path::new(
            "/project/coverage/lcov-report/index.js"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/.cache/babel-loader/hash.js"
        )));
    }

    #[test]
    fn test_should_not_sync_claude_worktrees() {
        assert!(!should_sync_file(Path::new(
            "/project/.claude/worktrees/abc123/src/main.rs"
        )));
        assert!(!should_sync_file(Path::new(
            "/project/.claude/worktrees/fix-bug/lib/utils.ts"
        )));
    }

    #[test]
    fn test_should_sync_empty_extension() {
        // Files without extension should not be synced
        assert!(!should_sync_file(Path::new("/project/Makefile")));
        assert!(!should_sync_file(Path::new("/project/Dockerfile")));
    }

    // ── resolve_project tests ─────────────────────────────────────────

    #[tokio::test]
    async fn test_resolve_project_single_match() {
        let map = Arc::new(RwLock::new(HashMap::new()));
        let pid = Uuid::new_v4();
        {
            let mut pm = map.write().await;
            pm.insert(
                PathBuf::from("/projects/my-app"),
                ProjectContext {
                    project_id: pid,
                    project_slug: "my-app".to_string(),
                },
            );
        }

        let result = resolve_project(Path::new("/projects/my-app/src/main.rs"), &map).await;
        assert!(result.is_some());
        assert_eq!(result.unwrap().project_id, pid);
    }

    #[tokio::test]
    async fn test_resolve_project_no_match() {
        let map = Arc::new(RwLock::new(HashMap::new()));
        {
            let mut pm = map.write().await;
            pm.insert(
                PathBuf::from("/projects/my-app"),
                ProjectContext {
                    project_id: Uuid::new_v4(),
                    project_slug: "my-app".to_string(),
                },
            );
        }

        let result = resolve_project(Path::new("/other/path/file.rs"), &map).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_resolve_project_longest_prefix_wins() {
        let map = Arc::new(RwLock::new(HashMap::new()));
        let parent_id = Uuid::new_v4();
        let child_id = Uuid::new_v4();
        {
            let mut pm = map.write().await;
            pm.insert(
                PathBuf::from("/projects/mono"),
                ProjectContext {
                    project_id: parent_id,
                    project_slug: "mono".to_string(),
                },
            );
            pm.insert(
                PathBuf::from("/projects/mono/packages/web"),
                ProjectContext {
                    project_id: child_id,
                    project_slug: "web".to_string(),
                },
            );
        }

        // File in child project → should resolve to child
        let result =
            resolve_project(Path::new("/projects/mono/packages/web/src/app.ts"), &map).await;
        assert!(result.is_some());
        assert_eq!(result.unwrap().project_id, child_id);

        // File in parent project (not in child) → should resolve to parent
        let result = resolve_project(Path::new("/projects/mono/src/lib.rs"), &map).await;
        assert!(result.is_some());
        assert_eq!(result.unwrap().project_id, parent_id);
    }

    #[tokio::test]
    async fn test_resolve_project_empty_map() {
        let map = Arc::new(RwLock::new(HashMap::new()));
        let result = resolve_project(Path::new("/any/path/file.rs"), &map).await;
        assert!(result.is_none());
    }

    // ── constants and config tests ───────────────────────────────────

    // Compile-time validation of constants — these fail compilation if violated
    const _: () = assert!(BULK_SYNC_THRESHOLD > 0);
    const _: () = assert!(BULK_SYNC_THRESHOLD <= 200); // Would never trigger bulk sync if too high
    const _: () = assert!(SYNC_DEBOUNCE_SECS >= 1); // Too short won't absorb bulk ops
    const _: () = assert!(SYNC_DEBOUNCE_SECS <= 10); // Too long means slow feedback loop

    #[test]
    fn test_bulk_sync_threshold_value() {
        // Current value is 50 — enough to trigger on git checkout (~100+ files)
        // but not so low that normal edits trigger bulk sync
        assert_eq!(BULK_SYNC_THRESHOLD, 50);
    }

    #[test]
    fn test_sync_debounce_secs_value() {
        // Current value is 3 — absorbs git checkout while staying responsive
        assert_eq!(SYNC_DEBOUNCE_SECS, 3);
    }

    // ── flush_pending_files logic tests ──────────────────────────────
    //
    // flush_pending_files requires an Arc<Orchestrator> which needs
    // Neo4j/Meilisearch. Instead we test the data structures it consumes.

    #[test]
    fn test_pending_files_collection_below_threshold() {
        // Simulate collecting files below BULK_SYNC_THRESHOLD
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "test-proj".to_string(),
        };

        let mut pending: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();

        // Add 10 files (below threshold of 50)
        let entry = pending.entry(pid).or_insert_with(|| (ctx, HashSet::new()));
        for i in 0..10 {
            entry
                .1
                .insert(PathBuf::from(format!("/tmp/src/file_{}.rs", i)));
        }

        assert_eq!(pending.len(), 1);
        assert_eq!(pending[&pid].1.len(), 10);
        assert!(
            pending[&pid].1.len() < BULK_SYNC_THRESHOLD,
            "Should be below threshold — incremental sync path"
        );
    }

    #[test]
    fn test_pending_files_collection_above_threshold() {
        // Simulate collecting files above BULK_SYNC_THRESHOLD (git checkout)
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "big-proj".to_string(),
        };

        let mut pending: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();

        let entry = pending.entry(pid).or_insert_with(|| (ctx, HashSet::new()));
        for i in 0..100 {
            entry
                .1
                .insert(PathBuf::from(format!("/tmp/src/file_{}.rs", i)));
        }

        assert_eq!(pending[&pid].1.len(), 100);
        assert!(
            pending[&pid].1.len() >= BULK_SYNC_THRESHOLD,
            "Should be above threshold — bulk sync path"
        );
    }

    #[test]
    fn test_pending_files_multi_project_collection() {
        // Simulate collecting files from multiple projects during debounce window
        let pid_a = Uuid::new_v4();
        let pid_b = Uuid::new_v4();
        let ctx_a = ProjectContext {
            project_id: pid_a,
            project_slug: "proj-a".to_string(),
        };
        let ctx_b = ProjectContext {
            project_id: pid_b,
            project_slug: "proj-b".to_string(),
        };

        let mut pending: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();

        // 3 files in proj-a
        let entry_a = pending
            .entry(pid_a)
            .or_insert_with(|| (ctx_a, HashSet::new()));
        for i in 0..3 {
            entry_a
                .1
                .insert(PathBuf::from(format!("/tmp/a/file_{}.rs", i)));
        }

        // 2 files in proj-b
        let entry_b = pending
            .entry(pid_b)
            .or_insert_with(|| (ctx_b, HashSet::new()));
        for i in 0..2 {
            entry_b
                .1
                .insert(PathBuf::from(format!("/tmp/b/file_{}.rs", i)));
        }

        assert_eq!(pending.len(), 2, "Should have 2 distinct projects");
        assert_eq!(pending[&pid_a].1.len(), 3);
        assert_eq!(pending[&pid_b].1.len(), 2);

        // Total files
        let total: usize = pending.values().map(|(_, files)| files.len()).sum();
        assert_eq!(total, 5);
    }

    #[test]
    fn test_pending_files_dedup_same_path() {
        // Same file path inserted multiple times → HashSet deduplicates
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "dup-proj".to_string(),
        };

        let mut pending: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();
        let entry = pending.entry(pid).or_insert_with(|| (ctx, HashSet::new()));

        let path = PathBuf::from("/tmp/src/main.rs");
        entry.1.insert(path.clone());
        entry.1.insert(path.clone());
        entry.1.insert(path.clone());

        assert_eq!(entry.1.len(), 1, "Same path should be deduped by HashSet");
    }

    #[test]
    fn test_pending_orphans_collection() {
        // Files with no project association go to orphans set
        let mut orphans: HashSet<PathBuf> = HashSet::new();

        orphans.insert(PathBuf::from("/tmp/untracked/file1.rs"));
        orphans.insert(PathBuf::from("/tmp/untracked/file2.rs"));
        orphans.insert(PathBuf::from("/tmp/untracked/file1.rs")); // dupe

        assert_eq!(orphans.len(), 2, "Orphans should be deduped");
    }

    #[test]
    fn test_mem_take_clears_pending() {
        // Verifies that std::mem::take (used in flush_pending_files) clears the map
        let mut pending: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "test".to_string(),
        };
        pending.insert(pid, (ctx, HashSet::from([PathBuf::from("/a.rs")])));

        let batch = std::mem::take(&mut pending);
        assert!(pending.is_empty(), "Original should be empty after take");
        assert_eq!(batch.len(), 1, "Taken batch should contain the data");
    }

    // ── WatchEventKind tests ────────────────────────────────────────────

    #[test]
    fn test_watch_event_kind_clone_and_eq() {
        let changed = WatchEventKind::Changed;
        let deleted = WatchEventKind::Deleted;

        assert_eq!(changed.clone(), WatchEventKind::Changed);
        assert_eq!(deleted.clone(), WatchEventKind::Deleted);
        assert_ne!(changed, deleted);
    }

    #[test]
    fn test_watch_event_kind_from_notify_remove() {
        // Simulate the mapping logic used in the notify callback
        use notify::EventKind;

        let remove_kinds = [
            EventKind::Remove(notify::event::RemoveKind::File),
            EventKind::Remove(notify::event::RemoveKind::Folder),
            EventKind::Remove(notify::event::RemoveKind::Any),
            EventKind::Remove(notify::event::RemoveKind::Other),
        ];

        for kind in &remove_kinds {
            let mapped = match kind {
                EventKind::Remove(_) => WatchEventKind::Deleted,
                _ => WatchEventKind::Changed,
            };
            assert_eq!(
                mapped,
                WatchEventKind::Deleted,
                "Remove({:?}) should map to Deleted",
                kind
            );
        }
    }

    #[test]
    fn test_watch_event_kind_from_notify_non_remove() {
        // All non-Remove event kinds should map to Changed
        use notify::EventKind;

        let non_remove_kinds = [
            EventKind::Create(notify::event::CreateKind::File),
            EventKind::Modify(notify::event::ModifyKind::Data(
                notify::event::DataChange::Content,
            )),
            EventKind::Modify(notify::event::ModifyKind::Name(
                notify::event::RenameMode::Both,
            )),
            EventKind::Access(notify::event::AccessKind::Close(
                notify::event::AccessMode::Write,
            )),
            EventKind::Any,
            EventKind::Other,
        ];

        for kind in &non_remove_kinds {
            let mapped = match kind {
                EventKind::Remove(_) => WatchEventKind::Deleted,
                _ => WatchEventKind::Changed,
            };
            assert_eq!(
                mapped,
                WatchEventKind::Changed,
                "{:?} should map to Changed",
                kind
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_that_is_read_has_not_changed() {
        let dir = tempfile::tempdir().unwrap();
        let (read, written) = (dir.path().join("read"), dir.path().join("written"));
        std::fs::write(&read, "a").unwrap();
        let (events, received) = std::sync::mpsc::channel();
        let mut watcher = RecommendedWatcher::new(events, watch_config()).unwrap();
        watcher.watch(dir.path(), RecursiveMode::Recursive).unwrap();
        std::fs::read(&read).unwrap();
        std::fs::write(&written, "b").unwrap();
        let next = received.recv_timeout(Duration::from_secs(10));
        assert_eq!(next.unwrap().unwrap().paths, [written]);
    }

    // ── Deletion event routing tests ────────────────────────────────────

    #[tokio::test]
    async fn test_deletion_event_routes_to_pending_deletions() {
        // Simulate the recv loop routing logic for Deleted events
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "del-proj".to_string(),
        };

        let mut pending_files: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();
        let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
            HashMap::new();

        let path = PathBuf::from("/project/src/removed_file.rs");
        let event_kind = WatchEventKind::Deleted;

        // Simulate the routing logic
        match event_kind {
            WatchEventKind::Deleted => {
                pending_deletions
                    .entry(pid)
                    .or_insert_with(|| (ctx.clone(), HashSet::new()))
                    .1
                    .insert(path.clone());
            }
            WatchEventKind::Changed => {
                pending_files
                    .entry(pid)
                    .or_insert_with(|| (ctx.clone(), HashSet::new()))
                    .1
                    .insert(path.clone());
            }
        }

        assert!(
            pending_files.is_empty(),
            "Deleted event should NOT go to pending_files"
        );
        assert_eq!(
            pending_deletions.len(),
            1,
            "Deleted event should go to pending_deletions"
        );
        assert!(pending_deletions[&pid].1.contains(&path));
    }

    #[tokio::test]
    async fn test_changed_event_routes_to_pending_files() {
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "chg-proj".to_string(),
        };

        let mut pending_files: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();
        let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
            HashMap::new();

        let path = PathBuf::from("/project/src/modified_file.rs");
        let event_kind = WatchEventKind::Changed;

        match event_kind {
            WatchEventKind::Deleted => {
                pending_deletions
                    .entry(pid)
                    .or_insert_with(|| (ctx.clone(), HashSet::new()))
                    .1
                    .insert(path.clone());
            }
            WatchEventKind::Changed => {
                pending_files
                    .entry(pid)
                    .or_insert_with(|| (ctx.clone(), HashSet::new()))
                    .1
                    .insert(path.clone());
            }
        }

        assert!(
            pending_deletions.is_empty(),
            "Changed event should NOT go to pending_deletions"
        );
        assert_eq!(
            pending_files.len(),
            1,
            "Changed event should go to pending_files"
        );
        assert!(pending_files[&pid].1.contains(&path));
    }

    #[tokio::test]
    async fn test_mixed_events_route_correctly() {
        // Mix of changed and deleted events for the same project
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "mix-proj".to_string(),
        };

        let mut pending_files: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> = HashMap::new();
        let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
            HashMap::new();

        let events: Vec<(PathBuf, WatchEventKind)> = vec![
            (PathBuf::from("/project/src/a.rs"), WatchEventKind::Changed),
            (PathBuf::from("/project/src/b.rs"), WatchEventKind::Deleted),
            (PathBuf::from("/project/src/c.rs"), WatchEventKind::Changed),
            (PathBuf::from("/project/src/d.rs"), WatchEventKind::Deleted),
            (PathBuf::from("/project/src/e.rs"), WatchEventKind::Changed),
        ];

        for (path, kind) in events {
            match kind {
                WatchEventKind::Deleted => {
                    pending_deletions
                        .entry(pid)
                        .or_insert_with(|| (ctx.clone(), HashSet::new()))
                        .1
                        .insert(path);
                }
                WatchEventKind::Changed => {
                    pending_files
                        .entry(pid)
                        .or_insert_with(|| (ctx.clone(), HashSet::new()))
                        .1
                        .insert(path);
                }
            }
        }

        assert_eq!(
            pending_files[&pid].1.len(),
            3,
            "Should have 3 changed files"
        );
        assert_eq!(
            pending_deletions[&pid].1.len(),
            2,
            "Should have 2 deleted files"
        );
    }

    #[test]
    fn test_pending_deletions_dedup_same_path() {
        // Same deleted file path inserted multiple times → HashSet deduplicates
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "dup-del".to_string(),
        };

        let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
            HashMap::new();
        let entry = pending_deletions
            .entry(pid)
            .or_insert_with(|| (ctx, HashSet::new()));

        let path = PathBuf::from("/tmp/src/removed.rs");
        entry.1.insert(path.clone());
        entry.1.insert(path.clone());
        entry.1.insert(path.clone());

        assert_eq!(
            entry.1.len(),
            1,
            "Same deletion path should be deduped by HashSet"
        );
    }

    #[test]
    fn test_pending_orphan_deletions_collection() {
        // Deleted files with no project association go to orphan_deletions set
        let mut orphan_deletions: HashSet<PathBuf> = HashSet::new();

        orphan_deletions.insert(PathBuf::from("/tmp/untracked/removed1.rs"));
        orphan_deletions.insert(PathBuf::from("/tmp/untracked/removed2.rs"));
        orphan_deletions.insert(PathBuf::from("/tmp/untracked/removed1.rs")); // dupe

        assert_eq!(
            orphan_deletions.len(),
            2,
            "Orphan deletions should be deduped"
        );
    }

    #[test]
    fn test_mem_take_clears_pending_deletions() {
        // std::mem::take on deletions map works the same as on files map
        let mut pending_deletions: HashMap<Uuid, (ProjectContext, HashSet<PathBuf>)> =
            HashMap::new();
        let pid = Uuid::new_v4();
        let ctx = ProjectContext {
            project_id: pid,
            project_slug: "take-del".to_string(),
        };
        pending_deletions.insert(pid, (ctx, HashSet::from([PathBuf::from("/gone.rs")])));

        let batch = std::mem::take(&mut pending_deletions);
        assert!(
            pending_deletions.is_empty(),
            "Deletions should be empty after take"
        );
        assert_eq!(batch.len(), 1, "Taken deletions should contain the data");
    }

    // ── Channel type tests ──────────────────────────────────────────────

    #[tokio::test]
    async fn test_event_channel_sends_tuple() {
        // Verify the channel now transports (PathBuf, WatchEventKind)
        let (tx, mut rx) = mpsc::channel::<(PathBuf, WatchEventKind)>(10);

        let path = PathBuf::from("/project/src/main.rs");
        tx.send((path.clone(), WatchEventKind::Changed))
            .await
            .unwrap();
        tx.send((path.clone(), WatchEventKind::Deleted))
            .await
            .unwrap();

        let (p1, k1) = rx.recv().await.unwrap();
        assert_eq!(p1, path);
        assert_eq!(k1, WatchEventKind::Changed);

        let (p2, k2) = rx.recv().await.unwrap();
        assert_eq!(p2, path);
        assert_eq!(k2, WatchEventKind::Deleted);
    }

    #[tokio::test]
    async fn test_deleted_file_not_checked_for_existence() {
        // Key bug fix: deleted files should NOT be filtered by path.exists()
        // Simulate the old vs new logic
        let path = PathBuf::from("/nonexistent/deleted/file.rs");

        // Old logic (broken): path.exists() would filter this out
        assert!(!path.exists(), "Deleted file should not exist on disk");

        // New logic: WatchEventKind::Deleted skips the exists() check
        // Just verify should_sync_file passes for the extension
        assert!(
            should_sync_file(&path),
            "should_sync_file should pass for .rs extension regardless of existence"
        );
    }

    // ── unregister / stop logic tests ──────────────────────────────
    //
    // These tests call the REAL FileWatcher methods (unregister_project,
    // stop_project, stop) using a mock Orchestrator built from mock_app_state().

    /// Build a FileWatcher backed by a mock Orchestrator.
    /// Pre-populates watched_paths and project_map with the given entries.
    async fn make_test_watcher(entries: Vec<(PathBuf, Uuid, &str)>) -> FileWatcher {
        let state = crate::test_helpers::mock_app_state();
        let orchestrator = Arc::new(
            crate::orchestrator::runner::Orchestrator::new(state)
                .await
                .expect("mock orchestrator"),
        );
        let watcher = FileWatcher::new(orchestrator);
        {
            let mut watched = watcher.watched_paths.write().await;
            let mut pm = watcher.project_map.write().await;
            for (path, pid, slug) in entries {
                watched.insert(path.clone());
                pm.insert(
                    path,
                    ProjectContext {
                        project_id: pid,
                        project_slug: slug.to_string(),
                    },
                );
            }
        }
        watcher
    }

    #[tokio::test]
    async fn test_unregister_project_clears_watched_paths() {
        let tmp1 = tempfile::tempdir().unwrap();
        let tmp2 = tempfile::tempdir().unwrap();
        let path1 = tmp1.path().canonicalize().unwrap();
        let path2 = tmp2.path().canonicalize().unwrap();
        let pid1 = Uuid::new_v4();
        let pid2 = Uuid::new_v4();

        let watcher = make_test_watcher(vec![
            (path1.clone(), pid1, "proj-a"),
            (path2.clone(), pid2, "proj-b"),
        ])
        .await;

        let mut both = vec![path1.clone(), path2.clone()];
        both.sort();
        assert_eq!(watcher.watched_paths().await, both);
        assert_eq!(watcher.registered_project_count().await, 2);

        // Call the real method
        watcher.unregister_project(pid1).await;

        // pid1 removed from both maps
        assert_eq!(watcher.registered_project_count().await, 1);
        assert_eq!(watcher.watched_paths().await.len(), 1);
        assert!(watcher.watched_paths().await.contains(&path2));
        assert!(!watcher.watched_paths().await.contains(&path1));
    }

    #[tokio::test]
    async fn test_unregister_nonexistent_project_is_noop() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().canonicalize().unwrap();
        let pid = Uuid::new_v4();

        let watcher = make_test_watcher(vec![(path.clone(), pid, "proj-a")]).await;

        // Unregister a project that doesn't exist
        watcher.unregister_project(Uuid::new_v4()).await;

        // Nothing changed
        assert_eq!(watcher.registered_project_count().await, 1);
        assert_eq!(watcher.watched_paths().await.len(), 1);
    }

    #[tokio::test]
    async fn test_stop_clears_all_state() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().canonicalize().unwrap();

        let mut watcher = make_test_watcher(vec![(path, Uuid::new_v4(), "test")]).await;

        assert_eq!(watcher.watched_paths().await.len(), 1);
        assert_eq!(watcher.registered_project_count().await, 1);

        // Call the real stop method
        watcher.stop().await;

        assert_eq!(watcher.watched_paths().await.len(), 0);
        assert_eq!(watcher.registered_project_count().await, 0);
    }

    #[tokio::test]
    async fn test_stop_empty_watcher_is_noop() {
        let mut watcher = make_test_watcher(vec![]).await;

        // Stopping an empty watcher should not panic
        watcher.stop().await;

        assert_eq!(watcher.watched_paths().await.len(), 0);
        assert_eq!(watcher.registered_project_count().await, 0);
    }

    // ── flush : les chemins livrés au graphe sont dans la forme du projet ──

    /// Un projet dont la racine déclarée est un lien, déjà migré (marqué).
    #[cfg(unix)]
    struct LinkedFlush {
        _tmp: tempfile::TempDir,
        orch: Arc<crate::orchestrator::runner::Orchestrator>,
        neo4j: Arc<crate::neo4j::mock::MockGraphStore>,
        search: Arc<crate::meilisearch::mock::MockSearchStore>,
        ctx: ProjectContext,
        project_map: Arc<RwLock<HashMap<PathBuf, ProjectContext>>>,
        real: PathBuf,
        declared: String,
        canonical: String,
    }

    #[cfg(unix)]
    async fn linked_flush() -> LinkedFlush {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real-repo");
        std::fs::create_dir_all(real.join("src")).unwrap();
        let link = tmp.path().join("declared-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let (state, neo4j, search) = crate::test_helpers::mock_app_state_with_stores();
        let orch = Arc::new(
            crate::orchestrator::runner::Orchestrator::new(state)
                .await
                .unwrap(),
        );
        let mut project = crate::test_helpers::test_project_named("flush");
        project.root_path = link.to_string_lossy().to_string();
        let pid = project.id;
        neo4j.projects.write().await.insert(pid, project);
        neo4j.paths_declared.write().await.insert(pid, true);
        let real = real.canonicalize().unwrap();
        LinkedFlush {
            canonical: real.to_string_lossy().to_string(),
            declared: link.to_string_lossy().to_string(),
            ctx: ProjectContext {
                project_id: pid,
                project_slug: "flush".into(),
            },
            project_map: Arc::new(RwLock::new(HashMap::new())),
            real,
            orch,
            neo4j,
            search,
            _tmp: tmp,
        }
    }

    #[cfg(unix)]
    fn graph_file(path: &str, project: Option<Uuid>) -> crate::neo4j::models::FileNode {
        crate::neo4j::models::FileNode {
            path: path.to_string(),
            language: "rust".into(),
            hash: "h".into(),
            last_parsed: chrono::Utc::now(),
            project_id: project,
        }
    }

    /// Le watcher livre le chemin RÉEL d'un fichier supprimé ; le graphe le
    /// tient sous la forme déclarée du projet. La suppression doit le trouver —
    /// et un fichier sans projet se supprime sous la forme canonique.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_flushed_deletion_is_looked_up_in_the_stored_form() {
        let t = linked_flush().await;
        let declared_file = format!("{}/src/gone.rs", t.declared);
        let orphan_file = format!("{}/src/orphan.rs", t.canonical);
        let kept = format!("{}/src/kept.rs", t.declared);
        {
            let mut files = t.neo4j.files.write().await;
            for p in [&declared_file, &kept] {
                files.insert(p.clone(), graph_file(p, Some(t.ctx.project_id)));
            }
            files.insert(orphan_file.clone(), graph_file(&orphan_file, None));
        }

        let mut pending_files = HashMap::new();
        let mut pending_deletions = HashMap::new();
        pending_deletions.insert(
            t.ctx.project_id,
            (t.ctx.clone(), HashSet::from([t.real.join("src/gone.rs")])),
        );
        let mut pending_orphans = HashSet::new();
        let mut pending_orphan_deletions = HashSet::from([t.real.join("src/orphan.rs")]);
        flush_pending_files(
            &mut pending_files,
            &mut pending_deletions,
            &mut pending_orphans,
            &mut pending_orphan_deletions,
            &t.orch,
            &t.project_map,
        )
        .await;

        let files = t.neo4j.files.read().await;
        assert!(
            !files.contains_key(&declared_file),
            "found in the declared form"
        );
        assert!(!files.contains_key(&orphan_file), "orphan: canonical form");
        assert!(files.contains_key(&kept), "an unrelated file is untouched");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_watched_deletion_waits_for_indexing_and_removes_the_published_file() {
        use crate::neo4j::traits::CodeStore;

        let t = linked_flush().await;
        let source = t.real.join("src/racing.rs");
        let stored = format!("{}/src/racing.rs", t.declared);
        std::fs::write(&source, "pub fn racing_symbol() {}\n").unwrap();
        let search = t.search.code_documents.write().await;
        let orch = Arc::clone(&t.orch);
        let pid = t.ctx.project_id;
        let sync_path = source.clone();
        let sync = tokio::spawn(async move {
            orch.sync_file_for_project(&sync_path, Some(pid), Some("flush"))
                .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(15), async {
            loop {
                let symbol_names = t.neo4j.get_file_symbol_names(&stored).await.unwrap();
                if symbol_names
                    .functions
                    .iter()
                    .any(|name| name == "racing_symbol")
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the graph never reached staging");
        assert!(t
            .neo4j
            .get_file(&stored)
            .await
            .unwrap()
            .unwrap()
            .hash
            .is_empty());
        std::fs::remove_file(&source).unwrap();

        let mut pending_files = HashMap::new();
        let mut pending_deletions =
            HashMap::from([(pid, (t.ctx.clone(), HashSet::from([source])))]);
        let mut pending_orphans = HashSet::new();
        let mut pending_orphan_deletions = HashSet::new();
        let mut flush = std::pin::pin!(flush_pending_files(
            &mut pending_files,
            &mut pending_deletions,
            &mut pending_orphans,
            &mut pending_orphan_deletions,
            &t.orch,
            &t.project_map,
        ));
        assert!(futures::poll!(flush.as_mut()).is_pending());
        assert!(t.neo4j.get_file(&stored).await.unwrap().is_some());

        drop(search);
        assert!(sync.await.unwrap().unwrap());
        flush.await;
        assert!(t.neo4j.get_file(&stored).await.unwrap().is_none());
        assert!(t
            .neo4j
            .get_file_symbol_names(&stored)
            .await
            .unwrap()
            .functions
            .is_empty());
        assert!(t.search.code_documents.read().await.is_empty());
    }

    /// Sans lecture possible de la politique de chemins, une suppression est
    /// SAUTÉE (jamais cherchée dans la mauvaise forme et comptée en succès), et
    /// l'invalidation d'une modification aussi.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_flush_without_a_path_policy_skips_instead_of_guessing() {
        let t = linked_flush().await;
        let declared_file = format!("{}/src/gone.rs", t.declared);
        t.neo4j.files.write().await.insert(
            declared_file.clone(),
            graph_file(&declared_file, Some(t.ctx.project_id)),
        );
        std::fs::write(t.real.join("src/changed.rs"), "fn c() {}").unwrap();
        t.neo4j.fail_reads.lock().unwrap().insert("path_policy");

        let mut pending_files = HashMap::new();
        pending_files.insert(
            t.ctx.project_id,
            (
                t.ctx.clone(),
                HashSet::from([t.real.join("src/changed.rs")]),
            ),
        );
        let mut pending_deletions = HashMap::new();
        pending_deletions.insert(
            t.ctx.project_id,
            (t.ctx.clone(), HashSet::from([t.real.join("src/gone.rs")])),
        );
        let mut pending_orphans = HashSet::new();
        let mut pending_orphan_deletions = HashSet::new();
        flush_pending_files(
            &mut pending_files,
            &mut pending_deletions,
            &mut pending_orphans,
            &mut pending_orphan_deletions,
            &t.orch,
            &t.project_map,
        )
        .await;

        let files = t.neo4j.files.read().await;
        assert!(
            files.contains_key(&declared_file),
            "the deletion was skipped, not applied in a guessed form"
        );
        assert_eq!(
            files.len(),
            1,
            "the changed file was not synced either: {:?}",
            files.keys()
        );
    }
}
