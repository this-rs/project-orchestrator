//! The code of a project, from the disk to all that is computed from it.
//!
//! Whatever has it read (a person, an agent, the creation of the project, its move to another directory), the same
//! follows. What a save or a commit changes is read by the watcher and by the commits, file by file.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::json;
use tokio::task::JoinHandle;
use uuid::Uuid;

use super::runner::{normalize_path, Orchestrator, SyncResult};
use super::topology_hook::check_topology_post_sync;
use crate::architecture::sync::spawn_derive_architecture;
use crate::chat::provider::settings::project_scope;
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::graph::guard::Cooldown;
use crate::neo4j::file_uid::PathPolicy;
use crate::neo4j::models::ProjectNode;
use crate::skills::activation::reconstruct_knowledge_links;

/// When the knowledge of each project was last linked to its files. It goes over every note of the graph (57 s, measured
/// on Neo4j): what starts by itself waits for ten minutes after the last time, whatever asked for it then.
static LINKED: LazyLock<Cooldown> = LazyLock::new(|| Cooldown::new(Duration::from_secs(10 * 60)));

impl Orchestrator {
    /// Reads the code of a project in `dir`, its own directory or one inside, then starts what follows. It goes on to
    /// its end when nobody waits for it any more: cut in the middle, it would leave half of a graph, and no date.
    pub fn index_project(
        self: &Arc<Self>,
        project: ProjectNode,
        dir: PathBuf,
        force: bool,
    ) -> JoinHandle<Result<SyncResult>> {
        let this = self.clone();
        tokio::spawn(async move {
            let read = this.read_project(&project, &dir, force).await;
            if let Err(error) = &read {
                tracing::warn!(project = project.slug, %error, "the code of a project was not read");
            }
            read
        })
    }

    async fn read_project(
        self: &Arc<Self>,
        project: &ProjectNode,
        dir: &Path,
        force: bool,
    ) -> Result<SyncResult> {
        let begun = Instant::now();
        let (id, slug) = (project.id, project.slug.as_str());
        let read = self
            .sync_directory_for_project_with_options(dir, Some(id), Some(slug), force)
            .await?;
        self.neo4j().update_project_synced(id).await?;
        let says = json!({
            "files_parsed": read.files_synced, "files_skipped": read.files_skipped,
            "files_deleted": read.files_deleted, "errors": read.errors,
            "duration_ms": begun.elapsed().as_millis() as u64, "is_first_sync": project.last_synced.is_none(),
        });
        let synced = CrudEvent::new(EntityType::Project, CrudAction::Synced, id.to_string());
        self.emit(synced.with_payload(says).in_project(Some(id)));

        let this = self.clone();
        tokio::spawn(async move {
            this.analyze_project_safe(id).await;
            this.follow_with_features(id).await;
        });
        spawn_derive_architecture(self.neo4j_arc(), id);
        self.tell_protocols(id, "post_sync");
        let changed = read.files_synced + read.files_deleted > 0;
        let this = self.clone();
        tokio::spawn(async move {
            if changed {
                LINKED.restart(id);
                this.link_knowledge(id).await;
            }
            this.check_topology(id).await;
        });
        Ok(read)
    }

    /// Links the notes and the decisions of a project to the files that they speak of, after a save or a commit: not
    /// when it was just done.
    pub async fn link_knowledge_in_turn(&self, project: Uuid) {
        match LINKED.try_start(project) {
            true => self.link_knowledge(project).await,
            false => {
                tracing::debug!(%project, "the knowledge was linked to the files not long ago")
            }
        }
    }

    async fn link_knowledge(&self, project: Uuid) {
        match reconstruct_knowledge_links(self.neo4j(), project).await {
            Ok(made) if made.notes_linked > 0 || made.affects_created > 0 => tracing::info!(
                %project,
                notes_linked = made.notes_linked,
                affects_created = made.affects_created,
                elapsed_ms = made.elapsed_ms,
                "the knowledge is linked to the files"
            ),
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(%project, %error, "the knowledge could not be linked to the files")
            }
        }
    }

    /// What breaks the rules of the project is written in its notes, once.
    async fn check_topology(&self, project: Uuid) {
        match check_topology_post_sync(self.neo4j_arc(), project).await {
            Ok(found) if found.violations_found > 0 => tracing::info!(
                %project,
                violations = found.violations_found,
                new_notes = found.notes_created,
                "the code breaks rules of its project"
            ),
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(%project, %error, "the rules of a project could not be checked")
            }
        }
    }

    /// What is in the graph for a project, and was found in `dir` or is outside of it: a directory says nothing of the
    /// rest of the project.
    pub(super) async fn still_there(
        &self,
        project: Uuid,
        policy: &PathPolicy,
        dir: &Path,
        found: Vec<String>,
    ) -> Result<Vec<String>> {
        let Some(inside) = policy.relative(&normalize_path(&dir.to_string_lossy())) else {
            return Ok(found);
        };
        let read = format!("{}/{inside}/", policy.stored_root());
        let known = self.neo4j().get_project_file_paths(project).await?;
        let elsewhere = known.into_iter().filter(|path| !path.starts_with(&read));
        Ok(found.into_iter().chain(elsewhere).collect())
    }

    /// The directory of a project changed: the form of its paths, kept for a while, is that of the old one.
    pub async fn forget_paths(&self, project: Uuid) {
        self.path_policies.invalidate(project).await;
    }

    /// Takes a project away with all that it holds, once nothing reads its code any more: from the graph, where its
    /// notes and its decisions are archived, then from the search.
    ///
    /// What it was allowed goes first: where its conversations go, and what may be sent there, is kept under its slug,
    /// and another project made later under the same one would have been allowed it too.
    pub async fn delete_project(&self, project: &ProjectNode) -> Result<()> {
        let _reading = self.code_sync.lock().await;
        let allowed = project_scope(&project.slug);
        for (what, _) in self.neo4j().list_llm_settings(&allowed, "").await? {
            self.neo4j().delete_llm_setting(&allowed, &what).await?;
        }
        self.neo4j()
            .delete_project(project.id, &project.name)
            .await?;
        // Its code is not looked for in the search once the project is gone: what is left there is lost, not wrong.
        if let Err(error) = self.meili().delete_code_for_project(&project.slug).await {
            tracing::warn!(project = project.slug, %error, "the code of a project stays in the search");
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "obrain-backend"))]
mod tests {
    use super::*;
    use crate::meilisearch::mock::MockSearchStore;
    use crate::obrain::ObrainGraphStore;
    use crate::test_helpers::{mock_app_state, test_project_named};

    /// A project whose code was read holds it, and has its date; one of its directories says nothing of the others.
    #[tokio::test]
    async fn the_code_of_a_project_is_read_on_obrain() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("in")).unwrap();
        for (file, says) in [
            ("main.rs", "fn main() {}\n"),
            ("in/a.rs", "fn a() {}\n"),
            ("in/b.rs", "fn b() {}\n"),
        ] {
            std::fs::write(dir.path().join(file), says).unwrap();
        }
        let graph = Arc::new(ObrainGraphStore::open_temporary().unwrap());
        let search = Arc::new(MockSearchStore::new());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        state.meili = search.clone();
        let orchestrator = Arc::new(Orchestrator::new(state).await.unwrap());
        let mut project = test_project_named("read");
        project.root_path = dir.path().to_string_lossy().into_owned();
        graph.create_project(&project).await.unwrap();
        let read = |inside: &str| {
            let reading =
                orchestrator.index_project(project.clone(), dir.path().join(inside), false);
            async { reading.await.unwrap().unwrap() }
        };

        let whole = read("").await;
        assert_eq!((whole.files_synced, whole.errors), (3, 0));
        assert_eq!(graph.count_project_files(project.id).await.unwrap(), 3);
        assert_eq!(search.code_documents.read().await.len(), 3);
        let now = graph.get_project(project.id).await.unwrap().unwrap();
        assert!(now.last_synced.is_some());

        std::fs::remove_file(dir.path().join("in/b.rs")).unwrap();
        let part = read("in").await;
        let counts = (part.files_synced, part.files_skipped, part.files_deleted);
        assert_eq!(counts, (0, 1, 1));
        assert_eq!(graph.count_project_files(project.id).await.unwrap(), 2);
        assert_eq!(search.code_documents.read().await.len(), 2);
    }
}
