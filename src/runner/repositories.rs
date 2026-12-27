//! Local execution of one dependency graph across several repositories.
//!
//! Linking a project to a plan grants no execution rights. Operators opt in with
//! PO_RUNNER_REPOSITORIES, a JSON object mapping signed-in user UUIDs to maps
//! of project UUIDs to canonical main checkout paths. The graph cannot add a
//! grant. Re-read the grants on recovery and before opening each task.
//!
//! For example, set this environment variable on the PO server before startup.
//! The outer key is a user UUID, each inner key a project UUID.
//!
//! ```text
//! PO_RUNNER_REPOSITORIES={"40000000-0000-4000-8000-000000000001":{"40000000-0000-4000-8000-000000000002":"/srv/this","40000000-0000-4000-8000-000000000003":"/srv/obrain"}}
//! ```
//!
//! Start the run as that person with the current primary slug and root. An
//! unassigned task inherits the primary. Work starts at the frozen origin/HEAD
//! (or HEAD if unavailable), not at uncommitted changes. A restart reloads the
//! owner, grants and routes and refuses dirty or mismatched linked checkouts.
//! Single-project runs require no extra configuration.
//!
//! The run keeps one private branch and linked checkout per target for review.
//! No checkout, collection of sibling worktrees, push or PR on the main trees.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use uuid::Uuid;

use super::ephemeral_worktree::{self, PlannedWorktree};
use super::git::{self, WorktreeCollector};
use crate::auth::jwt::Claims;
use crate::neo4j::models::ProjectNode;
use crate::neo4j::plan::Wave;
use crate::neo4j::traits::*;

type Grants = BTreeMap<Uuid, PathBuf>;

fn grants(owner: Uuid) -> Result<Grants> {
    let json = std::env::var("PO_RUNNER_REPOSITORIES")
        .context("multi-project execution needs PO_RUNNER_REPOSITORIES")?;
    serde_json::from_str::<BTreeMap<Uuid, Grants>>(&json)?
        .remove(&owner)
        .context("no multi-project execution grants for this user")
}

fn subject(claims: Option<&Claims>) -> Result<Uuid> {
    let person = claims
        .filter(|c| c.may_keep_lasting_approvals() && !c.only_reads())
        .context("multi-project execution requires a signed-in person")?;
    Ok(Uuid::parse_str(&person.sub)?)
}

fn approved(project: &ProjectNode, grants: &Grants) -> Result<PathBuf> {
    let grant = grants.get(&project.id).context("project not authorized")?;
    ensure!(
        grant.is_absolute()
            && grant == Path::new(&project.root_path)
            && grant.canonicalize()? == *grant
            && grant.is_dir(),
        "project root does not match the authorized main checkout"
    );
    Ok(grant.clone())
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct RepositoryRun {
    owner: Uuid,
    primary: Uuid,
    tasks: BTreeMap<Uuid, Uuid>,
    projects: BTreeMap<Uuid, Checkout>,
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub(super) struct Checkout {
    pub slug: String,
    tree: PlannedWorktree,
}

impl Checkout {
    pub fn cwd(&self) -> Result<&str> {
        self.tree.path.to_str().context("non-UTF-8 worktree path")
    }

    async fn check(&self, run: Uuid, project: Uuid, root: &Path) -> Result<()> {
        let tree = &self.tree;
        ensure!(
            tree.branch == format!("runner/{run}-{project}")
                && tree.path.canonicalize()? == tree.path
                && tree.path.parent() == Some(root.canonicalize()?.as_path())
                && git::current_branch(self.cwd()?).await? == tree.branch,
            "unexpected runner worktree or branch"
        );
        let repo = tree.repository.to_str().context("non-UTF-8 repository")?;
        let listed = WorktreeCollector::list_worktrees(repo).await?;
        ensure!(
            listed.first().is_some_and(|wt| wt.path == tree.repository)
                && listed
                    .iter()
                    .any(|wt| wt.path == tree.path
                        && wt.branch.as_deref() == Some(tree.branch.as_str())),
            "worktree no longer belongs to the expected repository"
        );
        ensure!(
            matches!(tree.base_sha.len(), 40 | 64)
                && tree.base_sha.bytes().all(|b| b.is_ascii_hexdigit())
                && Command::new("git")
                    .current_dir(&tree.path)
                    .args(["merge-base", "--is-ancestor", &tree.base_sha, "HEAD"])
                    .output()
                    .await?
                    .status
                    .success(),
            "run branch no longer descends from its frozen base"
        );
        Ok(())
    }

    /// Keep graph paths on the main tree and provider paths relative to its
    /// linked checkout. Never strip another project's prefix or follow a link
    /// outside either tree, including through the parent of a new file.
    pub fn files(&self, names: &[String]) -> Result<(Vec<String>, Vec<String>)> {
        let mut local = Vec::new();
        let mut graph = Vec::new();
        for name in names {
            let path = Path::new(name);
            let relative = if path.is_absolute() {
                path.strip_prefix(&self.tree.repository)?
            } else {
                path
            };
            ensure!(
                relative
                    .components()
                    .all(|part| matches!(part, Component::Normal(_) | Component::CurDir)),
                "affected file escapes its target repository"
            );
            for root in [&self.tree.repository, &self.tree.path] {
                let mut cursor = root.clone();
                for part in relative.components() {
                    cursor.push(part);
                    match cursor.symlink_metadata() {
                        Ok(_) => ensure!(
                            cursor.canonicalize()?.starts_with(root),
                            "file outside target"
                        ),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            local.push(relative.to_string_lossy().into_owned());
            graph.push(
                self.tree
                    .repository
                    .join(relative)
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        Ok((local, graph))
    }
}

impl RepositoryRun {
    pub(super) async fn prepare(
        graph: &dyn GraphStore,
        claims: Option<&Claims>,
        run: Uuid,
        plan: Uuid,
        primary: Option<Uuid>,
        waves: &[Wave],
    ) -> Result<Option<Self>> {
        let members = graph.list_plan_project_slugs(plan).await?;
        if members.len() <= 1 {
            return Ok(None);
        }
        let owner = subject(claims)?;
        let grants = grants(owner)?;
        let primary = primary.context("multi-project plan needs a primary project")?;
        let mut tasks = BTreeMap::new();
        let mut projects = BTreeMap::new();
        let mut targets = vec![primary];
        for task in waves.iter().flat_map(|w| &w.tasks) {
            let id = graph
                .get_task_execution_project(task.id)
                .await?
                .unwrap_or(primary);
            ensure!(tasks.insert(task.id, id).is_none(), "duplicate wave task");
            if !targets.contains(&id) {
                targets.push(id);
            }
        }
        for id in targets {
            let p = graph
                .get_project(id)
                .await?
                .context("missing target project")?;
            ensure!(members.contains(&p.slug), "target is outside the plan");
            let root = approved(&p, &grants)?;
            let mut tree =
                ephemeral_worktree::plan(&p.root_path, id, &ephemeral_worktree::root()).await?;
            ensure!(tree.repository == root, "expected the main repository");
            tree.branch = format!("runner/{run}-{id}");
            projects.insert(id, Checkout { slug: p.slug, tree });
        }
        let routes = Self {
            owner,
            primary,
            tasks,
            projects,
        };
        routes.check_roots()?;
        Ok(Some(routes))
    }

    fn check_roots(&self) -> Result<()> {
        for (id, repo) in &self.projects {
            for (other, candidate) in &self.projects {
                ensure!(
                    id == other || !repo.tree.repository.starts_with(&candidate.tree.repository),
                    "overlapping project roots"
                );
            }
        }
        Ok(())
    }

    pub(super) fn label(&self, task: Uuid, title: &str) -> Result<String> {
        let slug = &self.checkout(self.project(task)?)?.slug;
        Ok(format!("[{slug}] {title}"))
    }

    pub(super) async fn resume_owner(&self, graph: &dyn GraphStore) -> Result<Claims> {
        let user = graph
            .get_user_by_id(self.owner)
            .await?
            .context("run owner is gone")?;
        let claims = Claims::person(&user.id.to_string(), &user.email, &user.name);
        ensure!(subject(Some(&claims))? == self.owner, "run owner changed");
        grants(self.owner)?;
        Ok(claims)
    }

    pub(super) fn project(&self, task: Uuid) -> Result<Uuid> {
        self.tasks
            .get(&task)
            .copied()
            .context("task not in frozen run")
    }

    pub(super) fn checkout(&self, project: Uuid) -> Result<&Checkout> {
        self.projects.get(&project).context("missing run checkout")
    }

    async fn validate(
        &self,
        graph: &dyn GraphStore,
        plan: Uuid,
        task: Uuid,
        grants: &Grants,
    ) -> Result<()> {
        let id = self.project(task)?;
        let repo = self.checkout(id)?;
        let project = graph
            .get_project_for_task(task)
            .await?
            .context("task target missing")?;
        ensure!(
            graph.get_plan_id_for_task(task).await? == Some(plan)
                && graph
                    .get_task_execution_project(task)
                    .await?
                    .unwrap_or(self.primary)
                    == id
                && project.id == id
                && repo.slug == project.slug
                && approved(&project, grants)? == repo.tree.repository,
            "task execution project changed"
        );
        Ok(())
    }

    pub(super) async fn check_task(
        &self,
        graph: &dyn GraphStore,
        run: Uuid,
        plan: Uuid,
        task: Uuid,
        claims: Option<&Claims>,
    ) -> Result<()> {
        ensure!(subject(claims)? == self.owner, "run owner changed");
        self.validate(graph, plan, task, &grants(self.owner)?)
            .await?;
        let id = self.project(task)?;
        let repo = self.checkout(id)?;
        ensure!(
            graph
                .list_plan_project_slugs(plan)
                .await?
                .contains(&repo.slug)
                && graph.get_plan(plan).await?.and_then(|p| p.project_id) == Some(self.primary),
            "project membership changed"
        );
        ensure!(
            graph.get_task_blockers(task).await?.is_empty(),
            "task dependencies unfinished"
        );
        repo.check(run, id, &ephemeral_worktree::root()).await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn open(
        &self,
        graph: &dyn GraphStore,
        run: Uuid,
        plan: Uuid,
        waves: &[Wave],
        cwd: &str,
        slug: Option<&str>,
        recovering: bool,
    ) -> Result<()> {
        self.check_roots()?;
        let anchor = self.checkout(self.primary)?;
        ensure!(
            Path::new(cwd).canonicalize()? == anchor.tree.repository
                && slug.is_none_or(|s| s == anchor.slug)
                && graph.get_plan(plan).await?.and_then(|p| p.project_id) == Some(self.primary),
            "plan primary project changed"
        );
        let grants = grants(self.owner)?;
        let members = graph.list_plan_project_slugs(plan).await?;
        for (id, repo) in &self.projects {
            let p = graph.get_project(*id).await?.context("project missing")?;
            ensure!(
                members.contains(&repo.slug)
                    && p.slug == repo.slug
                    && approved(&p, &grants)? == repo.tree.repository,
                "unexpected project identity or root"
            );
        }
        let mut remaining = self.tasks.clone();
        for task in waves.iter().flat_map(|w| &w.tasks) {
            ensure!(remaining.remove(&task.id).is_some(), "unrecognized task");
            self.validate(graph, plan, task.id, &grants).await?;
        }
        ensure!(remaining.is_empty(), "task removed from run");
        for (id, repo) in &self.projects {
            if !recovering {
                ephemeral_worktree::create(&repo.tree).await?;
            }
            repo.check(run, *id, &ephemeral_worktree::root()).await?;
            if recovering {
                let status = Command::new("git")
                    .current_dir(repo.cwd()?)
                    .args(["status", "--porcelain", "--untracked-files=all"])
                    .output()
                    .await?;
                ensure!(
                    status.status.success() && status.stdout.is_empty(),
                    "review dirty worktree before resuming"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{RunnerState, TriggerSource};
    use crate::test_helpers::test_project_named;

    async fn git_at(path: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(path)
            .args([
                "-c",
                "user.email=runner@example.invalid",
                "-c",
                "user.name=Runner",
            ])
            .args(args)
            .output()
            .await
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn assignment_does_not_grant_access() {
        let temp = tempfile::tempdir().unwrap();
        let mut project = test_project_named("this");
        let root = temp.path().canonicalize().unwrap();
        project.root_path = root.to_str().unwrap().into();
        assert!(subject(None).is_err());
        assert!(subject(Some(&Claims::anonymous())).is_err());
        assert!(subject(Some(&Claims::service_account("runner"))).is_err());
        assert!(approved(&project, &Grants::new()).is_err());
        let access = Grants::from([(project.id, root.clone())]);
        assert_eq!(approved(&project, &access).unwrap(), root);
        project.root_path.push_str("/changed");
        assert!(approved(&project, &access).is_err());
    }

    #[tokio::test]
    async fn two_repositories_survive_state_roundtrip_without_switching_main_trees() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let private = root.join("private");
        let run = Uuid::new_v4();
        let primary = Uuid::new_v4();
        let secondary = Uuid::new_v4();
        let mut routes = RepositoryRun {
            owner: Uuid::new_v4(),
            primary,
            tasks: BTreeMap::new(),
            projects: BTreeMap::new(),
        };
        for (project, slug) in [(primary, "this"), (secondary, "obrain")] {
            let main = root.join(slug);
            std::fs::create_dir(&main).unwrap();
            git_at(&main, &["init", "-q", "-b", "main"]).await;
            git_at(&main, &["commit", "--allow-empty", "-qm", "base"]).await;
            let mut tree = ephemeral_worktree::plan(main.to_str().unwrap(), project, &private)
                .await
                .unwrap();
            tree.branch = format!("runner/{run}-{project}");
            ephemeral_worktree::create(&tree).await.unwrap();
            std::fs::write(tree.path.join("same.rs"), slug).unwrap();
            git_at(&tree.path, &["add", "same.rs"]).await;
            git_at(&tree.path, &["commit", "-qm", "local"]).await;
            assert!(!main.join("same.rs").exists());
            assert_eq!(
                git::current_branch(main.to_str().unwrap()).await.unwrap(),
                "main"
            );
            routes.tasks.insert(Uuid::new_v4(), project);
            routes.projects.insert(
                project,
                Checkout {
                    slug: slug.into(),
                    tree,
                },
            );
        }
        let mut state = RunnerState::new(run, Uuid::new_v4(), 2, TriggerSource::Manual);
        state.repositories = Some(routes.clone());
        let bytes = serde_json::to_vec(&state).unwrap();
        let restored: RunnerState = serde_json::from_slice(&bytes).unwrap();
        let recovered = restored.repositories.unwrap();
        assert_eq!(recovered, routes);
        for (&task, &project) in &recovered.tasks {
            let repo = recovered
                .checkout(recovered.project(task).unwrap())
                .unwrap();
            repo.check(run, project, &private).await.unwrap();
            assert_eq!(
                std::fs::read_to_string(repo.tree.path.join("same.rs")).unwrap(),
                repo.slug
            );
            assert!(repo.files(&["../same.rs".into()]).is_err());
            assert!(repo
                .files(&[root.join("other").to_string_lossy().into_owned()])
                .is_err());
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&root, repo.tree.path.join("escape")).unwrap();
                assert!(repo.files(&["escape/new.rs".into()]).is_err());
            }
            git_at(&repo.tree.path, &["switch", "-qc", "unexpected"]).await;
            assert!(repo.check(run, project, &private).await.is_err());
        }
        let mut overlap = recovered;
        let first = overlap.checkout(primary).unwrap().clone();
        overlap.projects.insert(secondary, first);
        assert!(overlap.check_roots().is_err());
    }
}
