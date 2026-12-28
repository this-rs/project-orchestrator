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

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use anyhow::{ensure, Context, Result};
use po_contract::plans::{ExpectedPlan, PlanStatus};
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

/// A caller can narrow a run to the effective routes it reviewed. No paths,
/// grant or execution policy are supplied by this precondition.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpectedMultiProjectScope {
    primary_project_id: Uuid,
    tasks: Vec<ExpectedTarget>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedTarget {
    task_id: Uuid,
    project_id: Uuid,
}

impl ExpectedMultiProjectScope {
    pub(super) fn require(self, prepared: Option<&mut RepositoryRun>) -> Result<()> {
        let routes = prepared.context("expected a multi-project run")?;
        let tasks = self.tasks.into_iter().map(|t| (t.task_id, t.project_id));
        routes.check_scope(Some(self.primary_project_id), tasks)?;
        // The persisted manifest already contains exactly the confirmed map.
        routes.scope_confirmed = true;
        Ok(())
    }
}

/// A start from the review form must carry both limits explicitly. Keep the
/// submitted values separate from the server defaults until admission.
pub(crate) struct PlanApproval {
    pub expected: ExpectedPlan,
    pub max_cost_usd: Option<f64>,
    pub max_tokens: Option<u64>,
}

impl PlanApproval {
    /// Compare the actual waves and prepared checkouts under RUNNER_START_LOCK,
    /// before the runner persists the run or starts any work.
    pub(super) async fn require(
        self,
        graph: &dyn GraphStore,
        state: &mut super::RunnerState,
        waves: &[Wave],
        cwd: &str,
        slug: Option<&str>,
    ) -> Result<()> {
        let limits = state.limits.context("missing run limits")?;
        ensure!(
            self.max_cost_usd
                .is_some_and(|usd| usd.is_finite() && usd > 0.0)
                && self.max_cost_usd == Some(limits.budget.max_cost_usd)
                && self.max_tokens.is_some_and(|tokens| tokens > 0)
                && self.max_tokens == limits.session_max_tokens,
            "reviewed start requires positive USD and per-session token limits"
        );
        let expected = self.expected;
        let primary = expected.primary_project_id;
        let plan = graph
            .get_plan(state.plan_id)
            .await?
            .context("missing plan")?;
        ensure!(plan.status == PlanStatus::Approved, "plan is not approved");
        ensure!(
            plan.project_id == Some(primary) && state.project_id == Some(primary),
            "primary project changed"
        );
        let slug = slug
            .filter(|s| !s.trim().is_empty())
            .context("missing primary slug")?;
        let project = graph
            .get_project_by_slug(slug)
            .await?
            .context("missing primary project")?;
        ensure!(
            project.id == primary
                && project.slug == slug
                && project.root_path == cwd
                && Path::new(cwd).is_absolute()
                && Path::new(cwd).is_dir(),
            "primary project slug or root changed"
        );
        let members = graph.list_plan_project_slugs(state.plan_id).await?;
        ensure!(
            members.contains(&project.slug)
                && (members.len() > 1) == expected.multi_project
                && state.repositories.is_some() == expected.multi_project,
            "plan project mode changed"
        );

        let mut remaining = BTreeMap::new();
        for task in &expected.tasks {
            ensure!(
                remaining.insert(task.task_id, task).is_none(),
                "duplicate reviewed task"
            );
        }
        ensure!(
            !remaining.is_empty() && remaining.len() == state.total_tasks,
            "task set changed"
        );
        for task in waves.iter().flat_map(|w| &w.tasks) {
            let reviewed = remaining
                .remove(&task.id)
                .context("unexpected or duplicate wave task")?;
            ensure!(task.status == reviewed.status, "task status changed");
            let deps: BTreeSet<_> = task.depends_on.iter().copied().collect();
            ensure!(
                deps.len() == task.depends_on.len()
                    && deps.len() == reviewed.depends_on.len()
                    && deps == reviewed.depends_on.iter().copied().collect(),
                "task dependencies changed or duplicated"
            );
            // An invalid explicit assignment is an error. Only the store
            // resolves inheritance and validates the effective target.
            let target = graph
                .get_project_for_task(task.id)
                .await?
                .context("missing task target")?;
            ensure!(
                target.id == reviewed.project_id
                    && (expected.multi_project || target.id == primary),
                "task project changed"
            );
        }
        ensure!(remaining.is_empty(), "task removed from waves");
        if let Some(routes) = state.repositories.as_mut() {
            routes.check_scope(
                Some(primary),
                expected.tasks.iter().map(|t| (t.task_id, t.project_id)),
            )?;
            routes.scope_confirmed = true;
        }
        Ok(())
    }
}

fn unconfirmed(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct RepositoryRun {
    owner: Uuid,
    primary: Uuid,
    tasks: BTreeMap<Uuid, Uuid>,
    projects: BTreeMap<Uuid, Checkout>,
    #[serde(default, skip_serializing_if = "unconfirmed")]
    scope_confirmed: bool,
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
    fn check_scope(
        &self,
        primary: Option<Uuid>,
        tasks: impl IntoIterator<Item = (Uuid, Uuid)>,
    ) -> Result<()> {
        ensure!(primary == Some(self.primary), "primary project changed");
        let mut remaining = self.tasks.clone();
        let mut used = BTreeSet::from([self.primary]);
        for (task, project) in tasks {
            ensure!(
                remaining.remove(&task) == Some(project),
                "unexpected, duplicate or reassigned task {task}"
            );
            used.insert(project);
        }
        ensure!(remaining.is_empty(), "task set changed");
        ensure!(
            used.len() > 1 && used.iter().eq(self.projects.keys()),
            "expected the same multiple repository targets"
        );
        Ok(())
    }

    pub(super) async fn check_resumed_scope(
        &self,
        graph: &dyn GraphStore,
        primary: Option<Uuid>,
        waves: &[Wave],
    ) -> Result<()> {
        if !self.scope_confirmed {
            return Ok(());
        }
        let mut tasks = Vec::new();
        for task in waves.iter().flat_map(|w| &w.tasks) {
            let project = graph
                .get_project_for_task(task.id)
                .await?
                .context("missing task execution project")?;
            tasks.push((task.id, project.id));
        }
        self.check_scope(primary, tasks)
    }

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
            scope_confirmed: false,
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

#[cfg(all(
    test,
    feature = "obrain-backend",
    any(target_os = "linux", target_os = "macos")
))]
mod obrain_restart;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{RunnerState, TriggerSource};
    use crate::test_helpers::test_project_named;

    // Pure manifest fixtures: no repository, provider or working directory.
    fn planned(assignments: &[(u128, u128)]) -> RepositoryRun {
        let primary = Uuid::from_u128(1);
        let tasks: BTreeMap<_, _> = assignments
            .iter()
            .map(|&(task, project)| (Uuid::from_u128(task), Uuid::from_u128(project)))
            .collect();
        let projects = tasks
            .values()
            .copied()
            .chain([primary])
            .map(|id| {
                let tree = PlannedWorktree {
                    repository: PathBuf::from(id.to_string()),
                    base_ref: "HEAD".into(),
                    base_sha: "a".repeat(40),
                    branch: id.to_string(),
                    path: PathBuf::from(id.to_string()),
                };
                (
                    id,
                    Checkout {
                        slug: id.to_string(),
                        tree,
                    },
                )
            })
            .collect();
        RepositoryRun {
            owner: Uuid::from_u128(7),
            primary,
            tasks,
            projects,
            scope_confirmed: false,
        }
    }

    fn expected(assignments: &[(u128, u128)]) -> ExpectedMultiProjectScope {
        ExpectedMultiProjectScope {
            primary_project_id: Uuid::from_u128(1),
            tasks: assignments
                .iter()
                .map(|&(task, project)| ExpectedTarget {
                    task_id: Uuid::from_u128(task),
                    project_id: Uuid::from_u128(project),
                })
                .collect(),
        }
    }

    #[test]
    fn confirmed_scope_rejects_mono_fallback_and_changes_in_both_directions() {
        let tasks = [(10, 1), (20, 2)];
        assert!(expected(&tasks).require(None).is_err());
        let mut single = planned(&[(10, 1), (20, 1)]);
        assert!(expected(&[(10, 1), (20, 1)])
            .require(Some(&mut single))
            .is_err());

        let mut routes = planned(&tasks);
        for changed in [
            vec![(10, 2), (20, 1)],
            vec![(10, 1)],
            vec![(10, 1), (20, 2), (30, 2)],
            vec![(10, 1), (20, 2), (20, 2)],
            vec![],
        ] {
            assert!(expected(&changed).require(Some(&mut routes)).is_err());
        }
        let mut wrong_primary = expected(&tasks);
        wrong_primary.primary_project_id = Uuid::from_u128(2);
        assert!(wrong_primary.require(Some(&mut routes)).is_err());
        assert!(!routes.scope_confirmed);
    }

    #[test]
    fn confirmed_scope_is_order_independent_and_survives_the_run_round_trip() {
        let mut routes = planned(&[(10, 1), (20, 2)]);
        let legacy = serde_json::to_value(&routes).unwrap();
        assert!(legacy.get("scope_confirmed").is_none());
        assert_eq!(
            serde_json::from_value::<RepositoryRun>(legacy).unwrap(),
            routes
        );
        expected(&[(20, 2), (10, 1)])
            .require(Some(&mut routes))
            .unwrap();
        let mut state = RunnerState::new(
            Uuid::from_u128(8),
            Uuid::from_u128(9),
            2,
            TriggerSource::Manual,
        );
        state.repositories = Some(routes);
        let bytes = serde_json::to_vec(&state).unwrap();
        let restored = serde_json::from_slice::<RunnerState>(&bytes)
            .unwrap()
            .repositories
            .unwrap();
        assert!(restored.scope_confirmed);
        let primary = Some(restored.primary);
        let routes = restored.tasks.iter().rev().map(|(&task, &to)| (task, to));
        assert!(restored.check_scope(primary, routes.clone()).is_ok());
        assert!(restored.check_scope(None, routes).is_err());
        assert!(restored.check_scope(primary, []).is_err());
        let moved = restored.tasks.keys().map(|&task| (task, restored.primary));
        assert!(restored.check_scope(primary, moved).is_err());
    }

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
            scope_confirmed: false,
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
