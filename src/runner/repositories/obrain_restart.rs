//! Run the repository boundary of PlanRunner against real Obrain and Git.
//! No provider, network operation or alternate copy of the runner manifest.

use super::{ephemeral_worktree, Claims, RepositoryRun};
use crate::modules::plan_runs::scope_tests::restart_request;
use crate::neo4j::models::{PlanStatus, TaskStatus};
use crate::neo4j::traits::*;
use crate::obrain::{Creation, ObrainGraphStore};
use crate::runner::eligibility::resume_breakdown;
use crate::runner::state::{AttemptCost, BudgetBreach, RunBudget};
use crate::runner::{PlanRunStatus, RunnerState, TriggerSource};
use crate::test_helpers::{test_plan, test_project_named, test_task_titled, test_user};
use anyhow::{Context, Result};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::{env, fs, process};
use uuid::Uuid;

const NAMES: [&str; 4] = ["this", "this-harness", "obrain", "llama-obrain"];
const OWNER: Uuid = Uuid::from_u128(101);
const PLAN: Uuid = Uuid::from_u128(102);
const RUN: Uuid = Uuid::from_u128(103);

fn project(i: usize) -> Uuid {
    Uuid::from_u128(200 + i as u128)
}

fn task(i: usize) -> Uuid {
    Uuid::from_u128(300 + i as u128)
}

fn git(path: &Path, args: &[&str]) -> Result<String> {
    let output = process::Command::new("git")
        .current_dir(path)
        .args([
            "-c",
            "user.name=Test",
            "-c",
            "user.email=runner@example.invalid",
        ])
        .args(args)
        .output()?;
    assert!(
        output.status.success(),
        "{args:?} in {path:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

// W076: after the initial phase both caps and spend come from Obrain.
fn check_spend(state: &RunnerState, done: usize) {
    let limits = state.limits.as_ref().expect("lost run limits");
    assert_eq!(limits.session_max_tokens, Some(44));
    let budget = limits.budget;
    assert_eq!(state.current_wave, done);
    assert_eq!(state.progress_pct(), 25.0 * done as f64);
    assert_eq!(state.tokens_used, 11 * done as u64);
    assert_eq!(state.cost_usd, 0.25 * done as f64);
    assert_eq!(budget.max_cost_usd, 1.0);
    assert_eq!(budget.max_tokens, Some(48));
    assert_eq!(state.budget_breach(&budget), None);
    // At and after recovery, prove each limit uses the whole run, even
    // where no individual repository would have crossed that limit.
    if done >= 2 {
        let usd = RunBudget {
            max_cost_usd: 0.375,
            ..budget
        };
        assert_eq!(
            state.budget_breach(&usd),
            Some(BudgetBreach::Usd {
                cumulated_usd: state.cost_usd,
                limit_usd: 0.375,
            })
        );
        let tokens = RunBudget {
            max_tokens: Some(12),
            ..budget
        };
        assert_eq!(
            state.budget_breach(&tokens),
            Some(BudgetBreach::Tokens {
                cumulated_tokens: state.tokens_used,
                limit_tokens: 12,
            })
        );
    }
}

// Include dangling commits: a main tree with clean status and a correct
// HEAD would otherwise conceal a commit copied into another object store.
fn check_commits(root: &Path, routes: &RepositoryRun, done: usize) -> Result<()> {
    let mut seen = BTreeSet::new();
    for (i, &name) in NAMES.iter().enumerate() {
        let tree = &routes.checkout(project(i))?.tree;
        assert_eq!(tree.repository, root.join(name));
        let receipt = root.join(format!("{name}.commit"));
        assert_eq!(receipt.exists(), i < done);
        let mut expected = BTreeSet::from([tree.base_sha.clone()]);
        if i < done {
            let commit = fs::read_to_string(receipt)?;
            assert_eq!(git(&tree.path, &["rev-parse", "HEAD"])?, commit);
            assert!(seen.insert(commit.clone()), "duplicate task commit");
            assert!(expected.insert(commit));
        }
        let objects = git(
            &tree.repository,
            &[
                "cat-file",
                "--batch-all-objects",
                "--batch-check=%(objecttype) %(objectname)",
            ],
        )?;
        let commits = objects
            .lines()
            .filter_map(|s| s.strip_prefix("commit "))
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        assert_eq!(commits, expected, "wrong commit inventory in {name}");
    }
    assert_eq!(seen.len(), done);
    Ok(())
}

async fn seed(store: &ObrainGraphStore, root: &Path) -> Result<RunnerState> {
    let targets: Vec<_> = (0..NAMES.len())
        .map(|i| json!({"task_id": task(i), "project_id": project(i)}))
        .collect();
    // Review in reverse order. Admission depends on the graph, never row order.
    let reviewed: Vec<_> = (0..NAMES.len()).rev().map(|i| {
        let deps: Vec<_> = i.checked_sub(1).map(task).into_iter().collect();
        json!({"task_id":task(i), "project_id":project(i), "status":"pending", "depends_on":deps})
    }).collect();
    let (scope, approval, limits) = restart_request(json!({
        "cwd": root.join(NAMES[0]), "project_slug": NAMES[0], "triggered_by": "manual",
        "max_cost_usd": 1.0, "max_tokens": 44,
        "expected_multi_project_scope": {"primary_project_id": project(0), "tasks": targets},
        "expected_plan": {"primary_project_id":project(0), "multi_project":true, "tasks":reviewed}
    }));
    let mut user = test_user();
    user.id = OWNER;
    let user = store.upsert_user(&user).await?;
    assert_eq!(user.id, OWNER);
    let claims = Claims::person(&user.id.to_string(), &user.email, &user.name);
    let mut plan = test_plan();
    plan.id = PLAN;
    plan.status = PlanStatus::Approved;
    store.create_plan(&plan).await?;
    // The last link sets the primary. Keep all four memberships.
    for (i, &name) in NAMES.iter().enumerate().rev() {
        let path = root.join(name);
        fs::create_dir(&path)?;
        git(&path, &["init", "-q", "-b", "main"])?;
        git(&path, &["commit", "--allow-empty", "-qm", name])?;
        let mut repo = test_project_named(name);
        repo.id = project(i);
        repo.root_path = path.to_str().context("checkout path")?.to_owned();
        store.create_project(&repo).await?;
        store.link_plan_to_project(PLAN, repo.id).await?;
    }
    for (i, &name) in NAMES.iter().enumerate() {
        let mut node = test_task_titled(name);
        node.id = task(i);
        store.create_task(PLAN, &node).await?;
        if i != 0 {
            store.add_task_dependency(node.id, task(i - 1)).await?;
            store
                .set_task_execution_project(node.id, Some(project(i)))
                .await?;
        }
    }
    let primary = store.get_plan(PLAN).await?.context("plan")?.project_id;
    assert_eq!(primary, Some(project(0)));
    let waves = store.compute_waves(PLAN).await?;
    let mut state = RunnerState::new(RUN, PLAN, NAMES.len(), TriggerSource::Manual);
    state.project_id = primary;
    state.limits = Some(limits);
    let path = root.join(NAMES[0]);
    state.cwd = Some(path.to_str().context("primary")?.to_owned());
    state.repositories = RepositoryRun::prepare(
        store,
        // Use the owner from the newly persisted user.
        Some(&claims),
        RUN,
        PLAN,
        primary,
        &waves.waves,
    )
    .await?;
    let cwd = path.to_str().context("primary")?;
    for dependencies in [vec![], vec![task(0)], vec![task(2), task(2)]] {
        let mut stale = super::PlanApproval {
            expected: approval.expected.clone(),
            max_cost_usd: approval.max_cost_usd,
            max_tokens: approval.max_tokens,
        };
        stale.expected.tasks[0].depends_on = dependencies;
        let error = stale
            .require(store, &mut state, &waves.waves, cwd, Some(NAMES[0]))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("dependencies"), "{error}");
        assert!(!state.repositories.as_ref().unwrap().scope_confirmed);
        assert!(store.get_plan_run(RUN).await?.is_none());
    }
    approval
        .require(store, &mut state, &waves.waves, cwd, Some(NAMES[0]))
        .await?;
    assert!(state.repositories.as_ref().unwrap().scope_confirmed);
    scope.require(state.repositories.as_mut())?;
    store.create_plan_run(&state).await?;
    Ok(state)
}

async fn exercise(store: &ObrainGraphStore, root: &Path, phase: &str) -> Result<()> {
    let starting = phase == "start";
    let finished = phase == "verify";
    let mut state = if starting {
        seed(store, root).await?
    } else {
        store.get_plan_run(RUN).await?.context("lost run")?
    };
    let routes = state.repositories.clone().context("lost manifest")?;
    let active = store.list_active_plan_runs().await?;
    assert_eq!(state.run_id, RUN);
    assert_eq!(state.plan_id, PLAN);
    assert_eq!(state.project_id, Some(project(0)));
    assert_eq!(state.total_tasks, NAMES.len());
    assert!(routes.scope_confirmed);
    assert_eq!(routes.owner, OWNER);
    assert_eq!(routes.primary, project(0));
    assert_eq!(routes.tasks.len(), NAMES.len());
    assert_eq!(routes.projects.len(), NAMES.len());
    let plans = store.list_plan_runs(PLAN, 2).await?;
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].repositories.as_ref(), Some(&routes));
    if finished {
        assert_eq!(state.status, PlanRunStatus::Completed);
        assert!(state.completed_at.is_some());
        assert!(active.is_empty());
    } else {
        assert_eq!(state.status, PlanRunStatus::Running);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].repositories.as_ref(), Some(&routes));
        assert_eq!(active[0].completed_tasks, state.completed_tasks);
    }
    let done = match phase {
        "start" => 0,
        "revoked" | "resume" => 2,
        "verify" => 4,
        _ => unreachable!(),
    };
    let expected: Vec<_> = (0..done).map(task).collect();
    assert_eq!(state.completed_tasks, expected);
    check_spend(&state, done);
    let cwd = state.cwd.as_deref().context("lost primary checkout")?;
    assert_eq!(Path::new(cwd), root.join(NAMES[0]));
    let claims = routes.resume_owner(store).await?;
    let waves = store.compute_waves(PLAN).await?;
    assert_eq!(waves.waves.len(), NAMES.len());
    assert_eq!(waves.summary.dependency_edges, NAMES.len() - 1);
    for (i, wave) in waves.waves.iter().enumerate() {
        assert_eq!(wave.wave_number, i + 1);
        assert_eq!(wave.tasks.len(), 1);
        let item = &wave.tasks[0];
        assert_eq!(item.id, task(i));
        let previous: Vec<_> = i.checked_sub(1).map(task).into_iter().collect();
        assert_eq!(item.depends_on, previous);
        assert_eq!(
            item.status,
            if i < done {
                TaskStatus::Completed
            } else {
                TaskStatus::Pending
            }
        );
    }
    let preview = resume_breakdown(waves.waves.iter().flat_map(|w| &w.tasks));
    assert_eq!(preview.done as usize, done);
    assert_eq!(preview.todo as usize, NAMES.len() - done);
    routes
        .check_resumed_scope(store, state.project_id, &waves.waves)
        .await?;
    let open = |recovering| {
        routes.open(
            store,
            RUN,
            PLAN,
            &waves.waves,
            // Supply only persisted paths, never the process directory.
            cwd,
            Some(NAMES[0]),
            recovering,
        )
    };
    if phase == "revoked" {
        let why = open(true).await.unwrap_err();
        assert!(why.to_string().contains("project not authorized"), "{why}");
        return Ok(());
    }
    if phase == "resume" {
        // An edit between processes must never silently change the target.
        store.set_task_execution_project(task(2), None).await?;
        assert_eq!(
            store.get_project_for_task(task(2)).await?.unwrap().id,
            project(0)
        );
        let stale = routes
            .check_resumed_scope(store, state.project_id, &waves.waves)
            .await;
        assert!(stale.is_err());
        let why = open(true).await.unwrap_err();
        let reason = why.to_string();
        assert!(reason.contains("task execution project changed"), "{why}");
        store
            .set_task_execution_project(task(2), Some(project(2)))
            .await?;
    }
    routes
        .check_resumed_scope(store, state.project_id, &waves.waves)
        .await?;
    open(!starting).await?;
    check_commits(root, &routes, done)?;
    let until = if starting { 2 } else { 4 };
    for (i, &name) in NAMES.iter().enumerate() {
        assert_eq!(routes.project(task(i))?, project(i));
        assert_eq!(
            store.get_task_execution_project(task(i)).await?,
            (i != 0).then(|| project(i))
        );
        let allowed = routes
            .check_task(store, RUN, PLAN, task(i), Some(&claims))
            .await;
        if i > until {
            let why = allowed.unwrap_err();
            assert!(
                why.to_string().contains("task dependencies unfinished"),
                "{why}"
            );
        } else {
            allowed?;
        }
        let repo = routes.checkout(project(i))?;
        let tree = &repo.tree;
        assert_eq!(repo.slug, name);
        assert_eq!(tree.repository, root.join(name));
        let marker = tree.path.join("target.txt");
        assert_eq!(marker.exists(), i < done);
        if i >= done && i < until {
            check_spend(&state, i);
            if i + 1 < NAMES.len() {
                let blocked = task(i + 1);
                let blockers = store.get_task_blockers(blocked).await?;
                assert_eq!(blockers.iter().map(|t| t.id).collect::<Vec<_>>(), [task(i)]);
                let why = routes
                    .check_task(store, RUN, PLAN, blocked, Some(&claims))
                    .await
                    .unwrap_err();
                assert!(
                    why.to_string().contains("task dependencies unfinished"),
                    "{why}"
                );
            }
            fs::write(&marker, name)?;
            git(&tree.path, &["add", "target.txt"])?;
            git(&tree.path, &["commit", "-qm", "task"])?;
            fs::write(
                root.join(format!("{name}.commit")),
                git(&tree.path, &["rev-parse", "HEAD"])?,
            )?;
            store
                .update_task_status(task(i), TaskStatus::Completed)
                .await?;
            state.current_wave = i + 1;
            state.mark_task_completed(task(i));
            state.add_attempt_cost(&AttemptCost {
                usd: Some(0.25),
                basis: Some("reported".into()),
                tokens: Some(11),
            });
            check_spend(&state, i + 1);
            store.update_plan_run(&state).await?;
        }
        let base = git(&tree.repository, &["rev-parse", "HEAD"])?;
        assert_eq!(tree.base_sha, base);
        let branch = git(&tree.repository, &["branch", "--show-current"])?;
        assert_eq!(branch, "main");
        assert!(git(&tree.repository, &["status", "--porcelain"])?.is_empty());
        assert!(!tree.repository.join("target.txt").exists());
        if i < until {
            assert_eq!(fs::read_to_string(&marker)?, name);
            assert_eq!(git(&tree.path, &["rev-parse", "HEAD^"])?, base);
        } else {
            assert_eq!(git(&tree.path, &["rev-parse", "HEAD"])?, base);
        }
    }
    check_commits(root, &routes, until)?;
    if phase == "resume" {
        state.finalize(PlanRunStatus::Completed);
        store.update_plan_run(&state).await?;
    }
    Ok(())
}

#[tokio::test]
async fn obrain_recovers_four_git_targets_after_process_exit() -> Result<()> {
    const PHASE: &str = "PO_RUN_RESTART_TEST_PHASE";
    const DIRECTORY: &str = "PO_RUN_RESTART_TEST_DIRECTORY";
    if let Ok(phase) = env::var(PHASE) {
        let root = PathBuf::from(env::var_os(DIRECTORY).context("fixture directory")?);
        assert!(ephemeral_worktree::root().starts_with(&root));
        let mode = if phase == "start" {
            Creation::Permise
        } else {
            Creation::Interdite
        };
        let store = ObrainGraphStore::open(root.join("base"), mode)?;
        assert!(store.rapport_d_ouverture().en_quarantaine.is_empty());
        exercise(&store, &root, &phase).await?;
        if phase != "start" {
            store.close().await?;
        }
        let receipt = root.join(format!("{phase}.done"));
        fs::write(receipt, process::id().to_string())?;
        if phase == "start" {
            // No close, no destructors. Resume through Obrain's durable state.
            process::exit(0);
        }
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let module = module_path!().split_once("::").unwrap().1;
    let name = format!("{module}::obrain_recovers_four_git_targets_after_process_exit");
    for phase in ["start", "revoked", "resume", "verify"] {
        let grants = NAMES
            .iter()
            .enumerate()
            .filter(|(i, _)| phase != "revoked" || *i != 3)
            .map(|(i, name)| (project(i), root.join(name)))
            .collect::<BTreeMap<_, _>>();
        let output = process::Command::new(env::current_exe()?)
            .args(["--exact", &name, "--nocapture"])
            .env_clear()
            .env("PATH", env::var_os("PATH").context("Git needs PATH")?)
            .env("TMPDIR", &root)
            .env(PHASE, phase)
            .env(DIRECTORY, &root)
            .env("XDG_CONFIG_HOME", &root)
            .env("HOME", &root)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env(
                "PO_RUNNER_REPOSITORIES",
                serde_json::to_string(&BTreeMap::from([(OWNER, grants)]))?,
            )
            .output()?;
        assert!(
            output.status.success(),
            "{phase}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let pid = fs::read_to_string(root.join(format!("{phase}.done")))?;
        assert!(!pid.trim().is_empty());
        eprintln!("{phase} completed in process {pid}");
    }
    Ok(())
}
