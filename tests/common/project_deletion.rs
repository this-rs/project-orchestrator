//! What deleting a project takes, and what it leaves, on every store.
use chrono::{Duration, Utc};
use project_orchestrator::neo4j::models::{CommitNode, DecisionNode, DecisionStatus, ProjectNode};
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::notes::{EntityType, Note, NoteStatus, NoteType};
use uuid::Uuid;

use super::code_graph::{a_project, CodeBase};
use super::linked_entities::LinkedEntities;

/// What goes with its project.
pub const TAKEN: [EntityType; 9] = [
    EntityType::Step,
    EntityType::Task,
    EntityType::Constraint,
    EntityType::Plan,
    EntityType::Commit,
    EntityType::Release,
    EntityType::Milestone,
    EntityType::FeatureGraph,
    EntityType::Process,
];

/// Which of these a store still has.
pub async fn held(
    store: &dyn GraphStore,
    world: &LinkedEntities,
    kinds: &[EntityType],
) -> Vec<EntityType> {
    let mut held = Vec::new();
    for kind in kinds {
        let found = match kind {
            EntityType::Step => store.get_step(world.step.id).await.unwrap().is_some(),
            EntityType::Task => store.get_task(world.task.id).await.unwrap().is_some(),
            EntityType::Constraint => {
                let constraint = store.get_constraint(world.constraint.id).await;
                constraint.unwrap().is_some()
            }
            EntityType::Plan => store.get_plan(world.plan.id).await.unwrap().is_some(),
            EntityType::Commit => {
                let commit = store.get_commit(&world.commit.hash).await;
                commit.unwrap().is_some()
            }
            EntityType::Release => store.get_release(world.release.id).await.unwrap().is_some(),
            EntityType::Milestone => {
                let milestone = store.get_milestone(world.milestone.id).await;
                milestone.unwrap().is_some()
            }
            EntityType::FeatureGraph => {
                let graph = store.get_feature_graph(world.feature_graph.id).await;
                graph.unwrap().is_some()
            }
            EntityType::Process => {
                let process = store.get_process_detail(&world.process.id).await;
                process.unwrap().is_some()
            }
            EntityType::Skill => store.get_skill(world.skill.id).await.unwrap().is_some(),
            EntityType::Protocol => {
                let protocol = store.get_protocol(world.protocol.id).await;
                protocol.unwrap().is_some()
            }
            EntityType::ProtocolRun => {
                let run = store.get_protocol_run(world.run.id).await;
                run.unwrap().is_some()
            }
            EntityType::ChatSession => {
                let session = store.get_chat_session(world.session.id).await;
                session.unwrap().is_some()
            }
            EntityType::Document => {
                let document = store.get_document(world.document.id).await;
                document.unwrap().is_some()
            }
            EntityType::Workspace => {
                let workspace = store.get_workspace(world.workspace.id).await;
                workspace.unwrap().is_some()
            }
            _ => panic!("no {kind} here"),
        };
        if found {
            held.push(kind.clone());
        }
    }
    held
}

/// A decision that is the last one of the base.
fn a_late_decision(of: &DecisionNode) -> DecisionNode {
    DecisionNode {
        id: Uuid::new_v4(),
        decided_at: Utc::now() + Duration::days(1),
        ..of.clone()
    }
}

/// Whether a late decision is still among those that are accepted.
async fn is_accepted(store: &dyn GraphStore, decision: &DecisionNode) -> bool {
    let accepted = DecisionStatus::Accepted;
    let last = store.list_decisions_by_status(accepted, None, None, 100, 0);
    let (last, _) = last.await.unwrap();
    last.iter().any(|d| d.decision.id == decision.id)
}

/// The work of a project goes with it, with the commits that it alone knows. Its notes and its decisions are
/// archived, and are no longer its own. What is not its work stays, and another project loses nothing.
pub async fn check_a_project_goes_with_its_work(store: &dyn GraphStore) {
    let (world, other) = (LinkedEntities::new("doomed"), LinkedEntities::new("spared"));
    world.create(store).await;
    other.create(store).await;
    let project = &world.project;
    store
        .add_project_to_workspace(world.workspace.id, project.id)
        .await
        .unwrap();
    let of_both = CommitNode {
        hash: format!("{:040x}", Uuid::new_v4().as_u128()),
        ..world.commit.clone()
    };
    store.create_commit(&of_both).await.unwrap();
    for (commit, task) in [
        (&world.commit, &world.task),
        (&of_both, &world.task),
        (&of_both, &other.task),
    ] {
        store
            .link_commit_to_task(&commit.hash, task.id)
            .await
            .unwrap();
    }
    let (task, release) = (other.task.id, other.release.id);
    let linked = store.add_commit_to_release(release, &of_both.hash).await;
    linked.unwrap();
    let of_task = a_late_decision(&world.decision);
    store
        .create_decision(world.task.id, &of_task)
        .await
        .unwrap();
    let note = |project: Uuid| {
        let author = "somebody".to_string();
        Note::new(Some(project), NoteType::Tip, "kept".into(), author)
    };
    assert!(is_accepted(store, &of_task).await);
    let (own, foreign) = (note(project.id), note(other.project.id));
    store.create_note(&own).await.unwrap();
    store.create_note(&foreign).await.unwrap();

    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();

    assert!(store.get_project(project.id).await.unwrap().is_none());
    assert_eq!(held(store, &world, &TAKEN).await, []);
    let commits_of_the_other = || async {
        let of_task = store.get_task_commits(task).await.unwrap();
        let of_release = store.get_release_details(release).await.unwrap();
        let hash = |commit: CommitNode| commit.hash;
        [of_task, of_release.unwrap().2].map(|c| c.into_iter().map(hash).collect::<Vec<_>>())
    };
    let kept = vec![of_both.hash.clone()];
    assert_eq!(commits_of_the_other().await, [kept.clone(), kept]);
    let read = store.get_note(own.id).await.unwrap().expect("archived");
    assert_eq!((read.status, read.project_id), (NoteStatus::Archived, None));
    for decision in [&world.decision, &of_task] {
        let read = store.get_decision(decision.id).await.unwrap();
        assert_eq!(read.expect("archived").description, decision.description);
        let project = store.get_decision_project_id(decision.id).await.unwrap();
        assert_eq!(project, None);
    }
    assert!(!is_accepted(store, &of_task).await);
    let left = [
        EntityType::Skill,
        EntityType::Protocol,
        EntityType::ProtocolRun,
        EntityType::ChatSession,
        EntityType::Document,
        EntityType::Workspace,
    ];
    assert_eq!(held(store, &world, &left).await, left);
    let members = store.list_workspace_projects(world.workspace.id).await;
    assert!(members.unwrap().is_empty());

    assert_eq!(held(store, &other, &TAKEN).await, TAKEN);
    let read = store.get_note(foreign.id).await.unwrap().unwrap();
    assert_eq!(read.status, NoteStatus::Active);
    assert_eq!(read.project_id, Some(other.project.id));

    // Again, for a project that is not there: nothing.
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
    for id in [own.id, foreign.id] {
        assert!(store.delete_note(id).await.unwrap());
    }
    store.delete_decision(of_task.id).await.unwrap();
    // A commit that comes back is linked to nothing.
    store.delete_commit(&of_both.hash).await.unwrap();
    store.create_commit(&of_both).await.unwrap();
    assert!(commits_of_the_other().await.iter().all(Vec::is_empty));
    store.delete_commit(&of_both.hash).await.unwrap();
    world.remove(store).await;
    other.remove(store).await;
}

/// A plan that several projects have stays with the others, with all it holds, until the last one goes.
pub async fn check_a_shared_plan_stays_with_the_other_projects(store: &dyn GraphStore) {
    let world = LinkedEntities::new("shared");
    world.create(store).await;
    let named = || a_project(&format!("shared-{}", Uuid::new_v4()), "/shared");
    let others = [named(), named()];
    let plan = world.plan.id;
    for other in &others {
        store.create_project(other).await.unwrap();
        store.link_plan_to_project(plan, other.id).await.unwrap();
    }
    // The last project that a plan is linked to is the one that it says.
    let project = &world.project;
    store.link_plan_to_project(plan, project.id).await.unwrap();
    let mut left: Vec<&ProjectNode> = vec![project, &others[0], &others[1]];
    while left.len() > 1 {
        let gone = left.remove(0);
        store.delete_project(gone.id, &gone.name).await.unwrap();
        let read = store.get_plan(plan).await.unwrap();
        let said = read.expect("another has it").project_id;
        assert!(left.iter().any(|p| Some(p.id) == said));
        let with = [EntityType::Task, EntityType::Step, EntityType::Constraint];
        assert_eq!(held(store, &world, &with).await, with);
        let mut slugs: Vec<&str> = left.iter().map(|p| &*p.slug).collect();
        slugs.sort();
        let projects = store.list_plan_project_slugs(plan).await.unwrap();
        assert_eq!(projects, slugs);
    }
    let last = left[0];
    store.delete_project(last.id, &last.name).await.unwrap();
    assert!(store.get_plan(plan).await.unwrap().is_none());
    world.remove(store).await;
}

/// A decision that two projects have stays as it is with the other one, that archives it when it goes.
pub async fn check_a_shared_decision_stays_with_the_other_project(store: &dyn GraphStore) {
    let world = LinkedEntities::new("decided");
    world.create(store).await;
    let other = a_project(&format!("decided-{}", Uuid::new_v4()), "/decided");
    store.create_project(&other).await.unwrap();
    let (project, plan) = (&world.project, world.plan.id);
    for id in [other.id, project.id] {
        store.link_plan_to_project(plan, id).await.unwrap();
    }
    let decision = a_late_decision(&world.decision);
    store
        .create_decision(world.task.id, &decision)
        .await
        .unwrap();
    // The plan goes first: each of its projects keeps what was decided in it.
    store.delete_plan(plan).await.unwrap();
    for (gone, left) in [(project, Some(other.id)), (&other, None)] {
        store.delete_project(gone.id, &gone.name).await.unwrap();
        let of = store.get_decision_project_id(decision.id).await.unwrap();
        assert_eq!(of, left.map(|id| id.to_string()));
        assert_eq!(is_accepted(store, &decision).await, left.is_some());
    }
    store.delete_decision(decision.id).await.unwrap();
    world.remove(store).await;
}

/// The code of a project goes with it: its files, their symbols, and the commits that touched them alone. The
/// code of another one stays, with its commits.
pub async fn check_the_code_goes_with_its_project(store: &dyn GraphStore) {
    let code = CodeBase::new();
    code.write(store).await.unwrap();
    let project = &code.project;
    let commits: [&[&String]; 2] = [
        &[&code.engine, &code.usage],
        &[&code.engine, &code.elsewhere],
    ];
    code.commit(store, 1, &commits).await.unwrap();
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
    for (n, stays) in [(1, false), (2, true)] {
        let commit = store.get_commit(&code.a_commit(n).hash).await.unwrap();
        assert_eq!(commit.is_some(), stays, "{n}");
    }
    for path in [&code.engine, &code.usage, &code.model, &code.readme] {
        assert!(store.get_file(path).await.unwrap().is_none());
    }
    let functions = |path: String| async move {
        let functions = store.get_file_functions_summary(&path).await;
        functions.unwrap()
    };
    assert!(functions(code.engine.clone()).await.is_empty());
    assert_eq!(store.count_project_files(project.id).await.unwrap(), 0);
    assert!(store.get_file(&code.elsewhere).await.unwrap().is_some());
    assert!(!functions(code.elsewhere.clone()).await.is_empty());
    let other = &code.other;
    store.delete_project(other.id, &other.name).await.unwrap();
    assert!(store.get_file(&code.elsewhere).await.unwrap().is_none());
}
