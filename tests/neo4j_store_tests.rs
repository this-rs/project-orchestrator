//! `GraphStore` trait methods exercised against a REAL Neo4j.
//!
//! Why this file exists: `codecov.yml` used to ignore every `src/neo4j/*.rs`
//! with the justification "all methods require a running Neo4j instance". The
//! CI *has* a Neo4j service (ci.yml: integration-tests, api-tests, coverage),
//! so the files were not untestable — they were untested. Measured on
//! 2026-10-01 (docs/COVERAGE.md): `commit`, `constraint`, `decision`,
//! `milestone`, `release`, `user`, `workspace`, `feature_graph`, `plan_run`,
//! `event_trigger` and `chat` sat at **0 %** with Neo4j up.
//!
//! Shape of each test: one `GraphStore` trait call per assertion (the trait,
//! not the inherent method, so `impl_graph_store.rs` is exercised too), the
//! happy path, then the error cases that production actually hits:
//!
//! - **unknown id** — does the call report "nothing matched", or claim success?
//! - **duplicate** — is a second create idempotent, or does it fan out?
//! - **empty input** — an all-`None` partial update, an empty list, "".
//!
//! Run with:
//! ```text
//! NEO4J_URI=bolt://localhost:17687 NEO4J_USER=neo4j NEO4J_PASSWORD=testpassword \
//!   cargo test --test neo4j_store_tests
//! ```
//!
//! Every test allocates fresh UUIDs and deletes what it created, so the suite
//! is safe to run repeatedly against the same database and in parallel.
//!
//! The target comes from `common::harness::neo4j_target`: the harness port 17687
//! by default, and a refusal (never a skip) for the live service's 7687.
#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;

mod common;

use neo4rs::query;
use project_orchestrator::chat::provider::cognitive::segment::{
    Boundary, Dimension, Fingerprint, Observation, Segment, SegmentPolicy, Segmenter,
};
use project_orchestrator::neo4j::models::*;
use project_orchestrator::neo4j::{GraphStore, Neo4jClient};
use uuid::Uuid;

// ===========================================================================
// Harness
// ===========================================================================

/// Connect to the Neo4j named by the environment.
///
/// Returns `None` when no Neo4j answers, so a developer without the service
/// still gets a green `cargo test`. In CI that silence would be a lie — a
/// skipped suite exits 0 and uploads a coverage report full of zeroes — so
/// when `CI` is set, an unreachable Neo4j is a hard failure.
async fn store() -> Option<Neo4jClient> {
    let common::harness::Neo4jTarget {
        uri,
        user,
        password,
    } = common::harness::neo4j_target();

    match Neo4jClient::new(&uri, &user, &password).await {
        Ok(client) => Some(client),
        Err(err) => {
            if std::env::var("CI").is_ok() {
                panic!(
                    "Neo4j is required in CI but {uri} did not answer: {err}. \
                     A skipped suite would upload a coverage report in which \
                     src/neo4j/* is 0 % and look like the code is untestable."
                );
            }
            eprintln!("skipping: no Neo4j at {uri} ({err})");
            None
        }
    }
}

/// Bind a `&dyn GraphStore` or return early. Deliberately a trait object: an
/// inherent `Neo4jClient` method shadows the trait one, so calling through
/// `&dyn GraphStore` is what makes `impl_graph_store.rs` — the delegation layer
/// the API and MCP handlers actually go through — run too.
macro_rules! store_or_skip {
    () => {
        match store().await {
            Some(client) => client,
            None => return,
        }
    };
}

fn a_project() -> ProjectNode {
    ProjectNode {
        id: Uuid::new_v4(),
        name: "neo4j store test project".to_string(),
        slug: format!("n4j-store-{}", Uuid::new_v4()),
        root_path: String::new(),
        description: None,
        created_at: chrono::Utc::now(),
        last_synced: None,
        analytics_computed_at: None,
        last_co_change_computed_at: None,
        default_note_energy: None,
        scaffolding_override: None,
        sharing_policy: None,
        watch_enabled: false,
        profile: Default::default(),
    }
}

fn a_workspace() -> WorkspaceNode {
    WorkspaceNode {
        id: Uuid::new_v4(),
        name: "neo4j store test workspace".to_string(),
        slug: format!("n4j-ws-{}", Uuid::new_v4()),
        description: None,
        created_at: chrono::Utc::now(),
        updated_at: None,
        metadata: serde_json::Value::Null,
    }
}

fn a_milestone(project_id: Uuid) -> MilestoneNode {
    MilestoneNode {
        id: Uuid::new_v4(),
        title: "M1".to_string(),
        description: Some("first".to_string()),
        status: MilestoneStatus::Planned,
        target_date: None,
        closed_at: None,
        created_at: chrono::Utc::now(),
        project_id,
    }
}

fn a_release(project_id: Uuid) -> ReleaseNode {
    ReleaseNode {
        id: Uuid::new_v4(),
        version: "0.0.0-test".to_string(),
        title: Some("Test release".to_string()),
        description: None,
        status: ReleaseStatus::Planned,
        target_date: None,
        released_at: None,
        created_at: chrono::Utc::now(),
        project_id,
    }
}

fn a_commit(hash: &str) -> CommitNode {
    CommitNode {
        hash: hash.to_string(),
        message: "test: a commit".to_string(),
        author: "tester".to_string(),
        timestamp: chrono::Utc::now(),
    }
}

fn a_decision() -> DecisionNode {
    DecisionNode {
        id: Uuid::new_v4(),
        description: "Use Neo4j for the graph".to_string(),
        rationale: "Cypher beats hand-rolled joins here".to_string(),
        alternatives: vec!["SQLite".to_string(), "in-memory".to_string()],
        chosen_option: Some("Neo4j".to_string()),
        decided_by: "tester".to_string(),
        decided_at: chrono::Utc::now(),
        status: DecisionStatus::Proposed,
        embedding: None,
        embedding_model: None,
        scar_intensity: 0.0,
        sharing_consent: Default::default(),
    }
}

fn a_password_user() -> UserNode {
    UserNode {
        id: Uuid::new_v4(),
        email: format!("n4j-store-{}@example.test", Uuid::new_v4()),
        name: "Test User".to_string(),
        picture_url: None,
        auth_provider: AuthProvider::Password,
        external_id: None,
        password_hash: Some("$2b$12$notarealhash".to_string()),
        created_at: chrono::Utc::now(),
        last_login_at: chrono::Utc::now(),
    }
}

// ===========================================================================
// src/neo4j/constraint.rs
// ===========================================================================

#[tokio::test]
async fn test_constraint_lifecycle_and_error_cases() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let plan = PlanNode::new(
        format!("Constraint plan {}", Uuid::new_v4()),
        "plan carrying constraints".to_string(),
        "tester".to_string(),
        1,
    );
    store.create_plan(&plan).await.unwrap();

    // --- happy path ---
    let constraint = ConstraintNode {
        id: Uuid::new_v4(),
        constraint_type: ConstraintType::Performance,
        description: "p99 under 100ms".to_string(),
        enforced_by: Some("bench suite".to_string()),
    };
    store.create_constraint(plan.id, &constraint).await.unwrap();

    let fetched = store
        .get_constraint(constraint.id)
        .await
        .unwrap()
        .expect("the constraint just created must be readable");
    assert_eq!(fetched.description, "p99 under 100ms");
    assert_eq!(fetched.constraint_type, ConstraintType::Performance);
    assert_eq!(fetched.enforced_by.as_deref(), Some("bench suite"));

    let listed = store.get_plan_constraints(plan.id).await.unwrap();
    assert_eq!(listed.len(), 1, "the plan has exactly the one constraint");
    assert_eq!(listed[0].id, constraint.id);

    store
        .update_constraint(
            constraint.id,
            Some("p99 under 50ms".to_string()),
            Some(ConstraintType::Testing),
            None,
        )
        .await
        .unwrap();
    let updated = store.get_constraint(constraint.id).await.unwrap().unwrap();
    assert_eq!(updated.description, "p99 under 50ms");
    assert_eq!(updated.constraint_type, ConstraintType::Testing);
    assert_eq!(
        updated.enforced_by.as_deref(),
        Some("bench suite"),
        "a field left None must keep its stored value, not be blanked"
    );

    // --- error case: empty update (every field None) ---
    store
        .update_constraint(constraint.id, None, None, None)
        .await
        .expect("an update with nothing to set is a no-op, not an error");
    let untouched = store.get_constraint(constraint.id).await.unwrap().unwrap();
    assert_eq!(untouched.description, "p99 under 50ms");

    // --- error case: unknown id ---
    assert!(
        store
            .get_constraint(Uuid::new_v4())
            .await
            .unwrap()
            .is_none(),
        "an unknown constraint id reads as None, never as an error or a stub"
    );
    let unknown = Uuid::new_v4();
    store
        .update_constraint(unknown, Some("ghost".to_string()), None, None)
        .await
        .expect("updating an unknown constraint must not raise");
    assert!(
        store.get_constraint(unknown).await.unwrap().is_none(),
        "a partial update must MATCH, never MERGE an id into existence"
    );
    store
        .delete_constraint(unknown)
        .await
        .expect("deleting an unknown constraint is idempotent");

    // --- error case: creating a constraint under an unknown plan must return Err.
    //     Fix for bug 3693617b: Neo4j MATCH+CREATE was silently succeeding when
    //     the parent plan did not exist. ---
    let orphan_c = ConstraintNode::new(ConstraintType::Other, "orphan".into(), None);
    let err = store
        .create_constraint(Uuid::new_v4(), &orphan_c)
        .await
        .expect_err("create_constraint must fail when the plan does not exist");
    assert!(
        err.to_string().contains("not found"),
        "error message must name the missing parent: {err}"
    );
    assert!(
        store.get_constraint(orphan_c.id).await.unwrap().is_none(),
        "no constraint node must have been written on Err"
    );

    // --- error case: unknown plan has no constraints ---
    assert!(
        store
            .get_plan_constraints(Uuid::new_v4())
            .await
            .unwrap()
            .is_empty(),
        "an unknown plan id yields an empty list, not an error"
    );

    // --- cleanup ---
    store.delete_constraint(constraint.id).await.unwrap();
    assert!(store.get_constraint(constraint.id).await.unwrap().is_none());
    store.delete_plan(plan.id).await.unwrap();
}

// ===========================================================================
// src/neo4j/milestone.rs
// ===========================================================================

#[tokio::test]
async fn test_milestone_lifecycle_progress_and_error_cases() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let project = a_project();
    store.create_project(&project).await.unwrap();

    // --- happy path ---
    let milestone = a_milestone(project.id);
    store.create_milestone(&milestone).await.unwrap();

    let fetched = store
        .get_milestone(milestone.id)
        .await
        .unwrap()
        .expect("the milestone just created must be readable");
    assert_eq!(fetched.title, "M1");
    assert_eq!(fetched.status, MilestoneStatus::Planned);
    assert_eq!(fetched.project_id, project.id);

    let listed = store.list_project_milestones(project.id).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, milestone.id);

    store
        .update_milestone(
            milestone.id,
            Some(MilestoneStatus::InProgress),
            DateChange::Left,
            DateChange::Left,
            Some("M1 renamed".to_string()),
            None,
        )
        .await
        .unwrap();
    let updated = store.get_milestone(milestone.id).await.unwrap().unwrap();
    assert_eq!(updated.status, MilestoneStatus::InProgress);
    assert_eq!(updated.title, "M1 renamed");

    // --- progress counts tasks reached through the milestone ---
    let plan = PlanNode::new(
        format!("Milestone plan {}", Uuid::new_v4()),
        "plan whose tasks belong to a milestone".to_string(),
        "tester".to_string(),
        1,
    );
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("milestone task".to_string());
    store.create_task(plan.id, &task).await.unwrap();
    store
        .add_task_to_milestone(milestone.id, task.id)
        .await
        .unwrap();

    let (total, _completed, _in_progress, _pending) =
        store.get_milestone_progress(milestone.id).await.unwrap();
    assert_eq!(total, 1, "the milestone counts its one task");

    // --- error case: unknown milestone has an all-zero progress, not an error ---
    assert_eq!(
        store.get_milestone_progress(Uuid::new_v4()).await.unwrap(),
        (0, 0, 0, 0),
        "progress of an unknown milestone is zeroes, not an error"
    );

    // --- error case: unknown project ---
    let orphan = a_milestone(Uuid::new_v4());
    let created = store.create_milestone(&orphan).await;
    assert!(
        created.is_err(),
        "creating a milestone under an unknown project must fail loudly, \
         not leave a milestone dangling outside any project"
    );
    assert!(store.get_milestone(orphan.id).await.unwrap().is_none());

    // --- error case: unknown milestone id ---
    assert!(store.get_milestone(Uuid::new_v4()).await.unwrap().is_none());
    let unknown = Uuid::new_v4();
    store
        .update_milestone(
            unknown,
            Some(MilestoneStatus::Closed),
            DateChange::Left,
            DateChange::Left,
            None,
            None,
        )
        .await
        .expect("updating an unknown milestone must not raise");
    assert!(
        store.get_milestone(unknown).await.unwrap().is_none(),
        "a partial update must MATCH, never MERGE an id into existence"
    );

    // --- error case: empty update ---
    store
        .update_milestone(
            milestone.id,
            None,
            DateChange::Left,
            DateChange::Left,
            None,
            None,
        )
        .await
        .expect("an update with nothing to set is a no-op");
    let still = store.get_milestone(milestone.id).await.unwrap().unwrap();
    assert_eq!(still.title, "M1 renamed");

    // --- error case: unknown project lists nothing ---
    assert!(store
        .list_project_milestones(Uuid::new_v4())
        .await
        .unwrap()
        .is_empty());

    // --- cleanup ---
    store.delete_milestone(milestone.id).await.unwrap();
    assert!(store.get_milestone(milestone.id).await.unwrap().is_none());
    store.delete_plan(plan.id).await.unwrap();
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

// ===========================================================================
// src/neo4j/release.rs + src/neo4j/commit.rs
// ===========================================================================

#[tokio::test]
async fn test_release_lifecycle_commit_links_and_error_cases() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let project = a_project();
    store.create_project(&project).await.unwrap();

    // --- happy path ---
    let release = a_release(project.id);
    store.create_release(&release).await.unwrap();

    let fetched = store
        .get_release(release.id)
        .await
        .unwrap()
        .expect("the release just created must be readable");
    assert_eq!(fetched.version, "0.0.0-test");
    assert_eq!(fetched.status, ReleaseStatus::Planned);

    let listed = store.list_project_releases(project.id).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, release.id);

    let released_at = chrono::Utc::now();
    store
        .update_release(
            release.id,
            Some(ReleaseStatus::Released),
            DateChange::Left,
            DateChange::To(released_at),
            None,
            Some("shipped".to_string()),
        )
        .await
        .unwrap();
    let updated = store.get_release(release.id).await.unwrap().unwrap();
    assert_eq!(updated.status, ReleaseStatus::Released);
    assert_eq!(updated.description.as_deref(), Some("shipped"));
    assert!(updated.released_at.is_some());
    assert_eq!(
        updated.title.as_deref(),
        Some("Test release"),
        "a field left None keeps its stored value"
    );

    // --- a commit joins the release ---
    let hash = format!("{:x}", Uuid::new_v4().as_u128());
    let commit = a_commit(&hash);
    store.create_commit(&commit).await.unwrap();
    store
        .add_commit_to_release(release.id, &hash)
        .await
        .unwrap();

    // --- duplicate: adding the same commit twice must not double the link ---
    store
        .add_commit_to_release(release.id, &hash)
        .await
        .expect("adding the same commit twice is idempotent (MERGE)");
    let details = store
        .get_release_details(release.id)
        .await
        .unwrap()
        .expect("release details must resolve");
    assert_eq!(
        details.2.len(),
        1,
        "the commit appears once, not once per add_commit_to_release call"
    );

    store
        .remove_commit_from_release(release.id, &hash)
        .await
        .unwrap();
    let after_removal = store
        .get_release_details(release.id)
        .await
        .unwrap()
        .unwrap();
    assert!(after_removal.2.is_empty(), "the link is gone");

    // --- error case: removing a link that is not there ---
    store
        .remove_commit_from_release(release.id, &hash)
        .await
        .expect("removing an absent link is idempotent");

    // --- error case: empty commit hash ---
    store
        .add_commit_to_release(release.id, "")
        .await
        .expect("an empty hash matches no commit and must not raise");
    let unchanged = store
        .get_release_details(release.id)
        .await
        .unwrap()
        .unwrap();
    assert!(
        unchanged.2.is_empty(),
        "an empty hash must not attach a phantom commit"
    );

    // --- error case: unknown ids ---
    assert!(store.get_release(Uuid::new_v4()).await.unwrap().is_none());
    assert!(store
        .get_release_details(Uuid::new_v4())
        .await
        .unwrap()
        .is_none());
    assert!(store
        .list_project_releases(Uuid::new_v4())
        .await
        .unwrap()
        .is_empty());
    let unknown = Uuid::new_v4();
    store
        .update_release(
            unknown,
            Some(ReleaseStatus::Cancelled),
            DateChange::Left,
            DateChange::Left,
            None,
            None,
        )
        .await
        .expect("updating an unknown release must not raise");
    assert!(
        store.get_release(unknown).await.unwrap().is_none(),
        "a partial update must MATCH, never MERGE an id into existence"
    );

    // --- error case: empty update ---
    store
        .update_release(
            release.id,
            None,
            DateChange::Left,
            DateChange::Left,
            None,
            None,
        )
        .await
        .expect("an update with nothing to set is a no-op");
    assert_eq!(
        store.get_release(release.id).await.unwrap().unwrap().status,
        ReleaseStatus::Released
    );

    // --- error case: a release created under an unknown project must return Err.
    //     Fix for bug 3693617b: Neo4j MATCH+CREATE was silently succeeding when
    //     the parent project did not exist. ---
    let orphan = a_release(Uuid::new_v4());
    let err = store
        .create_release(&orphan)
        .await
        .expect_err("create_release must fail when the project does not exist");
    assert!(
        err.to_string().contains("not found"),
        "error message must name the missing parent: {err}"
    );
    assert!(
        store.get_release(orphan.id).await.unwrap().is_none(),
        "no release node must have been written on Err"
    );

    // --- cleanup ---
    store.delete_release(release.id).await.unwrap();
    assert!(store.get_release(release.id).await.unwrap().is_none());
    store.delete_commit(&hash).await.unwrap();
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

#[tokio::test]
async fn test_commit_lifecycle_duplicate_and_error_cases() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let plan = PlanNode::new(
        format!("Commit plan {}", Uuid::new_v4()),
        "plan whose task owns commits".to_string(),
        "tester".to_string(),
        1,
    );
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("commit task".to_string());
    store.create_task(plan.id, &task).await.unwrap();

    // --- happy path ---
    let hash = format!("{:x}", Uuid::new_v4().as_u128());
    let commit = a_commit(&hash);
    store.create_commit(&commit).await.unwrap();

    let fetched = store
        .get_commit(&hash)
        .await
        .unwrap()
        .expect("the commit just created must be readable");
    assert_eq!(fetched.hash, hash);
    assert_eq!(fetched.author, "tester");

    store.link_commit_to_task(&hash, task.id).await.unwrap();
    let task_commits = store.get_task_commits(task.id).await.unwrap();
    assert_eq!(task_commits.len(), 1);
    assert_eq!(task_commits[0].hash, hash);

    // --- duplicate: create_commit MERGEs on hash, so a re-create updates in
    //     place instead of producing a second node. ---
    let amended = CommitNode {
        hash: hash.clone(),
        message: "test: amended message".to_string(),
        author: "tester".to_string(),
        timestamp: commit.timestamp,
    };
    store.create_commit(&amended).await.unwrap();
    assert_eq!(
        store.get_commit(&hash).await.unwrap().unwrap().message,
        "test: amended message",
        "a second create on the same hash updates the node"
    );
    assert_eq!(
        store.get_task_commits(task.id).await.unwrap().len(),
        1,
        "re-creating must not fan out into a second Commit node"
    );

    // --- duplicate: linking twice must not double the relation ---
    store.link_commit_to_task(&hash, task.id).await.unwrap();
    assert_eq!(
        store.get_task_commits(task.id).await.unwrap().len(),
        1,
        "the commit appears once, not once per link call"
    );

    // --- error case: unknown / empty hash ---
    assert!(store
        .get_commit(&format!("{:x}", Uuid::new_v4().as_u128()))
        .await
        .unwrap()
        .is_none());
    assert!(
        store.get_commit("").await.unwrap().is_none(),
        "an empty hash matches nothing"
    );

    // --- error case: unknown task owns no commits ---
    assert!(store
        .get_task_commits(Uuid::new_v4())
        .await
        .unwrap()
        .is_empty());

    // --- error case: linking to an unknown task leaves no relation ---
    store
        .link_commit_to_task(&hash, Uuid::new_v4())
        .await
        .expect("linking to an unknown task must not raise");

    // --- error case: deleting an unknown commit is idempotent ---
    store
        .delete_commit(&format!("{:x}", Uuid::new_v4().as_u128()))
        .await
        .unwrap();

    // --- cleanup ---
    store.delete_commit(&hash).await.unwrap();
    assert!(store.get_commit(&hash).await.unwrap().is_none());
    store.delete_plan(plan.id).await.unwrap();
}

// ===========================================================================
// src/neo4j/decision.rs
// ===========================================================================

#[tokio::test]
async fn test_decision_lifecycle_and_error_cases() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let plan = PlanNode::new(
        format!("Decision plan {}", Uuid::new_v4()),
        "plan whose task records decisions".to_string(),
        "tester".to_string(),
        1,
    );
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("decision task".to_string());
    store.create_task(plan.id, &task).await.unwrap();

    // --- happy path ---
    let decision = a_decision();
    store.create_decision(task.id, &decision).await.unwrap();

    let fetched = store
        .get_decision(decision.id)
        .await
        .unwrap()
        .expect("the decision just created must be readable");
    assert_eq!(fetched.description, "Use Neo4j for the graph");
    assert_eq!(fetched.status, DecisionStatus::Proposed);
    assert_eq!(
        fetched.alternatives.len(),
        2,
        "the alternatives list round-trips"
    );

    store
        .update_decision(
            decision.id,
            None,
            Some("measured, not assumed".to_string()),
            None,
            Some(DecisionStatus::Accepted),
        )
        .await
        .unwrap();
    let updated = store.get_decision(decision.id).await.unwrap().unwrap();
    assert_eq!(updated.rationale, "measured, not assumed");
    assert_eq!(updated.status, DecisionStatus::Accepted);
    assert_eq!(
        updated.description, "Use Neo4j for the graph",
        "a field left None keeps its stored value"
    );

    // --- error case: empty update ---
    store
        .update_decision(decision.id, None, None, None, None)
        .await
        .expect("an update with nothing to set is a no-op");
    assert_eq!(
        store
            .get_decision(decision.id)
            .await
            .unwrap()
            .unwrap()
            .status,
        DecisionStatus::Accepted
    );

    // --- error case: unknown id ---
    assert!(store.get_decision(Uuid::new_v4()).await.unwrap().is_none());
    let unknown = Uuid::new_v4();
    store
        .update_decision(unknown, Some("ghost".to_string()), None, None, None)
        .await
        .expect("updating an unknown decision must not raise");
    assert!(
        store.get_decision(unknown).await.unwrap().is_none(),
        "a partial update must MATCH, never MERGE an id into existence"
    );
    store
        .delete_decision(unknown)
        .await
        .expect("deleting an unknown decision is idempotent");

    // --- error case: creating a decision under an unknown task must return Err.
    //     Fix for bug 3693617b: Neo4j MATCH+CREATE was silently succeeding when
    //     the parent task did not exist. ---
    let orphan = a_decision();
    let err = store
        .create_decision(Uuid::new_v4(), &orphan)
        .await
        .expect_err("create_decision must fail when the task does not exist");
    assert!(
        err.to_string().contains("not found"),
        "error message must name the missing parent: {err}"
    );
    assert!(
        store.get_decision(orphan.id).await.unwrap().is_none(),
        "no decision node must have been written on Err"
    );

    // --- cleanup ---
    store.delete_decision(decision.id).await.unwrap();
    assert!(store.get_decision(decision.id).await.unwrap().is_none());
    store.delete_plan(plan.id).await.unwrap();
}

// ===========================================================================
// src/neo4j/user.rs
// ===========================================================================

#[tokio::test]
async fn test_user_upsert_is_idempotent_and_rejects_oidc_without_external_id() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    // --- happy path ---
    let user = a_password_user();
    let created = store.upsert_user(&user).await.unwrap();
    assert_eq!(created.id, user.id);
    assert_eq!(created.email, user.email);
    assert_eq!(created.auth_provider, AuthProvider::Password);

    let by_id = store
        .get_user_by_id(user.id)
        .await
        .unwrap()
        .expect("the user just created must be readable by id");
    assert_eq!(by_id.email, user.email);
    let by_email = store
        .get_user_by_email(&user.email)
        .await
        .unwrap()
        .expect("…and by email");
    assert_eq!(by_email.id, user.id);

    assert!(
        store
            .list_users()
            .await
            .unwrap()
            .iter()
            .any(|u| u.id == user.id),
        "the user shows up in list_users"
    );

    // --- duplicate: a second upsert MERGEs on (provider, email). It must
    //     update the profile and KEEP the original id — a new id would orphan
    //     every node already linked to the user. ---
    let second = UserNode {
        id: Uuid::new_v4(),
        name: "Renamed User".to_string(),
        ..user.clone()
    };
    let merged = store.upsert_user(&second).await.unwrap();
    assert_eq!(
        merged.id, user.id,
        "re-upserting keeps the stored id, it does not take the new one"
    );
    assert_eq!(merged.name, "Renamed User", "the profile is refreshed");
    assert!(
        store.get_user_by_id(second.id).await.unwrap().is_none(),
        "the id offered by the second upsert never becomes a user"
    );

    // --- error case: an OIDC user with no external_id has no stable key ---
    let broken = UserNode {
        id: Uuid::new_v4(),
        email: format!("oidc-{}@example.test", Uuid::new_v4()),
        auth_provider: AuthProvider::Oidc,
        external_id: None,
        password_hash: None,
        ..a_password_user()
    };
    let err = store
        .upsert_user(&broken)
        .await
        .expect_err("an OIDC user without external_id must be refused");
    assert!(
        err.to_string().contains("external_id"),
        "the error names the missing field, got: {err}"
    );
    assert!(
        store.get_user_by_id(broken.id).await.unwrap().is_none(),
        "the refused upsert wrote nothing"
    );

    // --- error case: unknown id / unknown and empty email ---
    assert!(store
        .get_user_by_id(Uuid::new_v4())
        .await
        .unwrap()
        .is_none());
    assert!(store
        .get_user_by_email(&format!("absent-{}@example.test", Uuid::new_v4()))
        .await
        .unwrap()
        .is_none());
    assert!(
        store.get_user_by_email("").await.unwrap().is_none(),
        "an empty email matches no user"
    );
}

// ===========================================================================
// src/neo4j/workspace.rs — the regression that used to pass silently
// ===========================================================================

/// `update_workspace_milestone` answers whether the id matched.
///
/// Regression guard for the fix in #465 (commit dde8bfbf, "silent failure
/// paths found by the design-ref audit"). Before it, the method ran
/// `MATCH … SET …` and returned `Ok(())` whichever way: an unknown id produced
/// a cheerful 204 at the API layer, and a partial update of nothing at all
/// looked like it had worked. It returns `Result<bool>` via `run_matched` now,
/// and every assertion below on `false` fails against the old signature.
///
/// Note for whoever reads the bug inventory of 2026-09-30: it claims this
/// method "panics on an unknown id". It never did — `git show
/// dde8bfbf^:src/neo4j/workspace.rs` shows a plain `Ok(())`. Silent success,
/// not a panic; a different bug needing a different assertion.
#[tokio::test]
async fn test_update_workspace_milestone_reports_whether_the_id_matched() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let workspace = a_workspace();
    store.create_workspace(&workspace).await.unwrap();

    let milestone = WorkspaceMilestoneNode {
        id: Uuid::new_v4(),
        workspace_id: workspace.id,
        title: "WM1".to_string(),
        description: None,
        status: MilestoneStatus::Planned,
        target_date: None,
        closed_at: None,
        created_at: chrono::Utc::now(),
        tags: vec!["test".to_string()],
    };
    store.create_workspace_milestone(&milestone).await.unwrap();

    // --- happy path: a real id reports true and the change lands ---
    let matched = store
        .update_workspace_milestone(
            milestone.id,
            Some("WM1 renamed".to_string()),
            None,
            Some(MilestoneStatus::InProgress),
            DateChange::Left,
            DateChange::Left,
        )
        .await
        .unwrap();
    assert!(matched, "an existing milestone reports matched = true");
    let updated = store
        .get_workspace_milestone(milestone.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(updated.title, "WM1 renamed");
    assert_eq!(updated.status, MilestoneStatus::InProgress);

    // --- the case that used to lie: unknown id ---
    let unknown = Uuid::new_v4();
    let matched = store
        .update_workspace_milestone(
            unknown,
            Some("ghost".to_string()),
            None,
            None,
            DateChange::Left,
            DateChange::Left,
        )
        .await
        .expect("an unknown id is a normal answer, not an error");
    assert!(
        !matched,
        "an unknown id must report matched = false so the API can answer 404"
    );
    assert!(
        store
            .get_workspace_milestone(unknown)
            .await
            .unwrap()
            .is_none(),
        "and it must not have created the milestone on the way"
    );

    // --- empty update: nothing to SET, but existence is still reported ---
    let matched = store
        .update_workspace_milestone(
            milestone.id,
            None,
            None,
            None,
            DateChange::Left,
            DateChange::Left,
        )
        .await
        .unwrap();
    assert!(
        matched,
        "an empty update on an existing milestone still reports true"
    );
    let matched = store
        .update_workspace_milestone(
            Uuid::new_v4(),
            None,
            None,
            None,
            DateChange::Left,
            DateChange::Left,
        )
        .await
        .unwrap();
    assert!(
        !matched,
        "an empty update on an unknown id reports false — this is the path \
         that returned Ok(()) for everything before the fix"
    );
    assert_eq!(
        store
            .get_workspace_milestone(milestone.id)
            .await
            .unwrap()
            .unwrap()
            .title,
        "WM1 renamed",
        "the empty update changed nothing"
    );

    // --- cleanup ---
    store
        .delete_workspace_milestone(milestone.id)
        .await
        .unwrap();
    assert!(store
        .get_workspace_milestone(milestone.id)
        .await
        .unwrap()
        .is_none());
    store.delete_workspace(workspace.id).await.unwrap();
}

/// MCP tokens end to end against a real graph: issue, check, revoke, inventory,
/// purge.
///
/// Why this one earns its place beyond the coverage number: `purge_mcp_tokens`
/// is the only call in this family that **deletes rows**, and the sole reason
/// deleting is safe is that `is_mcp_token_active` answers `false` for a `jti`
/// it cannot find. The unit tests can only pin that in `MockGraphStore`; the
/// assertion after the purge below is what keeps it true in the Cypher. If a
/// future rewrite made an unknown `jti` return `true`, a purge would silently
/// re-enable every revoked token — and this test is what fails first.
#[tokio::test]
async fn test_mcp_token_lifecycle_revocation_and_purge() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let user = Uuid::new_v4();
    let other = Uuid::new_v4();
    let future = chrono::Utc::now() + chrono::Duration::days(30);
    let past = chrono::Utc::now() - chrono::Duration::days(1);

    let live = format!("jti-live-{}", Uuid::new_v4());
    let revoked = format!("jti-revoked-{}", Uuid::new_v4());
    let expired = format!("jti-expired-{}", Uuid::new_v4());
    let foreign = format!("jti-foreign-{}", Uuid::new_v4());
    let never_issued = format!("jti-never-issued-{}", Uuid::new_v4());

    // --- happy path: issue, then ask whether each one still grants access ---
    store
        .create_mcp_token(user, &live, "working", "mcp:read", future)
        .await
        .unwrap();
    store
        .create_mcp_token(user, &revoked, "to revoke", "mcp:read mcp:write", future)
        .await
        .unwrap();
    store
        .create_mcp_token(user, &expired, "lapsed", "mcp:read", past)
        .await
        .unwrap();
    store
        .create_mcp_token(other, &foreign, "another user's", "mcp:read", future)
        .await
        .unwrap();

    assert!(store.is_mcp_token_active(&live).await.unwrap());
    assert!(
        !store.is_mcp_token_active(&expired).await.unwrap(),
        "expiry alone must reject, without any revocation"
    );
    assert!(
        !store.is_mcp_token_active(&never_issued).await.unwrap(),
        "an unknown jti must be rejected — this is the fail-closed arm the \
         purge below depends on"
    );

    // --- revocation, and what it reports ---
    assert!(store.revoke_mcp_token(user, &revoked).await.unwrap());
    assert!(!store.is_mcp_token_active(&revoked).await.unwrap());
    assert!(
        store.revoke_mcp_token(user, &revoked).await.unwrap(),
        "revoking twice is idempotent: the row is still there, so it matched"
    );
    assert!(
        !store.revoke_mcp_token(user, &never_issued).await.unwrap(),
        "an unknown jti reports NO match, so the API can answer 404 instead of \
         telling the operator a token was revoked when none was"
    );
    assert!(
        !store.revoke_mcp_token(user, &foreign).await.unwrap(),
        "another user's token is not ours to revoke"
    );
    assert!(
        store.is_mcp_token_active(&foreign).await.unwrap(),
        "and it is left working"
    );

    // --- the inventory deliberately keeps the dead ones: that is the audit
    //     trail, and the reason a separate purge has to exist at all ---
    assert_eq!(store.list_mcp_tokens(user).await.unwrap().len(), 3);

    // --- purge ---
    assert_eq!(
        store.purge_mcp_tokens(user).await.unwrap(),
        2,
        "the revoked one and the expired one, not the working one"
    );
    let left = store.list_mcp_tokens(user).await.unwrap();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].jti, live);
    assert!(
        store.is_mcp_token_active(&live).await.unwrap(),
        "a purge must never disable a token that still works"
    );
    assert!(
        !store.is_mcp_token_active(&revoked).await.unwrap(),
        "a purged row stays rejected — deleting it must not resurrect the token"
    );
    assert_eq!(
        store.purge_mcp_tokens(user).await.unwrap(),
        0,
        "a second purge has nothing left to do"
    );
    assert_eq!(
        store.list_mcp_tokens(other).await.unwrap().len(),
        1,
        "the purge never reached the other user's records"
    );

    // --- cleanup: leave the database as we found it ---
    store.revoke_mcp_token(user, &live).await.unwrap();
    store.purge_mcp_tokens(user).await.unwrap();
    store.revoke_mcp_token(other, &foreign).await.unwrap();
    store.purge_mcp_tokens(other).await.unwrap();
    assert!(store.list_mcp_tokens(user).await.unwrap().is_empty());
    assert!(store.list_mcp_tokens(other).await.unwrap().is_empty());
}

// ===========================================================================
// src/neo4j/segment.rs — the conversation segment query layer
// ===========================================================================

/// A two-turn harness switch: the first turn opens a segment on the harness
/// axis, the second (a different harness) confirms a boundary at once, so the
/// segmenter yields two segments and one boundary.
fn a_harness_switch() -> (Vec<Segment>, Vec<Boundary>) {
    let history = [
        Observation {
            turn: 0,
            prints: [(Dimension::Harness, Fingerprint::new(["deepseek"]))]
                .into_iter()
                .collect(),
        },
        Observation {
            turn: 1,
            prints: [(Dimension::Harness, Fingerprint::new(["claude-code"]))]
                .into_iter()
                .collect(),
        },
    ];
    let segmenter = Segmenter::replay(SegmentPolicy::default(), 7, &history).unwrap();
    (segmenter.segments(), segmenter.boundaries().to_vec())
}

#[tokio::test]
async fn test_segment_store_round_trips_and_replaces() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let conversation = Uuid::new_v4().to_string();
    let (segments, boundaries) = a_harness_switch();
    assert!(!segments.is_empty(), "the fixture must open a segment");
    assert!(!boundaries.is_empty(), "the fixture must cut a boundary");

    // --- an unknown conversation reads as empty, never as an error ---
    assert!(store.get_segments(&conversation).await.unwrap().is_empty());
    assert!(store
        .get_boundaries(&conversation)
        .await
        .unwrap()
        .is_empty());

    // --- happy path: segments and boundaries round-trip ---
    store.put_segments(&conversation, &segments).await.unwrap();
    assert_eq!(store.get_segments(&conversation).await.unwrap(), segments);
    store
        .put_boundaries(&conversation, &boundaries)
        .await
        .unwrap();
    assert_eq!(
        store.get_boundaries(&conversation).await.unwrap(),
        boundaries
    );

    // --- another conversation stays empty ---
    let other = Uuid::new_v4().to_string();
    assert!(store.get_segments(&other).await.unwrap().is_empty());
    assert!(store.get_boundaries(&other).await.unwrap().is_empty());

    // --- a second put replaces, never accumulates ---
    store
        .put_segments(&conversation, &segments[..1])
        .await
        .unwrap();
    assert_eq!(
        store.get_segments(&conversation).await.unwrap(),
        segments[..1].to_vec(),
        "putting a subset must replace the stored set, not append to it"
    );
    store.put_boundaries(&conversation, &[]).await.unwrap();
    assert!(
        store
            .get_boundaries(&conversation)
            .await
            .unwrap()
            .is_empty(),
        "putting no boundaries clears the stored ones"
    );

    // --- cleanup: clear what this test wrote ---
    store.put_segments(&conversation, &[]).await.unwrap();
    store.put_boundaries(&conversation, &[]).await.unwrap();
    assert!(store.get_segments(&conversation).await.unwrap().is_empty());
    assert!(store
        .get_boundaries(&conversation)
        .await
        .unwrap()
        .is_empty());
}

// ===========================================================================
// src/neo4j/chat.rs
// ===========================================================================
//
// Excluded from coverage until B19 with "needs the fake CLI of task 3.2": a
// session is a Neo4j node, and these calls need no CLI, fake or real, to write
// and read one. The anchors, the provider settings and the spawned-by edge are
// exercised by `tests/harness_neo4j.rs` (also in the coverage pass); what
// follows covers the rest: the session fields, the event log, the lineage,
// the plan/task links and the DISCUSSED relations.

fn a_chat_session(project_slug: Option<&str>) -> ChatSessionNode {
    ChatSessionNode {
        effort: None,
        effort_applied: None,
        id: Uuid::new_v4(),
        cli_session_id: None,
        project_slug: project_slug.map(str::to_string),
        workspace_slug: None,
        cwd: "/tmp/neo4j-store-chat".to_string(),
        title: None,
        model: "test-model".to_string(),
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
        message_count: 0,
        total_cost_usd: None,
        conversation_id: None,
        preview: None,
        permission_mode: None,
        add_dirs: None,
        spawned_by: None,
        provider_id: None,
        routed_by: None,
        capabilities: None,
        engine: None,
        resume_token: None,
        execution_place: Default::default(),
        project_inferred: false,
        access: Default::default(),
        owner: None,
        file_scope_lifted: false,
        mirror_of: None,
        routing_pool: None,
        routing_mode: None,
    }
}

fn an_event(
    session_id: Uuid,
    seq: i64,
    event_type: &str,
    data: serde_json::Value,
) -> ChatEventRecord {
    ChatEventRecord {
        id: Uuid::new_v4(),
        session_id,
        seq,
        event_type: event_type.to_string(),
        data: data.to_string(),
        created_at: chrono::Utc::now(),
    }
}

/// `update_chat_session_owner`: written once over a session that names nobody, and never over
/// somebody's — the rule the adoption rests on (`ChatManager::adopt_ownerless_session`), run here
/// against the REAL store, through the `&dyn GraphStore` delegation layer as every other method.
///
/// Review of #1406, 2: two persons resuming the same ownerless conversation both read « nobody ».
/// The conditional write is what makes only one of them win, so it is checked here, where a
/// blind `SET` would be invisible to the mock.
#[tokio::test]
async fn test_chat_session_owner_is_written_only_over_a_session_that_names_nobody() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let session = a_chat_session(None);
    store.create_chat_session(&session).await.unwrap();
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert!(read.named_owner().is_none(), "created without an owner");

    // Nobody's session: the write wins, and says so.
    let person = Uuid::new_v4().to_string();
    assert!(
        store
            .update_chat_session_owner(session.id, &person)
            .await
            .unwrap(),
        "a session that names nobody is adopted"
    );
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(read.named_owner(), Some(person.as_str()));

    // Somebody's session: the second write is refused, and the owner is unchanged.
    let intruder = Uuid::new_v4().to_string();
    assert!(
        !store
            .update_chat_session_owner(session.id, &intruder)
            .await
            .unwrap(),
        "a session that names somebody keeps them"
    );
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(read.named_owner(), Some(person.as_str()));

    // An empty owner is not a person: refused rather than written (a blank reads back as nobody).
    assert!(store
        .update_chat_session_owner(session.id, "   ")
        .await
        .is_err());
    // An unknown session: no row, so no write, and no lie about it.
    assert!(!store
        .update_chat_session_owner(Uuid::new_v4(), &intruder)
        .await
        .unwrap());
}

#[tokio::test]
async fn test_chat_session_fields_round_trip_and_unknown_ids_match_nothing() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let session = a_chat_session(None);
    store.create_chat_session(&session).await.unwrap();

    // --- the partial update sets what it is given, and only that ---
    let updated = store
        .update_chat_session(
            session.id,
            Some("cli-1".to_string()),
            Some("A title".to_string()),
            Some(3),
            Some(0.5),
            Some("conv-1".to_string()),
            Some("a preview".to_string()),
        )
        .await
        .unwrap()
        .expect("the session exists");
    assert_eq!(updated.cli_session_id.as_deref(), Some("cli-1"));
    assert_eq!(updated.title.as_deref(), Some("A title"));
    assert_eq!(updated.message_count, 3);
    assert_eq!(updated.total_cost_usd, Some(0.5));
    assert_eq!(updated.conversation_id.as_deref(), Some("conv-1"));
    assert_eq!(updated.preview.as_deref(), Some("a preview"));
    let unchanged = store
        .update_chat_session(session.id, None, None, None, None, None, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        unchanged.title.as_deref(),
        Some("A title"),
        "an empty update keeps the fields"
    );
    assert!(
        store
            .update_chat_session(
                Uuid::new_v4(),
                None,
                Some("x".into()),
                None,
                None,
                None,
                None
            )
            .await
            .unwrap()
            .is_none(),
        "an unknown id is reported, never created"
    );

    // --- the per-field setters ---
    store
        .update_chat_session_permission_mode(session.id, "plan")
        .await
        .unwrap();
    store
        .update_chat_session_file_scope_lifted(session.id, true)
        .await
        .unwrap();
    store
        .update_chat_session_model(session.id, "other-model")
        .await
        .unwrap();
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(read.permission_mode.as_deref(), Some("plan"));
    assert!(read.file_scope_lifted);
    assert_eq!(read.model, "other-model");

    // --- routing: replaced, an absent value reads back as None ---
    assert!(store
        .update_chat_session_routing(session.id, Some("full"), Some("[\"a\"]"), Some("user"))
        .await
        .unwrap());
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(read.routing_mode.as_deref(), Some("full"));
    assert_eq!(read.routing_pool.as_deref(), Some("[\"a\"]"));
    assert_eq!(read.routed_by.as_deref(), Some("user"));
    assert!(store
        .update_chat_session_routing(session.id, None, None, None)
        .await
        .unwrap());
    let read = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(read.routing_mode, None);
    assert_eq!(read.routing_pool, None);
    assert!(!store
        .update_chat_session_routing(Uuid::new_v4(), Some("full"), None, None)
        .await
        .unwrap());

    // --- provider re-target clears the provider-specific fields; restore puts them back ---
    store
        .update_chat_session_harness(session.id, Some("{\"tools\":true}"), Some("token"))
        .await
        .unwrap();
    let before = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert!(store
        .update_chat_session_provider(session.id, "openai", "gpt", "fallback", "agent")
        .await
        .unwrap());
    let moved = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(moved.provider_id.as_deref(), Some("openai"));
    assert_eq!(moved.model, "gpt");
    assert_eq!(moved.engine.as_deref(), Some("agent"));
    assert_eq!(moved.resume_token, None, "a token never crosses providers");
    assert_eq!(moved.capabilities, None);
    assert_eq!(moved.cli_session_id, None);
    assert!(store
        .restore_chat_session_provider(&before, "local")
        .await
        .unwrap());
    let restored = store.get_chat_session(session.id).await.unwrap().unwrap();
    assert_eq!(restored.provider_id.as_deref(), Some("local"));
    assert_eq!(restored.model, before.model);
    assert_eq!(restored.resume_token, before.resume_token);
    assert_eq!(restored.cli_session_id, before.cli_session_id);
    assert!(!store
        .update_chat_session_provider(Uuid::new_v4(), "p", "m", "r", "e")
        .await
        .unwrap());
    let mut ghost = before.clone();
    ghost.id = Uuid::new_v4();
    assert!(!store
        .restore_chat_session_provider(&ghost, "p")
        .await
        .unwrap());

    // --- shell moved: a new session has not moved, set is Some(true), unknown is None ---
    assert_eq!(
        store
            .get_chat_session_shell_moved(session.id)
            .await
            .unwrap(),
        Some(false)
    );
    store
        .set_chat_session_shell_moved(session.id)
        .await
        .unwrap();
    assert_eq!(
        store
            .get_chat_session_shell_moved(session.id)
            .await
            .unwrap(),
        Some(true)
    );
    assert_eq!(
        store
            .get_chat_session_shell_moved(Uuid::new_v4())
            .await
            .unwrap(),
        None
    );

    // --- delete reports whether something was there ---
    assert!(store.delete_chat_session(session.id).await.unwrap());
    assert!(!store.delete_chat_session(session.id).await.unwrap());
    assert!(store.get_chat_session(session.id).await.unwrap().is_none());
}

#[tokio::test]
async fn test_chat_events_replay_paginate_count_and_delete() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let session = a_chat_session(None);
    store.create_chat_session(&session).await.unwrap();
    let sid = session.id;

    // --- empty log ---
    assert_eq!(store.count_chat_events(sid).await.unwrap(), 0);
    assert_eq!(store.get_latest_chat_event_seq(sid).await.unwrap(), 0);
    store.store_chat_events(sid, vec![]).await.unwrap();
    assert!(store.get_attention_events(&[]).await.unwrap().is_empty());

    store
        .store_chat_events(
            sid,
            vec![
                an_event(
                    sid,
                    1,
                    "user_message",
                    serde_json::json!({"content": "Bonjour, regarde src/main.rs"}),
                ),
                an_event(
                    sid,
                    2,
                    "assistant_text",
                    serde_json::json!({"content": "ok"}),
                ),
                an_event(
                    sid,
                    3,
                    "permission_request",
                    serde_json::json!({"id": "req-1"}),
                ),
                an_event(
                    sid,
                    4,
                    "permission_decision",
                    serde_json::json!({"id": "req-1", "allow": true}),
                ),
            ],
        )
        .await
        .unwrap();

    // --- replay after a seq, in order, bounded ---
    let after: Vec<i64> = store
        .get_chat_events(sid, 1, 2)
        .await
        .unwrap()
        .iter()
        .map(|e| e.seq)
        .collect();
    assert_eq!(after, vec![2, 3]);
    let page: Vec<i64> = store
        .get_chat_events_paginated(sid, 1, 10)
        .await
        .unwrap()
        .iter()
        .map(|e| e.seq)
        .collect();
    assert_eq!(page, vec![2, 3, 4]);
    assert_eq!(store.count_chat_events(sid).await.unwrap(), 4);
    assert_eq!(store.get_latest_chat_event_seq(sid).await.unwrap(), 4);

    // --- attention: only the kinds that matter, the user text blanked ---
    let attention = store.get_attention_events(&[sid]).await.unwrap();
    let kinds: Vec<&str> = attention.iter().map(|e| e.event_type.as_str()).collect();
    assert_eq!(
        kinds,
        vec!["user_message", "permission_request", "permission_decision"]
    );
    assert_eq!(attention[0].data, "", "the user's words are not read back");
    assert!(attention[1].data.contains("req-1"));

    // --- previews are backfilled from the first user message ---
    assert!(store.backfill_chat_session_previews().await.unwrap() >= 1);
    let read = store.get_chat_session(sid).await.unwrap().unwrap();
    assert!(
        read.preview
            .as_deref()
            .is_some_and(|p| p.contains("Bonjour")),
        "{:?}",
        read.preview
    );
    assert!(read.title.is_some());

    // --- delete the log, the session stays ---
    store.delete_chat_events(sid).await.unwrap();
    assert_eq!(store.count_chat_events(sid).await.unwrap(), 0);
    assert!(store.get_chat_events(sid, 0, 10).await.unwrap().is_empty());
    assert!(store.get_chat_session(sid).await.unwrap().is_some());

    // --- unknown session: nothing, no error ---
    let unknown = Uuid::new_v4();
    assert_eq!(store.count_chat_events(unknown).await.unwrap(), 0);
    store
        .store_chat_events(
            unknown,
            vec![an_event(unknown, 1, "user_message", serde_json::json!({}))],
        )
        .await
        .unwrap();
    assert_eq!(
        store.count_chat_events(unknown).await.unwrap(),
        0,
        "an event is never written outside a session"
    );

    store.delete_chat_session(sid).await.unwrap();
}

#[tokio::test]
async fn test_chat_lineage_runs_and_plan_task_links() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let plan = PlanNode::new(
        format!("Chat plan {}", Uuid::new_v4()),
        "plan a conversation is linked to".to_string(),
        "tester".to_string(),
        1,
    );
    store.create_plan(&plan).await.unwrap();
    let task = TaskNode::new("chat task".to_string());
    store.create_task(plan.id, &task).await.unwrap();
    let run_id = Uuid::new_v4();
    store
        .create_plan_run(&project_orchestrator::runner::RunnerState::new(
            run_id,
            plan.id,
            1,
            Default::default(),
        ))
        .await
        .unwrap();

    let root = a_chat_session(None);
    let child = a_chat_session(None);
    let grandchild = a_chat_session(None);
    for s in [&root, &child, &grandchild] {
        store.create_chat_session(s).await.unwrap();
    }
    let (r, c, g) = (
        root.id.to_string(),
        child.id.to_string(),
        grandchild.id.to_string(),
    );
    store
        .create_spawned_by_relation(&c, &r, "delegate", Some(run_id), Some(task.id))
        .await
        .unwrap();
    store
        .create_spawned_by_relation(&g, &c, "delegate", None, None)
        .await
        .unwrap();

    // --- the tree, the root, the children ---
    let tree = store.get_session_tree(&r).await.unwrap();
    let depths: Vec<(String, u32)> = tree
        .iter()
        .map(|n| (n.session_id.clone(), n.depth))
        .collect();
    assert_eq!(depths, vec![(r.clone(), 0), (c.clone(), 1), (g.clone(), 2)]);
    assert_eq!(tree[1].parent_session_id.as_deref(), Some(r.as_str()));
    assert_eq!(tree[1].run_id, Some(run_id));
    assert_eq!(tree[1].task_id, Some(task.id));
    assert_eq!(tree[1].spawn_type.as_deref(), Some("delegate"));
    assert_eq!(
        store.get_session_root(&g).await.unwrap().as_deref(),
        Some(r.as_str())
    );
    assert_eq!(
        store.get_session_root(&r).await.unwrap().as_deref(),
        Some(r.as_str())
    );
    assert_eq!(
        store
            .get_session_root(&Uuid::new_v4().to_string())
            .await
            .unwrap(),
        None
    );
    let children: Vec<Uuid> = store
        .get_session_children(root.id)
        .await
        .unwrap()
        .iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(children, vec![child.id]);

    // --- the sessions of a run ---
    let run_sessions = store.get_run_sessions(run_id).await.unwrap();
    assert_eq!(run_sessions.len(), 1);
    assert_eq!(run_sessions[0].session_id, c);
    assert_eq!(run_sessions[0].task_id, Some(task.id));

    // --- a session linked to its run, and the link rows ---
    assert!(store
        .link_session_to_run(&r, run_id, Some(plan.id), Some(task.id))
        .await
        .unwrap());
    assert!(
        !store
            .link_session_to_run(&r, Uuid::new_v4(), None, None)
            .await
            .unwrap(),
        "an unknown run links nothing"
    );
    assert!(store
        .create_associated_with(grandchild.id, "Plan", plan.id, "manual")
        .await
        .unwrap());
    assert!(store
        .create_associated_with(grandchild.id, "Task", task.id, "chat")
        .await
        .unwrap());
    assert!(store
        .create_associated_with(grandchild.id, "Milestone", plan.id, "manual")
        .await
        .is_err());
    assert!(
        !store
            .create_associated_with(grandchild.id, "Plan", Uuid::new_v4(), "manual")
            .await
            .unwrap(),
        "an unknown plan links nothing"
    );
    let rows = store
        .get_session_link_rows(&[root.id, child.id, grandchild.id])
        .await
        .unwrap();
    let kinds_of = |id: Uuid| -> Vec<SessionLinkKind> {
        let mut k: Vec<_> = rows
            .iter()
            .filter(|r| r.session_id == id)
            .map(|r| r.kind)
            .collect();
        k.sort_by_key(|k| format!("{k:?}"));
        k
    };
    assert_eq!(kinds_of(root.id), vec![SessionLinkKind::RunRelation]);
    assert_eq!(kinds_of(child.id), vec![SessionLinkKind::SpawnedByRelation]);
    assert_eq!(
        kinds_of(grandchild.id),
        vec![
            SessionLinkKind::PlanAssociation,
            SessionLinkKind::SpawnedByRelation,
            SessionLinkKind::TaskAssociation,
        ]
    );
    let run_row = rows.iter().find(|r| r.session_id == root.id).unwrap();
    assert_eq!(run_row.run_id, Some(run_id));
    assert_eq!(run_row.plan_id, Some(plan.id));
    assert!(store.get_session_link_rows(&[]).await.unwrap().is_empty());

    // --- the links of a session, one and many ---
    let links = store.get_session_links(grandchild.id).await.unwrap();
    assert_eq!(links.linked_tasks.len(), 1);
    assert_eq!(links.linked_tasks[0].id, task.id);
    assert_eq!(links.linked_tasks[0].source, "chat");
    assert!(links
        .linked_plans
        .iter()
        .any(|p| p.id == plan.id && p.source == "manual"));
    let batch = store
        .get_session_links_batch(&[grandchild.id, root.id])
        .await
        .unwrap();
    assert_eq!(batch[&grandchild.id].linked_tasks.len(), 1);
    assert!(batch
        .get(&root.id)
        .is_none_or(|l| l.linked_tasks.is_empty() && l.linked_plans.is_empty()));
    assert!(store.get_session_links_batch(&[]).await.unwrap().is_empty());

    // --- and the reverse: the sessions of a plan, of a task ---
    let for_plan = store.get_sessions_for_plan(plan.id).await.unwrap();
    assert!(for_plan.iter().any(|s| s.session.id == grandchild.id));
    let for_task = store.get_sessions_for_task(task.id).await.unwrap();
    assert_eq!(for_task.len(), 1);
    assert_eq!(for_task[0].session.id, grandchild.id);
    assert_eq!(for_task[0].source, "chat");
    assert_eq!(
        store.get_plan_id_for_task(task.id).await.unwrap(),
        Some(plan.id)
    );
    assert_eq!(
        store.get_plan_id_for_task(Uuid::new_v4()).await.unwrap(),
        None
    );

    // --- cleanup ---
    for s in [&root, &child, &grandchild] {
        store.delete_chat_session(s.id).await.unwrap();
    }
    store.delete_plan(plan.id).await.unwrap();
}

#[tokio::test]
async fn test_chat_discussed_entities_and_graph_data() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let project = a_project();
    store.create_project(&project).await.unwrap();
    let path = format!("/tmp/n4j-chat-{}/src/lib.rs", Uuid::new_v4());
    store
        .upsert_file(&FileNode {
            path: path.clone(),
            language: "rust".to_string(),
            hash: "h".to_string(),
            last_parsed: chrono::Utc::now(),
            project_id: Some(project.id),
        })
        .await
        .unwrap();
    let session = a_chat_session(Some(&project.slug));
    store.create_chat_session(&session).await.unwrap();

    // --- nothing to link, an unknown kind, an unknown file ---
    assert_eq!(store.add_discussed(session.id, &[]).await.unwrap(), 0);
    assert_eq!(
        store
            .add_discussed(
                session.id,
                &[
                    ("Galaxy".to_string(), "x".to_string()),
                    ("File".to_string(), "/no/such/file.rs".to_string()),
                ],
            )
            .await
            .unwrap(),
        0
    );

    // --- a mention, then a second one: one relation, counted twice ---
    let mention = [("File".to_string(), path.clone())];
    assert_eq!(store.add_discussed(session.id, &mention).await.unwrap(), 1);
    assert_eq!(store.add_discussed(session.id, &mention).await.unwrap(), 1);
    let entities = store
        .get_session_entities(session.id, Some(project.id))
        .await
        .unwrap();
    assert_eq!(entities.len(), 1);
    assert_eq!(entities[0].entity_type, "File");
    assert_eq!(entities[0].entity_id, path);
    assert_eq!(entities[0].mention_count, 2);
    assert!(entities[0].last_mentioned_at.is_some());
    assert_eq!(
        store
            .get_session_entities(session.id, None)
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(
        store
            .get_session_entities(session.id, Some(Uuid::new_v4()))
            .await
            .unwrap()
            .is_empty(),
        "another project's view does not see this file"
    );

    // --- the chat layer of the project graph ---
    let (sessions, discussed) = store.get_chat_graph_data(project.id, 10).await.unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].id, session.id.to_string());
    assert_eq!(discussed.len(), 1);
    let (none, _) = store.get_chat_graph_data(Uuid::new_v4(), 10).await.unwrap();
    assert!(none.is_empty());

    // --- no co-change history: no prediction, no error ---
    assert!(store
        .get_discussed_co_changers(project.id, 5, 10)
        .await
        .unwrap()
        .is_empty());

    // --- cleanup ---
    store.delete_chat_session(session.id).await.unwrap();
    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

/// P18-suite, point 9: the DETACH DELETE of a parent takes the SPAWNED_BY edges of its
/// children with it; the `spawned_by` JSON fallback must not then hand the children back as
/// the children of a session that no longer exists.
#[tokio::test]
async fn test_a_deleted_parent_has_no_children_left_by_the_spawned_by_fallback() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let parent = a_chat_session(None);
    let mut child = a_chat_session(None);
    child.spawned_by = Some(
        serde_json::json!({"type": "conversation", "parent_session_id": parent.id.to_string()})
            .to_string(),
    );
    for s in [&parent, &child] {
        store.create_chat_session(s).await.unwrap();
    }
    let listed: Vec<Uuid> = store
        .get_session_children(parent.id)
        .await
        .unwrap()
        .iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(listed, vec![child.id]);

    assert!(store.delete_chat_session(parent.id).await.unwrap());
    assert!(
        store
            .get_session_children(parent.id)
            .await
            .unwrap()
            .is_empty(),
        "a deleted parent has no children"
    );

    store.delete_chat_session(child.id).await.unwrap();
}

// ===========================================================================
// src/neo4j/user.rs — rotation of refresh tokens
// ===========================================================================

/// `/auth/refresh` calls exactly this, once per rotation.
///
/// Three properties are asserted, in the order the handler depends on them:
/// a fresh token is consumed and reports its owner; the same cookie replayed
/// is refused (single use, no window where two concurrent refreshes both win);
/// and an expired token is refused even though consuming it still revokes it.
#[tokio::test]
async fn refresh_token_rotation_is_single_use_and_carries_its_user() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;

    let user = a_password_user();
    store.upsert_user(&user).await.unwrap();
    let hash = format!("{:064x}", Uuid::new_v4().as_u128());

    store
        .create_refresh_token(
            user.id,
            &hash,
            chrono::Utc::now() + chrono::Duration::hours(1),
        )
        .await
        .unwrap();

    // --- happy path: consumed, and the user comes back with the token ---
    let (consumed, owner) = store
        .consume_refresh_token(&hash)
        .await
        .unwrap()
        .expect("a freshly issued token must be consumable");
    assert_eq!(consumed.user_id, user.id);
    assert!(
        !consumed.revoked,
        "the returned node carries the state observed BEFORE the revoke, not the one just written"
    );
    assert_eq!(
        owner.expect("the user row exists in the graph").id,
        user.id,
        "the same round trip must hand back the user the JWT claims are built from"
    );

    // --- replay of the same cookie: refused, and the node reads as revoked ---
    assert!(
        store.consume_refresh_token(&hash).await.unwrap().is_none(),
        "rotation is single use"
    );
    assert!(store.validate_refresh_token(&hash).await.unwrap().is_none());

    // --- expired token: refused, and consuming it still revokes it ---
    let expired = format!("{:064x}", Uuid::new_v4().as_u128());
    store
        .create_refresh_token(
            user.id,
            &expired,
            chrono::Utc::now() - chrono::Duration::hours(1),
        )
        .await
        .unwrap();
    assert!(
        store
            .consume_refresh_token(&expired)
            .await
            .unwrap()
            .is_none(),
        "an expired token must not rotate"
    );

    // --- a token whose user row is gone still rotates: the caller falls back
    // to the root account, so `owner` is legitimately `None` ---
    let orphan = format!("{:064x}", Uuid::new_v4().as_u128());
    store
        .create_refresh_token(
            Uuid::new_v4(),
            &orphan,
            chrono::Utc::now() + chrono::Duration::hours(1),
        )
        .await
        .unwrap();
    let (_, no_owner) = store
        .consume_refresh_token(&orphan)
        .await
        .unwrap()
        .expect("rotates without a user row");
    assert!(
        no_owner.is_none(),
        "no user row -> None, the handler falls back to the root account"
    );

    // --- unknown hash: None, not an error, not a created node ---
    assert!(store
        .consume_refresh_token(&format!("{:064x}", Uuid::new_v4().as_u128()))
        .await
        .unwrap()
        .is_none());
}

// ===========================================================================
// Windowed reads (memory): ask for a window, not for the project
// ===========================================================================

/// `get_import_edges_among` and `get_file_structural_dna` exist because the multi-layer
/// graph endpoint used to load EVERY import edge and EVERY DNA vector of the project and
/// keep only what fell inside the window it had been asked for. The filter now runs in
/// Cypher, so what comes back is the window itself.
#[tokio::test]
async fn the_windowed_reads_only_return_what_is_inside_the_window() {
    let client = store_or_skip!();
    let store = &client as &dyn GraphStore;

    let project = a_project();
    store.create_project(&project).await.unwrap();
    let root = project.slug.clone();

    let a = format!("{root}/a.rs");
    let b = format!("{root}/b.rs");
    let c = format!("{root}/c.rs");
    for path in [&a, &b, &c] {
        let file = FileNode {
            path: path.clone(),
            language: "rust".to_string(),
            hash: "h".to_string(),
            last_parsed: chrono::Utc::now(),
            project_id: Some(project.id),
        };
        store.upsert_file(&file).await.unwrap();
        store.link_file_to_project(path, project.id).await.unwrap();
    }
    store.create_import_relationship(&a, &b, "b").await.unwrap();
    store.create_import_relationship(&b, &c, "c").await.unwrap();

    // The whole-project read still sees both edges.
    let all = store.get_project_import_edges(project.id).await.unwrap();
    assert_eq!(all.len(), 2, "the unfiltered read is unchanged");

    // The window keeps only the edge whose two ends are inside it.
    let window = vec![a.clone(), b.clone()];
    let inside = store
        .get_import_edges_among(project.id, &window)
        .await
        .unwrap();
    assert_eq!(
        inside,
        vec![(a.clone(), b.clone())],
        "b.rs -> c.rs leaves the window"
    );

    // An empty window reads nothing at all.
    assert!(store
        .get_import_edges_among(project.id, &[])
        .await
        .unwrap()
        .is_empty());

    // DNA: written for one file, read back for that file only.
    store
        .batch_update_structural_dna(&[project_orchestrator::graph::models::StructuralDnaUpdate {
            path: a.clone(),
            dna: vec![0.1, 0.9],
        }])
        .await
        .unwrap();
    assert_eq!(
        store
            .get_file_structural_dna(&project.id.to_string(), &a)
            .await
            .unwrap(),
        Some(vec![0.1, 0.9])
    );
    assert!(
        store
            .get_file_structural_dna(&project.id.to_string(), &c)
            .await
            .unwrap()
            .is_none(),
        "a file without DNA answers None, not an empty vector"
    );

    store
        .delete_project(project.id, &project.name)
        .await
        .unwrap();
}

// ===========================================================================
// Projections: the call edges among a window, and the note embeddings read
// ===========================================================================

/// A raw connection for the Cypher the store does not expose: the fixtures below put
/// rows in the shape the queries read, including the malformed ones the store must skip.
async fn raw_graph() -> neo4rs::Graph {
    let common::harness::Neo4jTarget {
        uri,
        user,
        password,
    } = common::harness::neo4j_target();
    neo4rs::Graph::new(&uri, &user, &password)
        .await
        .expect("the raw connection opens once the store one did")
}

/// `get_call_edges_among` keeps only the calls whose two ends are both in the window.
#[tokio::test]
async fn the_call_edges_read_is_restricted_to_the_given_functions() {
    let client = store_or_skip!();
    let store = &client as &dyn GraphStore;
    let raw = raw_graph().await;

    let project = a_project();
    store.create_project(&project).await.unwrap();
    let root = project.slug.clone();
    let a = format!("{root}/a.rs");
    let b = format!("{root}/b.rs");
    for path in [&a, &b] {
        let file = FileNode {
            path: path.clone(),
            language: "rust".to_string(),
            hash: "h".to_string(),
            last_parsed: chrono::Utc::now(),
            project_id: Some(project.id),
        };
        store.upsert_file(&file).await.unwrap();
        store.link_file_to_project(path, project.id).await.unwrap();
    }

    // f1 and f3 live in a.rs, f2 in b.rs; both f1 and f3 call f2.
    let f1 = format!("{a}:f1:1");
    let f2 = format!("{b}:f2:1");
    let f3 = format!("{a}:f3:1");
    raw.run(
        query(
            "MATCH (fa:File {path: $a}), (fb:File {path: $b})
             CREATE (fa)-[:CONTAINS]->(:Function {id: $f1, name: 'f1'})
             CREATE (fa)-[:CONTAINS]->(:Function {id: $f3, name: 'f3'})
             CREATE (fb)-[:CONTAINS]->(:Function {id: $f2, name: 'f2'})",
        )
        .param("a", a.clone())
        .param("b", b.clone())
        .param("f1", f1.clone())
        .param("f2", f2.clone())
        .param("f3", f3.clone()),
    )
    .await
    .unwrap();
    raw.run(
        query(
            "MATCH (x:Function {id: $f1}), (y:Function {id: $f2}), (z:Function {id: $f3})
             CREATE (x)-[:CALLS]->(y)
             CREATE (z)-[:CALLS]->(y)",
        )
        .param("f1", f1.clone())
        .param("f2", f2.clone())
        .param("f3", f3.clone()),
    )
    .await
    .unwrap();

    // Both ends inside the window: f1 -> f2 only. f3 -> f2 leaves it.
    let among = store
        .get_call_edges_among(project.id, &[f1.clone(), f2.clone()])
        .await
        .unwrap();
    assert_eq!(among, vec![(f1.clone(), f2.clone())]);

    // An empty window reads nothing.
    assert!(store
        .get_call_edges_among(project.id, &[])
        .await
        .unwrap()
        .is_empty());
}

/// The embedding projection skips the rows it cannot read, instead of failing the whole
/// read, and honours its limit.
#[tokio::test]
async fn the_embedding_projection_skips_unreadable_rows_and_honours_the_limit() {
    let client = store_or_skip!();
    let store = &client as &dyn GraphStore;
    let raw = raw_graph().await;

    let project = a_project();
    store.create_project(&project).await.unwrap();
    let pid = project.id.to_string();

    // Two readable notes. Their ids sort FIRST (`a-`): the read is `ORDER BY n.id LIMIT`, and a
    // page of one must be a readable row, not the corrupt one it skips (ids are random).
    for _ in 0..2 {
        raw.run(
            query(
                "CREATE (:Note {id: $id, project_id: $p, status: 'active',
                               embedding: [0.1, 0.2, 0.3], note_type: 'context',
                               importance: 'medium', energy: 0.5, tags: [],
                               content: 'healthy'})",
            )
            .param("id", format!("a-{}", Uuid::new_v4()))
            .param("p", pid.clone()),
        )
        .await
        .unwrap();
    }
    // An embedding that is a string, not a list of numbers: the row is skipped.
    raw.run(
        query(
            "CREATE (:Note {id: $id, project_id: $p, status: 'active',
                           embedding: 'not-a-vector', content: 'corrupt vector'})",
        )
        .param("id", format!("z-{}", Uuid::new_v4()))
        .param("p", pid.clone()),
    )
    .await
    .unwrap();
    // An id stored as an integer, not a string: the row is skipped too. The integer is
    // random because `Note.id` is unique: a rerun on the same database must not collide.
    raw.run(
        query(
            "CREATE (:Note {id: $id, project_id: $p, status: 'active',
                           embedding: [0.1, 0.2, 0.3], content: 'corrupt id'})",
        )
        .param("id", (Uuid::new_v4().as_u128() % 1_000_000_000) as i64)
        .param("p", pid.clone()),
    )
    .await
    .unwrap();

    let points = store
        .get_note_embeddings_for_project(project.id, 10)
        .await
        .unwrap();
    assert_eq!(points.len(), 2, "only the two readable notes come back");
    assert!(points.iter().all(|p| p.embedding.len() == 3));

    let capped = store
        .get_note_embeddings_for_project(project.id, 1)
        .await
        .unwrap();
    assert_eq!(capped.len(), 1, "the limit caps the page");
}

// ===========================================================================
// T7 — the four reads that make a relation assertion refutable (src/neo4j/beliefs.rs)
// ===========================================================================

/// The belief reads against a real graph: an unknown kind is « I don't know » (`None`),
/// never « absent » (`Some(false)`); an edge outside the closed list is refused; the
/// verdict written by `record_assertion_check` is read back as the note's last result.
#[tokio::test]
async fn the_belief_reads_tell_unknown_from_absent_and_keep_the_last_verdict() {
    use project_orchestrator::notes::models::{
        AssertionCheckType, AssertionResult, AssertionRule, Note, NoteStatus, NoteType,
        ViolationAction,
    };

    let client = store_or_skip!();
    let store = &client as &dyn GraphStore;
    let raw = raw_graph().await;

    let tag = Uuid::new_v4().simple().to_string();
    let caller = format!("t7_caller_{tag}");
    let callee = format!("t7_callee_{tag}");

    // Existence: unknown kind, then absent, then present.
    assert_eq!(
        store.entity_exists("banana", &caller, None).await.unwrap(),
        None
    );
    assert_eq!(
        store
            .entity_exists("function", &caller, None)
            .await
            .unwrap(),
        Some(false)
    );
    raw.run(
        query(
            "CREATE (:Function {id: $a_id, name: $a})-[:CALLS]->(:Function {id: $b_id, name: $b})",
        )
        .param("a_id", format!("{caller}:id"))
        .param("a", caller.clone())
        .param("b_id", format!("{callee}:id"))
        .param("b", callee.clone()),
    )
    .await
    .unwrap();
    assert_eq!(
        store
            .entity_exists("function", &caller, None)
            .await
            .unwrap(),
        Some(true)
    );

    // PORTÉE : `Function.name` est ambigu entre projets. Deux fonctions du MÊME nom dans
    // deux projets différents ne doivent pas se confondre — sinon une croyance se vérifie
    // contre l'homonyme de l'autre, et sous `Block` elle est effacée à tort.
    let project_a = Uuid::new_v4();
    let project_b = Uuid::new_v4();
    let shared = format!("t7_shared_{tag}");
    raw.run(
        query(
            "CREATE (:Function {id: $a_id, name: $n, project_id: $pa}), \
                    (:Function {id: $b_id, name: $n, project_id: $pb})",
        )
        .param("a_id", format!("{shared}:a"))
        .param("b_id", format!("{shared}:b"))
        .param("n", shared.clone())
        .param("pa", project_a.to_string())
        .param("pb", project_b.to_string()),
    )
    .await
    .unwrap();
    assert_eq!(
        store
            .entity_exists("function", &shared, Some(project_a))
            .await
            .unwrap(),
        Some(true),
        "le projet qui la porte la voit"
    );
    assert_eq!(
        store
            .entity_exists("function", &shared, Some(project_b))
            .await
            .unwrap(),
        Some(true),
        "l'autre projet a son propre homonyme"
    );
    assert_eq!(
        store
            .entity_exists("function", &shared, Some(Uuid::new_v4()))
            .await
            .unwrap(),
        Some(false),
        "un troisième projet ne voit AUCUN des deux homonymes"
    );
    // Et la portée vaut aussi pour les liens : l'arête créée plus haut n'a pas de projet,
    // donc elle n'apparaît dans aucun projet précis, mais elle existe hors portée.
    assert_eq!(
        store
            .entities_linked(
                "function",
                &shared,
                "CALLS",
                "function",
                &shared,
                Some(project_a)
            )
            .await
            .unwrap(),
        Some(false),
        "aucune arête entre les homonymes d'un même projet"
    );

    // Links: an edge outside the closed list is `None` — « je ne sais pas » — and NOT an
    // error: a single badly written assertion must not make the whole re-verification
    // pass fail, which would silence every other belief. An unknown kind is `None` too,
    // the real edge is seen in its direction only.
    assert_eq!(
        store
            .entities_linked(
                "function",
                &caller,
                "DELETE_EVERYTHING",
                "function",
                &callee,
                None
            )
            .await
            .unwrap(),
        None,
        "une relation inconnue est invérifiable, pas une panne"
    );
    assert_eq!(
        store
            .entities_linked("banana", &caller, "CALLS", "function", &callee, None)
            .await
            .unwrap(),
        None
    );
    assert_eq!(
        store
            .entities_linked("function", &caller, "CALLS", "function", &callee, None)
            .await
            .unwrap(),
        Some(true)
    );
    assert_eq!(
        store
            .entities_linked("function", &callee, "CALLS", "function", &caller, None)
            .await
            .unwrap(),
        Some(false)
    );

    // `impl` n'est plus « nommable » : il ne porte pas de propriété `name`, donc l'ancienne
    // table répondait `false` (« absent ») à une question qu'on ne sait pas poser. C'est
    // maintenant invérifiable.
    assert_eq!(
        store.entity_exists("impl", "whatever", None).await.unwrap(),
        None,
        "un type qu'on ne sait pas nommer est invérifiable, pas absent"
    );

    // La FRAÎCHEUR de synchro : un projet jamais synchronisé ne peut pas réfuter sur une
    // absence ; un projet synchronisé le peut ; un projet inconnu laisse la question ouverte.
    let synced = Uuid::new_v4();
    let unsynced = Uuid::new_v4();
    raw.run(
        query(
            "CREATE (:Project {id: $a, slug: $as, last_synced: datetime()}), \
                    (:Project {id: $b, slug: $bs})",
        )
        .param("a", synced.to_string())
        .param("as", format!("synced-{tag}"))
        .param("b", unsynced.to_string())
        .param("bs", format!("unsynced-{tag}")),
    )
    .await
    .unwrap();
    assert_eq!(
        store.project_synced(synced).await.unwrap(),
        Some(true),
        "last_synced posé = synchronisé"
    );
    assert_eq!(
        store.project_synced(unsynced).await.unwrap(),
        Some(false),
        "last_synced absent = jamais synchronisé"
    );
    assert_eq!(
        store.project_synced(Uuid::new_v4()).await.unwrap(),
        None,
        "projet inconnu = on ne sait pas"
    );

    // An assertion note is listed, then its verdict is written and read back.
    let mut note = Note::new(
        None,
        NoteType::Assertion,
        format!("t7 belief {tag}"),
        "t7".into(),
    );
    note.assertion_rule = Some(AssertionRule {
        check_type: AssertionCheckType::Calls,
        target: format!("function:{caller}"),
        file_pattern: None,
        parameters: Some(serde_json::json!({"to": format!("function:{callee}")})),
        on_violation: ViolationAction::FlagNote,
    });
    store.create_note(&note).await.unwrap();

    // Une note SANS règle ne doit PAS être listée. `create_note` écrit pourtant
    // `assertion_rule_json` sur toutes les notes, avec la chaîne vide : un filtre
    // `IS NOT NULL` matchait donc tout le corpus (30 813 notes mesurées sur l'instance
    // vivante, zéro croyance), et la re-vérification examinait les 200 plus anciennes
    // sans jamais atteindre une vraie croyance.
    let plain = Note::new(
        None,
        NoteType::Context,
        format!("t7 plain {tag}"),
        "t7".into(),
    );
    store.create_note(&plain).await.unwrap();

    // Mais une note qui SE DÉCLARE croyance sans porter de procédure est listée quand
    // même : elle est invérifiable, donc VISIBLE. Mesuré le 07/11 sur l'instance vivante :
    // 31 notes dans ce cas, qu'aucune passe ne regardait — une croyance qui ne dit pas
    // comment se vérifier est une dette de rédaction, pas un silence.
    let dangling = Note::new(
        None,
        NoteType::Assertion,
        format!("t7 dangling {tag}"),
        "t7".into(),
    );
    assert!(dangling.assertion_rule.is_none());
    store.create_note(&dangling).await.unwrap();

    let listed = store.list_assertion_notes(100_000).await.unwrap();
    assert!(
        !listed.iter().any(|n| n.id == plain.id),
        "une note ordinaire sans procédure n'est pas une croyance"
    );
    assert!(
        listed.iter().any(|n| n.id == dangling.id),
        "une croyance déclarée sans procédure doit être listée pour être vue"
    );
    let mine = listed
        .iter()
        .find(|n| n.id == note.id)
        .expect("a note with a rule is listed");
    assert!(mine.last_assertion_result.is_none(), "never checked yet");

    store
        .record_assertion_check(
            note.id,
            &AssertionResult::failed("refuted"),
            Some(NoteStatus::NeedsReview),
            Some("à revoir : refuted"),
        )
        .await
        .unwrap();
    // `None` writes the verdict and leaves the status alone.
    store
        .record_assertion_check(
            note.id,
            &AssertionResult::failed("still refuted"),
            None,
            None,
        )
        .await
        .unwrap();

    let listed = store.list_assertion_notes(100_000).await.unwrap();
    let mine = listed.iter().find(|n| n.id == note.id).unwrap();
    let last = mine
        .last_assertion_result
        .as_ref()
        .expect("the written verdict is read back");
    assert!(!last.passed);
    assert_eq!(last.message, "still refuted");
    assert_eq!(mine.status, NoteStatus::NeedsReview, "None kept the status");

    // Clean up.
    store.delete_note(note.id).await.unwrap();
    raw.run(
        query("MATCH (f:Function) WHERE f.name IN [$a, $b] DETACH DELETE f")
            .param("a", caller)
            .param("b", callee),
    )
    .await
    .unwrap();
    // The two bare `Project` nodes (id and slug only) must not outlive the test: `list_projects`
    // decodes every Project of the instance and fails as a whole on one without a `name`
    // (« The property does not exist »), so a leftover breaks every later suite that lists
    // projects on the same Neo4j — found by the project conformance checks.
    raw.run(
        query("MATCH (p:Project) WHERE p.id IN [$a, $b] DETACH DELETE p")
            .param("a", synced.to_string())
            .param("b", unsynced.to_string()),
    )
    .await
    .unwrap();
}

/// The project-scoped suffix lookup answers on a graph of the size the CI has.
///
/// The failure this sits next to is real and measured: on 2026-11-23, with the
/// query written `f.path ENDS WITH $suffix`, `main` went red (run 45267830143,
/// `store_conformance::check_project_scoped_suffix_lookup_filters_before_limit`
/// — the suites share one database) with "Tried to query index with illegal
/// query. A STRING_SUFFIX predicate is not allowed for a RANGE index", and the
/// same form turns a relative `analyze_impact` target into a 500
/// (`src/api/code_handlers.rs` -> this method).
///
/// This test does NOT reproduce that failure on demand, and must not pretend to:
/// the plan choice depends on internal planner state a test cannot set. The same
/// data on the same image failed on one instance and answered correctly on a
/// fresh one, so a behavioural test asserting an error would be green with the
/// defect present. The planner decision is guarded where it can be — on the
/// SHAPE of the Cypher, in `src/neo4j/code.rs`
/// (`the_project_suffix_cypher_never_offers_the_suffix_to_an_index`).
///
/// What this test holds is the other half: the expression that replaced
/// `ENDS WITH` still answers the right file while the graph carries thousands of
/// `CONTAINS` relations, with the project's own file holding the last position
/// in path order — the case a `LIMIT` applied before the filter would lose.
///
/// The noise is labelled `:__SuffixPlannerNoise` so the cleanup removes exactly
/// what this test wrote, and nothing of its neighbours.
#[tokio::test]
async fn the_project_suffix_lookup_answers_on_a_large_file_population() {
    let client = store_or_skip!();
    let store: &dyn GraphStore = &client;
    let raw = raw_graph().await;

    // The scale the CI database reaches by the time this suite runs: thousands
    // of `CONTAINS` relations from the neighbouring suites.
    const NOISE: i64 = 6_000;

    // The paths carry a fresh tag: `File.path` is unique across the whole graph,
    // so a fixed prefix would collide with a previous run that was interrupted
    // before its cleanup, or with a neighbour writing the same name.
    let noise_id = Uuid::new_v4().to_string();
    let prefix = format!("noise/{}/", Uuid::new_v4());
    raw.run(
        query(
            r#"
            CREATE (p:Project:__SuffixPlannerNoise {id: $id, name: $id, slug: $id})
            WITH p
            UNWIND range(1, $n) AS i
            CREATE (f:File:__SuffixPlannerNoise {path: $prefix + toString(i) + '/src/mod.rs'})
            CREATE (p)-[:CONTAINS]->(f)
            "#,
        )
        .param("id", noise_id.clone())
        .param("prefix", prefix)
        .param("n", NOISE),
    )
    .await
    .expect("the noise population is written");

    // The wanted project holds ONE file: that is the shape whose plan broke.
    let tag = Uuid::new_v4();
    let project_id = Uuid::new_v4().to_string();
    let suffix = format!("/{tag}/src/lib.rs");
    let wanted = format!("conformance/z-wanted{suffix}");
    raw.run(
        query(
            r#"
            CREATE (p:Project:__SuffixPlannerNoise {id: $pid, name: $pid, slug: $pid})
            CREATE (f:File:__SuffixPlannerNoise {path: $path, project_id: $pid})
            CREATE (p)-[:CONTAINS]->(f)
            "#,
        )
        .param("pid", project_id.clone())
        .param("path", wanted.clone()),
    )
    .await
    .expect("the wanted project is written");

    let found = store
        .find_project_files_by_path_suffix(Uuid::parse_str(&project_id).unwrap(), &suffix, 2)
        .await;

    // Clean up BEFORE asserting. On the failing path — the defect coming back, or
    // a run interrupted between the two writes — 6 000 nodes would otherwise stay
    // in the database every neighbouring suite shares. The wanted project and its
    // file carry the same label, so one delete covers them too.
    raw.run(query("MATCH (n:__SuffixPlannerNoise) DETACH DELETE n"))
        .await
        .unwrap();

    match found {
        Ok(found) => assert_eq!(found, vec![wanted.clone()], "the wanted file is found"),
        Err(err) => panic!("the lookup answered an error on a large graph: {err}"),
    }
}
