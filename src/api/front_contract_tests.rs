//! What the screens in Leptos (`front/`) ask is what the server answers.
//!
//! Most types are the same on both sides (`po-contract`): what is left to check is that each address answers with the one
//! that the screens read there, and that the parts that they read (`ProjectSeen`, `AnchoredPage`) are parts of the whole.

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use po_contract::accounts::{Account, SignInWays, SocketTicket};
use po_contract::conversations::AnchoredPage;
use po_contract::dates::DateChange;
use po_contract::decisions::{
    AffectsRelation, DecisionChange, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use po_contract::documents::{Document, DocumentFormat};
use po_contract::feedback::{CreateFeedbackRequest, FeedbackTarget};
use po_contract::notes::{
    NoteChanged, NoteFound, NoteImportance, NoteInvalidated, NoteSeen, NoteStatus, NoteType,
    NoteWritten, NotesAround,
};
use po_contract::objectives::{
    AddPlanRequest, AddTaskRequest, CreateMilestoneRequest, CreateWorkspaceMilestoneRequest,
    MilestoneStatus, ObjectiveOfProject, ObjectiveOfWorkspace, ObjectiveSeen,
    UpdateMilestoneRequest,
};
use po_contract::operations::{Day, SetDay};
use po_contract::plans::{
    AddConstraintRequest, ConstraintSeen, ConstraintType, CreatePlanRequest, CreateTaskRequest,
    LinkPlanToProjectRequest, PlanSeen, PlanStatus, PlanWhole, TasksDone, UpdatePlanFullRequest,
    UpdatePlanRequest,
};
use po_contract::projects::{
    AddProjectRequest, CreateProjectRequest, CreateReleaseRequest, KnownOfIt, ProjectWhole,
    ReleaseSeen, ReleaseStatus, Synced, UpdateProjectRequest, UpdateReleaseRequest, WatchStatus,
};
use po_contract::rfcs::{RfcGoes, RfcSeen, RfcStatus};
use po_contract::tasks::{
    AddDependenciesRequest, AddStepRequest, CommitSeen, CreateDecisionRequest, LinkCommitRequest,
    ModelAlias, StepSeen, StepStatus, TaskListed, TaskPlace, TaskSeen, TaskStatus, TaskWhole,
    UpdateStepRequest, UpdateTaskRequest, WorkedOn,
};
use po_contract::workspaces::{ProjectProfile, ProjectSeen, WorkspaceNode, WorkspaceOverview};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::neo4j::mock::MockGraphStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{
    router_with_auth, test_bearer_token, test_chat_session, test_plan, test_project,
    test_project_named, test_task, test_workspace,
};

mod code;
mod components;
mod deployments;
mod features;
mod personas;
mod plan_runs;
mod protocols;
mod skills;
mod triggers;

/// What a screen sends.
fn sent(with: &impl serde::Serialize) -> Option<Value> {
    Some(serde_json::to_value(with).unwrap())
}

struct Screens(axum::Router, String);

impl Screens {
    /// One account, for as long as they are looked at.
    async fn on(graph: Arc<MockGraphStore>) -> Self {
        Self(router_with_auth(graph).await, test_bearer_token())
    }

    async fn ask(&self, method: &str, at: &str, with: Option<Value>) -> (StatusCode, Vec<u8>) {
        let asked = Request::builder().method(method).uri(at);
        let asked = asked.header("authorization", &self.1);
        let asked = asked.header("content-type", "application/json");
        let body = with.map_or(Body::empty(), |with| Body::from(with.to_string()));
        let answer = self.0.clone().oneshot(asked.body(body).unwrap()).await;
        let answer = answer.unwrap();
        let status = answer.status();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        (status, body.unwrap().to_vec())
    }

    async fn reads<T: DeserializeOwned>(&self, at: &str) -> T {
        let (status, body) = self.ask("GET", at, None).await;
        let said = String::from_utf8_lossy(&body);
        assert_eq!(status, StatusCode::OK, "{at}: {said}");
        serde_json::from_slice(&body).unwrap_or_else(|why| panic!("{at}: {why}: {said}"))
    }

    async fn writes<T: DeserializeOwned>(&self, at: &str, with: impl serde::Serialize) -> T {
        let with = serde_json::to_value(with).unwrap();
        let (status, body) = self.ask("POST", at, Some(with)).await;
        let said = String::from_utf8_lossy(&body);
        assert!(status.is_success(), "{at}: {status} {said}");
        serde_json::from_slice(&body).unwrap_or_else(|why| panic!("{at}: {why}: {said}"))
    }

    async fn changes(&self, method: &str, at: &str, with: Option<Value>) {
        let (status, body) = self.ask(method, at, with).await;
        let said = String::from_utf8_lossy(&body);
        assert!(status.is_success(), "{method} {at}: {status} {said}");
    }
}

#[derive(Deserialize)]
struct PageOf<T> {
    items: Vec<T>,
}

#[tokio::test]
async fn the_screens_read_what_the_server_answers() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, mut project) = (test_workspace(), test_project_named("alpha"));
    project.profile = ProjectProfile::Work;
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let joined = graph.add_project_to_workspace(workspace.id, project.id);
    joined.await.unwrap();
    let talk = test_chat_session(Some("alpha"));
    graph.create_chat_session(&talk).await.unwrap();
    let screens = Screens::on(graph).await;

    // Who looks, and at which workspace.
    assert!(
        screens
            .reads::<SignInWays>("/auth/providers")
            .await
            .auth_required
    );
    let who: Account = screens.reads("/auth/me").await;
    assert!(!who.email.is_empty());
    let (status, ticket) = screens.ask("POST", "/auth/ws-ticket", None).await;
    assert_eq!(status, StatusCode::OK);
    serde_json::from_slice::<SocketTicket>(&ticket).unwrap();
    let all: PageOf<WorkspaceNode> = screens
        .reads("/api/workspaces?limit=100&sort_by=name&sort_order=asc")
        .await;
    assert_eq!(all.items[0].slug, workspace.slug);
    let projects = format!("/api/workspaces/{}/projects", workspace.slug);
    let projects: Vec<ProjectSeen> = screens.reads(&projects).await;
    assert_eq!(
        (projects[0].id, projects[0].profile),
        (project.id, ProjectProfile::Work)
    );

    let overview: WorkspaceOverview = screens
        .reads(&format!("/api/workspaces/{}/overview", workspace.slug))
        .await;
    assert_eq!(overview.workspace.id, workspace.id);
    assert_eq!(overview.projects[0].slug, project.slug);

    // A decision, from the list to its page.
    let says = json!({"description": "One index for each domain", "rationale": "reads stay out of the engine",
        "alternatives": ["read everything again"], "project_id": project.id});
    screens.changes("POST", "/api/decisions", Some(says)).await;
    let list = format!(
        "/api/decisions/search?q=%2A&limit=100&workspace_slug={}",
        workspace.slug
    );
    let found: Vec<DecisionNode> = screens.reads(&list).await;
    let list = "/api/decisions/search?q=%2A&limit=100&project_slug=alpha";
    assert_eq!(screens.reads::<Vec<DecisionNode>>(list).await, found);
    let id = found[0].id;
    let one = format!("/api/decisions/{id}");
    let change = DecisionChange {
        status: Some(DecisionStatus::Accepted),
        chosen_option: Some("an index".into()),
        ..Default::default()
    };
    let change = serde_json::to_value(change).unwrap();
    screens.changes("PATCH", &one, Some(change)).await;
    let decision: DecisionNode = screens.reads(&one).await;
    assert_eq!(decision.status, DecisionStatus::Accepted);
    assert_eq!(decision.rationale, "reads stay out of the engine");

    let affects = format!("{one}/affects");
    let what =
        json!({"entity_type": "File", "entity_id": "src/a.rs", "impact_description": "it moves"});
    screens.changes("POST", &affects, Some(what)).await;
    let changed: Vec<AffectsRelation> = screens.reads(&affects).await;
    assert_eq!(changed[0].entity_id, "src/a.rs");
    let gone = format!("{affects}?entity_type=File&entity_id=src%2Fa.rs");
    screens.changes("DELETE", &gone, None).await;
    assert!(screens
        .reads::<Vec<AffectsRelation>>(&affects)
        .await
        .is_empty());

    let when = decision.decided_at.to_rfc3339().replace('+', "%2B");
    let line = format!("/api/decisions/timeline?from={when}&to={when}");
    let line: Vec<DecisionTimelineEntry> = screens.reads(&line).await;
    assert_eq!(
        line.iter()
            .map(|entry| entry.decision.id)
            .collect::<Vec<_>>(),
        [id]
    );

    // The conversations about it.
    let on = json!({"target_type": "decision", "target_id": id});
    let anchors = format!("/api/chat/sessions/{}/anchors", talk.id);
    screens.changes("POST", &anchors, Some(on)).await;
    let about = format!("/api/chat/anchored-sessions?target_type=decision&target_id={id}&limit=20");
    let about: AnchoredPage = screens.reads(&about).await;
    assert_eq!(about.items[0].session.id, talk.id);
    assert_eq!((about.items.len(), about.next_cursor), (1, None));

    screens.changes("DELETE", &one, None).await;
    assert_eq!(
        screens.ask("GET", &one, None).await.0,
        StatusCode::NOT_FOUND
    );
}

#[derive(Deserialize)]
struct Counted<T> {
    items: Vec<T>,
    total: usize,
}

#[tokio::test]
async fn the_notes_are_read_and_written_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project) = (test_workspace(), test_project_named("alpha"));
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let joined = graph.add_project_to_workspace(workspace.id, project.id);
    joined.await.unwrap();
    let screens = Screens::on(graph).await;

    let written = |content: &str| NoteWritten {
        project_id: Some(project.id),
        note_type: NoteType::Gotcha,
        content: content.to_string(),
        importance: None,
        tags: Some(vec!["graph".into()]),
    };
    let note: NoteSeen = screens
        .writes("/api/notes", written("the lock is held"))
        .await;
    assert_eq!(
        (note.importance, note.status),
        (NoteImportance::Medium, NoteStatus::Active)
    );
    assert_eq!(note.changes[0].change_type, "created");
    let one = format!("/api/notes/{}", note.id);

    // The list, whole and through its filters.
    let list = format!(
        "/api/notes?workspace_slug={}&offset=0&limit=50",
        workspace.slug
    );
    for (more, found) in [
        ("", 1),
        ("&note_type=gotcha&status=active", 1),
        ("&note_type=tip", 0),
    ] {
        let page: Counted<NoteSeen> = screens.reads(&format!("{list}{more}")).await;
        assert_eq!((page.items.len(), page.total), (found, found), "{more}");
    }
    // A provider without a snapshot witness leaves the old JSON unchanged.
    let old: serde_json::Value = screens.reads(&list).await;
    let opted: serde_json::Value = screens.reads(&format!("{list}&snapshot=true")).await;
    assert!(old.get("revision").is_none());
    assert_eq!(old, opted);
    let alike = format!(
        "/api/notes/search-semantic?query=lock&workspace_slug={}&limit=20",
        workspace.slug
    );
    screens.reads::<Vec<NoteFound>>(&alike).await;

    // What becomes of one.
    let change = NoteChanged {
        importance: Some(NoteImportance::Critical),
        status: Some(NoteStatus::NeedsReview),
        ..Default::default()
    };
    screens
        .changes("PATCH", &one, Some(serde_json::to_value(change).unwrap()))
        .await;
    let changed: NoteSeen = screens.reads(&one).await;
    assert_eq!(
        (changed.importance, changed.status),
        (NoteImportance::Critical, NoteStatus::NeedsReview)
    );
    assert_eq!(changed.content, note.content);
    screens
        .changes("POST", &format!("{one}/confirm"), None)
        .await;
    assert_eq!(
        screens.reads::<NoteSeen>(&one).await.status,
        NoteStatus::Active
    );

    let link = json!({"entity_type": "project", "entity_id": project.id});
    screens
        .changes("POST", &format!("{one}/links"), Some(link))
        .await;
    let around = format!(
        "/api/notes/context?entity_type=project&entity_id={}&max_depth=2",
        project.id
    );
    let around: NotesAround = screens.reads(&around).await;
    assert!(around.direct_notes.iter().any(|it| it.id == note.id));
    screens
        .changes(
            "DELETE",
            &format!("{one}/links/project/{}", project.id),
            None,
        )
        .await;

    let better: NoteSeen = screens
        .writes(&format!("{one}/supersede"), written("one writer"))
        .await;
    assert_eq!(better.supersedes, Some(note.id));
    assert_eq!(
        screens.reads::<NoteSeen>(&one).await.superseded_by,
        Some(better.id)
    );
    let one = format!("/api/notes/{}", better.id);
    let reason = NoteInvalidated {
        reason: "the lock is gone".into(),
    };
    let gone: NoteSeen = screens.writes(&format!("{one}/invalidate"), reason).await;
    assert_eq!(gone.status, NoteStatus::Obsolete);
    screens.changes("DELETE", &one, None).await;
    assert_eq!(
        screens.ask("GET", &one, None).await.0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn the_proposals_and_the_documents_are_read_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project) = (test_workspace(), test_project_named("Atelier"));
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let its = graph.add_project_to_workspace(workspace.id, project.id);
    its.await.unwrap();
    let document = Document {
        id: uuid::Uuid::new_v4(),
        filename: "budget.xlsx".into(),
        format: DocumentFormat::Xlsx,
        sha256: "0".repeat(64),
        size_bytes: 2048,
        page_count: 0,
        chunk_count: 0,
        warnings: Vec::new(),
        created_at: chrono::Utc::now(),
        project_id: Some(project.id),
        session_id: None,
        extracted: true,
        mime_type: None,
    };
    graph.create_document(&document, &[]).await.unwrap();
    let screens = Screens::on(graph).await;
    let of = format!("workspace_slug={}&offset=0&limit=50", workspace.slug);

    // A proposal goes on by what the server says can come next, from a list as from its page.
    let sections = json!([{"title": "Why", "content": "it is slow"}]);
    let asked = json!({"title": "A cache", "sections": sections, "project_id": project.id});
    let rfc: RfcSeen = screens.writes("/api/rfcs", asked).await;
    let list = format!("/api/rfcs?{of}&transitions=true&status=draft&search=slow");
    let page: Counted<RfcSeen> = screens.reads(&list).await;
    assert_eq!((page.total, &page.items), (1, &vec![rfc.clone()]));
    let ways = rfc.available_transitions.unwrap();
    assert_eq!(ways[0].trigger, "propose");
    let goes = RfcGoes {
        action: ways[0].trigger.clone(),
    };
    let one = format!("/api/rfcs/{}", rfc.id);
    let went: RfcSeen = screens.writes(&format!("{one}/transition"), goes).await;
    assert_eq!(went.status, RfcStatus::Proposed);
    assert_eq!(screens.reads::<RfcSeen>(&one).await, went);

    let page: Counted<Document> = screens.reads(&format!("/api/documents?{of}")).await;
    assert_eq!((page.total, page.items), (1, vec![document.clone()]));
    let other = format!("/api/documents?{of}&search=plan");
    assert_eq!(screens.reads::<Counted<Document>>(&other).await.total, 0);
}

#[tokio::test]
async fn the_tasks_are_read_and_changed_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project) = (test_workspace(), test_project_named("Atelier"));
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let its = graph.add_project_to_workspace(workspace.id, project.id);
    its.await.unwrap();
    let screens = Screens::on(graph.clone()).await;
    let plan = json!({"title": "Locks", "description": "one writer", "project_id": project.id});
    let plan: Value = screens.writes("/api/plans", plan).await;
    let plan: uuid::Uuid = plan["id"].as_str().unwrap().parse().unwrap();
    let new =
        |title: &str| json!({"title": title, "description": "one", "priority": 8, "tags": ["io"]});
    let tasks = format!("/api/plans/{plan}/tasks");
    let (first, task): (TaskSeen, TaskSeen) = (
        screens.writes(&tasks, new("first")).await,
        screens.writes(&tasks, new("then")).await,
    );
    let one = format!("/api/tasks/{}", task.id);

    // The list, and the columns of the board.
    let of = format!("workspace_slug={}&offset=0&limit=50", workspace.slug);
    for (more, found) in [
        (String::new(), 2),
        ("&status=pending".into(), 2),
        ("&status=blocked".into(), 0),
        (format!("&project_id={}", project.id), 2),
        (format!("&plan_id={plan}"), 2),
    ] {
        let list = format!("/api/tasks?{of}{more}");
        let page: Counted<TaskListed> = screens.reads(&list).await;
        assert_eq!((page.items.len(), page.total), (found, found), "{more}");
        assert!(page.items.iter().all(|it| it.plan_title == "Locks"));
    }

    // Where it is, and what it waits for.
    let place: TaskPlace = screens.reads(&format!("{one}/plan")).await;
    assert_eq!((place.plan_id, &*place.plan_title), (plan, "Locks"));
    assert_eq!(place.project.unwrap().slug, project.slug);
    let waits = AddDependenciesRequest {
        depends_on: vec![first.id],
    };
    screens
        .changes("POST", &format!("{one}/dependencies"), sent(&waits))
        .await;
    let waits: Vec<TaskSeen> = screens.reads(&format!("{one}/blockers")).await;
    assert_eq!(waits[0].id, first.id);
    let blocking = format!("/api/tasks/{}/blocking", first.id);
    let waited: Vec<TaskSeen> = screens.reads(&blocking).await;
    assert_eq!(waited[0].id, task.id);

    // Its steps, its decisions, its commits.
    let step = AddStepRequest {
        description: "take it".into(),
        verification: None,
    };
    let step: StepSeen = screens.writes(&format!("{one}/steps"), step).await;
    let done = UpdateStepRequest {
        status: Some(StepStatus::Completed),
        ..Default::default()
    };
    let at = format!("/api/steps/{}", step.id);
    screens.changes("PATCH", &at, sent(&done)).await;
    let decided = CreateDecisionRequest {
        description: "One lock".into(),
        rationale: "two would wait for each other".into(),
        alternatives: Some(vec!["two".into()]),
        chosen_option: Some("one".into()),
        run_id: None,
    };
    screens
        .changes("POST", &format!("{one}/decisions"), sent(&decided))
        .await;
    let hash = "a".repeat(40);
    let commit = json!({"hash": hash, "message": "one lock", "author": "me", "timestamp": chrono::Utc::now()});
    screens.changes("POST", "/api/commits", Some(commit)).await;
    let link = LinkCommitRequest {
        commit_hash: hash.clone(),
    };
    screens
        .changes("POST", &format!("{one}/commits"), sent(&link))
        .await;
    let commits: Vec<CommitSeen> = screens.reads(&format!("{one}/commits")).await;
    assert_eq!(commits[0].hash, hash);
    screens
        .reads::<Vec<WorkedOn>>(&format!("{one}/sessions"))
        .await;
    screens
        .reads::<Vec<ModelAlias>>("/api/chat/model-aliases")
        .await;

    let change = UpdateTaskRequest {
        status: Some(TaskStatus::InProgress),
        tags: Some(Vec::new()),
        ..Default::default()
    };
    screens.changes("PATCH", &one, sent(&change)).await;
    let whole: TaskWhole = screens.reads(&one).await;
    assert_eq!(whole.task.status, TaskStatus::InProgress);
    assert_eq!((whole.task.title, whole.task.tags), (task.title, vec![]));
    assert_eq!(whole.steps[0].status, StepStatus::Completed);
    assert_eq!(whole.decisions[0].description, "One lock");
    assert_eq!(whole.depends_on, [first.id]);
    screens.changes("DELETE", &one, None).await;
    assert_eq!(
        screens.ask("GET", &one, None).await.0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn the_plans_are_read_and_changed_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project) = (test_workspace(), test_project_named("Atelier"));
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let its = graph.add_project_to_workspace(workspace.id, project.id);
    its.await.unwrap();
    let screens = Screens::on(graph.clone()).await;

    let new = CreatePlanRequest {
        title: "Locks".into(),
        description: "one writer".into(),
        priority: Some(8),
        constraints: None,
        project_id: Some(project.id),
    };
    let plan: PlanSeen = screens.writes("/api/plans", new).await;
    assert_eq!((plan.status, plan.priority), (PlanStatus::Draft, 8));
    let one = format!("/api/plans/{}", plan.id);

    // The list, and the columns of the board.
    let of = format!("workspace_slug={}&offset=0&limit=50", workspace.slug);
    for (more, found) in [
        (String::new(), 1),
        ("&status=draft".into(), 1),
        ("&status=approved".into(), 0),
        ("&search=lock".into(), 1),
        (format!("&project_id={}", project.id), 1),
    ] {
        let page: Counted<PlanSeen> = screens.reads(&format!("/api/plans?{of}{more}")).await;
        assert_eq!((page.items.len(), page.total), (found, found), "{more}");
    }

    // Its tasks, how far they are, and what they are held to.
    let task = CreateTaskRequest {
        description: "take it".into(),
        tags: Some(vec!["io".into()]),
        ..Default::default()
    };
    let task: TaskSeen = screens.writes(&format!("{one}/tasks"), task).await;
    let done = UpdateTaskRequest {
        status: Some(TaskStatus::Completed),
        ..Default::default()
    };
    let at = format!("/api/tasks/{}", task.id);
    screens.changes("PATCH", &at, sent(&done)).await;
    let counted = format!("/api/progress?kind=plan&ids={}", plan.id);
    let counted: HashMap<uuid::Uuid, TasksDone> = screens.reads(&counted).await;
    let (total, completed) = (1, 1);
    assert_eq!(counted[&plan.id], TasksDone { total, completed });
    let opinion = CreateFeedbackRequest {
        target_type: FeedbackTarget::Task,
        target_id: task.id,
        score: 1.0,
        comment: None,
        project_id: Some(project.id),
        session_id: None,
    };
    screens
        .changes("POST", "/api/feedback", sent(&opinion))
        .await;
    let held = |to: &str| AddConstraintRequest {
        constraint_type: ConstraintType::Performance,
        description: to.into(),
        enforced_by: Some("the bench".into()),
    };
    let at = format!("{one}/constraints");
    let constraint: ConstraintSeen = screens.writes(&at, held("10 ms")).await;
    let at = format!("/api/constraints/{}", constraint.id);
    screens.changes("PATCH", &at, sent(&held("5 ms"))).await;
    screens
        .reads::<Vec<CommitSeen>>(&format!("{one}/commits"))
        .await;

    // Its words, where it stands, and what it is for.
    let changed = UpdatePlanFullRequest {
        fields: UpdatePlanRequest {
            title: Some("One lock".into()),
            ..Default::default()
        },
        status: None,
    };
    screens.changes("PATCH", &one, sent(&changed)).await;
    let approved = UpdatePlanFullRequest {
        status: Some(PlanStatus::Approved),
        ..Default::default()
    };
    screens.changes("PATCH", &one, sent(&approved)).await;
    let whole: PlanWhole = screens.reads(&one).await;
    assert_eq!(whole.plan.title, "One lock");
    assert_eq!(whole.plan.description, "one writer");
    assert_eq!(whole.plan.status, PlanStatus::Approved);
    assert_eq!(whole.tasks[0].task.status, TaskStatus::Completed);
    assert_eq!(whole.constraints[0].description, "5 ms");
    let its = format!("{one}/project");
    screens.changes("DELETE", &its, None).await;
    let to = LinkPlanToProjectRequest {
        project_id: project.id,
    };
    screens.changes("PUT", &its, sent(&to)).await;
    screens.changes("DELETE", &at, None).await;
    screens.changes("DELETE", &one, None).await;
    let (gone, _) = screens.ask("GET", &one, None).await;
    assert_eq!(gone, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_projects_are_read_and_changed_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    let screens = Screens::on(graph.clone()).await;

    // Created, then put in the workspace that one looks at.
    let new = CreateProjectRequest {
        name: "Summer party".into(),
        slug: Some("summer-party".into()),
        root_path: None,
        description: Some("eighty people".into()),
        profile: Some(ProjectProfile::Work),
    };
    let project: ProjectSeen = screens.writes("/api/projects", new).await;
    assert_eq!(project.profile, ProjectProfile::Work);
    let of_workspace = format!("/api/workspaces/{}/projects", workspace.slug);
    let put = AddProjectRequest {
        project_id: project.id.to_string(),
    };
    screens.changes("POST", &of_workspace, sent(&put)).await;
    let all: Vec<ProjectSeen> = screens.reads(&of_workspace).await;
    assert_eq!(all[0].name, "Summer party");
    assert_eq!(all[0].description.as_deref(), Some("eighty people"));

    // Its page, and what is said of it.
    let one = "/api/projects/summer-party";
    let changed = UpdateProjectRequest {
        name: Some("Party".into()),
        description: Some(None),
        root_path: Some(String::new()),
        profile: Some(ProjectProfile::Work),
    };
    screens.changes("PATCH", one, sent(&changed)).await;
    let whole: ProjectWhole = screens.reads(one).await;
    assert_eq!((whole.file_count, whole.plan_count), (0, 0));
    assert_eq!(&*whole.project.name, "Party");
    assert_eq!(whole.project.description, None);
    let counted = format!("/api/progress?kind=project&ids={}", project.id);
    screens
        .reads::<HashMap<uuid::Uuid, TasksDone>>(&counted)
        .await;
    let known = format!("{one}/intelligence/summary");
    let known: KnownOfIt = screens.reads(&known).await;
    assert_eq!(known.code.files, 0);

    // Its code: this one has none. Whether it is watched.
    let read: Synced = screens.writes(&format!("{one}/sync"), ()).await;
    assert!(matches!(read, Synced::Read(read) if read.skipped_reason.is_some()));
    let watched: WatchStatus = screens.reads("/api/watch").await;
    assert_eq!(watched.watched_projects, []);

    // Its releases. One that comes out is dated.
    let due = "2027-06-21T00:00:00Z".parse().ok();
    let of_project = format!("/api/projects/{}/releases", project.id);
    let new = CreateReleaseRequest {
        version: "1".into(),
        target_date: due,
        ..Default::default()
    };
    let release: ReleaseSeen = screens.writes(&of_project, new).await;
    assert_eq!(release.status, ReleaseStatus::Planned);
    let out = UpdateReleaseRequest {
        status: Some(ReleaseStatus::Released),
        ..Default::default()
    };
    let at = format!("/api/releases/{}", release.id);
    screens.changes("PATCH", &at, sent(&out)).await;
    let page: Counted<ReleaseSeen> = screens.reads(&format!("{of_project}?limit=100")).await;
    assert!(page.items[0].released_at.is_some());
    screens.changes("DELETE", &at, None).await;

    screens.changes("DELETE", one, None).await;
    let (gone, _) = screens.ask("GET", one, None).await;
    assert_eq!(gone, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_objectives_are_read_and_changed_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project, plan) = (test_workspace(), test_project(), test_plan());
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    graph
        .add_project_to_workspace(workspace.id, project.id)
        .await
        .unwrap();
    graph.create_plan(&plan).await.unwrap();
    let task = test_task();
    graph.create_task(plan.id, &task).await.unwrap();
    let screens = Screens::on(graph.clone()).await;

    // One for the whole workspace, one for a project.
    let due = "2027-06-21T00:00:00Z".parse().ok();
    let new = CreateWorkspaceMilestoneRequest {
        title: "Launch".into(),
        description: Some("everybody".into()),
        target_date: due,
        tags: vec!["spring".into()],
    };
    let of_workspace = format!("/api/workspaces/{}/milestones", workspace.slug);
    let shared: ObjectiveSeen = screens.writes(&of_workspace, new).await;
    assert_eq!((shared.project_id, shared.target_date), (None, due));
    assert_eq!(shared.tags, ["spring"]);
    let new = CreateMilestoneRequest {
        title: "Beta".into(),
        ..Default::default()
    };
    let of_project = format!("/api/projects/{}/milestones", project.id);
    let own: ObjectiveSeen = screens.writes(&of_project, new).await;
    assert_eq!(own.project_id, Some(project.id));

    // The list, by whose they are, and how far they are.
    let all = format!("/api/workspaces/{}/objectives", workspace.slug);
    let page: Counted<ObjectiveSeen> = screens.reads(&format!("{all}?limit=50")).await;
    assert_eq!((page.total, page.items[0].id), (2, shared.id));
    for (whose, id) in [
        ("of=workspace".to_string(), shared.id),
        (format!("project_id={}", project.id), own.id),
    ] {
        let page: Counted<ObjectiveSeen> = screens.reads(&format!("{all}?{whose}")).await;
        assert_eq!((page.total, page.items[0].id), (1, id));
    }
    for (kind, id) in [("milestone", own.id), ("workspace_milestone", shared.id)] {
        let at = format!("/api/progress?kind={kind}&ids={id}");
        screens.reads::<HashMap<uuid::Uuid, TasksDone>>(&at).await;
    }

    // The page of each: its plans, that one links and unlinks, and what the plan says of it.
    let link = AddPlanRequest {
        plan_id: plan.id.to_string(),
    };
    let at_own = format!("/api/milestones/{}", own.id);
    let at_shared = format!("/api/workspace-milestones/{}", shared.id);
    for at in [&at_own, &at_shared] {
        let to = format!("{at}/plans");
        screens.changes("POST", &to, sent(&link)).await;
    }
    let whole = format!("{at_own}?include_tasks=false");
    let whole: ObjectiveOfProject = screens.reads(&whole).await;
    assert_eq!((whole.milestone.id, whole.progress.total), (own.id, 1));
    let page: ObjectiveOfWorkspace = screens.reads(&at_shared).await;
    assert_eq!((page.milestone.id, &page.plans), (shared.id, &whole.plans));
    assert!(page.plans[0].linked);
    assert_eq!((page.plans[0].id, page.plans[0].tasks.len()), (plan.id, 1));
    let toward = format!("/api/plans/{}/objectives", plan.id);
    assert_eq!(screens.reads::<Vec<ObjectiveSeen>>(&toward).await.len(), 2);
    let unlink = format!("{at_shared}/plans/{}", plan.id);
    screens.changes("DELETE", &unlink, None).await;
    let page: ObjectiveOfWorkspace = screens.reads(&at_shared).await;
    assert_eq!(page.plans, []);

    // The page of a task: the objectives where it was put by itself, and not those of its plan.
    let toward = format!("/api/tasks/{}/objectives", task.id);
    assert_eq!(screens.reads::<Vec<ObjectiveSeen>>(&toward).await, []);
    let put = AddTaskRequest {
        task_id: task.id.to_string(),
    };
    for (at, id) in [(&at_own, own.id), (&at_shared, shared.id)] {
        screens
            .changes("POST", &format!("{at}/tasks"), sent(&put))
            .await;
        let its: Vec<ObjectiveSeen> = screens.reads(&toward).await;
        assert_eq!(its.iter().map(|it| it.id).collect::<Vec<_>>(), [id]);
        let one_less = format!("{at}/tasks/{}", task.id);
        screens.changes("DELETE", &one_less, None).await;
        assert_eq!(screens.reads::<Vec<ObjectiveSeen>>(&toward).await, []);
    }

    // One that ends is dated. It goes on again, and nobody waits for a day any more.
    for (id, at) in [(own.id, &at_own), (shared.id, &at_shared)] {
        let is_now = |status: MilestoneStatus| UpdateMilestoneRequest {
            status: Some(status),
            ..Default::default()
        };
        let ends = is_now(MilestoneStatus::Completed);
        screens.changes("PATCH", at, sent(&ends)).await;
        let page: Counted<ObjectiveSeen> = screens.reads(&all).await;
        let last = page.items.last().unwrap();
        assert_eq!((last.id, last.closed_at.is_some()), (id, true));
        let goes_on = UpdateMilestoneRequest {
            target_date: DateChange::Taken,
            title: Some("Again".into()),
            ..is_now(MilestoneStatus::InProgress)
        };
        screens.changes("PATCH", at, sent(&goes_on)).await;
        let page: Counted<ObjectiveSeen> = screens.reads(&all).await;
        let it = page.items.iter().find(|it| it.id == id).unwrap();
        assert_eq!((it.closed_at, it.target_date), (None, None));
        assert_eq!(it.title, "Again");
        screens.changes("DELETE", at, None).await;
    }
    let page: Counted<ObjectiveSeen> = screens.reads(&all).await;
    assert_eq!(page.total, 0);
}

#[tokio::test]
async fn the_day_is_read_and_ordered_as_the_screens_do() {
    let graph = Arc::new(MockGraphStore::new());
    let (workspace, project, mut plan) = (test_workspace(), test_project(), test_plan());
    plan.project_id = Some(project.id);
    plan.status = PlanStatus::InProgress;
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    let joined = graph.add_project_to_workspace(workspace.id, project.id);
    joined.await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    let [first, second] = [test_task(), test_task()];
    for task in [&first, &second] {
        graph.create_task(plan.id, task).await.unwrap();
    }
    let screens = Screens::on(graph).await;

    // What can be started: the next task of each plan in progress.
    let plans = format!(
        "/api/plans?workspace_slug={}&status=in_progress&sort_by=priority&limit=20",
        workspace.slug
    );
    let plans: PageOf<PlanSeen> = screens.reads(&plans).await;
    assert_eq!(plans.items[0].id, plan.id);
    let next = format!("/api/plans/{}/next-task", plan.id);
    let next: Option<TaskSeen> = screens.reads(&next).await;
    assert!([first.id, second.id].contains(&next.unwrap().id));

    // They are put in the day one by one, then in the order that one wants, and taken out of it.
    let (at, day) = ("/api/day-plan", "2026-12-27");
    let ids = |day: Day| {
        let mut tasks = day.tasks;
        tasks.sort_by_key(|it| it.order);
        tasks.into_iter().map(|it| it.id).collect::<Vec<_>>()
    };
    let of_the_day = format!("{at}?date={day}");
    for task in [&first, &second] {
        let one_more = format!("{at}/tasks/{}?date={day}", task.id);
        screens.changes("POST", &one_more, None).await;
    }
    let read: Day = screens.reads(&of_the_day).await;
    assert_eq!(
        (read.date.as_str(), ids(read.clone())),
        (day, vec![first.id, second.id])
    );
    let order = SetDay {
        date: day.to_string(),
        ids: vec![second.id, first.id],
    };
    screens.changes("PUT", at, sent(&order)).await;
    assert_eq!(ids(screens.reads(&of_the_day).await), order.ids);
    let one_less = format!("{at}/tasks/{}?date={day}", second.id);
    screens.changes("DELETE", &one_less, None).await;
    assert_eq!(ids(screens.reads(&of_the_day).await), [first.id]);
}
