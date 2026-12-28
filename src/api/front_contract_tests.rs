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

mod skills;

/// What a screen sends.
fn sent(with: &impl serde::Serialize) -> Option<Value> {
    Some(serde_json::to_value(with).unwrap())
}

#[cfg(feature = "obrain-backend")]
mod providers;

struct Screens(axum::Router, String);

impl Screens {
    fn new(router: axum::Router) -> Self {
        Self(router, test_bearer_token())
    }

    /// One account, for as long as they are looked at.
    async fn on(graph: Arc<MockGraphStore>) -> Self {
        Self::new(router_with_auth(graph).await)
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
    assert_eq!(
        whole.constraints[0].enforced_by.as_deref(),
        Some("the bench")
    );
    assert_eq!(
        whole.constraints[0].constraint_type,
        ConstraintType::Performance
    );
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

#[test]
fn the_three_forms_accept_calendar_days_and_instants_and_reject_invalid_dates() {
    use crate::modules::workspace_milestones::UpdateWorkspaceMilestoneRequest;
    use serde_json::from_value;

    let midnight = "2027-01-27T00:00:00Z".parse().unwrap();
    for date in ["2027-01-27", "2027-01-27T01:00:00+01:00"] {
        let milestone = json!({"title":"m","target_date":date});
        let release = json!({"version":"v1","target_date":date});
        let own: CreateMilestoneRequest = from_value(milestone.clone()).unwrap();
        let shared: CreateWorkspaceMilestoneRequest = from_value(milestone).unwrap();
        let version: CreateReleaseRequest = from_value(release).unwrap();
        assert_eq!(own.target_date, Some(midnight));
        assert_eq!(shared.target_date, Some(midnight));
        assert_eq!(version.target_date, Some(midnight));
    }
    for (patch, expected) in [
        (json!({}), DateChange::Left),
        (json!({"target_date":null}), DateChange::Left),
        (json!({"target_date":""}), DateChange::Taken),
        (
            json!({"target_date":"2027-01-27"}),
            DateChange::To(midnight),
        ),
        (
            json!({"target_date":"2027-01-27T00:00:00Z"}),
            DateChange::To(midnight),
        ),
    ] {
        let own: UpdateMilestoneRequest = from_value(patch.clone()).unwrap();
        let shared: UpdateWorkspaceMilestoneRequest = from_value(patch.clone()).unwrap();
        let version: UpdateReleaseRequest = from_value(patch).unwrap();
        assert_eq!(own.target_date, expected);
        assert_eq!(shared.target_date, expected);
        assert_eq!(version.target_date, expected);
    }
    let invalid = "2027-02-30";
    let milestone = json!({"title":"m","target_date":invalid});
    let release = json!({"version":"v1","target_date":invalid});
    assert!(from_value::<CreateMilestoneRequest>(milestone.clone()).is_err());
    assert!(from_value::<CreateWorkspaceMilestoneRequest>(milestone).is_err());
    assert!(from_value::<CreateReleaseRequest>(release).is_err());
    let patch = json!({"target_date":invalid});
    assert!(from_value::<UpdateMilestoneRequest>(patch.clone()).is_err());
    assert!(from_value::<UpdateWorkspaceMilestoneRequest>(patch.clone()).is_err());
    assert!(from_value::<UpdateReleaseRequest>(patch).is_err());
}

#[tokio::test]
async fn verdicts_follow_the_task_even_after_adding_another_default_to_its_plan() {
    let graph = Arc::new(MockGraphStore::new());
    let execution = test_project_named("execution");
    let primary = test_project_named("primary");
    graph.create_project(&execution).await.unwrap();
    graph.create_project(&primary).await.unwrap();
    let screens = Screens::on(graph).await;
    let p: PlanSeen = screens
        .writes(
            "/api/plans",
            json!({
                "title":"two projects","description":"feedback","project_id":execution.id
            }),
        )
        .await;
    let path = format!("/api/plans/{}", p.id);
    let t: TaskSeen = screens
        .writes(&format!("{path}/tasks"), json!({"description":"review"}))
        .await;
    let target = format!("/api/tasks/{}/execution-project", t.id);
    screens
        .changes("PUT", &target, Some(json!({"project_id": execution.id})))
        .await;
    screens
        .changes(
            "PUT",
            &format!("{path}/project"),
            Some(json!({"project_id": primary.id})),
        )
        .await;
    // A task-specific choice overrides the last project added to the plan.
    // A stale client must never charge that project for a different task.
    let feedback = "/api/feedback";
    let history = format!("{feedback}?target_type=task&target_id={}", t.id);
    let before: Value = screens.reads(&history).await;
    let mut vote = json!({
        "target_type": "task", "target_id": t.id, "score": 1.0, "project_id": primary.id
    });
    let (status, _) = screens.ask("POST", feedback, Some(vote.clone())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(screens.reads::<Value>(&history).await, before);
    vote.as_object_mut().unwrap().remove("project_id");
    let accepted: Value = screens.writes(feedback, vote).await;
    assert_eq!(accepted["project_id"], json!(execution.id));
    let recorded: Value = screens.reads(&history).await;
    assert_eq!(recorded[0]["project_id"], json!(execution.id));
    let task_path = format!("/api/tasks/{}", t.id);
    screens
        .changes("PATCH", &task_path, Some(json!({"status":"completed"})))
        .await;
    let both: Vec<Value> = screens.reads(&history).await;
    assert_eq!(both.len(), 2);
    assert_eq!(both[0]["project_id"], json!(execution.id));
    assert_ne!(both[0]["id"], both[1]["id"]);
    assert_eq!(both[1], recorded[0]);
}

/// The same checked-in JSON is consumed by the React service tests. These are
/// real handler requests; neither a successful decode nor an echo is enough.
fn form_cases() -> Value {
    serde_json::from_str(include_str!("../../tests/fixtures/form-contract.json")).unwrap()
}

#[tokio::test]
async fn the_form_constraint_contract_rejects_lost_fields() {
    let graph = Arc::new(MockGraphStore::new());
    let screens = Screens::on(graph).await;
    let p: PlanSeen = screens
        .writes(
            "/api/plans",
            json!({
                "title":"oracle", "description":"form contracts"
            }),
        )
        .await;
    let at = format!("/api/plans/{}/constraints", p.id);
    let cases = form_cases();
    let mut stale = cases["constraint"].clone();
    stale["severity"] = json!("critical");
    let (status, _) = screens.ask("POST", &at, Some(stale)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(screens.reads::<Vec<ConstraintSeen>>(&at).await.is_empty());

    let react: ConstraintSeen = screens.writes(&at, &cases["constraint"]).await;
    let leptos: AddConstraintRequest = serde_json::from_value(cases["constraint"].clone()).unwrap();
    let leptos: ConstraintSeen = screens.writes(&at, leptos).await;
    assert_eq!(react.constraint_type, leptos.constraint_type);
    assert_eq!(react.description, leptos.description);
    assert_eq!(react.enforced_by, leptos.enforced_by);
    let one = format!("/api/constraints/{}", react.id);
    let (status, _) = screens
        .ask("PATCH", &one, Some(json!({"severity":"high"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(screens.reads::<ConstraintSeen>(&one).await, react);

    screens
        .changes("PATCH", &one, Some(cases["constraint_clear"].clone()))
        .await;
    // The persistent backend returns None for the empty-string clear token.
    // MockGraphStore is not used as a proof of that storage normalization.
    let one = screens.reads::<ConstraintSeen>(&one).await;
    assert!(one.enforced_by.as_deref().unwrap_or("").is_empty());
}

#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn form_contract_on_obrain_survives_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let cases = form_cases();
    let (plan, constraint, kept, first, task, note, milestone, release, workspace_milestone);
    {
        let graph = Arc::new(ObrainGraphStore::open(&path, Creation::Permise).unwrap());
        let project = test_project_named("form-oracle");
        let workspace = test_workspace();
        graph.create_project(&project).await.unwrap();
        graph.create_workspace(&workspace).await.unwrap();
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        let p: PlanSeen = screens
            .writes(
                "/api/plans",
                json!({
                    "title":"oracle", "description":"form contracts"
                }),
            )
            .await;
        plan = p.id;

        let at = format!("/api/plans/{plan}/constraints");
        let c: ConstraintSeen = screens.writes(&at, &cases["constraint"]).await;
        constraint = c.id;
        let l: AddConstraintRequest = serde_json::from_value(cases["constraint"].clone()).unwrap();
        let c2: ConstraintSeen = screens.writes(&at, l).await;
        kept = c2.id;
        assert_eq!(c.enforced_by, c2.enforced_by);
        let one = format!("/api/constraints/{constraint}");
        assert_eq!(screens.reads::<ConstraintSeen>(&one).await, c);
        assert_eq!(
            graph
                .get_constraint(constraint)
                .await
                .unwrap()
                .unwrap()
                .enforced_by,
            c.enforced_by
        );
        screens
            .changes("PATCH", &one, Some(cases["constraint_clear"].clone()))
            .await;
        assert_eq!(
            screens.reads::<ConstraintSeen>(&one).await.enforced_by,
            None
        );

        let at = format!("/api/plans/{plan}/tasks");
        let a: TaskSeen = screens.writes(&at, json!({"description": "first"})).await;
        first = a.id;
        let t: TaskSeen = screens
            .writes(
                &at,
                json!({"description":"second", "tags":["old"], "depends_on":[first]}),
            )
            .await;
        task = t.id;
        let one = format!("/api/tasks/{task}");
        let before: TaskWhole = screens.reads(&one).await;
        assert_eq!(before.depends_on, vec![first]);
        assert_eq!(before.task.tags, vec!["old".to_string()]);
        screens
            .changes("PATCH", &one, Some(cases["task_tags_clear"].clone()))
            .await;
        // Seed an existing override, exactly at the real settings store used by Task::run_on.
        graph
            .put_llm_setting(&format!("task:{task}"), "model_alias", "test-alias")
            .await
            .unwrap();
        assert_eq!(
            screens
                .reads::<TaskWhole>(&one)
                .await
                .task
                .model_alias
                .as_deref(),
            Some("test-alias")
        );
        screens
            .changes("PATCH", &one, Some(cases["model_alias_clear"].clone()))
            .await;
        let updated: TaskWhole = screens.reads(&one).await;
        assert!(updated.task.tags.is_empty());
        assert_eq!(updated.task.model_alias, None);

        let saved: Value = screens.writes("/api/notes", &cases["note_global"]).await;
        note = saved["id"].as_str().unwrap().parse::<uuid::Uuid>().unwrap();
        assert!(saved["project_id"].is_null());
        let commit: Value = screens.writes("/api/commits", &cases["commit"]).await;
        assert_eq!(commit["hash"], cases["commit"]["hash"]);

        let m: Value = screens
            .writes(
                &format!("/api/projects/{}/milestones", project.id),
                json!({"title":"milestone", "target_date":"2027-01-27T00:00:00Z"}),
            )
            .await;
        milestone = m["id"].as_str().unwrap().parse::<uuid::Uuid>().unwrap();
        let r: Value = screens
            .writes(
                &format!("/api/projects/{}/releases", project.id),
                json!({"version":"v1", "target_date":"2027-01-27T00:00:00Z"}),
            )
            .await;
        release = r["id"].as_str().unwrap().parse::<uuid::Uuid>().unwrap();
        let w: Value = screens
            .writes(
                &format!("/api/workspaces/{}/milestones", workspace.slug),
                json!({"title":"workspace milestone", "target_date":"2027-01-27"}),
            )
            .await;
        workspace_milestone = w["id"].as_str().unwrap().parse::<uuid::Uuid>().unwrap();

        for (at, body) in [
            (
                format!("/api/milestones/{milestone}"),
                json!({"target_date":"2027-01-28T00:00:00Z"}),
            ),
            (
                format!("/api/releases/{release}"),
                json!({"target_date":"2027-01-28T00:00:00Z"}),
            ),
            (
                format!("/api/workspace-milestones/{workspace_milestone}"),
                json!({"target_date":"2027-01-28T00:00:00Z"}),
            ),
        ] {
            screens.changes("PATCH", &at, Some(body)).await;
        }

        drop(screens);
        graph.close().await.unwrap();
    }
    {
        let graph = Arc::new(ObrainGraphStore::open(&path, Creation::Interdite).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        let whole: PlanWhole = screens.reads(&format!("/api/plans/{plan}")).await;
        assert_eq!(whole.constraints.len(), 2);
        let cleared = whole
            .constraints
            .iter()
            .find(|c| c.id == constraint)
            .unwrap();
        assert_eq!(cleared.enforced_by, None);
        let kept = whole.constraints.iter().find(|c| c.id == kept).unwrap();
        assert_eq!(
            kept.enforced_by.as_deref(),
            cases["constraint"]["enforced_by"].as_str()
        );
        assert_eq!(
            kept.description,
            cases["constraint"]["description"].as_str().unwrap()
        );
        let whole: TaskWhole = screens.reads(&format!("/api/tasks/{task}")).await;
        assert_eq!(whole.depends_on, vec![first]);
        assert!(whole.task.tags.is_empty());
        assert_eq!(whole.task.model_alias, None);
        assert_eq!(
            graph
                .get_llm_setting(&format!("task:{task}"), "model_alias")
                .await
                .unwrap(),
            None
        );
        let saved: Value = screens.reads(&format!("/api/notes/{note}")).await;
        assert!(saved["project_id"].is_null());
        assert_eq!(saved["content"], cases["note_global"]["content"]);
        let commit = graph
            .get_commit(cases["commit"]["hash"].as_str().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(commit.message, cases["commit"]["message"].as_str().unwrap());
        let expected = chrono::DateTime::parse_from_rfc3339("2027-01-28T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        assert_eq!(
            graph
                .get_milestone(milestone)
                .await
                .unwrap()
                .unwrap()
                .target_date,
            Some(expected)
        );
        assert_eq!(
            graph
                .get_release(release)
                .await
                .unwrap()
                .unwrap()
                .target_date,
            Some(expected)
        );
        assert_eq!(
            graph
                .get_workspace_milestone(workspace_milestone)
                .await
                .unwrap()
                .unwrap()
                .target_date,
            Some(expected)
        );

        screens
            .changes("DELETE", &format!("/api/constraints/{constraint}"), None)
            .await;
        drop(screens);
        graph.close().await.unwrap();
    }
    let graph = ObrainGraphStore::open(&path, Creation::Interdite).unwrap();
    assert!(graph.get_constraint(constraint).await.unwrap().is_none());
    assert_eq!(graph.get_plan_constraints(plan).await.unwrap().len(), 1);
    graph.close().await.unwrap();
}

/// A child process uses the same real HTTP router and filesystem backend as the
/// earlier contract test. No mock graph, no reused store, no live installation.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn multi_project_obrain_process_restart() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};
    use po_contract::plans::PlanProject;
    use po_contract::tasks::TaskExecutionProject;
    use std::{fs, io::Write, process::Command};
    use uuid::Uuid;

    let Ok(phase) = std::env::var("PO_FORM_TEST_CHILD_PHASE") else {
        for mode in ["clean", "abrupt"] {
            let tmp = tempfile::tempdir().unwrap();
            let exe = std::env::current_exe().unwrap();
            let module = module_path!().split_once("::").unwrap().1;
            let name = format!("{module}::multi_project_obrain_process_restart");
            for phase in [mode, "read-and-unlink", "read-deleted"] {
                let output = Command::new(&exe)
                    .args(["--exact", &name, "--nocapture"])
                    .env("PO_FORM_TEST_CHILD_PHASE", phase)
                    .env("PO_FORM_TEST_CHILD_DIR", tmp.path())
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{mode}/{phase}: {}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    tmp.path().join(format!("{phase}.done")).is_file(),
                    "child did not execute {mode}/{phase}"
                );
            }
        }
        return;
    };
    let dir = std::path::PathBuf::from(std::env::var_os("PO_FORM_TEST_CHILD_DIR").unwrap());
    assert!(dir.is_dir());
    let seed = phase == "clean" || phase == "abrupt";
    let graph = Arc::new(
        ObrainGraphStore::open(
            dir.join("base"),
            if seed {
                Creation::Permise
            } else {
                Creation::Interdite
            },
        )
        .unwrap(),
    );
    assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
    let mut state = mock_app_state();
    state.neo4j = graph.clone();
    let screens = Screens::new(router_over(state).await.0);
    let cases = form_cases();
    if seed {
        let w = test_workspace();
        let mut other = test_workspace();
        other.slug = "other-workspace".into();
        other.name = "Other workspace".into();
        graph.create_workspace(&w).await.unwrap();
        graph.create_workspace(&other).await.unwrap();
        let mut ids = Vec::new();
        for (i, name) in ["this", "this-harness", "obrain", "llama-obrain"]
            .iter()
            .enumerate()
        {
            let mut project = test_project_named(name);
            project.root_path = dir.join(name).to_string_lossy().into_owned();
            project.watch_enabled = false;
            graph.create_project(&project).await.unwrap();
            graph
                .add_project_to_workspace(if i < 2 { w.id } else { other.id }, project.id)
                .await
                .unwrap();
            ids.push(project.id);
        }
        let p: PlanSeen = screens.writes("/api/plans", json!({
            "title":"oracle cross-project", "description":"one plan, four projects", "project_id":ids[0]
        })).await;
        let at = format!("/api/plans/{}/project", p.id);
        for id in ids.iter().skip(1).chain(ids.last()) {
            screens
                .changes(
                    "PUT",
                    &at,
                    sent(&LinkPlanToProjectRequest { project_id: *id }),
                )
                .await;
        }
        let missing = Uuid::new_v4();
        let (status, _) = screens
            .ask("PUT", &at, Some(json!({"project_id":missing})))
            .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(screens.reads::<Vec<PlanProject>>(&at).await.len(), 4);
        let c: ConstraintSeen = screens
            .writes(
                &format!("/api/plans/{}/constraints", p.id),
                &cases["constraint"],
            )
            .await;
        let c_at = format!("/api/constraints/{}", c.id);
        screens
            .changes("PATCH", &c_at, Some(cases["constraint_clear"].clone()))
            .await;
        let t: TaskSeen = screens
            .writes(
                &format!("/api/plans/{}/tasks", p.id),
                json!({
                    "description":"persist before restart", "tags":["old"]
                }),
            )
            .await;
        screens
            .changes(
                "PATCH",
                &format!("/api/tasks/{}", t.id),
                Some(cases["task_tags_clear"].clone()),
            )
            .await;
        let target = format!("/api/tasks/{}/execution-project", t.id);
        let inherited: TaskExecutionProject = screens.reads(&target).await;
        assert_eq!(inherited.project_id, None);
        assert_eq!(inherited.effective_project_id, Some(ids[3]));

        // Each project has its own task, and the tasks form ONE dependency chain.
        let mut task_ids = vec![t.id];
        for i in 1..4 {
            let next: TaskSeen = screens
                .writes(
                    &format!("/api/plans/{}/tasks", p.id),
                    json!({
                        "title": format!("project task {i}"),
                        "description": "persist cross-project dependencies",
                        "depends_on": [task_ids[i - 1]]
                    }),
                )
                .await;
            task_ids.push(next.id);
        }
        let outside = test_project_named("outside");
        graph.create_project(&outside).await.unwrap();
        for (task, project) in task_ids.iter().zip(&ids) {
            let path = format!("/api/tasks/{task}/execution-project");
            for _ in 0..2 {
                screens
                    .changes("PUT", &path, Some(json!({"project_id":project})))
                    .await;
            }
            let (status, _) = screens
                .ask("PUT", &path, Some(json!({"project_id":outside.id})))
                .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let assigned: TaskExecutionProject = screens.reads(&path).await;
            assert_eq!(assigned.project_id, Some(*project));
            assert_eq!(assigned.effective_project_id, Some(*project));
            assert_eq!(assigned.projects.len(), 4);
            let place: TaskPlace = screens.reads(&format!("/api/tasks/{task}/plan")).await;
            assert_eq!(place.project.unwrap().id, *project);
        }
        graph
            .update_task_status(t.id, TaskStatus::InProgress)
            .await
            .unwrap();
        let (status, _) = screens.ask("DELETE", &target, None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        graph
            .update_task_status(t.id, TaskStatus::Pending)
            .await
            .unwrap();
        assert_eq!(
            screens
                .reads::<TaskExecutionProject>(&target)
                .await
                .project_id,
            Some(ids[0])
        );
        let record = json!({
            "plan":p.id,"constraint":c.id,"task":t.id,"tasks":task_ids,
            "projects":ids,"workspaces":[w.slug,other.slug]
        });
        let mut file = fs::File::create(dir.join("ids.json")).unwrap();
        file.write_all(record.to_string().as_bytes()).unwrap();
        file.sync_all().unwrap();
    } else {
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("ids.json")).unwrap()).unwrap();
        let plan: Uuid = serde_json::from_value(saved["plan"].clone()).unwrap();
        let ids: Vec<Uuid> = serde_json::from_value(saved["projects"].clone()).unwrap();
        let at = format!("/api/plans/{plan}/project");
        let p_at = format!("/api/plans/{plan}");
        let task_ids: Vec<Uuid> = serde_json::from_value(saved["tasks"].clone()).unwrap();
        let whole: PlanWhole = screens.reads(&p_at).await;
        if phase == "read-and-unlink" {
            let members = screens.reads::<Vec<PlanProject>>(&at).await;
            let mut actual: Vec<_> = members.iter().map(|p| p.id).collect();
            actual.sort();
            let mut expected = ids.clone();
            expected.sort();
            assert_eq!(actual, expected);
            assert_eq!(whole.plan.project_id, ids.last().copied());
            for (i, (task, project)) in task_ids.iter().zip(&ids).enumerate() {
                let target = format!("/api/tasks/{task}/execution-project");
                let assigned: TaskExecutionProject = screens.reads(&target).await;
                assert_eq!(assigned.project_id, Some(*project));
                assert_eq!(assigned.effective_project_id, Some(*project));
                let place: TaskPlace = screens.reads(&format!("/api/tasks/{task}/plan")).await;
                assert_eq!(place.project.unwrap().id, *project);
                assert_eq!(
                    graph.get_project_for_task(*task).await.unwrap().unwrap().id,
                    *project
                );
                let full: TaskWhole = screens.reads(&format!("/api/tasks/{task}")).await;
                assert_eq!(
                    full.depends_on,
                    if i == 0 {
                        vec![]
                    } else {
                        vec![task_ids[i - 1]]
                    }
                );
            }
            assert_eq!(whole.constraints.len(), 1);
            assert_eq!(whole.constraints[0].enforced_by, None);
            assert_eq!(whole.tasks.len(), 4);
            let cleared_task = whole
                .tasks
                .iter()
                .find(|it| it.task.id == task_ids[0])
                .unwrap();
            assert!(cleared_task.task.tags.is_empty());
            for id in &ids {
                let listed: Value = screens
                    .reads(&format!("/api/plans?project_id={id}&limit=1&offset=0"))
                    .await;
                assert_eq!(listed["total"], 1);
                assert_eq!(listed["items"][0]["id"], json!(plan));
            }
            for slug in saved["workspaces"].as_array().unwrap() {
                let slug = slug.as_str().unwrap();
                for offset in [0, 1] {
                    let path = format!(
                        "/api/plans?workspace_slug={slug}&limit=1&offset={offset}&search=oracle"
                    );
                    let listed: Value = screens.reads(&path).await;
                    assert_eq!(listed["total"], 1);
                    assert_eq!(
                        listed["items"].as_array().unwrap().len(),
                        if offset == 0 { 1 } else { 0 }
                    );
                }
            }
            // Legacy explicit clear is ALL links, never an edit-form blank.
            screens.changes("DELETE", &at, None).await;
            for (task, project) in task_ids.iter().zip(&ids) {
                let target = format!("/api/tasks/{task}/execution-project");
                let dangling: TaskExecutionProject = screens.reads(&target).await;
                assert_eq!(dangling.project_id, Some(*project));
                assert_eq!(dangling.effective_project_id, None);
                assert!(graph.get_project_for_task(*task).await.is_err());
                screens.changes("DELETE", &target, None).await;
            }
            screens
                .changes(
                    "DELETE",
                    &format!("/api/constraints/{}", saved["constraint"].as_str().unwrap()),
                    None,
                )
                .await;
            assert!(screens.reads::<Vec<PlanProject>>(&at).await.is_empty());
        } else {
            assert_eq!(phase, "read-deleted");
            for (i, task) in task_ids.iter().enumerate() {
                let target = format!("/api/tasks/{task}/execution-project");
                let cleared: TaskExecutionProject = screens.reads(&target).await;
                assert_eq!(cleared.project_id, None);
                assert_eq!(cleared.effective_project_id, None);
                assert!(graph.get_project_for_task(*task).await.unwrap().is_none());
                let full: TaskWhole = screens.reads(&format!("/api/tasks/{task}")).await;
                assert_eq!(
                    full.depends_on,
                    if i == 0 {
                        vec![]
                    } else {
                        vec![task_ids[i - 1]]
                    }
                );
            }
            assert!(screens.reads::<Vec<PlanProject>>(&at).await.is_empty());
            assert_eq!(whole.plan.project_id, None);
            assert!(whole.constraints.is_empty());
            assert_eq!(whole.tasks.len(), 4);
            for id in ids {
                let listed: Value = screens.reads(&format!("/api/plans?project_id={id}")).await;
                assert_eq!(listed["total"], 0);
            }
        }
    }
    if phase != "abrupt" {
        drop(screens);
        graph.close().await.unwrap();
    }
    let mut receipt = fs::File::create(dir.join(format!("{phase}.done"))).unwrap();
    receipt.write_all(b"checked\n").unwrap();
    receipt.sync_all().unwrap();
    if phase == "abrupt" {
        // Exit without Rust destructors, without calling close on the graph.
        std::process::exit(0);
    }
}

/// Writes 27–30 use the authenticated router. Three different processes create,
/// edit and read the same Obrain directory. No deployment job is started.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn environments_and_deployments_obrain_process_restart() {
    use crate::neo4j::models::{
        DeploymentMatrixEntry, DeploymentNode, DeploymentStatus, EnvironmentKind, EnvironmentNode,
    };
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};
    use chrono::SubsecRound;
    use std::{fs, path::PathBuf, process::Command};

    async fn check(
        screens: &Screens,
        graph: &ObrainGraphStore,
        env: &EnvironmentNode,
        deployment: &DeploymentNode,
    ) {
        let project = format!("/api/projects/{}", env.project_id);
        let at = format!("/api/environments/{}", env.id);
        let list: Vec<EnvironmentNode> = screens.reads(&format!("{project}/environments")).await;
        assert_eq!(list, std::slice::from_ref(env));
        assert_eq!(&screens.reads::<EnvironmentNode>(&at).await, env);
        let history: Counted<DeploymentNode> = screens
            .reads(&format!("{at}/deployments?offset=0&limit=20"))
            .await;
        assert_eq!(history.total, 1);
        assert_eq!(history.items, std::slice::from_ref(deployment));
        let matrix: Vec<DeploymentMatrixEntry> =
            screens.reads(&format!("{project}/deployment-matrix")).await;
        assert_eq!(matrix.len(), 1);
        assert_eq!(&matrix[0].environment, env);
        assert_eq!(matrix[0].latest_deployment.as_ref(), Some(deployment));
        assert_eq!(matrix[0].recent_statuses, [deployment.status]);
        assert_eq!(
            graph.get_environment(env.id).await.unwrap().as_ref(),
            Some(env)
        );
        assert_eq!(
            graph.get_deployment(deployment.id).await.unwrap().as_ref(),
            Some(deployment)
        );
    }

    let Ok(phase) = std::env::var("PO_ENV_FORM_PHASE") else {
        let temp = tempfile::tempdir().unwrap();
        let module = module_path!().split_once("::").unwrap().1;
        let name = format!("{module}::environments_and_deployments_obrain_process_restart");
        for phase in ["create", "edit", "read"] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &name, "--nocapture"])
                .env("PO_ENV_FORM_PHASE", phase)
                .env("PO_ENV_FORM_DIR", temp.path())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{phase}: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(temp.path().join(phase).is_file(), "child skipped {phase}");
        }
        return;
    };

    let dir = PathBuf::from(std::env::var_os("PO_ENV_FORM_DIR").unwrap());
    let mode = if phase == "create" {
        Creation::Permise
    } else {
        Creation::Interdite
    };
    let graph = Arc::new(ObrainGraphStore::open(dir.join("base"), mode).unwrap());
    assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
    let mut state = mock_app_state();
    state.neo4j = graph.clone();
    let screens = Screens::new(router_over(state).await.0);

    let (env, deployment) = if phase == "create" {
        let project = test_project_named("form-environments");
        graph.create_project(&project).await.unwrap();
        let at = format!("/api/projects/{}/environments", project.id);
        let input = json!({
            "name":"preview", "kind":"staging", "url":"https://preview.example.invalid",
            "description":"PO", "config":r#"{"port":8080}"#
        });
        let invalid = json!({"name":"preview","config":"{"});
        assert_eq!(
            screens.ask("POST", &at, Some(invalid)).await.0,
            StatusCode::BAD_REQUEST
        );

        // #27 and #29. Obrain stores these timestamps at microsecond precision.
        let mut env: EnvironmentNode = screens.writes(&at, &input).await;
        assert_eq!(env.project_id, project.id);
        assert_eq!(env.name, "preview");
        assert_eq!(env.kind, EnvironmentKind::Staging);
        assert_eq!(env.url.as_deref(), Some("https://preview.example.invalid"));
        assert_eq!(env.description.as_deref(), Some("PO"));
        assert_eq!(env.config.as_deref(), Some(r#"{"port":8080}"#));
        env.created_at = env.created_at.trunc_subsecs(6);
        assert_eq!(
            screens.ask("POST", &at, Some(input)).await.0,
            StatusCode::CONFLICT
        );
        let mut deployment: DeploymentNode = screens.writes(
            &format!("/api/environments/{}/deployments", env.id),
            json!({"version":"v1","commit_sha":"abc1234","status":"running","notes":"keep","created_by":"ui"}),
        ).await;
        assert_eq!(deployment.environment_id, env.id);
        assert_eq!(deployment.status, DeploymentStatus::Running);
        assert_eq!(deployment.version.as_deref(), Some("v1"));
        assert_eq!(deployment.commit_sha.as_deref(), Some("abc1234"));
        assert_eq!(deployment.notes.as_deref(), Some("keep"));
        assert_eq!(deployment.created_by, "ui");
        assert_eq!(deployment.finished_at, None);
        deployment.started_at = deployment.started_at.trunc_subsecs(6);
        (env, deployment)
    } else {
        let previous = if phase == "edit" { "create" } else { "edit" };
        let (mut env, mut deployment): (EnvironmentNode, DeploymentNode) =
            serde_json::from_slice(&fs::read(dir.join(previous)).unwrap()).unwrap();
        check(&screens, &graph, &env, &deployment).await;
        if phase == "edit" {
            // #28. Editing sends explicit empty strings to clear optional fields.
            let at = format!("/api/environments/{}", env.id);
            screens
                .changes(
                    "PATCH",
                    &at,
                    Some(json!({
                        "name":"beta","kind":"production","url":"","description":"web","config":""
                    })),
                )
                .await;
            env.name = "beta".into();
            env.kind = EnvironmentKind::Production;
            env.url = None;
            env.description = Some("web".into());
            env.config = None;

            // #30. A status-only edit preserves notes. Clearing notes preserves the finish time.
            let at = format!("/api/deployments/{}", deployment.id);
            let (code, body) = screens
                .ask("PATCH", &at, Some(json!({"status":"succeeded"})))
                .await;
            assert_eq!(code, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let finished: DeploymentNode = serde_json::from_slice(&body).unwrap();
            assert!(finished.finished_at.is_some());
            deployment.status = DeploymentStatus::Succeeded;
            deployment.finished_at = finished.finished_at;
            assert_eq!(finished, deployment);
            screens
                .changes("PATCH", &at, Some(json!({"notes":""})))
                .await;
            deployment.notes = None;
            let invalid = json!({"status":"not-a-status"});
            assert_eq!(
                screens.ask("PATCH", &at, Some(invalid)).await.0,
                StatusCode::BAD_REQUEST
            );
        } else {
            assert_eq!(phase, "read");
        }
        (env, deployment)
    };
    if phase != "read" {
        check(&screens, &graph, &env, &deployment).await;
    }
    drop(screens);
    graph.close().await.unwrap();
    // Expected values flow between test processes, never back into the store.
    fs::write(
        dir.join(phase),
        serde_json::to_vec(&(env, deployment)).unwrap(),
    )
    .unwrap();
}

#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn rfc_form_contract_on_obrain_survives_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};
    use std::path::Path;
    use uuid::Uuid;

    async fn open(path: &Path, mode: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, mode).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn submit(screens: &Screens, id: Option<Uuid>, body: Value) -> RfcSeen {
        let (method, at, expected) = match id {
            None => ("POST", "/api/rfcs".to_string(), StatusCode::CREATED),
            Some(id) => ("PATCH", format!("/api/rfcs/{id}"), StatusCode::OK),
        };
        let (status, response) = screens.ask(method, &at, Some(body)).await;
        assert_eq!(
            status,
            expected,
            "{method} {at}: {}",
            String::from_utf8_lossy(&response)
        );
        let answer: RfcSeen = serde_json::from_slice(&response).unwrap();
        if let Some(id) = id {
            assert_eq!(answer.id, id);
        }
        answer
    }

    fn assert_fields(actual: &RfcSeen, expected: &RfcSeen) {
        assert_eq!(actual.id, expected.id);
        assert_eq!(actual.title, expected.title);
        assert_eq!(actual.sections, expected.sections);
        assert_eq!(actual.importance, expected.importance);
        assert_eq!(actual.tags, expected.tags);
        assert_eq!(actual.created_by, expected.created_by);
        assert_eq!(actual.status, RfcStatus::Draft);
        assert!(actual.protocol_run_id.is_none());
    }

    async fn verify(
        graph: &ObrainGraphStore,
        screens: &Screens,
        project_id: Uuid,
        workspace: &str,
        local: &RfcSeen,
        global: &RfcSeen,
    ) {
        // Read storage first. A GET of a proposal can repair a missing lifecycle tag.
        for (rfc, project) in [(local, Some(project_id)), (global, None)] {
            let note = graph.get_note(rfc.id).await.unwrap().unwrap();
            assert_eq!(note.project_id, project);
            assert_eq!(note.importance, rfc.importance);
            let content: Value = serde_json::from_str(&note.content).unwrap();
            assert_eq!(
                content,
                json!({"title": rfc.title, "sections": rfc.sections})
            );
            assert_eq!(
                note.tags
                    .iter()
                    .filter(|tag| *tag == "rfc-status:draft")
                    .count(),
                1
            );
            let user: Vec<_> = note
                .tags
                .into_iter()
                .filter(|tag| tag != "rfc-status:draft")
                .collect();
            assert_eq!(user, rfc.tags);
            let read: RfcSeen = screens.reads(&format!("/api/rfcs/{}", rfc.id)).await;
            assert_fields(&read, rfc);
            if project.is_none() {
                assert!(read.available_transitions.is_none());
            }
        }
        for scope in [
            format!("workspace_slug={workspace}"),
            format!("project_id={project_id}"),
        ] {
            let page: Counted<RfcSeen> = screens
                .reads(&format!("/api/rfcs?{scope}&status=draft"))
                .await;
            assert_eq!((page.total, page.items.len()), (1, 1));
            assert_fields(&page.items[0], local);
        }
        let all: Counted<RfcSeen> = screens.reads("/api/rfcs").await;
        assert_eq!((all.total, all.items.len()), (2, 2));
        assert!(all.items.iter().any(|rfc| rfc.id == global.id));
        assert!(all.items.iter().any(|rfc| rfc.id == local.id));
    }

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let project = test_project_named("form-rfc");
    let workspace = test_workspace();
    let (graph, screens) = open(&path, Creation::Permise).await;
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    graph
        .add_project_to_workspace(workspace.id, project.id)
        .await
        .unwrap();

    // #72. A global proposal has a direct address but no project lifecycle.
    let sections = json!([{"title": "Why", "content": "  A\n"}, {"title": "How", "content": "B"}]);
    let body = json!({"project_id": project.id, "title": "Global plan",
        "sections": sections, "importance": "high", "tags": ["this", "obrain"]});
    let mut invalid = body.clone();
    invalid["project_id"] = json!(Uuid::new_v4());
    assert_eq!(
        screens.ask("POST", "/api/rfcs", Some(invalid)).await.0,
        StatusCode::NOT_FOUND
    );
    let local = submit(&screens, None, body).await;
    assert_eq!(local.title, "Global plan");
    assert_eq!(json!(local.sections), sections);
    assert_eq!(local.importance, NoteImportance::High);
    assert_eq!(local.tags, ["this", "obrain"]);
    let global = submit(
        &screens,
        None,
        json!({
            "title":"Discussion", "sections":[], "importance":"medium", "tags":[]
        }),
    )
    .await;
    assert_ne!(local.id, global.id);
    assert_eq!(global.title, "Discussion");
    assert_eq!(global.importance, NoteImportance::Medium);
    assert!(global.sections.is_empty() && global.tags.is_empty());
    verify(
        &graph,
        &screens,
        project.id,
        &workspace.slug,
        &local,
        &global,
    )
    .await;
    drop(screens);
    graph.close().await.unwrap();

    // #73. A rename preserves the sections, then clearing lists preserves the title.
    let (graph, screens) = open(&path, Creation::Interdite).await;
    verify(
        &graph,
        &screens,
        project.id,
        &workspace.slug,
        &local,
        &global,
    )
    .await;
    let at = format!("/api/rfcs/{}", local.id);
    let invalid = json!({"title":"  ", "tags":[]});
    assert_eq!(
        screens.ask("PATCH", &at, Some(invalid)).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_fields(&screens.reads::<RfcSeen>(&at).await, &local);
    let renamed = submit(&screens, Some(local.id), json!({"title":"A new name"})).await;
    let expected = RfcSeen {
        title: "A new name".into(),
        ..local
    };
    assert_fields(&renamed, &expected);
    assert_fields(&screens.reads::<RfcSeen>(&at).await, &expected);
    let cleared = submit(
        &screens,
        Some(renamed.id),
        json!({
            "sections":[], "importance":"critical", "tags":[]
        }),
    )
    .await;
    let expected = RfcSeen {
        sections: vec![],
        tags: vec![],
        importance: NoteImportance::Critical,
        ..expected
    };
    assert_fields(&cleared, &expected);
    verify(
        &graph,
        &screens,
        project.id,
        &workspace.slug,
        &expected,
        &global,
    )
    .await;
    drop(screens);
    graph.close().await.unwrap();

    let (graph, screens) = open(&path, Creation::Interdite).await;
    verify(
        &graph,
        &screens,
        project.id,
        &workspace.slug,
        &expected,
        &global,
    )
    .await;
    drop(screens);
    graph.close().await.unwrap();
}

/// Forms 90, 91, 94 and 95, through the HTTP router. Reopen without permission
/// to recreate the database. Keep the workspace ID across a slug change.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn workspace_asset_forms_on_obrain_survive_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};

    async fn open(path: &std::path::Path, creation: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, creation).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn write(screens: &Screens, method: &str, path: &str, values: Value) -> Value {
        let (status, body) = screens.ask(method, path, Some(values)).await;
        let expected = if method == "POST" {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        };
        assert_eq!(
            status,
            expected,
            "{method} {path}: {}",
            String::from_utf8_lossy(&body)
        );
        serde_json::from_slice(&body).unwrap()
    }

    async fn check_assets(screens: &Screens, at: &str, expected: &[(&str, Value)]) {
        for kind in ["resources", "components"] {
            let all = format!("{at}/{kind}");
            let listed: Vec<Value> = screens.reads(&all).await;
            let wanted: Vec<_> = expected.iter().filter(|(what, _)| *what == kind).collect();
            assert_eq!(listed.len(), wanted.len(), "{all}");
            for (_, row) in wanted {
                let id = row["id"].as_str().unwrap();
                let one = format!("/api/{kind}/{id}");
                assert_eq!(&screens.reads::<Value>(&one).await, row, "{one}");
                assert_eq!(
                    listed.iter().filter(|item| *item == row).count(),
                    1,
                    "{all}"
                );
            }
            let other = format!("/api/workspaces/other-space/{kind}");
            assert!(
                screens.reads::<Vec<Value>>(&other).await.is_empty(),
                "{other}"
            );
        }
    }

    const SPACES: &str = "/api/workspaces";
    const OLD: &str = "/api/workspaces/this-team";
    const NEW: &str = "/api/workspaces/global-team";
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let metadata = json!({"settings":{"languages":["fr","en"],"shared":true},"priority":3});
    let (graph, screens) = open(&path, Creation::Permise).await;
    assert!(screens
        .reads::<PageOf<WorkspaceNode>>(SPACES)
        .await
        .items
        .is_empty());

    // #90: only the name is submitted. The server derives the slug.
    let created: WorkspaceNode =
        serde_json::from_value(write(&screens, "POST", SPACES, json!({"name":"This Team"})).await)
            .unwrap();
    assert_eq!(created.slug, "this-team");
    assert_eq!(created.name, "This Team");
    assert_eq!(created.description, None);
    assert_eq!(created.metadata, Value::Null);
    let initial: WorkspaceNode = screens.reads(OLD).await;
    assert_eq!(initial.id, created.id);
    assert_eq!(initial.name, created.name);
    assert_eq!(initial.slug, created.slug);
    assert_eq!(initial.description.as_deref().unwrap_or_default(), "");
    assert_eq!(initial.metadata, created.metadata);
    write(&screens, "POST", SPACES, json!({"name":"Other Space"})).await;
    check_assets(&screens, OLD, &[]).await;

    // #94 and #95: one full form each, then sparse API inputs with structured
    // metadata and config. Do not depend on the ordering of either collection.
    let mut assets = Vec::new();
    for (kind, type_key, stored_type, request) in [
        (
            "resources",
            "resource_type",
            "ApiContract",
            json!({
                "name":"Public API","resource_type":"api_contract","file_path":"spec/openapi.yml",
                "url":"https://example.invalid/openapi.yml","format":"yaml","version":"2.1",
                "description":"Shared by this and this-harness"
            }),
        ),
        (
            "components",
            "component_type",
            "MessageQueue",
            json!({
                "name":"Jobs","component_type":"message_queue","description":"Pending jobs",
                "runtime":"rust","tags":["this","obrain","llama-obrain"]
            }),
        ),
        (
            "resources",
            "resource_type",
            "JsonSchema",
            json!({
                "name":"Schema","resource_type":"json_schema","file_path":"schema.json",
                "metadata":{"patterns":["a","b"],"enabled":true}
            }),
        ),
        (
            "components",
            "component_type",
            "Service",
            json!({
                "name":"Inference","component_type":"service","config":{"ports":[8000,8001],"tls":false}
            }),
        ),
    ] {
        let made = write(&screens, "POST", &format!("{OLD}/{kind}"), request.clone()).await;
        let id = made["id"].as_str().unwrap().parse::<uuid::Uuid>().unwrap();
        assert_eq!(made["workspace_id"], json!(initial.id));
        assert_eq!(made[type_key], stored_type);
        for (field, value) in request.as_object().unwrap() {
            if field != type_key {
                assert_eq!(&made[field], value, "{kind} {field}");
            }
        }
        let mut expected = made;
        if kind == "resources" {
            assert_eq!(expected.get("project_id"), Some(&Value::Null));
            assert_eq!(expected.get("metadata"), Some(&request["metadata"]));
        } else {
            assert_eq!(expected.get("config"), Some(&request["config"]));
            if request.get("tags").is_none() {
                assert_eq!(expected["tags"], json!([]));
            }
        }
        // Obrain stores absent optional text as an empty string.
        for field in ["description", "url", "format", "version", "runtime"] {
            if expected.get(field) == Some(&Value::Null) {
                expected[field] = json!("");
            }
        }
        assert_eq!(
            screens.reads::<Value>(&format!("/api/{kind}/{id}")).await,
            expected
        );
        assets.push((kind, expected));
    }
    let invalid = json!({"name":"Typo","component_type":"unknown"});
    assert_eq!(
        screens
            .ask("POST", &format!("{OLD}/components"), Some(invalid))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    check_assets(&screens, OLD, &assets).await;
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    assert_eq!(screens.reads::<WorkspaceNode>(OLD).await, initial);
    check_assets(&screens, OLD, &assets).await;
    // Seed metadata independently. The edit form has no metadata control.
    write(&screens, "PATCH", OLD, json!({"metadata":metadata})).await;
    assert_eq!(screens.reads::<WorkspaceNode>(OLD).await.metadata, metadata);
    let conflict = json!({"slug":"other-space","name":"Must not be applied"});
    assert_eq!(
        screens.ask("PATCH", OLD, Some(conflict)).await.0,
        StatusCode::CONFLICT
    );
    assert_eq!(screens.reads::<WorkspaceNode>(OLD).await.name, initial.name);

    // #91: changing the slug must not reparent the workspace's contents.
    let edit = json!({"name":"Global Team","slug":"global-team","description":"All projects"});
    let renamed: WorkspaceNode =
        serde_json::from_value(write(&screens, "PATCH", OLD, edit).await).unwrap();
    assert_eq!(renamed.id, initial.id);
    assert_eq!(renamed.name, "Global Team");
    assert_eq!(renamed.slug, "global-team");
    assert_eq!(renamed.description.as_deref(), Some("All projects"));
    assert_eq!(renamed.metadata, metadata);
    assert_eq!(screens.ask("GET", OLD, None).await.0, StatusCode::NOT_FOUND);
    assert_eq!(screens.reads::<WorkspaceNode>(NEW).await, renamed);
    check_assets(&screens, NEW, &assets).await;
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    assert_eq!(screens.reads::<WorkspaceNode>(NEW).await, renamed);
    assert_eq!(screens.ask("GET", OLD, None).await.0, StatusCode::NOT_FOUND);
    check_assets(&screens, NEW, &assets).await;
    // Omission keeps the description. An explicit empty string clears it.
    write(&screens, "PATCH", NEW, json!({"name":"Global Team"})).await;
    assert_eq!(
        screens.reads::<WorkspaceNode>(NEW).await.description,
        renamed.description
    );
    let clear = json!({"name":"Global Team","slug":"global-team","description":""});
    let cleared: WorkspaceNode =
        serde_json::from_value(write(&screens, "PATCH", NEW, clear).await).unwrap();
    assert_eq!(cleared.description.as_deref().unwrap_or_default(), "");
    assert_eq!(cleared.id, initial.id);
    assert_eq!(cleared.name, renamed.name);
    assert_eq!(cleared.slug, renamed.slug);
    assert_eq!(cleared.metadata, metadata);
    assert_eq!(screens.reads::<WorkspaceNode>(NEW).await, cleared);
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    assert_eq!(screens.reads::<WorkspaceNode>(NEW).await, cleared);
    let all: PageOf<WorkspaceNode> = screens.reads(SPACES).await;
    assert_eq!(all.items.len(), 2);
    assert!(all.items.contains(&cleared));
    assert_eq!(screens.ask("GET", OLD, None).await.0, StatusCode::NOT_FOUND);
    check_assets(&screens, NEW, &assets).await;
    drop(screens);
    graph.close().await.unwrap();
}

/// Form 12. Two conversations point at the same note. Only the first changes.
/// No chat manager, provider or external server is required.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn conversation_anchors_on_obrain_survive_reopen() {
    use crate::chat::anchor::{AnchorRole, AnchorSet, AnchorState, AnchorTargetType};
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over, test_note};
    use axum::http::header;
    use po_contract::conversations::SessionSeen;
    use std::collections::BTreeSet;
    use uuid::Uuid;

    async fn open(path: &std::path::Path, creation: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, creation).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    fn base(session: Uuid) -> String {
        format!("/api/chat/sessions/{session}/anchors")
    }

    // Screens::ask does not carry conditional headers or return response headers.
    async fn request(
        screens: &Screens,
        verb: &str,
        path: &str,
        version: Option<u64>,
        payload: Option<Value>,
        expected: StatusCode,
    ) -> Value {
        let mut request = Request::builder()
            .method(verb)
            .uri(path)
            .header(header::AUTHORIZATION, test_bearer_token());
        if let Some(version) = version {
            request = request.header(header::IF_MATCH, format!(r#""{version}""#));
        }
        let body = if let Some(payload) = payload {
            request = request.header(header::CONTENT_TYPE, "application/json");
            Body::from(payload.to_string())
        } else {
            Body::empty()
        };
        let response = screens
            .0
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let etag = response
            .headers()
            .get(header::ETAG)
            .map(|h| h.to_str().unwrap().to_owned());
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            status,
            expected,
            "{verb} {path}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let answer: Value = serde_json::from_slice(&bytes).unwrap();
        if status.is_success() || status == StatusCode::CONFLICT {
            let set = if status == StatusCode::CONFLICT {
                &answer["current"]
            } else {
                &answer
            };
            let version = set["version"].as_u64().unwrap();
            assert_eq!(etag, Some(format!(r#""{version}""#)), "{verb} {path}");
        }
        answer
    }

    async fn read(graph: &ObrainGraphStore, screens: &Screens, session: Uuid) -> AnchorSet {
        let answer = request(screens, "GET", &base(session), None, None, StatusCode::OK).await;
        assert_eq!(answer["session_id"], json!(session));
        let set: AnchorSet = serde_json::from_value(answer).unwrap();
        assert_eq!(set, graph.get_anchor_set(session).await.unwrap().unwrap());
        set
    }

    async fn add(screens: &Screens, session: Uuid, version: u64, note: Uuid, role: &str) -> Uuid {
        let body = json!({"target_type":"note", "target_id":note, "roles":[role]});
        let answer = request(
            screens,
            "POST",
            &base(session),
            Some(version),
            Some(body),
            StatusCode::CREATED,
        )
        .await;
        assert_eq!(answer["created"], true);
        assert_eq!(answer["changed"], true);
        assert_eq!(answer["version"], version + 1);
        assert_eq!(answer["anchor"]["version"], 1);
        assert_eq!(answer["anchor"]["roles"], json!([role]));
        assert_eq!(answer["anchor"]["session_id"], json!(session));
        assert_eq!(answer["anchor"]["target_id"], json!(note));
        serde_json::from_value(answer["anchor"]["id"].clone()).unwrap()
    }

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let (graph, screens) = open(&path, Creation::Permise).await;
    let workspace = test_workspace();
    let mut project = test_project_named("anchor-test");
    project.root_path = temp.path().to_string_lossy().into_owned();
    graph.create_workspace(&workspace).await.unwrap();
    graph.create_project(&project).await.unwrap();
    graph
        .add_project_to_workspace(workspace.id, project.id)
        .await
        .unwrap();
    let target = test_note(project.id, NoteType::Tip, "A shared discussion topic");
    let context = test_note(project.id, NoteType::Tip, "Where the discussion began");
    graph.create_note(&target).await.unwrap();
    graph.create_note(&context).await.unwrap();
    let mut first = test_chat_session(Some(&project.slug));
    let mut second = test_chat_session(Some(&project.slug));
    for session in [&mut first, &mut second] {
        session.workspace_slug = Some(workspace.slug.clone());
        session.cwd = project.root_path.clone();
        graph.create_chat_session(session).await.unwrap();
    }
    let (a, b) = (first.id, second.id);
    let initial = read(&graph, &screens, a).await;
    assert_eq!(initial, AnchorSet::default());
    let link = add(&screens, a, initial.version, target.id, "focus").await;
    let observed = read(&graph, &screens, a).await;
    let other_link = add(&screens, b, 0, target.id, "focus").await;
    assert_ne!(link, other_link);
    assert_eq!(read(&graph, &screens, b).await.version, 1);
    // A concurrent edit advances the set, while the first anchor remains at v1.
    let origin = add(&screens, a, observed.version, context.id, "origin").await;
    let at = format!("{}/{link}", base(a));
    let reverse = format!(
        "/api/chat/anchored-sessions?target_type=note&target_id={}&limit=20",
        target.id
    );
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let choices: PageOf<SessionSeen> = screens
        .reads(&format!(
            "/api/chat/sessions?workspace_slug={}&offset=0&limit=20",
            workspace.slug
        ))
        .await;
    assert_eq!(
        choices.items.iter().map(|s| s.id).collect::<BTreeSet<_>>(),
        BTreeSet::from([a, b])
    );
    // The store writes timestamps at microsecond precision. Compare stable
    // business values across the first reopen, then retain this disk snapshot.
    let other = read(&graph, &screens, b).await;
    assert_eq!((other.version, other.anchors.len()), (1, 1));
    assert_eq!(other.anchors[0].id, other_link);
    assert_eq!(other.anchors[0].target_id, target.id.to_string());
    assert_eq!(other.anchors[0].roles, BTreeSet::from([AnchorRole::Focus]));
    let promote = json!({"action":"promote","role":"mention"});
    let conflict = request(
        &screens,
        "PATCH",
        &at,
        Some(observed.version),
        Some(promote.clone()),
        StatusCode::CONFLICT,
    )
    .await;
    assert_eq!(conflict["code"], "anchor_set_version_conflict");
    let current = read(&graph, &screens, a).await;
    assert_eq!(conflict["current"], json!(current));
    assert_eq!((current.version, current.anchors.len()), (2, 2));
    let unchanged = current.anchors.iter().find(|it| it.id == link).unwrap();
    assert_eq!(unchanged.version, 1);
    assert_eq!(unchanged.roles, BTreeSet::from([AnchorRole::Focus]));
    assert_eq!(unchanged.target_id, target.id.to_string());
    // An explicit choice after rereading the set. A focus-only anchor must
    // gain mention before dropping focus. Chain the two response versions.
    let both = request(
        &screens,
        "PATCH",
        &at,
        Some(current.version),
        Some(promote),
        StatusCode::OK,
    )
    .await;
    assert_eq!(both["version"], 3);
    assert_eq!(both["anchor"]["roles"], json!(["focus", "mention"]));
    let demote = json!({"action":"demote","role":"focus"});
    let changed = request(
        &screens,
        "PATCH",
        &at,
        Some(both["version"].as_u64().unwrap()),
        Some(demote),
        StatusCode::OK,
    )
    .await;
    assert_eq!(changed["version"], 4);
    assert_eq!(changed["anchor"]["roles"], json!(["mention"]));
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let now = read(&graph, &screens, a).await;
    let anchor = now.anchors.iter().find(|it| it.id == link).unwrap();
    assert_eq!((now.version, anchor.version), (4, 3));
    assert_eq!(anchor.session_id, a);
    assert_eq!(anchor.target_type, AnchorTargetType::Note);
    assert_eq!(anchor.target_id, target.id.to_string());
    assert_eq!(anchor.roles, BTreeSet::from([AnchorRole::Mention]));
    assert_eq!(anchor.state, AnchorState::Live);
    let page: AnchoredPage = screens.reads(&reverse).await;
    assert_eq!(page.items.len(), 2);
    let item = page.items.iter().find(|it| it.session.id == a).unwrap();
    assert_eq!(item.anchor.id, link);
    assert_eq!(item.anchor.roles, vec!["mention"]);
    assert_eq!(read(&graph, &screens, b).await, other);
    // Stale set, wrong conversation, and immutable origin are independent refusals.
    let conflict = request(
        &screens,
        "DELETE",
        &at,
        Some(anchor.version),
        None,
        StatusCode::CONFLICT,
    )
    .await;
    assert_eq!(conflict["code"], "anchor_set_version_conflict");
    assert_eq!(conflict["current"], json!(now));
    request(
        &screens,
        "DELETE",
        &format!("{}/{link}", base(b)),
        Some(other.version),
        None,
        StatusCode::NOT_FOUND,
    )
    .await;
    let fixed = request(
        &screens,
        "DELETE",
        &format!("{}/{origin}", base(a)),
        Some(now.version),
        None,
        StatusCode::FORBIDDEN,
    )
    .await;
    assert_eq!(fixed["code"], "origin_immutable");
    let fresh = read(&graph, &screens, a).await;
    assert_eq!(fresh, now);
    let removed = request(
        &screens,
        "DELETE",
        &at,
        Some(fresh.version),
        None,
        StatusCode::OK,
    )
    .await;
    assert_eq!(removed["changed"], true);
    assert_eq!(removed["version"], 5);
    assert_eq!(removed["anchor"]["id"], json!(link));
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let last = read(&graph, &screens, a).await;
    assert_eq!((last.version, last.anchors.len()), (5, 1));
    assert_eq!(last.anchors[0].id, origin);
    assert_eq!(last.anchors[0].roles, BTreeSet::from([AnchorRole::Origin]));
    assert_eq!(read(&graph, &screens, b).await, other);
    let page: AnchoredPage = screens.reads(&reverse).await;
    assert_eq!((page.items.len(), page.next_cursor), (1, None));
    assert_eq!(page.items[0].session.id, b);
    assert_eq!(page.items[0].anchor.id, other_link);
    assert_eq!(page.items[0].anchor.roles, vec!["focus"]);
    assert_eq!(
        graph.get_note(target.id).await.unwrap().unwrap().content,
        target.content
    );
    // No failed or stale write left a journal entry in either session.
    let events = graph.list_anchor_events(a).await.unwrap();
    assert_eq!(
        events
            .iter()
            .map(|e| (e.seq, e.anchor_id, e.kind.as_str()))
            .collect::<Vec<_>>(),
        vec![
            (1, link, "added"),
            (2, origin, "added"),
            (3, link, "promoted"),
            (4, link, "demoted"),
            (5, link, "removed")
        ]
    );
    assert_eq!(graph.list_anchor_events(b).await.unwrap().len(), 1);
    drop(screens);
    graph.close().await.unwrap();
}

#[cfg(feature = "obrain-backend")]
mod feature_form_contract_on_obrain {
    use super::*;
    use crate::neo4j::models::{FeatureGraphDetail, FileNode, FunctionNode, Visibility};
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over};
    use std::collections::BTreeMap;
    use std::path::Path;
    use uuid::Uuid;

    const ALL: &str = "/api/feature-graphs";
    const BUILD: &str = "/api/feature-graphs/auto-build";

    struct Site {
        graph: Arc<ObrainGraphStore>,
        screens: Screens,
    }

    struct Code {
        project: Uuid,
        path: String,
        function: &'static str,
    }

    // Case on the wire differs between POST ("function") and GET ("Function").
    type Members = BTreeMap<(String, String), Option<String>>;
    fn members(detail: &FeatureGraphDetail) -> Members {
        let mut unique = Members::new();
        for entity in &detail.entities {
            let key = (
                entity.entity_type.to_ascii_lowercase(),
                entity.entity_id.clone(),
            );
            assert!(
                unique.insert(key, entity.role.clone()).is_none(),
                "duplicate entity {entity:?}"
            );
        }
        unique
    }

    impl Site {
        async fn open(root: &Path, mode: Creation) -> Self {
            let graph = Arc::new(ObrainGraphStore::open(root.join("base"), mode).unwrap());
            assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
            let mut state = mock_app_state();
            state.neo4j = graph.clone();
            Self {
                graph,
                screens: Screens::new(router_over(state).await.0),
            }
        }

        async fn close(self) {
            drop(self.screens);
            self.graph.close().await.unwrap();
        }

        async fn reopen(self, root: &Path) -> Self {
            self.close().await;
            Self::open(root, Creation::Interdite).await
        }

        // Two separate project roots each contain a main.rs, with a different function.
        async fn seed(&self, root: &Path, name: &str, function: &'static str) -> Code {
            let home = root.join(name);
            std::fs::create_dir(&home).unwrap();
            let home = home.canonicalize().unwrap();
            let mut project = test_project_named(name);
            project.root_path = home.to_str().unwrap().to_owned();
            self.graph.create_project(&project).await.unwrap();
            let path = home.join("main.rs");
            std::fs::write(&path, format!("pub fn {function}() {{}}\n")).unwrap();
            let path = path.to_str().unwrap().to_owned();
            self.graph
                .upsert_file(&FileNode {
                    path: path.clone(),
                    language: "rust".into(),
                    hash: format!("test-{name}"),
                    last_parsed: chrono::Utc::now(),
                    project_id: Some(project.id),
                })
                .await
                .unwrap();
            self.graph
                .link_file_to_project(&path, project.id)
                .await
                .unwrap();
            self.graph
                .upsert_function(&FunctionNode {
                    name: function.into(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: path.clone(),
                    line_start: 1,
                    line_end: 1,
                    docstring: None,
                    owner: None,
                })
                .await
                .unwrap();
            Code {
                project: project.id,
                path,
                function,
            }
        }

        async fn post(&self, at: &str, body: Value, expected: StatusCode) -> Value {
            let (status, data) = self.screens.ask("POST", at, Some(body)).await;
            assert_eq!(
                status,
                expected,
                "POST {at}: {}",
                String::from_utf8_lossy(&data)
            );
            if expected.is_success() {
                serde_json::from_slice(&data).unwrap()
            } else {
                Value::Null
            }
        }

        async fn listed(&self, project: Uuid, expected: Option<Uuid>) {
            let page: Value = self
                .screens
                .reads(&format!("{ALL}?project_id={project}"))
                .await;
            let items = page["feature_graphs"].as_array().unwrap();
            assert_eq!(page["count"], json!(items.len()));
            assert_eq!(items.len(), usize::from(expected.is_some()));
            if let Some(id) = expected {
                assert_eq!(items[0]["id"], json!(id));
                assert_eq!(items[0]["project_id"], json!(project));
            }
        }

        async fn check(&self, code: &Code, id: Uuid, expected: &Members) -> FeatureGraphDetail {
            let at = format!("{ALL}/{id}");
            let stored = self
                .graph
                .get_feature_graph_detail(id)
                .await
                .unwrap()
                .unwrap();
            let read: FeatureGraphDetail = self.screens.reads(&at).await;
            for detail in [&stored, &read] {
                assert_eq!(detail.graph.id, id);
                assert_eq!(detail.graph.project_id, code.project);
                assert_eq!(&members(detail), expected);
                for entity in &detail.entities {
                    if let Some(path) = &entity.file_path {
                        assert_eq!(path, &code.path);
                    }
                }
            }
            assert_eq!(read.graph.entity_count, Some(expected.len() as i64));
            let stats: Value = self.screens.reads(&format!("{at}/statistics")).await;
            assert_eq!(stats["id"], json!(id));
            assert_eq!(stats["entity_count"], json!(expected.len()));
            let counts = stats["entity_breakdown"].as_object().unwrap();
            assert_eq!(
                counts.values().map(|n| n.as_u64().unwrap()).sum::<u64>(),
                expected.len() as u64
            );
            self.listed(code.project, Some(id)).await;
            read
        }
    }

    #[tokio::test]
    async fn manual_graph_and_scoped_additions_survive_reopen() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let site = Site::open(root, Creation::Permise).await;
        let left = site.seed(root, "this", "start_this").await;
        let right = site.seed(root, "this-harness", "start_harness").await;
        // #31. Neither a blank title nor a missing project creates a graph.
        site.post(
            ALL,
            json!({"name":" ","project_id":left.project}),
            StatusCode::BAD_REQUEST,
        )
        .await;
        site.post(
            ALL,
            json!({"name":"Missing","project_id":Uuid::new_v4()}),
            StatusCode::NOT_FOUND,
        )
        .await;
        site.listed(left.project, None).await;
        let created = site
            .post(
                ALL,
                json!({
                    "project_id":left.project,"name":"Startup","description":"Entry points"
                }),
                StatusCode::OK,
            )
            .await;
        let id = created["id"].as_str().unwrap().parse::<Uuid>().unwrap();
        assert_eq!(created["entity_count"], 0);
        let mut expected = Members::new();
        site.check(&left, id, &expected).await;
        let site = site.reopen(root).await;
        let initial = site.check(&left, id, &expected).await;
        assert_eq!(initial.graph.name, "Startup");
        assert_eq!(initial.graph.description.as_deref(), Some("Entry points"));
        assert!(initial.graph.entry_function.is_none());

        // #33. The request names a symbol that exists, but only in the other project.
        let add = format!("{ALL}/{id}/entities");
        site.post(
            &add,
            json!({"entity_type":"function","entity_id":right.function}),
            StatusCode::NOT_FOUND,
        )
        .await;
        site.post(
            &add,
            json!({"entity_type":"unknown","entity_id":left.function}),
            StatusCode::BAD_REQUEST,
        )
        .await;
        site.check(&left, id, &expected).await;
        let function =
            json!({"entity_type":"function","entity_id":left.function,"role":"entry_point"});
        let added = site.post(&add, function, StatusCode::OK).await;
        assert_eq!(
            added,
            json!({"added":true,"feature_graph_id":id,"entity_type":"function",
            "entity_id":left.function,"role":"entry_point"})
        );
        expected.insert(
            ("function".into(), left.function.into()),
            Some("entry_point".into()),
        );
        site.check(&left, id, &expected).await;
        // A repeated membership without a role keeps the existing role and one edge.
        site.post(
            &add,
            json!({"entity_type":"function","entity_id":left.function}),
            StatusCode::OK,
        )
        .await;
        site.check(&left, id, &expected).await;
        let file = site
            .post(
                &add,
                json!({"entity_type":"file","entity_id":"main.rs","role":"support"}),
                StatusCode::OK,
            )
            .await;
        assert_eq!(file["entity_id"], left.path);
        assert_ne!(file["entity_id"], right.path);
        expected.insert(("file".into(), left.path.clone()), Some("support".into()));
        site.check(&left, id, &expected).await;
        let site = site.reopen(root).await;
        site.check(&left, id, &expected).await;
        site.listed(right.project, None).await;
        site.close().await;
    }

    #[tokio::test]
    async fn build_uses_only_the_selected_project_and_keeps_its_options() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let site = Site::open(root, Creation::Permise).await;
        let left = site.seed(root, "obrain", "read_memory").await;
        let right = site.seed(root, "llama-obrain", "read_model").await;
        // #32. A function present elsewhere cannot be used to seed this project.
        let around = |project: Uuid, entry: &str| {
            json!({
                "name":"Read","project_id":project,"entry_function":entry,
                "depth":2,"include_relations":["CALLS","IMPORTS"],"filter_community":false
            })
        };
        site.post(
            BUILD,
            around(left.project, right.function),
            StatusCode::NOT_FOUND,
        )
        .await;
        site.listed(left.project, None).await;
        site.listed(right.project, None).await;
        let mut built = Vec::new();
        for code in [&left, &right] {
            let body = site
                .post(BUILD, around(code.project, code.function), StatusCode::OK)
                .await;
            let created: FeatureGraphDetail = serde_json::from_value(body).unwrap();
            let id = created.graph.id;
            let expected = members(&created);
            let entry = ("function".to_string(), code.function.to_string());
            assert_eq!(expected.get(&entry), Some(&Some("entry_point".to_string())));
            // The one source file may also be included. No other code is in this project.
            for (kind, key) in expected.keys() {
                assert!(
                    (kind == "function" && key == code.function)
                        || (kind == "file" && key == &code.path)
                );
            }
            site.check(code, id, &expected).await;
            built.push((code, id, expected));
        }
        assert_ne!(built[0].1, built[1].1);
        let site = site.reopen(root).await;
        for (code, id, expected) in built {
            let detail = site.check(code, id, &expected).await;
            assert_eq!(detail.graph.name, "Read");
            assert_eq!(detail.graph.entry_function.as_deref(), Some(code.function));
            assert_eq!(detail.graph.build_depth, Some(2));
            assert_eq!(detail.graph.filter_community, Some(false));
            assert_eq!(
                detail.graph.include_relations,
                Some(vec!["CALLS".to_string(), "IMPORTS".to_string()])
            );
        }
        site.close().await;
    }
}

/// Six form entries share three wire contracts. Use only a temporary store and
/// an in-process router. Every restart must open the original files.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn neural_maintenance_on_obrain_survives_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over, test_note};
    use uuid::Uuid;

    const ENERGY: &str = "/api/notes/update-energy";
    const REINFORCE: &str = "/api/notes/neurons/reinforce";
    const DECAY: &str = "/api/notes/neurons/decay";

    async fn open(path: &std::path::Path, creation: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, creation).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn post(screens: &Screens, path: &str, body: Value, expected: Value) {
        let (status, bytes) = screens.ask("POST", path, Some(body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{path}: {}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            expected,
            "{path}"
        );
    }

    async fn check_notes(
        graph: &ObrainGraphStore,
        screens: &Screens,
        expected: &[(Uuid, Uuid, NoteStatus, f64)],
        scar: f64,
    ) {
        for &(id, project, status, energy) in expected {
            let note: NoteSeen = screens.reads(&format!("/api/notes/{id}")).await;
            let stored = graph.get_note(id).await.unwrap().unwrap();
            assert_eq!(note.id, id);
            assert_eq!(note.project_id, Some(project));
            assert_eq!(stored.project_id, Some(project));
            assert_eq!(note.status, status);
            assert_eq!(stored.status, status);
            for intensity in [note.scar_intensity, stored.scar_intensity] {
                assert!(
                    (intensity - scar).abs() < 1e-12,
                    "{id}: scar {intensity}, expected {scar}"
                );
            }
            for found in [note.energy, stored.energy] {
                assert!(
                    (found - energy).abs() < 1e-12,
                    "{id}: energy {found}, expected {energy}"
                );
            }
        }
    }

    async fn check_pair(graph: &ObrainGraphStore, project: Uuid, a: Uuid, b: Uuid, weight: f64) {
        // The neighbourhood collapses equal reciprocal links. Count the two
        // outgoing weights separately to catch a missing direction.
        let weights = graph.get_all_synapse_weights(Some(project)).await.unwrap();
        assert_eq!(weights, vec![weight, weight]);
        assert_eq!(graph.get_synapses(a).await.unwrap(), vec![(b, weight)]);
        assert_eq!(graph.get_synapses(b).await.unwrap(), vec![(a, weight)]);
    }

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let (graph, screens) = open(&path, Creation::Permise).await;
    let mut dormant = test_project_named("synthetic-dormant");
    let mut active = test_project_named("synthetic-active");
    for project in [&mut dormant, &mut active] {
        let root = temp.path().join(&project.slug);
        std::fs::create_dir(&root).unwrap();
        project.root_path = root.to_string_lossy().into_owned();
        graph.create_project(project).await.unwrap();
    }
    let (p, q) = (dormant.id, active.id);
    // Creation does not write last_synced. Leave p dormant so that decay
    // cannot change the measured reinforcement, regardless of test duration.
    graph.update_project_synced(q).await.unwrap();
    let mut ids = Vec::new();
    for (project, content, status, energy) in [
        (p, "Below the energy floor", NoteStatus::Active, 0.04),
        (p, "Near saturation", NoteStatus::Active, 0.93),
        (q, "Second project", NoteStatus::Active, 0.02),
        (q, "Inactive endpoint", NoteStatus::Archived, 0.03),
    ] {
        let mut note = test_note(project, NoteType::Tip, content);
        note.status = status;
        note.energy = energy;
        note.scar_intensity = 0.1;
        graph.create_note(&note).await.unwrap();
        ids.push(note.id);
    }
    let [a, b, c, d]: [Uuid; 4] = ids.try_into().unwrap();
    assert_eq!(graph.create_synapses(a, &[(b, 0.4)]).await.unwrap(), 2);
    assert_eq!(graph.create_synapses(c, &[(d, 0.82)]).await.unwrap(), 2);
    assert_eq!(graph.count_inactive_synapses(None).await.unwrap(), (2, 0));

    // #9 / #45. With no previous energy stamp, only the 0.05 cut-off
    // changes energy. It applies across projects and skips archived notes.
    for count in [2, 0] {
        post(
            &screens,
            ENERGY,
            json!({}),
            json!({"notes_updated":count, "half_life_days":90.0}),
        )
        .await;
    }
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let after_energy = [
        (a, p, NoteStatus::Active, 0.0),
        (b, p, NoteStatus::Active, 0.93),
        (c, q, NoteStatus::Active, 0.0),
        (d, q, NoteStatus::Archived, 0.03),
    ];
    check_notes(&graph, &screens, &after_energy, 0.1).await;

    // #10 / #43. Reject invalid selections before even the first boost.
    for (selection, expected) in [
        ([a, a], StatusCode::BAD_REQUEST),
        ([a, c], StatusCode::BAD_REQUEST),
        ([a, Uuid::new_v4()], StatusCode::NOT_FOUND),
    ] {
        let (status, bytes) = screens
            .ask("POST", REINFORCE, Some(json!({"note_ids":selection})))
            .await;
        assert_eq!(status, expected, "{}", String::from_utf8_lossy(&bytes));
    }
    check_notes(&graph, &screens, &after_energy, 0.1).await;
    check_pair(&graph, p, a, b, 0.4).await;
    check_pair(&graph, q, c, d, 0.82).await;
    let reinforced = json!({
        "neurons_boosted":2,"notes_wired":2,"synapses_reinforced":2,
        "energy_boost":0.2,"synapse_boost":0.05
    });
    post(
        &screens,
        REINFORCE,
        json!({"note_ids":[a,b]}),
        reinforced.clone(),
    )
    .await;

    // #11 / #44. The two directions touching the archived note are
    // eligible regardless of weight. The 5% cap rounds up to one per pass.
    for walked in [2, 1] {
        post(
            &screens,
            DECAY,
            json!({}),
            json!({
                "synapses_decayed":walked, "synapses_pruned":1,
                "decay_amount":0.01, "prune_threshold":0.1
            }),
        )
        .await;
        assert_eq!(
            graph.count_inactive_synapses(None).await.unwrap(),
            (walked - 1, 0)
        );
        assert_eq!(
            graph.get_all_synapse_weights(Some(q)).await.unwrap(),
            vec![0.82; walked - 1]
        );
    }
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let boosted = [
        (a, p, NoteStatus::Active, 0.2),
        (b, p, NoteStatus::Active, 1.0),
        after_energy[2],
        after_energy[3],
    ];
    // A pass also heals every note by 0.001, even in a dormant project.
    check_notes(&graph, &screens, &boosted, 0.098).await;
    check_pair(&graph, p, a, b, 0.4 + 0.05).await;
    assert!(graph
        .get_all_synapse_weights(Some(q))
        .await
        .unwrap()
        .is_empty());
    assert!(graph.get_synapses(c).await.unwrap().is_empty());
    assert!(graph.get_synapses(d).await.unwrap().is_empty());

    // Restore the endpoint in the fixture. The second reinforcement must
    // revive the archived 0.82, not create a fresh pair at 0.5.
    graph
        .update_note(d, None, None, Some(NoteStatus::Active), None, None)
        .await
        .unwrap()
        .unwrap();
    post(&screens, REINFORCE, json!({"note_ids":[c,d]}), reinforced).await;
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    check_notes(
        &graph,
        &screens,
        &[
            boosted[0],
            boosted[1],
            (c, q, NoteStatus::Active, 0.2),
            (d, q, NoteStatus::Active, 0.23),
        ],
        0.098,
    )
    .await;
    check_pair(&graph, p, a, b, 0.4 + 0.05).await;
    check_pair(&graph, q, c, d, 0.82).await;
    drop(screens);
    graph.close().await.unwrap();
}

#[cfg(feature = "obrain-backend")]
mod persona_form_contract_on_obrain {
    use super::*;
    use crate::neo4j::models::{FileNode, FunctionNode, PersonaSubgraph, Visibility};
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::test_helpers::{mock_app_state, router_over, test_note};
    use std::path::Path;
    use uuid::Uuid;

    const ALL: &str = "/api/personas";
    const FILE: &str = "src/oracle/code #1.rs";
    const ENTRY: &str = "read_context";

    struct Site {
        graph: Arc<ObrainGraphStore>,
        screens: Screens,
    }

    impl Site {
        async fn open(path: &Path, mode: Creation) -> Self {
            let graph = Arc::new(ObrainGraphStore::open(path, mode).unwrap());
            assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
            let mut state = mock_app_state();
            state.neo4j = graph.clone();
            Self {
                graph,
                screens: Screens::new(router_over(state).await.0),
            }
        }

        async fn close(self) {
            drop(self.screens);
            self.graph.close().await.unwrap();
        }

        async fn reopen(self, path: &Path) -> Self {
            self.close().await;
            Self::open(path, Creation::Interdite).await
        }

        async fn project(&self, name: &str) -> Uuid {
            let project = test_project_named(name);
            self.graph.create_project(&project).await.unwrap();
            project.id
        }

        async fn send(&self, method: &str, at: &str, data: Value, expected: u16) -> Value {
            let (status, body) = self.screens.ask(method, at, Some(data)).await;
            assert_eq!(
                status.as_u16(),
                expected,
                "{method} {at}: {}",
                String::from_utf8_lossy(&body)
            );
            if expected == 204 {
                assert!(body.is_empty());
            }
            if expected == 204 || expected >= 400 {
                return Value::Null;
            }
            serde_json::from_slice(&body).unwrap()
        }

        async fn read(&self, id: Uuid, expected: &Value) {
            let stored = self.graph.get_persona(id).await.unwrap().unwrap();
            let api: Value = self.screens.reads(&format!("{ALL}/{id}")).await;
            for actual in [serde_json::to_value(stored).unwrap(), api] {
                assert_eq!(actual["id"], json!(id));
                fields(&actual, expected);
            }
        }

        async fn members(&self, project: Uuid, ids: &[Uuid]) {
            let at = format!("{ALL}?project_id={project}");
            let page: Counted<Value> = self.screens.reads(&at).await;
            assert_eq!((page.total, page.items.len()), (ids.len(), ids.len()));
            for id in ids {
                assert_eq!(
                    page.items
                        .iter()
                        .filter(|row| row["id"] == json!(id))
                        .count(),
                    1
                );
            }
        }

        async fn code(&self, project: Uuid) {
            for path in [FILE, "tests/unrelated.rs"] {
                let file = FileNode {
                    path: path.into(),
                    language: "rust".into(),
                    hash: "fixture".into(),
                    last_parsed: chrono::Utc::now(),
                    project_id: Some(project),
                };
                self.graph.upsert_file(&file).await.unwrap();
                self.graph
                    .link_file_to_project(path, project)
                    .await
                    .unwrap();
            }
            self.graph
                .upsert_function(&FunctionNode {
                    name: ENTRY.into(),
                    visibility: Visibility::Public,
                    params: vec![],
                    return_type: None,
                    generics: vec![],
                    is_async: false,
                    is_unsafe: false,
                    complexity: 1,
                    file_path: FILE.into(),
                    line_start: 1,
                    line_end: 2,
                    docstring: None,
                    owner: None,
                })
                .await
                .unwrap();
        }

        async fn relations(&self, id: Uuid, file: bool, function: bool) {
            let at = format!("{ALL}/{id}/subgraph");
            let api: PersonaSubgraph = self.screens.reads(&at).await;
            let stored = self.graph.get_persona_subgraph(id).await.unwrap();
            // Links accept a name, but a subgraph carries the full symbol id.
            let symbol = format!("{FILE}:{ENTRY}:1");
            for graph in [stored, api] {
                assert_eq!(graph.persona_id, id);
                for (edges, present, key) in [
                    (&graph.files, file, FILE),
                    (&graph.functions, function, symbol.as_str()),
                ] {
                    assert_eq!(edges.len(), usize::from(present), "{key} on {id}");
                    if present {
                        assert_eq!(edges[0].entity_id, key);
                        assert_eq!(edges[0].weight, 1.0);
                    }
                }
            }
        }
    }

    fn fields(actual: &Value, expected: &Value) {
        for (key, value) in expected.as_object().unwrap() {
            assert_eq!(actual.get(key), Some(value), "persona field {key}");
        }
    }

    fn id_of(value: &Value, key: &str) -> Uuid {
        value[key].as_str().unwrap().parse().unwrap()
    }

    #[tokio::test]
    async fn manual_creation_and_partial_edit_survive_two_reopens() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("base");
        let site = Site::open(&path, Creation::Permise).await;
        let project = site.project("this").await;
        // #46. Scoped and global personas are listed separately.
        site.send("POST", ALL, json!({"project_id":project,"name":" "}), 400)
            .await;
        let created = site
            .send(
                "POST",
                ALL,
                json!({"project_id":project,"name":"Reader","description":"Code"}),
                201,
            )
            .await;
        let id = id_of(&created, "id");
        let before = json!({"project_id":project,"name":"Reader","description":"Code",
            "status":"emerging","origin":"manual","energy":0.5,"cohesion":0.0});
        fields(&created, &before);
        site.read(id, &before).await;
        let global = site.send("POST", ALL, json!({"name":"Global"}), 201).await;
        let outside = id_of(&global, "id");
        assert_ne!(id, outside);
        site.members(project, &[id]).await;
        let site = site.reopen(&path).await;
        site.read(id, &before).await;

        // #47. A refused PUT cannot change another field. The next PUT changes only status.
        let at = format!("{ALL}/{id}");
        site.send("PUT", &at, json!({"name":" ", "description":"lost"}), 400)
            .await;
        site.read(id, &before).await;
        let changes = json!({"name":"Worker","description":"Runs checks","model_preference":"local",
            "complexity_default":"complex","system_prompt_override":"Read files",
            "timeout_secs":90,"max_cost_usd":1.25,"energy":0.75,"cohesion":0.25});
        let answer = site.send("PUT", &at, changes.clone(), 200).await;
        fields(&answer, &changes);
        site.read(id, &changes).await;
        let answer = site.send("PUT", &at, json!({"status":"active"}), 200).await;
        let mut after = changes;
        after["status"] = json!("active");
        after["project_id"] = json!(project);
        after["origin"] = json!("manual");
        fields(&answer, &after);
        site.read(id, &after).await;

        let site = site.reopen(&path).await;
        site.read(id, &after).await;
        site.members(project, &[id]).await;
        site.read(outside, &json!({"project_id":null,"name":"Global"}))
            .await;
        let globals: Vec<Value> = site.screens.reads("/api/personas/global").await;
        assert_eq!(globals.len(), 1);
        assert_eq!(globals[0]["id"], json!(outside));
        site.close().await;
    }

    #[tokio::test]
    async fn unlinking_file_and_function_preserves_the_other_persona() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("base");
        let site = Site::open(&path, Creation::Permise).await;
        let project = site.project("this-harness").await;
        site.code(project).await;
        let mut ids = Vec::new();
        for name in ["Edited", "Untouched"] {
            let made = site
                .send("POST", ALL, json!({"name":name,"project_id":project}), 201)
                .await;
            let id = id_of(&made, "id");
            ids.push(id);
            let files = format!("{ALL}/{id}/files");
            site.send("POST", &files, json!({"file_path":"ode #1.rs"}), 404)
                .await;
            site.relations(id, false, false).await;
            for (part, data) in [
                ("files", json!({"file_path":FILE})),
                ("files", json!({"file_path":"code #1.rs"})),
                ("functions", json!({"function_name":ENTRY})),
            ] {
                // A repeated link must still identify exactly one relation.
                let at = format!("{ALL}/{id}/{part}");
                site.send("POST", &at, data.clone(), 204).await;
                site.send("POST", &at, data, 204).await;
            }
            site.relations(id, true, true).await;
        }
        let site = site.reopen(&path).await;
        let id = ids[0];
        site.members(project, &ids).await;
        site.relations(id, true, true).await;
        // #48 and #49. Names and paths are in the body, never path segments.
        site.send(
            "DELETE",
            &format!("{ALL}/{id}/files"),
            json!({"file_path":FILE}),
            204,
        )
        .await;
        site.relations(id, false, true).await;
        site.send(
            "DELETE",
            &format!("{ALL}/{id}/functions"),
            json!({"function_name":ENTRY}),
            204,
        )
        .await;
        site.relations(id, false, false).await;
        site.relations(ids[1], true, true).await;

        let site = site.reopen(&path).await;
        site.relations(id, false, false).await;
        site.relations(ids[1], true, true).await;
        assert!(site.graph.get_file(FILE).await.unwrap().is_some());
        site.close().await;
    }

    #[tokio::test]
    async fn importing_a_real_export_skips_duplicates_then_replaces_only_the_destination() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("base");
        let site = Site::open(&path, Creation::Permise).await;
        let source = site.project("obrain").await;
        let destination = site.project("llama-obrain").await;
        let made = site
            .send(
                "POST",
                ALL,
                json!({"name":"Expert","project_id":source}),
                201,
            )
            .await;
        let id = id_of(&made, "id");
        let note = test_note(source, NoteType::Tip, "Close the fixture");
        site.graph.create_note(&note).await.unwrap();
        site.send(
            "POST",
            &format!("{ALL}/{id}/notes/{}", note.id),
            json!({"weight":0.5}),
            204,
        )
        .await;
        let package: Value = site.screens.reads(&format!("{ALL}/{id}/export")).await;
        assert_eq!(package["schema_version"], 1);
        assert_eq!(package["notes"][0]["content"], note.content);
        // #50. Refusing an unknown destination must not consume the package.
        let at = "/api/personas/import";
        let mut body =
            json!({"project_id":Uuid::new_v4(),"package":package,"conflict_strategy":"skip"});
        site.send("POST", at, body.clone(), 404).await;
        body["project_id"] = json!(destination);
        let receipt = site.send("POST", at, body.clone(), 201).await;
        let copy = id_of(&receipt, "persona_id");
        assert_ne!(id, copy);
        assert_eq!(receipt["notes_imported"], 1);
        let expected = json!({"project_id":destination,"origin":"imported","name":"Expert"});
        site.read(copy, &expected).await;
        let site = site.reopen(&path).await;
        site.read(copy, &expected).await;
        let skipped = site.send("POST", at, body.clone(), 200).await;
        assert_eq!(id_of(&skipped, "persona_id"), copy);
        assert_eq!(skipped["notes_imported"], 0);
        site.members(destination, &[copy]).await;
        let subgraph: PersonaSubgraph = site.screens.reads(&format!("{ALL}/{copy}/subgraph")).await;
        assert_eq!(subgraph.notes.len(), 1);
        assert_eq!(subgraph.notes[0].weight, 0.5);
        let imported = subgraph.notes[0].entity_id.parse::<Uuid>().unwrap();
        assert_ne!(imported, note.id);
        let stored = site.graph.get_note(imported).await.unwrap().unwrap();
        assert_eq!(stored.project_id, Some(destination));
        assert_eq!(stored.content, note.content);

        body["conflict_strategy"] = json!("replace");
        body["package"]["persona"]["description"] = json!("Replacement");
        body["package"]["notes"] = json!([]);
        let replaced = site.send("POST", at, body, 201).await;
        let replacement = id_of(&replaced, "persona_id");
        assert_ne!(replacement, copy);
        let site = site.reopen(&path).await;
        site.members(destination, &[replacement]).await;
        site.members(source, &[id]).await;
        site.read(
            replacement,
            &json!({"description":"Replacement","origin":"imported","project_id":destination}),
        )
        .await;
        assert_eq!(
            site.screens
                .ask("GET", &format!("{ALL}/{copy}"), None)
                .await
                .0,
            StatusCode::NOT_FOUND
        );
        assert!(site
            .graph
            .get_persona_subgraph(replacement)
            .await
            .unwrap()
            .notes
            .is_empty());
        let original = site.graph.get_persona_subgraph(id).await.unwrap();
        assert_eq!(original.notes.len(), 1);
        assert_eq!(original.notes[0].entity_id, note.id.to_string());
        site.close().await;
    }

    #[tokio::test]
    async fn building_from_a_pattern_or_entry_function_persists_only_matching_relations() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("base");
        let site = Site::open(&path, Creation::Permise).await;
        let project = site.project("this").await;
        site.code(project).await;
        // #51. Match one file and leave the unrelated test file out.
        let at = "/api/personas/auto-build";
        site.send(
            "POST",
            at,
            json!({"project_id":project,"name":"Missing source"}),
            400,
        )
        .await;
        site.members(project, &[]).await;
        let mut ids = Vec::new();
        for (name, mut body, file) in [
            ("Pattern", json!({"file_pattern":"src/oracle/*.rs"}), true),
            ("Entry", json!({"entry_function":ENTRY,"depth":3}), false),
        ] {
            body["project_id"] = json!(project);
            body["name"] = json!(name);
            body["description"] = json!("Code");
            let created = site.send("POST", at, body, 201).await;
            let id = id_of(&created, "id");
            ids.push(id);
            fields(
                &created,
                &json!({"project_id":project,"name":name,"origin":"auto_build"}),
            );
            site.relations(id, file, !file).await;
        }
        let site = site.reopen(&path).await;
        site.members(project, &ids).await;
        for (i, name) in ["Pattern", "Entry"].into_iter().enumerate() {
            site.read(ids[i],&json!({"project_id":project,"name":name,"description":"Code","origin":"auto_build"})).await;
            site.relations(ids[i], i == 0, i == 1).await;
        }
        site.close().await;
    }
}

/// Forms 35–36. Real REST requests over a fresh Obrain store. Scoring a saved
/// protocol must not start a run or change the definition that was composed.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn protocol_forms_on_obrain_survive_reopen_without_starting_a_run() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::protocol::routing::{
        compute_affinity, ContextVector, DimensionWeights, RelevanceVector,
    };
    use crate::test_helpers::{mock_app_state, router_over, test_note};
    use uuid::Uuid;

    const COMPOSE: &str = "/api/protocols/compose";
    const SIMULATE: &str = "/api/protocols/simulate";

    async fn open(path: &std::path::Path, mode: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, mode).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn listed(screens: &Screens, project: Uuid, protocol: Option<Uuid>, skill: Option<Uuid>) {
        for (resource, expected) in [("protocols", protocol), ("skills", skill)] {
            let at = format!("/api/{resource}?project_id={project}&offset=0&limit=100");
            let page: Counted<Value> = screens.reads(&at).await;
            let count = usize::from(expected.is_some());
            assert_eq!((page.total, page.items.len()), (count, count), "{at}");
            if let Some(id) = expected {
                assert_eq!(page.items[0]["id"], json!(id));
                assert_eq!(page.items[0]["project_id"], json!(project));
            }
        }
    }

    fn id(value: &Value) -> Uuid {
        value.as_str().unwrap().parse().unwrap()
    }

    async fn check(
        screens: &Screens,
        graph: &ObrainGraphStore,
        body: &Value,
        protocol: Uuid,
        skill: Uuid,
    ) -> Vec<Uuid> {
        let project = id(&body["project_id"]);
        listed(screens, project, Some(protocol), Some(skill)).await;
        let at = format!("/api/protocols/{protocol}");
        let detail: Value = screens.reads(&at).await;
        assert_eq!(detail["id"], json!(protocol));
        assert_eq!(detail["skill_id"], json!(skill));
        assert_eq!(detail["protocol_category"], body["category"]);
        for key in ["name", "project_id", "description", "relevance_vector"] {
            assert_eq!(detail[key], body[key], "{key}");
        }

        // Match by name, never by the order returned by the storage engine.
        let mut keys = Vec::new();
        let mut states = HashMap::new();
        let found = detail["states"].as_array().unwrap();
        assert_eq!(found.len(), 3);
        for asked in body["states"].as_array().unwrap() {
            let state = found.iter().find(|s| s["name"] == asked["name"]).unwrap();
            assert_eq!(state["protocol_id"], json!(protocol));
            for field in ["state_type", "description", "action"] {
                assert_eq!(state[field], asked[field], "{field}");
            }
            let key = id(&state["id"]);
            assert!(!keys.contains(&key));
            keys.push(key);
            states.insert(asked["name"].as_str().unwrap(), key);
        }
        assert_eq!(detail["entry_state"], json!(states["ready"]));
        assert_eq!(detail["terminal_states"], json!([states["done"]]));
        let edges = detail["transitions"].as_array().unwrap();
        assert_eq!(edges.len(), 2);
        for asked in body["transitions"].as_array().unwrap() {
            let edge = edges
                .iter()
                .find(|e| e["trigger"] == asked["trigger"])
                .unwrap();
            assert_eq!(edge["protocol_id"], json!(protocol));
            assert_eq!(edge["guard"], asked["guard"]);
            for field in ["from_state", "to_state"] {
                let name = asked[field].as_str().unwrap();
                assert_eq!(edge[field], json!(states[name]), "{field}");
            }
            let key = id(&edge["id"]);
            assert!(!keys.contains(&key));
            keys.push(key);
        }

        let at = format!("/api/skills/{skill}");
        let saved: Value = screens.reads(&at).await;
        assert_eq!(saved["id"], json!(skill));
        assert_eq!(saved["project_id"], json!(project));
        assert_eq!(saved["name"], "Skill: review");
        assert_eq!(saved["description"], body["description"]);
        let stored = graph.get_skill(skill).await.unwrap().unwrap();
        assert_eq!(stored.status, crate::skills::SkillStatus::Active);
        let persisted: Value =
            serde_json::from_slice(&serde_json::to_vec(&stored).unwrap()).unwrap();
        assert_eq!(saved, persisted);

        // Compose validates each state_name. Only the skill membership is
        // persisted, so the member list cannot prove a per-state association.
        let members: Value = screens.reads(&format!("{at}/members")).await;
        assert_eq!(members["decisions"], json!([]));
        let notes = members["notes"].as_array().unwrap();
        assert_eq!(notes.len(), 2);
        for binding in body["notes"].as_array().unwrap() {
            let expected = &binding["note_id"];
            assert_eq!(notes.iter().filter(|n| &n["id"] == expected).count(), 1);
            let note = notes.iter().find(|n| &n["id"] == expected).unwrap();
            assert_eq!(note["project_id"], json!(project));
        }

        let (runs, total) = graph
            .list_protocol_runs(protocol, None, 100, 0)
            .await
            .unwrap();
        assert!(runs.is_empty());
        assert_eq!(total, 0);
        keys
    }

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("base");
    let project = test_project_named("form-protocols");
    let other = test_project_named("form-protocols-outside");
    let first = test_note(project.id, NoteType::Tip, "Inspect the change.");
    let second = test_note(project.id, NoteType::Gotcha, "Read the tests.");
    let body = json!({
        "project_id":project.id, "name":"review", "description":"Review a change", "category":"business",
        "states":[
            {"name":"ready","state_type":"start","description":"Pending review"},
            {"name":"reviewing","state_type":"intermediate","description":"Read the diff","action":"inspect"},
            {"name":"done","state_type":"terminal","description":"Reviewed"}
        ],
        "transitions":[
            {"from_state":"ready","to_state":"reviewing","trigger":"begin"},
            {"from_state":"reviewing","to_state":"done","trigger":"accept","guard":"approved"}
        ],
        "notes":[{"note_id":first.id,"state_name":"ready"},{"note_id":second.id,"state_name":"reviewing"}],
        "relevance_vector":{"phase":0.75,"structure":0.5,"domain":0.25,"resource":1.0,"lifecycle":0.5}
    });

    let (protocol, skill, keys);
    {
        let (graph, screens) = open(&path, Creation::Permise).await;
        graph.create_project(&project).await.unwrap();
        graph.create_project(&other).await.unwrap();
        graph.create_note(&first).await.unwrap();
        graph.create_note(&second).await.unwrap();

        // #35. An invalid second reference must leave neither a partial
        // protocol nor a skill with just the first note.
        for (pointer, invalid, expected) in [
            (
                "/transitions/1/to_state",
                json!("missing"),
                StatusCode::BAD_REQUEST,
            ),
            (
                "/notes/1/state_name",
                json!("missing"),
                StatusCode::BAD_REQUEST,
            ),
            (
                "/notes/1/note_id",
                json!(Uuid::new_v4()),
                StatusCode::NOT_FOUND,
            ),
        ] {
            let mut request = body.clone();
            *request.pointer_mut(pointer).unwrap() = invalid;
            let (status, reply) = screens.ask("POST", COMPOSE, Some(request)).await;
            assert_eq!(
                status,
                expected,
                "{pointer} {}",
                String::from_utf8_lossy(&reply)
            );
            listed(&screens, project.id, None, None).await;
        }

        let (status, reply) = screens.ask("POST", COMPOSE, Some(body.clone())).await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "{}",
            String::from_utf8_lossy(&reply)
        );
        let ack: Value = serde_json::from_slice(&reply).unwrap();
        protocol = id(&ack["protocol_id"]);
        skill = id(&ack["skill_id"]);
        assert_ne!(protocol, skill);
        assert_eq!(ack["states_created"], 3);
        assert_eq!(ack["transitions_created"], 2);
        assert_eq!(ack["notes_linked"], 2);
        assert_eq!(
            screens.ask("POST", COMPOSE, Some(body.clone())).await.0,
            StatusCode::CONFLICT
        );
        keys = check(&screens, &graph, &body, protocol, skill).await;
        listed(&screens, other.id, None, None).await;
        drop(screens);
        graph.close().await.unwrap();
    }

    {
        let (graph, screens) = open(&path, Creation::Interdite).await;
        assert_eq!(check(&screens, &graph, &body, protocol, skill).await, keys);

        // #36. Use the actual scorer over the vector sent at creation, not the
        // vector read back from storage. This catches fallback to defaults.
        let missing = json!({"protocol_id":Uuid::new_v4(),"context":body["relevance_vector"]});
        assert_eq!(
            screens.ask("POST", SIMULATE, Some(missing)).await.0,
            StatusCode::NOT_FOUND
        );
        let before = graph.get_protocol(protocol).await.unwrap().unwrap();
        let skill_before = graph.get_skill(skill).await.unwrap().unwrap();
        let relevance: RelevanceVector =
            serde_json::from_value(body["relevance_vector"].clone()).unwrap();
        for context in [
            body["relevance_vector"].clone(),
            json!({"phase":0.25,"structure":0.75,"domain":1.0,"resource":0.25,"lifecycle":0.0}),
        ] {
            let request = json!({"protocol_id":protocol,"context":context});
            let (status, reply) = screens.ask("POST", SIMULATE, Some(request)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&reply)
            );
            let result: Value = serde_json::from_slice(&reply).unwrap();
            assert_eq!(result["context_used"], context);
            let input: ContextVector = serde_json::from_value(context).unwrap();
            let expected = compute_affinity(&input, &relevance, &DimensionWeights::default());
            assert!((result["score"].as_f64().unwrap() - expected.score).abs() < 1e-10);
            assert_eq!(result["would_activate"], json!(expected.score >= 0.6));
            assert_eq!(result["explanation"], expected.explanation);
            // Compare via the same JSON wire conversion as the handler.
            let dimensions: Value =
                serde_json::from_slice(&serde_json::to_vec(&expected.dimensions).unwrap()).unwrap();
            assert_eq!(result["dimensions"], dimensions);
        }
        let after = graph.get_protocol(protocol).await.unwrap().unwrap();
        assert_eq!(json!(before), json!(after));
        let skill_after = graph.get_skill(skill).await.unwrap().unwrap();
        assert_eq!(json!(skill_before), json!(skill_after));
        assert_eq!(check(&screens, &graph, &body, protocol, skill).await, keys);
        drop(screens);
        graph.close().await.unwrap();
    }

    let (graph, screens) = open(&path, Creation::Interdite).await;
    assert_eq!(check(&screens, &graph, &body, protocol, skill).await, keys);
    listed(&screens, other.id, None, None).await;
    drop(screens);
    graph.close().await.unwrap();
}

/// Forms 80–82. Create and edit, reopen for an import from a signed export,
/// then reopen again to check both projects and the imported membership.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn skill_forms_on_obrain_survive_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::skills::{SkillNode, SkillStatus};
    use crate::test_helpers::{mock_app_state, router_over, test_note};
    use uuid::Uuid;

    async fn open(path: &std::path::Path, mode: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, mode).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn check(
        screens: &Screens,
        graph: &ObrainGraphStore,
        project: Uuid,
        skill: Uuid,
        status: SkillStatus,
    ) -> Uuid {
        let at = format!("/api/skills/{skill}");
        let stored = graph.get_skill(skill).await.unwrap().unwrap();
        assert_eq!(stored.project_id, Some(project));
        assert_eq!(stored.name, "Review");
        assert_eq!(stored.description, "Review a change");
        assert_eq!(stored.tags, ["code", "review"]);
        assert_eq!(stored.status, status);
        assert_eq!(stored.context_template.as_deref(), Some("Read the diff.\n"));
        assert_eq!(
            stored.imported_at.is_some(),
            status == SkillStatus::Imported
        );
        let expected = serde_json::to_value(&stored).unwrap();
        assert_eq!(screens.reads::<Value>(&at).await, expected);
        let list = format!("/api/skills?project_id={project}&offset=0&limit=100");
        let page: Counted<Value> = screens.reads(&list).await;
        assert_eq!(page.total, 1);
        assert_eq!(page.items, [expected]);

        let (notes, decisions) = graph.get_skill_members(skill).await.unwrap();
        assert_eq!(notes.len(), 1);
        assert!(decisions.is_empty());
        let note = &notes[0];
        assert_eq!(note.project_id, Some(project));
        assert_eq!(note.content, "Review the tests.");
        assert_eq!(
            note.tags.iter().any(|tag| tag == "imported"),
            status == SkillStatus::Imported
        );
        let members: Value = screens.reads(&format!("{at}/members")).await;
        assert_eq!(members["notes"].as_array().unwrap().len(), 1);
        assert_eq!(members["notes"][0]["id"], json!(note.id));
        assert_eq!(members["decisions"], json!([]));
        note.id
    }

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("base");
    let source = test_project_named("form-skills-source");
    let target = test_project_named("form-skills-target");
    let (skill, original_note, package);
    {
        let (graph, screens) = open(&path, Creation::Permise).await;
        graph.create_project(&source).await.unwrap();
        graph.create_project(&target).await.unwrap();

        // #80. The form omits empty optional fields.
        let empty = json!({"project_id":source.id, "name":" "});
        assert_eq!(
            screens.ask("POST", "/api/skills", Some(empty)).await.0,
            StatusCode::BAD_REQUEST
        );
        let created: SkillNode = screens
            .writes(
                "/api/skills",
                json!({
                    "project_id":source.id, "name":"Review","tags":["code","review"]
                }),
            )
            .await;
        skill = created.id;
        let at = format!("/api/skills/{skill}");
        assert_eq!(created.status, SkillStatus::Emerging);
        assert!(created.description.is_empty());
        assert_eq!(created.project_id, Some(source.id));

        // #81. No project_id on PUT. An invalid transition must not change the name.
        let invalid = json!({"name":"discard","status":"imported"});
        assert_eq!(
            screens.ask("PUT", &at, Some(invalid)).await.0,
            StatusCode::BAD_REQUEST
        );
        screens
            .changes("PUT", &at, Some(json!({"description":"Review a change"})))
            .await;
        screens
            .changes(
                "PUT",
                &at,
                Some(json!({"context_template":"Read the diff.\n"})),
            )
            .await;
        screens
            .changes("PUT", &at, Some(json!({"status":"active"})))
            .await;

        // A valid package requires a real note. The test router signs its own exports.
        let note = test_note(
            source.id,
            crate::notes::NoteType::Gotcha,
            "Review the tests.",
        );
        graph.create_note(&note).await.unwrap();
        original_note = note.id;
        screens
            .changes(
                "POST",
                &format!("{at}/members"),
                Some(json!({
                    "entity_type":"note","entity_id":original_note
                })),
            )
            .await;
        assert_eq!(
            check(&screens, &graph, source.id, skill, SkillStatus::Active).await,
            original_note
        );
        package = screens
            .reads::<Value>(&format!(
                "{at}/export?source_project_name=form-skills-source"
            ))
            .await;
        assert!(package["signature"].is_object());
        assert_eq!(package["notes"].as_array().unwrap().len(), 1);
        drop(screens);
        graph.close().await.unwrap();
    }

    let (imported, imported_note);
    {
        let (graph, screens) = open(&path, Creation::Interdite).await;
        assert_eq!(
            check(&screens, &graph, source.id, skill, SkillStatus::Active).await,
            original_note
        );

        // #82. The import receives the complete exported JSON, never a reconstructed subset.
        let route = "/api/skills/import";
        let input = json!({"project_id":target.id,"package":package,"conflict_strategy":"skip"});
        let mut incoherent = input.clone();
        incoherent["package"]["notes"] = json!([]);
        assert_eq!(
            screens.ask("POST", route, Some(incoherent)).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            graph
                .list_skills(Some(target.id), None, 100, 0)
                .await
                .unwrap()
                .1,
            0
        );
        let receipt: Value = screens.writes(route, &input).await;
        imported = serde_json::from_value::<Uuid>(receipt["skill_id"].clone()).unwrap();
        assert_ne!(imported, skill);
        assert_eq!(receipt["notes_created"], 1);
        assert_eq!(receipt["decisions_imported"], 0);
        assert_eq!(receipt["was_merged"], false);
        assert_eq!(
            screens.ask("POST", route, Some(input)).await.0,
            StatusCode::CONFLICT
        );
        imported_note = check(&screens, &graph, target.id, imported, SkillStatus::Imported).await;
        assert_ne!(imported_note, original_note);
        drop(screens);
        graph.close().await.unwrap();
    }

    let (graph, screens) = open(&path, Creation::Interdite).await;
    assert_eq!(
        check(&screens, &graph, source.id, skill, SkillStatus::Active).await,
        original_note
    );
    assert_eq!(
        check(&screens, &graph, target.id, imported, SkillStatus::Imported).await,
        imported_note
    );
    drop(screens);
    graph.close().await.unwrap();
}

/// #87 and #88. Persist only disabled configurations in a private store.
/// No provider, chat manager or protocol runner is started.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn event_triggers_on_obrain_survive_reopen() {
    use crate::obrain::{Creation, ObrainGraphStore};
    use crate::protocol::{Protocol, ProtocolState};
    use crate::test_helpers::{mock_app_state, router_over};
    use std::collections::BTreeSet;
    use uuid::Uuid;

    const ALL: &str = "/api/event-triggers";

    async fn open(path: &std::path::Path, creation: Creation) -> (Arc<ObrainGraphStore>, Screens) {
        let graph = Arc::new(ObrainGraphStore::open(path, creation).unwrap());
        assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
        let mut state = mock_app_state();
        state.neo4j = graph.clone();
        let screens = Screens::new(router_over(state).await.0);
        (graph, screens)
    }

    async fn create(screens: &Screens, body: Value) -> Uuid {
        // Missing enabled would mean true on POST.
        assert_eq!(body["enabled"], false);
        let (status, bytes) = screens.ask("POST", ALL, Some(body.clone())).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let answer: Value = serde_json::from_slice(&bytes).unwrap();
        for (field, expected) in body.as_object().unwrap() {
            assert_eq!(&answer[field.as_str()], expected, "{field}");
        }
        serde_json::from_value(answer["id"].clone()).unwrap()
    }

    async fn update(screens: &Screens, at: &str, body: Value) {
        assert!(body.get("enabled").is_none());
        let (status, bytes) = screens.ask("PUT", at, Some(body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            json!({"ok":true})
        );
    }

    async fn check(graph: &ObrainGraphStore, screens: &Screens, id: Uuid, expected: &Value) {
        let read: Value = screens.reads(&format!("{ALL}/{id}")).await;
        let stored = graph.get_event_trigger(id).await.unwrap().unwrap();
        for record in [read, serde_json::to_value(stored).unwrap()] {
            assert_eq!(record["id"], json!(id));
            assert_eq!(record["enabled"], false);
            for (field, wanted) in expected.as_object().unwrap() {
                // In particular, require an explicit null after clearing.
                assert_eq!(record.get(field), Some(wanted), "{id} {field}");
            }
        }
    }

    async fn visible(screens: &Screens, project: Uuid, expected: &[Uuid]) {
        let rows: Vec<Value> = screens.reads(&format!("{ALL}?project_id={project}")).await;
        assert_eq!(rows.len(), expected.len());
        let ids = rows
            .iter()
            .map(|row| {
                assert_eq!(row["enabled"], false);
                serde_json::from_value::<Uuid>(row["id"].clone()).unwrap()
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(ids, expected.iter().copied().collect::<BTreeSet<_>>());
    }

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("base");
    let (graph, screens) = open(&path, Creation::Permise).await;
    let mut first = test_project_named("synthetic-trigger-a");
    let mut second = test_project_named("synthetic-trigger-b");
    for project in [&mut first, &mut second] {
        let root = temp.path().join(&project.slug);
        std::fs::create_dir(&root).unwrap();
        project.root_path = root.to_string_lossy().into_owned();
        graph.create_project(project).await.unwrap();
    }
    // A global protocol available in both projects, with no executable action.
    let protocol = Protocol::new(None, "Synthetic inert protocol", Uuid::new_v4());
    graph.upsert_protocol(&protocol).await.unwrap();
    let mut state = ProtocolState::new(protocol.id, "inert");
    state.id = protocol.entry_state;
    graph.upsert_protocol_state(&state).await.unwrap();

    let malformed = json!({"name":"Invalid", "protocol_id":"invalid", "enabled":false});
    assert_eq!(
        screens.ask("POST", ALL, Some(malformed)).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let unknown = format!("{ALL}/{}", Uuid::new_v4());
    assert_eq!(
        screens
            .ask("PUT", &unknown, Some(json!({"enabled":false})))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert!(screens.reads::<Vec<Value>>(ALL).await.is_empty());

    let bare = create(
        &screens,
        json!({
            "name":"Synthetic global","protocol_id":protocol.id,"enabled":false
        }),
    )
    .await;
    let global = json!({
        "name":"Synthetic global","protocol_id":protocol.id,"enabled":false,
        "entity_type_pattern":null,"action_pattern":null,"payload_conditions":null,
        "cooldown_secs":0,"project_scope":null
    });
    let configured = json!({
        "name":"Synthetic scoped","protocol_id":protocol.id,"enabled":false,
        "entity_type_pattern":"task","action_pattern":"updated",
        "payload_conditions":{"status":["completed"],"source":"synthetic"},
        "cooldown_secs":60,"project_scope":first.id
    });
    let id = create(&screens, configured.clone()).await;
    let at = format!("{ALL}/{id}");
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    check(&graph, &screens, bare, &global).await;
    check(&graph, &screens, id, &configured).await;
    visible(&screens, first.id, &[bare, id]).await;
    visible(&screens, second.id, &[bare]).await;
    let invalid = json!({"name":"Rejected","project_scope":"invalid"});
    assert_eq!(
        screens.ask("PUT", &at, Some(invalid)).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    check(&graph, &screens, id, &configured).await;
    // The form sends only its changed fields. A zero cooldown is a value.
    update(&screens, &at, json!({"name":"Renamed","cooldown_secs":0})).await;
    let mut moved = configured.clone();
    moved["name"] = json!("Renamed");
    moved["cooldown_secs"] = json!(0);
    check(&graph, &screens, id, &moved).await;
    update(&screens, &at, json!({"project_scope":second.id})).await;
    moved["project_scope"] = json!(second.id);
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    check(&graph, &screens, id, &moved).await;
    visible(&screens, first.id, &[bare]).await;
    visible(&screens, second.id, &[bare, id]).await;
    let clear = json!({
        "entity_type_pattern":null,"action_pattern":null,
        "payload_conditions":null,"project_scope":null
    });
    update(&screens, &at, clear).await;
    drop(screens);
    graph.close().await.unwrap();
    drop(graph);

    let (graph, screens) = open(&path, Creation::Interdite).await;
    let mut cleared = global.clone();
    cleared["name"] = json!("Renamed");
    check(&graph, &screens, id, &cleared).await;
    check(&graph, &screens, bare, &global).await;
    for project in [first.id, second.id] {
        visible(&screens, project, &[bare, id]).await;
    }
    assert!(graph
        .list_event_triggers(None, true)
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        graph
            .list_protocol_runs(protocol.id, None, 1, 0)
            .await
            .unwrap()
            .1,
        0
    );
    drop(screens);
    graph.close().await.unwrap();
}

#[cfg(feature = "obrain-backend")]
mod settings;
