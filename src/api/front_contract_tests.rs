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
use po_contract::decisions::{
    AffectsRelation, DecisionChange, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use po_contract::documents::{Document, DocumentFormat};
use po_contract::feedback::{CreateFeedbackRequest, FeedbackTarget};
use po_contract::notes::{
    NoteChanged, NoteFound, NoteImportance, NoteInvalidated, NoteSeen, NoteStatus, NoteType,
    NoteWritten, NotesAround,
};
use po_contract::plans::{
    AddConstraintRequest, ConstraintSeen, ConstraintType, CreatePlanRequest, CreateTaskRequest,
    LinkPlanToProjectRequest, PlanSeen, PlanStatus, PlanWhole, TasksDone, UpdatePlanFullRequest,
    UpdatePlanRequest,
};
use po_contract::rfcs::{RfcGoes, RfcSeen, RfcStatus};
use po_contract::tasks::{
    AddDependenciesRequest, AddStepRequest, CommitSeen, CreateDecisionRequest, LinkCommitRequest,
    ModelAlias, StepSeen, StepStatus, TaskListed, TaskPlace, TaskSeen, TaskStatus, TaskWhole,
    UpdateStepRequest, UpdateTaskRequest, WorkedOn,
};
use po_contract::workspaces::{ProjectProfile, ProjectSeen, WorkspaceNode};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::neo4j::mock::MockGraphStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{
    router_with_auth, test_bearer_token, test_chat_session, test_project_named, test_workspace,
};

/// What a screen sends.
fn sent(with: &impl serde::Serialize) -> Option<Value> {
    Some(serde_json::to_value(with).unwrap())
}

struct Screens(axum::Router);

impl Screens {
    async fn ask(&self, method: &str, at: &str, with: Option<Value>) -> (StatusCode, Vec<u8>) {
        let asked = Request::builder().method(method).uri(at);
        let asked = asked.header("authorization", test_bearer_token());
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
    let screens = Screens(router_with_auth(graph).await);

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
    let screens = Screens(router_with_auth(graph).await);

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
    let screens = Screens(router_with_auth(graph).await);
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
    let screens = Screens(router_with_auth(graph.clone()).await);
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
    let screens = Screens(router_with_auth(graph.clone()).await);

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
async fn verdicts_follow_the_task_even_after_adding_another_default_to_its_plan() {
    let graph = Arc::new(MockGraphStore::new());
    let execution = test_project_named("execution");
    let primary = test_project_named("primary");
    graph.create_project(&execution).await.unwrap();
    graph.create_project(&primary).await.unwrap();
    let screens = Screens(router_with_auth(graph).await);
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
    let screens = Screens(router_with_auth(graph).await);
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
        let screens = Screens(router_over(state).await.0);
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
        let screens = Screens(router_over(state).await.0);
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
    let screens = Screens(router_over(state).await.0);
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
