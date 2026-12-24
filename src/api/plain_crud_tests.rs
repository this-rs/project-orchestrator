//! What the API answers for the constraints of a plan, the lifecycle hooks, the analysis profiles, the releases and
//! the milestones: statuses, bodies, events. Each was written while `src/api/` served it, to hold unchanged once
//! this-rs does (`src/modules/`).
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use tokio::sync::broadcast::Receiver;
use tower::ServiceExt;
use uuid::Uuid;

use crate::events::CrudEvent;
use crate::graph::models::AnalysisProfile;
use crate::lifecycle::{LifecycleActionType, LifecycleHook, LifecycleScope};
use crate::neo4j::mock::MockGraphStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::test_helpers::{
    router_with_auth_and_events, test_bearer_token, test_commit, test_plan, test_project,
    test_step, test_task,
};

struct Api {
    app: Router,
    events: Receiver<CrudEvent>,
}

impl Api {
    async fn new(graph: Arc<MockGraphStore>) -> Self {
        let (app, bus) = router_with_auth_and_events(graph).await;
        let events = bus.subscribe();
        Self { app, events }
    }

    /// The status, and the body: `null` when there is none, a text when it is no JSON.
    async fn ask(&self, method: &str, uri: &str, body: Option<Value>) -> (u16, Value) {
        let request = Request::builder()
            .method(method)
            .uri(uri)
            .header("authorization", test_bearer_token())
            .header("content-type", "application/json")
            .body(body.map_or_else(Body::empty, |b| Body::from(b.to_string())))
            .unwrap();
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let body = response.into_body();
        let body = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let text = || Value::from(String::from_utf8_lossy(&body).into_owned());
        let said = match body.is_empty() {
            true => Value::Null,
            false => serde_json::from_slice(&body).unwrap_or_else(|_| text()),
        };
        (status, said)
    }

    async fn get(&self, uri: &str) -> (u16, Value) {
        self.ask("GET", uri, None).await
    }

    /// Among the events since the last time, one says exactly this.
    fn told(
        &mut self,
        kind: &str,
        action: &str,
        id: &Value,
        payload: Value,
        project: Option<Uuid>,
    ) {
        self.said(kind, action, id, |event| {
            let of_project = event.get("project_id").and_then(Value::as_str);
            event["payload"] == payload && of_project == project.map(|p| p.to_string()).as_deref()
        });
    }

    fn said(&mut self, kind: &str, action: &str, id: &Value, this: impl Fn(&Value) -> bool) {
        let events = std::iter::from_fn(|| self.events.try_recv().ok());
        let events: Vec<Value> = events.map(|e| serde_json::to_value(e).unwrap()).collect();
        let of_it = |event: &&Value| {
            event["entity_type"] == kind && event["action"] == action && event["entity_id"] == *id
        };
        let found = events.iter().filter(of_it).any(this);
        assert!(found, "{kind} {action}: {events:#?}");
    }
}

fn error(status: StatusCode, message: &str) -> (u16, Value) {
    (status.as_u16(), json!({ "error": message }))
}

#[tokio::test]
async fn the_constraints_of_a_plan() {
    let graph = Arc::new(MockGraphStore::new());
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    let mut api = Api::new(graph).await;
    let of_plan = format!("/api/plans/{}/constraints", plan.id);
    assert_eq!(api.get(&of_plan).await, (200, json!([])));

    let asked = json!({"constraint_type": "security", "description": "nothing in clear"});
    let (status, made) = api.ask("POST", &of_plan, Some(asked)).await;
    let id = made["id"].clone();
    let one = format!("/api/constraints/{}", id.as_str().unwrap());
    let whole = json!({"id": id, "constraint_type": "security", "description": "nothing in clear", "enforced_by": null});
    assert_eq!((status, &made), (200, &whole));
    let payload = json!({"plan_id": plan.id, "constraint_type": "security"});
    api.told("constraint", "created", &id, payload, None);
    assert_eq!(api.get(&of_plan).await, (200, json!([made])));
    assert_eq!(api.get(&one).await, (200, made));

    let change = json!({"constraint_type": "style", "enforced_by": "clippy"});
    let changed = api.ask("PATCH", &one, Some(change)).await;
    assert_eq!(changed, (204, Value::Null));
    let payload = json!({ "constraint_id": id });
    api.told("constraint", "updated", &id, payload, None);
    let now = json!({"id": id, "constraint_type": "style", "description": "nothing in clear", "enforced_by": "clippy"});
    assert_eq!(api.get(&one).await, (200, now));

    let gone = api.ask("DELETE", &one, None).await;
    assert_eq!(gone, (204, Value::Null));
    api.told("constraint", "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Constraint not found");
    assert_eq!(api.get(&one).await, none);
    assert_eq!(api.get(&of_plan).await, (200, json!([])));

    let nobody = Uuid::new_v4();
    let of_nobody = format!("/api/plans/{nobody}/constraints");
    let asked = json!({"constraint_type": "style", "description": "x"});
    let refused = api.ask("POST", &of_nobody, Some(asked)).await;
    let no_plan = format!("Plan {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_plan));
    let asked = json!({"constraint_type": "whim", "description": "x"});
    assert_eq!(api.ask("POST", &of_plan, Some(asked)).await.0, 422);
    assert_eq!(api.get("/api/constraints/none").await.0, 400);
}

#[tokio::test]
async fn the_lifecycle_hooks() {
    let graph = Arc::new(MockGraphStore::new());
    let mut native = LifecycleHook::new(
        "native".into(),
        LifecycleScope::Task,
        "failed".into(),
        LifecycleActionType::EmitAlert,
        json!({}),
    );
    native.builtin = true;
    graph.create_lifecycle_hook(&native).await.unwrap();
    let mut api = Api::new(graph).await;
    let [project, another] = [(); 2].map(|()| Uuid::new_v4());

    let asked = json!({
        "name": "tell", "scope": "task", "on_status": "completed", "action_type": "emit_alert",
        "priority": 7, "project_id": project,
    });
    let (status, made) = api.ask("POST", "/api/lifecycle-hooks", Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "name": "tell", "description": null, "scope": "task", "on_status": "completed",
        "action_type": "emit_alert", "action_config": {}, "priority": 7, "enabled": true,
        "builtin": false, "project_id": project, "created_at": made["created_at"], "updated_at": null,
    });
    assert_eq!((status, &made), (200, &whole));
    let payload = json!({"name": "tell", "scope": "Task"});
    api.told("lifecycle_hook", "created", &id, payload, Some(project));

    let names = |listed: (u16, Value)| {
        assert_eq!(listed.0, 200);
        let names = listed.1.as_array().unwrap().iter();
        names.map(|h| h["name"].clone()).collect::<Vec<_>>()
    };
    let of = |project: &str| format!("/api/lifecycle-hooks?project_id={project}");
    let both = ["tell", "native"];
    assert_eq!(names(api.get("/api/lifecycle-hooks").await), both);
    assert_eq!(names(api.get(&of(&project.to_string())).await), both);
    assert_eq!(names(api.get(&of(&another.to_string())).await), ["native"]);
    // What is no identifier filters nothing.
    assert_eq!(names(api.get(&of("none")).await), both);

    let one = format!("/api/lifecycle-hooks/{}", id.as_str().unwrap());
    assert_eq!(api.get(&one).await, (200, made));
    let off = json!({"enabled": false, "description": "quiet"});
    assert_eq!(api.ask("PATCH", &one, Some(off)).await, (200, Value::Null));
    api.told(
        "lifecycle_hook",
        "updated",
        &id,
        json!({ "hook_id": id }),
        None,
    );
    let now = api.get(&one).await.1;
    assert_eq!(
        (&now["enabled"], &now["description"]),
        (&json!(false), &json!("quiet"))
    );

    assert_eq!(api.ask("DELETE", &one, None).await, (204, Value::Null));
    api.told("lifecycle_hook", "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Lifecycle hook not found");
    assert_eq!(api.get(&one).await, none);
    let native = format!("/api/lifecycle-hooks/{}", native.id);
    let refused = api.ask("DELETE", &native, None).await;
    assert_eq!(
        refused,
        error(StatusCode::CONFLICT, "Cannot delete builtin lifecycle hook")
    );
}

#[tokio::test]
async fn the_analysis_profiles() {
    let graph = Arc::new(MockGraphStore::new());
    let native = AnalysisProfile {
        id: "native".into(),
        project_id: None,
        name: "native".into(),
        description: None,
        edge_weights: Default::default(),
        fusion_weights: Default::default(),
        is_builtin: true,
    };
    graph.create_analysis_profile(&native).await.unwrap();
    let mut api = Api::new(graph).await;
    let profiles = "/api/analysis-profiles";

    let project = Uuid::new_v4();
    let asked = json!({"name": "mine", "project_id": project, "edge_weights": {"IMPORTS": 0.5}});
    let (status, made) = api.ask("POST", profiles, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "project_id": project, "name": "mine", "description": null,
        "edge_weights": {"IMPORTS": 0.5}, "fusion_weights": native.fusion_weights, "is_builtin": false,
    });
    assert_eq!((status, &made), (201, &whole));
    let payload = json!({"name": "mine", "project_id": project});
    api.told("analysis_profile", "created", &id, payload, Some(project));

    let native = json!(native);
    assert_eq!(api.get(profiles).await, (200, json!([native])));
    let of_project = format!("{profiles}?project_id={project}");
    assert_eq!(api.get(&of_project).await, (200, json!([native, made])));
    let one = format!("{profiles}/{}", id.as_str().unwrap());
    assert_eq!(api.get(&one).await, (200, made));

    let refusals = [
        (json!({"name": " "}), "name cannot be empty"),
        (
            json!({"name": "n".repeat(201)}),
            "name must be 200 characters or less",
        ),
        (
            json!({"name": "n", "edge_weights": {"CALLS": -1.0}}),
            "edge weight for 'CALLS' must be non-negative, got -1",
        ),
    ];
    for (asked, message) in refusals {
        let refused = api.ask("POST", profiles, Some(asked)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, message));
    }

    assert_eq!(api.ask("DELETE", &one, None).await, (204, Value::Null));
    api.told("analysis_profile", "deleted", &id, Value::Null, None);
    let none = format!("Analysis profile '{}' not found", id.as_str().unwrap());
    assert_eq!(api.get(&one).await, error(StatusCode::NOT_FOUND, &none));
    let refused = api.ask("DELETE", &format!("{profiles}/native"), None).await;
    let native = "Cannot delete built-in profile 'native'";
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, native));
}

#[tokio::test]
async fn the_releases_of_a_project() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, plan, task) = (test_project(), test_plan(), test_task());
    let commit = test_commit("abc123", "feat: one");
    graph.create_project(&project).await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    graph.create_commit(&commit).await.unwrap();
    let mut api = Api::new(graph).await;
    let of_project = format!("/api/projects/{}/releases", project.id);
    let page = |items: Vec<&Value>| {
        let total = items.len();
        json!({"items": items, "total": total, "limit": 50, "offset": 0, "has_more": false})
    };
    assert_eq!(api.get(&of_project).await, (200, page(vec![])));

    let asked = json!({"version": "1.0.0", "title": "First"});
    let (status, made) = api.ask("POST", &of_project, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "version": "1.0.0", "title": "First", "description": null, "status": "planned",
        "target_date": null, "released_at": null, "created_at": made["created_at"], "project_id": project.id,
    });
    assert_eq!((status, &made), (200, &whole));
    let payload = json!({"version": "1.0.0", "title": "First"});
    api.told("release", "created", &id, payload, Some(project.id));
    assert_eq!(api.get(&of_project).await, (200, page(vec![&made])));
    let released = format!("{of_project}?status=released");
    assert_eq!(api.get(&released).await, (200, page(vec![])));
    let one = format!("/api/releases/{}", id.as_str().unwrap());
    let alone = json!({"release": made, "tasks": [], "commits": []});
    assert_eq!(api.get(&one).await, (200, alone));

    let done = (204, Value::Null);
    let title = json!({"title": "The first"});
    assert_eq!(api.ask("PATCH", &one, Some(title)).await, done);
    let payload = json!({"title": "The first", "description": null});
    api.told("release", "updated", &id, payload, None);
    let out = json!({"status": "released"});
    assert_eq!(api.ask("PATCH", &one, Some(out)).await, done);
    let payload = json!({"old_status": "planned", "new_status": "released"});
    api.told("release", "status_changed", &id, payload, None);
    assert_eq!(api.get(&released).await.1["total"], 1);

    let holds = json!({ "task_id": task.id });
    let tasks = format!("{one}/tasks");
    assert_eq!(api.ask("POST", &tasks, Some(holds)).await, done);
    let to = json!({"entity_type": "task", "entity_id": task.id});
    api.said("release", "linked", &id, |event| event["related"] == to);
    let holds = json!({"commit_hash": "abc123"});
    let commits = format!("{one}/commits");
    assert_eq!(api.ask("POST", &commits, Some(holds)).await, done);
    let now = api.get(&one).await.1;
    assert_eq!(now["release"]["title"], "The first");
    assert_eq!(now["tasks"][0]["id"], json!(task.id));
    assert_eq!(now["commits"][0]["hash"], "abc123");
    let out = api.ask("DELETE", &format!("{commits}/abc123"), None).await;
    assert_eq!(out, done);
    assert_eq!(api.get(&one).await.1["commits"], json!([]));

    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told("release", "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Release not found");
    assert_eq!(api.get(&one).await, none);
    let nobody = Uuid::new_v4();
    let of_nobody = format!("/api/projects/{nobody}/releases");
    let refused = api
        .ask("POST", &of_nobody, Some(json!({"version": "1"})))
        .await;
    let none = format!("Project {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &none));
}

#[tokio::test]
async fn the_milestones_of_a_project() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, plan, task) = (test_project(), test_plan(), test_task());
    let step = test_step(1, "the first step");
    graph.create_project(&project).await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    graph.create_step(task.id, &step).await.unwrap();
    let mut api = Api::new(graph).await;
    let of_project = format!("/api/projects/{}/milestones", project.id);
    assert_eq!(api.get(&of_project).await.1["items"], json!([]));

    let asked = json!({"title": "Alpha", "target_date": "2027-01-01T00:00:00Z"});
    let (status, made) = api.ask("POST", &of_project, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "title": "Alpha", "description": null, "status": "open", "project_id": project.id,
        "target_date": "2027-01-01T00:00:00Z", "closed_at": null, "created_at": made["created_at"],
    });
    assert_eq!((status, &made), (200, &whole));
    let payload = json!({"title": "Alpha", "description": null});
    api.told("milestone", "created", &id, payload, Some(project.id));
    let listed = json!({"items": [made], "total": 1, "limit": 50, "offset": 0, "has_more": false});
    assert_eq!(api.get(&of_project).await, (200, listed));
    let closed = format!("{of_project}?status=closed");
    assert_eq!(api.get(&closed).await.1["items"], json!([]));

    let one = format!("/api/milestones/{}", id.as_str().unwrap());
    let progress = |pending: u32| json!({"total": pending, "completed": 0, "in_progress": 0, "pending": pending, "percentage": 0.0});
    let alone = json!({"milestone": made, "plans": [], "tasks": [], "progress": progress(0)});
    assert_eq!(api.get(&one).await, (200, alone));

    let done = (204, Value::Null);
    let title = json!({"title": "The first"});
    assert_eq!(api.ask("PATCH", &one, Some(title)).await, done);
    let payload = json!({"title": "The first", "description": null});
    api.told("milestone", "updated", &id, payload, None);
    let closing = json!({"status": "closed"});
    assert_eq!(api.ask("PATCH", &one, Some(closing)).await, done);
    let payload = json!({"old_status": "open", "new_status": "closed"});
    api.told("milestone", "status_changed", &id, payload, None);
    assert_eq!(api.get(&closed).await.1["total"], 1);

    for (kind, other) in [("task", task.id), ("plan", plan.id)] {
        let body = json!({ format!("{kind}_id"): other });
        let link = format!("{one}/{kind}s");
        assert_eq!(api.ask("POST", &link, Some(body)).await, done);
        let to = json!({"entity_type": kind, "entity_id": other});
        api.said("milestone", "linked", &id, |event| event["related"] == to);
    }
    let step = json!({
        "id": step.id, "order": 1, "description": "the first step", "status": "pending", "verification": null,
    });
    let tasks = json!([{
        "id": task.id, "title": "Test Task", "description": "Implement test functionality", "status": "pending",
        "priority": 5, "tags": ["test"], "created_at": task.created_at.to_rfc3339(), "completed_at": null,
        "steps": [step],
    }]);
    let plans = json!([{"id": plan.id, "title": "Test Plan", "status": "draft", "tasks": tasks}]);
    let held = api.get(&one).await.1;
    assert_eq!(held["plans"], plans);
    assert_eq!(held["progress"], progress(1));
    assert_eq!(held["tasks"][0]["id"], json!(task.id));
    let light = api.get(&format!("{one}?include_tasks=false")).await.1;
    assert_eq!(light["plans"], plans);
    assert_eq!(light["tasks"], json!([]));
    let counted = api.get(&format!("{one}/progress")).await;
    assert_eq!(counted, (200, progress(1)));

    let link = format!("{one}/plans/{}", plan.id);
    assert_eq!(api.ask("DELETE", &link, None).await, done);
    let payload = json!({ "plan_id": plan.id });
    api.told("milestone", "unlinked", &id, payload, None);
    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told("milestone", "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Milestone not found");
    assert_eq!(api.get(&one).await, none);

    // The milestone of a workspace says what it holds in the same words.
    let named = Some(json!({"name": "Team"}));
    let (_, workspace) = api.ask("POST", "/api/workspaces", named).await;
    let slug = workspace["slug"].as_str().unwrap();
    let of_workspace = format!("/api/workspaces/{slug}/milestones");
    let titled = Some(json!({"title": "Beta"}));
    let (status, mut made) = api.ask("POST", &of_workspace, titled).await;
    assert_eq!(status, 201);
    let one = format!("/api/workspace-milestones/{}", made["id"].as_str().unwrap());
    let body = Some(json!({ "plan_id": plan.id }));
    let linked = api.ask("POST", &format!("{one}/plans"), body).await;
    assert_eq!(linked, (201, Value::Null));
    made["plans"] = plans;
    made["progress"] = progress(1);
    assert_eq!(api.get(&one).await, (200, made));
}

#[tokio::test]
async fn the_milestones_of_a_workspace() {
    let graph = Arc::new(MockGraphStore::new());
    let (plan, task) = (test_plan(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    let mut api = Api::new(graph).await;
    let named = Some(json!({"name": "Team"}));
    let (_, workspace) = api.ask("POST", "/api/workspaces", named).await;
    let (of_team, of_all) = (
        "/api/workspaces/team/milestones",
        "/api/workspace-milestones",
    );
    assert_eq!(api.get(of_team).await.1["items"], json!([]));
    let page = |items: Value| {
        let total = items.as_array().unwrap().len();
        json!({"items": items, "total": total, "limit": 50, "offset": 0, "has_more": false})
    };

    // A date that cannot be read is no date.
    let asked = json!({"title": "Beta", "target_date": "soon", "tags": ["x"]});
    let (status, made) = api.ask("POST", of_team, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "workspace_id": workspace["id"], "title": "Beta", "description": null, "status": "open",
        "target_date": null, "closed_at": null, "created_at": made["created_at"], "tags": ["x"],
    });
    assert_eq!((status, &made), (201, &whole));
    let kind = "workspace_milestone";
    api.told(kind, "created", &id, json!({"title": "Beta"}), None);
    assert_eq!(api.get(of_team).await, (200, page(json!([made]))));
    let mut placed = made.clone();
    placed["workspace_name"] = json!("Team");
    placed["workspace_slug"] = json!("team");
    assert_eq!(api.get(of_all).await, (200, page(json!([placed]))));
    let elsewhere = format!("workspace_id={}", Uuid::new_v4());
    for nothing in ["status=closed", &elsewhere] {
        let none = api.get(&format!("{of_all}?{nothing}")).await;
        assert_eq!(none, (200, page(json!([]))), "{nothing}");
    }
    let first = format!("{of_all}?workspace_id=&status=open&limit=1");
    let (status, first) = api.get(&first).await;
    assert_eq!((status, &first["limit"]), (200, &json!(1)));
    assert_eq!(first["items"], json!([placed]));
    let refused = |why: &str| error(StatusCode::BAD_REQUEST, why);
    let unread = api.get(&format!("{of_all}?workspace_id=x")).await;
    assert_eq!(unread, refused("Invalid workspace_id UUID"));

    let one = format!("{of_all}/{}", id.as_str().unwrap());
    let change = json!({"status": "In_Progress", "target_date": "2027-01-01T01:00:00+01:00"});
    let (status, now) = api.ask("PATCH", &one, Some(change)).await;
    assert_eq!((status, &now["status"]), (200, &json!("in_progress")));
    assert_eq!(now["target_date"], "2027-01-01T00:00:00+00:00");
    api.told(kind, "updated", &id, Value::Null, None);
    let done = api
        .ask("PATCH", &one, Some(json!({"status": "done"})))
        .await;
    let valid = "Valid: planned, open, in_progress, completed, closed";
    let why = format!("Invalid milestone status 'done'. {valid}");
    assert_eq!(done, refused(&why));

    for (what, other) in [("task", task.id), ("plan", plan.id)] {
        let (key, link) = (format!("{what}_id"), format!("{one}/{what}s"));
        let body = json!({ key.clone(): other });
        let linked = api.ask("POST", &link, Some(body.clone())).await;
        assert_eq!(linked, (201, Value::Null));
        api.told(kind, "linked", &id, body, None);
        let unread = api.ask("POST", &link, Some(json!({ key: "x" }))).await;
        assert_eq!(unread, refused(&format!("Invalid {what} ID")));
    }
    let (status, tasks) = api.get(&format!("{one}/tasks")).await;
    assert_eq!((status, tasks.as_array().unwrap().len()), (200, 1));
    assert_eq!(tasks[0]["id"], json!(task.id));
    assert_eq!(tasks[0]["plan_id"], json!(plan.id));
    let progress =
        json!({"total": 1, "completed": 0, "in_progress": 0, "pending": 1, "percentage": 0.0});
    let counted = api.get(&format!("{one}/progress")).await;
    assert_eq!(counted, (200, progress));

    let gone = (204, Value::Null);
    let link = format!("{one}/plans/{}", plan.id);
    assert_eq!(api.ask("DELETE", &link, None).await, gone);
    api.told(kind, "unlinked", &id, json!({ "plan_id": plan.id }), None);
    let unread = api.ask("DELETE", &format!("{one}/plans/x"), None).await;
    assert_eq!(unread, refused("Invalid plan ID"));
    assert_eq!(api.ask("DELETE", &one, None).await, gone);
    api.told(kind, "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Milestone not found");
    assert_eq!(api.get(&one).await, none);
    let late = api.ask("PATCH", &one, Some(json!({"title": "x"}))).await;
    let why = format!("Workspace milestone {} not found", id.as_str().unwrap());
    assert_eq!(late, error(StatusCode::NOT_FOUND, &why));

    let unread = format!("{of_all}/x");
    for (method, path) in [
        ("GET", ""),
        ("PATCH", ""),
        ("DELETE", ""),
        ("GET", "/tasks"),
        ("GET", "/progress"),
    ] {
        let body = (method == "PATCH").then(|| json!({}));
        let said = api.ask(method, &format!("{unread}{path}"), body).await;
        assert_eq!(said, refused("Invalid milestone ID"), "{method} {path}");
    }
    let nowhere = "/api/workspaces/nowhere/milestones";
    let none = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    assert_eq!(api.get(nowhere).await, none);
    let titled = Some(json!({"title": "x"}));
    assert_eq!(api.ask("POST", nowhere, titled).await, none);
}
