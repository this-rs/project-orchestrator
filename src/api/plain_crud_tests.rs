//! What the API answers for the constraints of a plan, the lifecycle hooks, the analysis profiles, the releases, the
//! milestones, the workspaces with their resources and their components, the commits, the triggers on an event, and the
//! decisions: statuses, bodies, events.
//! Each was written while `src/api/` served it, to hold unchanged once this-rs does (`src/modules/`).
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use tokio::sync::broadcast::Receiver;
use tower::ServiceExt;
use uuid::Uuid;

use crate::events::{CrudEvent, GraphEvent};
use crate::graph::models::AnalysisProfile;
use crate::lifecycle::{LifecycleActionType, LifecycleHook, LifecycleScope};
use crate::neo4j::mock::MockGraphStore;
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::notes::{EntityType, NoteType};
use crate::test_helpers::{
    router_with_auth_and_events, test_bearer_token, test_commit, test_note, test_plan,
    test_project, test_step, test_task,
};

struct Api {
    app: Router,
    events: Receiver<CrudEvent>,
    edges: Receiver<GraphEvent>,
}

impl Api {
    async fn new(graph: Arc<MockGraphStore>) -> Self {
        let (app, bus) = router_with_auth_and_events(graph).await;
        Self {
            app,
            events: bus.subscribe(),
            edges: bus.subscribe_graph(),
        }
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

    /// Among the events since the last time, one says exactly this, and no other says as much of it.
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
        let of_it: Vec<&Value> = events.iter().filter(of_it).collect();
        assert!(
            matches!(of_it[..], [event] if this(event)),
            "{kind} {action}: {events:#?}"
        );
    }

    /// The edges that the graph drew or erased since the last time: what, from, to, of which project.
    fn drawn(&mut self) -> Vec<[Value; 5]> {
        let edges = std::iter::from_fn(|| self.edges.try_recv().ok());
        let told = edges.map(|e| serde_json::to_value(e).unwrap());
        told.map(|e| {
            ["type", "edge_type", "node_id", "target_id", "project_id"].map(|f| e[f].clone())
        })
        .collect()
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

#[tokio::test]
async fn the_resources_of_a_workspace() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph).await;
    let named = Some(json!({"name": "Team"}));
    let (_, workspace) = api.ask("POST", "/api/workspaces", named).await;
    let of_team = "/api/workspaces/team/resources";
    assert_eq!(api.get(of_team).await, (200, json!([])));

    let asked = json!({"name": "API", "resource_type": "API_Contract", "file_path": "api.yaml", "version": "1"});
    let (status, made) = api.ask("POST", of_team, Some(asked)).await;
    let id = made["id"].clone();
    let mut whole = json!({
        "id": id, "workspace_id": workspace["id"], "project_id": null, "name": "API",
        "resource_type": "ApiContract", "file_path": "api.yaml", "url": null, "format": null, "version": "1",
        "description": null, "created_at": made["created_at"], "metadata": null,
    });
    assert_eq!((status, &made), (201, &whole));
    let kind = "resource";
    api.told(kind, "created", &id, json!({"name": "API"}), None);
    assert_eq!(api.get(of_team).await, (200, json!([made])));
    let asked = json!({"name": "Notes", "resource_type": "whim", "file_path": "", "metadata": {"by": "me"}});
    let (status, other) = api.ask("POST", of_team, Some(asked)).await;
    let what = (status, &other["resource_type"], &other["metadata"]);
    assert_eq!(what, (201, &json!("Other"), &json!({"by": "me"})));

    let one = format!("/api/resources/{}", id.as_str().unwrap());
    let (done, linked) = ((204, Value::Null), (201, Value::Null));
    let change = json!({"url": "https://example.org", "version": "2"});
    assert_eq!(api.ask("PATCH", &one, Some(change)).await, done);
    api.told(kind, "updated", &id, Value::Null, None);
    (whole["url"], whole["version"]) = (json!("https://example.org"), json!("2"));
    assert_eq!(api.get(&one).await, (200, whole));

    let of_one = format!("{one}/projects");
    for relation in ["implements", "Uses"] {
        let body = json!({"project_id": project.id, "relation": relation});
        assert_eq!(api.ask("POST", &of_one, Some(body)).await, linked);
        let how = json!({"project_id": project.id, "link_type": relation.to_lowercase()});
        api.told(kind, "linked", &id, how, None);
    }
    let refused = |why: &str| error(StatusCode::BAD_REQUEST, why);
    let reads = json!({"project_id": project.id, "relation": "reads"});
    let why = "Invalid relation type. Use 'implements' or 'uses'";
    let said = api.ask("POST", &of_one, Some(reads.clone())).await;
    assert_eq!(said, refused(why));
    let unread = json!({"project_id": "x", "relation": "reads"});
    let said = api.ask("POST", &of_one, Some(unread)).await;
    assert_eq!(said, refused("Invalid project ID"));

    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told(kind, "deleted", &id, Value::Null, None);
    assert_eq!(api.get(of_team).await, (200, json!([other])));
    let none = error(StatusCode::NOT_FOUND, "Resource not found");
    assert_eq!(api.get(&one).await, none);
    let why = format!("Resource {} not found", id.as_str().unwrap());
    let late = api.ask("PATCH", &one, Some(json!({"name": "x"}))).await;
    assert_eq!(late, error(StatusCode::NOT_FOUND, &why));
    for (method, path, body) in [
        ("GET", "", None),
        ("PATCH", "", Some(json!({}))),
        ("DELETE", "", None),
        ("POST", "/projects", Some(reads)),
    ] {
        let uri = format!("/api/resources/x{path}");
        let said = api.ask(method, &uri, body).await;
        assert_eq!(said, refused("Invalid resource ID"), "{method} {path}");
    }
    let nowhere = "/api/workspaces/nowhere/resources";
    let none = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    assert_eq!(api.get(nowhere).await, none);
    let asked = json!({"name": "x", "resource_type": "config", "file_path": ""});
    assert_eq!(api.ask("POST", nowhere, Some(asked)).await, none);
}

#[tokio::test]
async fn the_components_of_a_workspace() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph).await;
    let named = Some(json!({"name": "Team"}));
    let (_, workspace) = api.ask("POST", "/api/workspaces", named).await;
    let of_team = "/api/workspaces/team/components";
    let topology = "/api/workspaces/team/topology";
    assert_eq!(api.get(of_team).await, (200, json!([])));
    assert_eq!(api.get(topology).await, (200, json!({"components": []})));

    let asked = json!({
        "name": "API", "component_type": "service", "runtime": "docker", "config": {"port": 8080}, "tags": ["x"],
    });
    let (status, made) = api.ask("POST", of_team, Some(asked)).await;
    let id = made["id"].clone();
    let mut whole = json!({
        "id": id, "workspace_id": workspace["id"], "name": "API", "component_type": "Service", "description": null,
        "runtime": "docker", "config": {"port": 8080}, "created_at": made["created_at"], "tags": ["x"],
    });
    assert_eq!((status, &made), (201, &whole));
    let kind = "component";
    api.told(kind, "created", &id, json!({"name": "API"}), None);
    let asked = json!({"name": "Base", "component_type": "db"});
    let (status, base) = api.ask("POST", of_team, Some(asked)).await;
    let what = (status, &base["component_type"], &base["config"]);
    assert_eq!(what, (201, &json!("Database"), &Value::Null));
    assert_eq!(api.get(of_team).await, (200, json!([made, base])));

    let one = format!("/api/components/{}", id.as_str().unwrap());
    let done = (204, Value::Null);
    let change = json!({"component_type": "gateway", "tags": []});
    assert_eq!(api.ask("PATCH", &one, Some(change)).await, done);
    api.told(kind, "updated", &id, Value::Null, None);
    (whole["component_type"], whole["tags"]) = (json!("Gateway"), json!([]));
    assert_eq!(api.get(&one).await, (200, whole.clone()));

    let dependencies = format!("{one}/dependencies");
    let asked = json!({"depends_on_id": base["id"], "protocol": "sql"});
    let linked = api.ask("POST", &dependencies, Some(asked)).await;
    assert_eq!(linked, (201, Value::Null));
    let on_base = json!({"depends_on": base["id"]});
    api.told(kind, "linked", &id, on_base.clone(), None);
    let of_project = json!({"project_id": project.id});
    let mapped = format!("{one}/project");
    let said = api.ask("PUT", &mapped, Some(of_project.clone())).await;
    assert_eq!(said, (200, Value::Null));
    api.told(kind, "linked", &id, of_project.clone(), None);
    let sql = json!([{"to_id": base["id"], "protocol": "sql", "required": true}]);
    let drawn = |of_one: Value| {
        json!({"components": [
            {"component": whole, "project_name": project.name, "dependencies": of_one},
            {"component": base, "project_name": null, "dependencies": []},
        ]})
    };
    assert_eq!(api.get(topology).await, (200, drawn(sql)));
    let link = format!("{dependencies}/{}", base["id"].as_str().unwrap());
    assert_eq!(api.ask("DELETE", &link, None).await, done);
    api.told(kind, "unlinked", &id, on_base, None);
    assert_eq!(api.get(topology).await, (200, drawn(json!([]))));
    let derived = json!({"components_written": 0, "edges_written": 0, "projects_skipped": 0});
    let said = api.ask("POST", &format!("{topology}/derive"), None).await;
    assert_eq!(said, (200, derived));

    let refused = |why: &str| error(StatusCode::BAD_REQUEST, why);
    let known = "service, frontend, worker, database, message_queue, cache, gateway, external, library, cli, other";
    let why = format!("Unknown component_type 'whim'. Expected one of: {known}");
    let whim = json!({"name": "x", "component_type": "whim"});
    let said = api.ask("POST", of_team, Some(whim.clone())).await;
    assert_eq!(said, refused(&why));
    let said = api.ask("PATCH", &one, Some(whim.clone())).await;
    assert_eq!(said, refused(&why));
    let on_x = json!({"depends_on_id": "x"});
    let said = api.ask("POST", &dependencies, Some(on_x.clone())).await;
    assert_eq!(said, refused("Invalid depends_on_id"));
    let said = api.ask("DELETE", &format!("{dependencies}/x"), None).await;
    assert_eq!(said, refused("Invalid dependency ID"));
    let said = api
        .ask("PUT", &mapped, Some(json!({"project_id": "x"})))
        .await;
    assert_eq!(said, refused("Invalid project ID"));

    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told(kind, "deleted", &id, Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Component not found");
    assert_eq!(api.get(&one).await, none);
    let why = format!("Component {} not found", id.as_str().unwrap());
    let late = api.ask("PATCH", &one, Some(json!({"name": "x"}))).await;
    assert_eq!(late, error(StatusCode::NOT_FOUND, &why));
    for (method, path, body) in [
        ("GET", "", None),
        ("PATCH", "", Some(whim)),
        ("DELETE", "", None),
        ("POST", "/dependencies", Some(on_x)),
        ("DELETE", "/dependencies/x", None),
        ("PUT", "/project", Some(json!({"project_id": "x"}))),
    ] {
        let uri = format!("/api/components/x{path}");
        let said = api.ask(method, &uri, body).await;
        assert_eq!(said, refused("Invalid component ID"), "{method} {path}");
    }
    let none = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    for (method, path) in [
        ("GET", "components"),
        ("GET", "topology"),
        ("POST", "topology/derive"),
    ] {
        let uri = format!("/api/workspaces/nowhere/{path}");
        assert_eq!(api.ask(method, &uri, None).await, none, "{method} {path}");
    }
    let nowhere = "/api/workspaces/nowhere/components";
    let whim = json!({"name": "x", "component_type": "whim"});
    assert_eq!(api.ask("POST", nowhere, Some(whim)).await, none);
}

#[tokio::test]
async fn the_workspaces() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph).await;
    let all = "/api/workspaces";
    let page = |items: Value, total: u32, limit: u32, offset: u32, has_more: bool| {
        let page = json!({"items": items, "total": total, "limit": limit, "offset": offset, "has_more": has_more});
        (200, page)
    };
    assert_eq!(api.get(all).await, page(json!([]), 0, 50, 0, false));

    let asked = json!({"name": "My Team", "description": "us", "metadata": {"a": 1}});
    let (status, made) = api.ask("POST", all, Some(asked)).await;
    let id = made["id"].clone();
    let mut whole = json!({
        "id": id, "name": "My Team", "slug": "my-team", "description": "us", "created_at": made["created_at"],
        "updated_at": null, "metadata": {"a": 1},
    });
    assert_eq!((status, &made), (201, &whole));
    let kind = "workspace";
    let named = json!({"name": "My Team", "slug": "my-team"});
    api.told(kind, "created", &id, named, None);
    assert_eq!(api.get(all).await, page(json!([made]), 1, 50, 0, false));
    let asked = json!({"name": "Other", "slug": "the-other"});
    let (status, other) = api.ask("POST", all, Some(asked)).await;
    let what = (status, &other["slug"], &other["metadata"]);
    assert_eq!(what, (201, &json!("the-other"), &Value::Null));
    for (offset, has_more) in [(0, true), (1, false)] {
        let (_, said) = api.get(&format!("{all}?limit=1&offset={offset}")).await;
        let one = said["items"].clone();
        assert_eq!(one.as_array().unwrap().len(), 1);
        assert_eq!((200, said), page(one, 2, 1, offset, has_more));
    }

    let one = "/api/workspaces/my-team";
    assert_eq!(api.get(one).await, (200, whole.clone()));
    let change = json!({"name": "Crew", "slug": "my-team", "metadata": {"b": 2}});
    let (status, said) = api.ask("PATCH", one, Some(change)).await;
    (whole["name"], whole["metadata"]) = (json!("Crew"), json!({"b": 2}));
    whole["updated_at"] = said["updated_at"].clone();
    assert_eq!((status, said), (200, whole.clone()));
    api.told(kind, "updated", &id, Value::Null, None);
    let moved = api.ask("PATCH", one, Some(json!({"slug": "crew"}))).await;
    assert_eq!((moved.0, &moved.1["slug"]), (200, &json!("crew")));
    whole = moved.1;
    let none = |slug: &str| {
        let why = format!("Workspace '{slug}' not found");
        error(StatusCode::NOT_FOUND, &why)
    };
    assert_eq!(api.get(one).await, none("my-team"));

    let one = "/api/workspaces/crew";
    let projects = format!("{one}/projects");
    assert_eq!(api.get(&projects).await, (200, json!([])));
    let of_project = json!({"project_id": project.id});
    let linked = api.ask("POST", &projects, Some(of_project.clone())).await;
    assert_eq!(linked, (201, Value::Null));
    api.told(kind, "linked", &id, of_project.clone(), None);
    assert_eq!(api.get(&projects).await, (200, json!([project])));
    let told = json!({
        "id": project.id, "name": project.name, "slug": project.slug, "root_path": project.root_path,
        "created_at": project.created_at.to_rfc3339(),
    });
    let overview = json!({
        "workspace": whole, "projects": [told], "milestones": [], "resources": [], "components": [],
    });
    assert_eq!(api.get(&format!("{one}/overview")).await, (200, overview));
    let (status, coupling) = api.get(&format!("{one}/coupling-matrix")).await;
    let wanted = json!({
        "workspace_id": id, "project_count": 1, "entries": [], "elapsed_ms": coupling["elapsed_ms"],
    });
    assert!(coupling["elapsed_ms"].is_u64());
    assert_eq!((status, coupling), (200, wanted));
    let out = format!("{projects}/{}", project.id);
    let done = (204, Value::Null);
    assert_eq!(api.ask("DELETE", &out, None).await, done);
    api.told(kind, "unlinked", &id, of_project, None);
    assert_eq!(api.get(&projects).await, (200, json!([])));

    let of_x = json!({"project_id": "x"});
    let unread = error(StatusCode::BAD_REQUEST, "Invalid project ID");
    let said = api.ask("POST", &projects, Some(of_x.clone())).await;
    assert_eq!(said, unread);
    let said = api.ask("DELETE", &format!("{projects}/x"), None).await;
    assert_eq!(said, unread);
    let taken = json!({"name": "x", "slug": "the-other"});
    let why = "Slug 'the-other' is already taken by another workspace";
    for (method, uri) in [("POST", all), ("PATCH", one)] {
        let said = api.ask(method, uri, Some(taken.clone())).await;
        assert_eq!(said, error(StatusCode::CONFLICT, why), "{method}");
    }
    for (method, uri, body) in [
        ("POST", all, json!({"name": "-"})),
        ("PATCH", one, json!({"slug": "-x"})),
    ] {
        assert_eq!(api.ask(method, uri, Some(body)).await.0, 400, "{method}");
    }

    assert_eq!(api.ask("DELETE", one, None).await, done);
    api.told(kind, "deleted", &id, Value::Null, None);
    for (method, path, body) in [
        ("GET", "", None),
        ("PATCH", "", Some(json!({"slug": "-x"}))),
        ("DELETE", "", None),
        ("GET", "/overview", None),
        ("GET", "/projects", None),
        ("POST", "/projects", Some(of_x)),
        ("DELETE", "/projects/x", None),
        ("GET", "/coupling-matrix", None),
    ] {
        let said = api.ask(method, &format!("{one}{path}"), body).await;
        assert_eq!(said, none("crew"), "{method} {path}");
    }
}

#[tokio::test]
async fn the_commits() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, plan, task) = (test_project(), test_plan(), test_task());
    graph.create_project(&project).await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    // A note on a file of the project, by its absolute path.
    let file = format!("{}/src/a.rs", project.root_path);
    let note = test_note(project.id, NoteType::Tip, "on a file");
    graph.create_note(&note).await.unwrap();
    graph
        .link_note_to_entity(note.id, &EntityType::File, &file, None, None)
        .await
        .unwrap();
    let mut api = Api::new(graph.clone()).await;

    let at = "2026-01-02T03:04:05Z";
    let commit = json!({"hash": "cafe01", "message": "feat: one", "author": "me", "timestamp": at});
    let (status, mut made) = api.ask("POST", "/api/commits", Some(commit.clone())).await;
    assert_eq!((status, &made["sync_triggered"]), (200, &json!(false)));
    made.as_object_mut().unwrap().remove("sync_triggered");
    assert_eq!(made, commit);
    let (kind, hash) = ("commit", json!("cafe01"));
    let says = json!({"message": "feat: one", "author": "me"});
    api.told(kind, "created", &hash, says, None);

    // With its files and its project: what is known of these files is refreshed behind.
    let of_files = json!({
        "hash": "cafe02", "message": "fix: two", "author": "me", "project_id": project.id,
        "files_changed": ["src/a.rs", {"path": "/elsewhere/b.rs", "additions": 3}],
    });
    let (status, made) = api.ask("POST", "/api/commits", Some(of_files)).await;
    assert_eq!((status, &made["sync_triggered"]), (200, &json!(true)));
    let says = json!({"message": "fix: two", "author": "me"});
    api.told(kind, "created", &json!("cafe02"), says, Some(project.id));
    let fresh = async {
        while graph
            .get_note(note.id)
            .await
            .unwrap()
            .unwrap()
            .freshness_pinged_at
            .is_none()
        {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    let waited = tokio::time::timeout(std::time::Duration::from_secs(20), fresh).await;
    waited.expect("the relative path is that of the project");

    for (of, kind_of, id) in [("tasks", "task", task.id), ("plans", "plan", plan.id)] {
        let commits = format!("/api/{of}/{id}/commits");
        assert_eq!(api.get(&commits).await, (200, json!([])));
        let named = json!({"commit_hash": "cafe01"});
        let linked = api.ask("POST", &commits, Some(named)).await;
        assert_eq!(linked, (204, Value::Null));
        let to = json!({"entity_type": kind_of, "entity_id": id});
        api.said(kind, "linked", &hash, |event| event["related"] == to);
        assert_eq!(api.get(&commits).await, (200, json!([commit])));
        let unread = api.get(&format!("/api/{of}/x/commits")).await;
        assert_eq!(unread.0, 400);
    }

    let nothing = (200, json!([]));
    let of_project = format!("/api/projects/{}/co-changes?min_count=1", project.id);
    for uri in [
        "/api/commits/cafe01/files",
        "/api/files/history?path=src/a.rs&limit=5",
        "/api/files/co-changers?path=src/a.rs",
        &of_project,
    ] {
        assert_eq!(api.get(uri).await, nothing, "{uri}");
    }
    let why = "Failed to deserialize query string: missing field `path`";
    for of in ["history", "co-changers"] {
        let said = api.get(&format!("/api/files/{of}")).await;
        assert_eq!(said, (400, json!(why)), "{of}");
    }
}

#[tokio::test]
async fn the_event_triggers() {
    let mut api = Api::new(Arc::new(MockGraphStore::new())).await;
    let all = "/api/event-triggers";
    let nothing = json!({"total": 0, "enabled": 0, "disabled": 0, "by_entity_type": []});
    assert_eq!(api.get(all).await, (200, json!([])));
    assert_eq!(api.get(&format!("{all}/stats")).await, (200, nothing));

    // The least that makes one: it is on, and waits for nothing.
    let [protocol, mine, theirs] = [(); 3].map(|_| Uuid::new_v4());
    let asked = json!({"name": "all of it", "protocol_id": protocol});
    let (status, whole) = api.ask("POST", all, Some(asked)).await;
    let id = whole["id"].clone();
    let one = format!("{all}/{}", id.as_str().unwrap());
    let made = json!({
        "id": id, "name": "all of it", "protocol_id": protocol, "entity_type_pattern": null,
        "action_pattern": null, "payload_conditions": null, "cooldown_secs": 0, "enabled": true,
        "project_scope": null, "created_at": whole["created_at"], "updated_at": whole["created_at"],
    });
    assert_eq!((status, &whole), (200, &made));
    let payload = json!({"name": "all of it", "protocol_id": protocol});
    api.told("trigger", "created", &id, payload, None);
    assert_eq!(api.get(&one).await, (200, whole.clone()));

    let asked = json!({
        "name": "done", "protocol_id": protocol, "entity_type_pattern": "task", "action_pattern": "updated",
        "payload_conditions": {"status": ["completed"]}, "cooldown_secs": 60, "enabled": false, "project_scope": mine,
    });
    let (_, scoped) = api.ask("POST", all, Some(asked.clone())).await;
    for (field, value) in asked.as_object().unwrap() {
        assert_eq!(&scoped[field], value, "{field}");
    }
    // The last written first, and those of every project with those of one.
    assert_eq!(api.get(all).await, (200, json!([scoped, whole])));
    let of = |project: Uuid| format!("{all}?project_id={project}");
    assert_eq!(api.get(&of(mine)).await, (200, json!([scoped, whole])));
    assert_eq!(api.get(&of(theirs)).await, (200, json!([whole])));
    let (_, mut stats) = api.get(&format!("{all}/stats")).await;
    let kinds = stats["by_entity_type"].as_array_mut().unwrap();
    kinds.sort_by_key(|kind| kind["entity_type"].to_string());
    let kinds = json!([{"entity_type": "*", "count": 1}, {"entity_type": "task", "count": 1}]);
    let two = json!({"total": 2, "enabled": 1, "disabled": 1, "by_entity_type": kinds});
    assert_eq!(stats, two);

    // What is told changes, the rest stays.
    let change = json!({"name": "renamed", "entity_type_pattern": "plan", "cooldown_secs": 5, "project_scope": theirs});
    let done = (200, json!({"ok": true}));
    assert_eq!(api.ask("PUT", &one, Some(change.clone())).await, done);
    api.told("trigger", "updated", &id, Value::Null, None);
    let (_, now) = api.get(&one).await;
    for (field, value) in change.as_object().unwrap() {
        assert_eq!(&now[field], value, "{field}");
    }
    assert_eq!(now["protocol_id"], json!(protocol));
    assert_eq!(now["enabled"], true);
    // And `null` takes away: a pattern, the conditions, the project.
    let whichever = format!("{all}/{}", scoped["id"].as_str().unwrap());
    let wider = json!({"entity_type_pattern": null, "action_pattern": null, "payload_conditions": null, "project_scope": null});
    assert_eq!(api.ask("PUT", &whichever, Some(wider)).await, done);
    let (_, now) = api.get(&whichever).await;
    for field in [
        "entity_type_pattern",
        "action_pattern",
        "payload_conditions",
        "project_scope",
    ] {
        assert_eq!(now[field], Value::Null, "{field}");
    }
    assert_eq!(now["cooldown_secs"], 60);

    for (switch, on) in [("disable", false), ("enable", true)] {
        let said = api.ask("POST", &format!("{one}/{switch}"), None).await;
        assert_eq!(said, (200, json!({"ok": true, "enabled": on})));
        api.told("trigger", "updated", &id, json!({"enabled": on}), None);
        assert_eq!(api.get(&one).await.1["enabled"], on);
    }

    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told("trigger", "deleted", &id, Value::Null, None);
    let none = |id: &str| error(StatusCode::NOT_FOUND, &format!("Trigger {id} not found"));
    let gone = none(id.as_str().unwrap());
    assert_eq!(api.get(&one).await, gone);
    assert_eq!(api.ask("PUT", &one, Some(json!({}))).await, gone);
    assert_eq!(api.ask("DELETE", &one, None).await, gone);
    for switch in ["enable", "disable"] {
        assert_eq!(
            api.ask("POST", &format!("{one}/{switch}"), None).await,
            gone
        );
    }

    let nameless = json!({ "protocol_id": protocol });
    assert_eq!(api.ask("POST", all, Some(nameless)).await.0, 422);
    let aimless = json!({"name": "x"});
    assert_eq!(api.ask("POST", all, Some(aimless)).await.0, 422);
    assert_eq!(api.get(&format!("{all}/none")).await.0, 400);
    assert_eq!(api.get(&format!("{all}?project_id=none")).await.0, 400);
}

#[tokio::test]
async fn the_decisions() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, plan, task) = (test_project(), test_plan(), test_task());
    graph.create_project(&project).await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    graph
        .link_plan_to_project(plan.id, project.id)
        .await
        .unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/decisions";
    let one = |decision: &Value| format!("{all}/{}", decision["id"].as_str().unwrap());

    // Taken during a task, by nobody that PO knows as an agent.
    let of_task = format!("/api/tasks/{}/decisions", task.id);
    let asked = json!({
        "description": "obrain keeps the data", "rationale": "one engine", "alternatives": ["neo4j"],
        "chosen_option": "obrain",
    });
    let (status, mut first) = api.ask("POST", &of_task, Some(asked)).await;
    let whole = json!({
        "id": first["id"], "description": "obrain keeps the data", "rationale": "one engine",
        "alternatives": ["neo4j"], "chosen_option": "obrain", "decided_by": "agent",
        "decided_at": first["decided_at"], "status": "proposed", "scar_intensity": 0.0,
        "sharing_consent": "not_set",
    });
    assert_eq!((status, &first), (200, &whole));
    let says = json!({"task_id": task.id, "description": "obrain keeps the data"});
    api.told("decision", "created", &first["id"], says, Some(project.id));
    assert_eq!(api.get(&one(&first)).await, (200, first.clone()));

    // Taken outside any task, about a project.
    let asked = json!({"description": "this-rs serves the api", "rationale": "one frame", "project_id": project.id});
    let (status, second) = api.ask("POST", all, Some(asked)).await;
    assert_eq!((status, &second["alternatives"]), (200, &json!([])));
    let says = json!({"description": "this-rs serves the api"});
    api.told("decision", "created", &second["id"], says, Some(project.id));

    // By status, the last taken first, each with its task and its project.
    let listed = |decision: &Value, task: Option<Uuid>| {
        let mut item = decision.clone();
        item["project_id"] = json!(project.id);
        if let Some(task) = task {
            item["task_id"] = json!(task);
        }
        item
    };
    let items = [listed(&second, None), listed(&first, Some(task.id))];
    let page = |items: &[Value], limit: usize, offset: usize, has_more: bool| {
        let page = json!({"items": items, "total": 2, "limit": limit, "offset": offset, "has_more": has_more});
        (200, page)
    };
    let proposed = format!("{all}?status=proposed");
    assert_eq!(api.get(&proposed).await, page(&items, 50, 0, false));
    let of_project = format!(
        "{proposed}&project_id={}&workspace_slug=&limit=1",
        project.id
    );
    assert_eq!(api.get(&of_project).await, page(&items[..1], 1, 0, true));
    let rest = format!("{proposed}&limit=1000&offset=1");
    assert_eq!(api.get(&rest).await, page(&items[1..], 200, 1, false));
    let accepted = api.get(&format!("{all}?status=accepted")).await;
    assert_eq!(accepted.1["items"], json!([]));
    let unsaid = "status is required (e.g. status=proposed)";
    assert_eq!(api.get(all).await, error(StatusCode::BAD_REQUEST, unsaid));
    let whim = api.get(&format!("{all}?status=whim")).await;
    let unknown = "Invalid decision status: whim";
    assert_eq!(whim, error(StatusCode::BAD_REQUEST, unknown));

    // What is told changes, the rest stays.
    let change = json!({"rationale": "one engine, one file", "status": "accepted"});
    let changed = api.ask("PATCH", &one(&first), Some(change)).await;
    assert_eq!(changed, (204, Value::Null));
    api.told("decision", "updated", &first["id"], Value::Null, None);
    first["rationale"] = json!("one engine, one file");
    first["status"] = json!("accepted");
    assert_eq!(api.get(&one(&first)).await, (200, first.clone()));

    // What it changes in the code.
    let of_first = format!("{}/affects", one(&first));
    assert_eq!(api.get(&of_first).await, (200, json!([])));
    api.drawn();
    let edge = |what: &str| {
        let of = [json!(what), json!("AFFECTS"), first["id"].clone()];
        let [what, named, from] = of;
        [what, named, from, json!("src/a.rs"), json!(project.id)]
    };
    let affects =
        json!({"entity_type": "File", "entity_id": "src/a.rs", "impact_description": "goes"});
    let affected =
        json!([{"entity_type": "file", "entity_id": "src/a.rs", "impact_description": "goes"}]);
    let named = "entity_type=File&entity_id=src/a.rs";
    let by_query = format!("{of_first}?{named}");
    let by_path = format!("{of_first}/File/src%2Fa.rs");
    for erased in [by_query, by_path] {
        let linked = api.ask("POST", &of_first, Some(affects.clone())).await;
        assert_eq!(linked, (204, Value::Null));
        assert_eq!(api.drawn(), [edge("edge_created")]);
        assert_eq!(api.get(&of_first).await, (200, affected.clone()));
        let affecting = format!("{all}/affecting?{named}");
        assert_eq!(api.get(&affecting).await, (200, json!([first])));
        let refused = api.get(&format!("{affecting}&status=proposed")).await;
        assert_eq!(refused, (200, json!([])));

        assert_eq!(api.ask("DELETE", &erased, None).await, (204, Value::Null));
        assert_eq!(api.drawn(), [edge("edge_removed")], "{erased}");
        assert_eq!(api.get(&of_first).await, (200, json!([])));
    }

    // By its words.
    let found = |uri: String| {
        let api = &api;
        async move {
            let (status, found) = api.get(&uri).await;
            let ids = found.as_array().unwrap().iter().map(|d| d["id"].clone());
            (status, ids.collect::<Vec<_>>())
        }
    };
    let only = (200, vec![first["id"].clone()]);
    assert_eq!(found(format!("{all}/search?q=obrain")).await, only);
    let here = format!("{all}/search?q=obrain&project_slug={}", project.slug);
    assert_eq!(found(here).await, only);
    let elsewhere = format!("{all}/search?q=obrain&project_slug=elsewhere");
    assert_eq!(found(elsewhere).await, (200, vec![]));
    let nowhere = api
        .get(&format!("{all}/search?q=obrain&workspace_slug=nowhere"))
        .await;
    let none = error(StatusCode::NOT_FOUND, "Workspace not found: nowhere");
    assert_eq!(nowhere, none);
    assert_eq!(api.get(&format!("{all}/search")).await.0, 400);
    assert_eq!(api.get(&format!("{all}/search-semantic")).await.0, 400);

    // Which it replaces.
    let replaces = |by: &Value, old: &str| format!("{}/supersedes/{old}", one(by));
    let old = first["id"].as_str().unwrap().to_string();
    let replaced = api.ask("POST", &replaces(&second, &old), None).await;
    assert_eq!(replaced, (204, Value::Null));
    let now = json!({"status": "superseded", "superseded_by": second["id"]});
    api.told("decision", "updated", &first["id"], now, None);
    first["status"] = json!("superseded");
    assert_eq!(api.get(&one(&first)).await, (200, first.clone()));
    let (status, searched) = api.get(&format!("{all}/search?q=obrain")).await;
    assert_eq!((status, searched), (200, json!([first])));
    let told = json!([
        {"decision": second, "supersedes_chain": [first["id"]], "superseded_by": null},
        {"decision": first, "superseded_by": second["id"]},
    ]);
    let (status, mut timeline) = api.get(&format!("{all}/timeline")).await;
    timeline[0]["superseded_by"].take();
    assert_eq!((status, timeline), (200, told.clone()));
    let of_task = format!("{all}/timeline?task_id={}", task.id);
    assert_eq!(api.get(&of_task).await, (200, json!([told[1]])));
    let before = format!("{all}/timeline?to=2020-01-01T00:00:00Z");
    assert_eq!(api.get(&before).await, (200, json!([])));

    // What is not there.
    let nobody = Uuid::new_v4();
    let lost = format!("Decision not found: {nobody}");
    let refused = api
        .ask("POST", &replaces(&second, &nobody.to_string()), None)
        .await;
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &lost));
    let content = json!({"description": "d", "rationale": "r"});
    let of_nobody = format!("/api/tasks/{nobody}/decisions");
    let refused = api.ask("POST", &of_nobody, Some(content.clone())).await;
    let no_task = format!("Task {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_task));
    let mut elsewhere = content;
    elsewhere["project_id"] = json!(nobody);
    let refused = api.ask("POST", all, Some(elsewhere)).await;
    let no_project = format!("Project {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_project));
    let bare = json!({"description": "no reason"});
    assert_eq!(api.ask("POST", all, Some(bare)).await.0, 422);

    let gone = api.ask("DELETE", &one(&second), None).await;
    assert_eq!(gone, (204, Value::Null));
    api.told("decision", "deleted", &second["id"], Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Decision not found");
    assert_eq!(api.get(&one(&second)).await, none);
    let searched = api.get(&format!("{all}/search?q=this-rs")).await;
    assert_eq!(searched, (200, json!([])));
    assert_eq!(api.get(&format!("{all}/none")).await.0, 400);
}
