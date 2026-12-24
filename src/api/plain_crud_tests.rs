//! What the API answers for the constraints of a plan, the lifecycle hooks, the analysis profiles and the releases:
//! statuses, bodies, events. Each was written while `handlers.rs` served it, to hold unchanged once this-rs does
//! (`src/modules/`).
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
    router_with_auth_and_events, test_bearer_token, test_commit, test_plan, test_project, test_task,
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
