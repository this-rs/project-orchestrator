//! What the API answers for the domains that this-rs serves: statuses, bodies, events.
//! Each contract was written while `src/api/` served its routes, to hold unchanged once this-rs does (`src/modules/`).
//!
//! A binary of its own, over the in-memory stores and without a server: the library already takes rustc to 14 GB
//! with its tests and `obrain-backend`, on runners that have 16.

// `test_helpers.rs` is also a module of the library, and names it from the root.
use project_orchestrator::*;
#[path = "../src/test_helpers.rs"]
mod test_helpers;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::broadcast::Receiver;
use tokio::sync::Semaphore;
use tower::ServiceExt;
use uuid::Uuid;

use project_orchestrator::episodes::distill_models::SharingConsent;
use project_orchestrator::events::{CrudEvent, GraphEvent};
use project_orchestrator::graph::models::{
    AnalysisProfile, FileAnalyticsUpdate, FileSignalRecord, FunctionAnalyticsUpdate,
    IsomorphicGroup,
};
use project_orchestrator::graph::neighborhood::{InMemoryGraph, RawNode};
use project_orchestrator::identity::InstanceIdentity;
use project_orchestrator::lifecycle::{LifecycleActionType, LifecycleHook, LifecycleScope};
use project_orchestrator::mcp::{RouterClient, ToolTransport};
use project_orchestrator::meilisearch::indexes::CodeDocument;
use project_orchestrator::meilisearch::mock::MockSearchStore;
use project_orchestrator::meilisearch::SearchStore;
use project_orchestrator::neo4j::mock::MockGraphStore;
use project_orchestrator::neo4j::models::{
    AlertNode, AlertSeverity, ChatEventRecord, ChatSessionNode, ConstraintType, FeatureGraphNode,
    FileChangedInfo, FileNode, PlanStatus, ProjectNode, TaskStatus, WorkspaceNode,
};
#[allow(unused_imports)]
use project_orchestrator::neo4j::traits::*;
use project_orchestrator::notes::{EntityType, NoteStatus, NoteType};
use project_orchestrator::protocol::{
    Protocol, ProtocolCategory, ProtocolRun, ProtocolState, ProtocolTransition, StateType,
    TriggerConfig, TriggerMode,
};
use project_orchestrator::runner::{
    self, PlanRunStatus, RunnerState, TriggerFiring, TriggerSource,
};
use project_orchestrator::skills::package::sign_package;
use project_orchestrator::skills::{SkillNode, SkillPackage};
use test_helpers::{
    agent_bearer, alone_with_the_runner, mock_app_state_with_graph, router_over, router_running,
    test_auth_config, test_bearer_token, test_chat_session, test_commit, test_constraint,
    test_decision, test_note, test_plan, test_project, test_project_named, test_step, test_task,
    test_workspace, ROOT_EMAIL,
};

struct Api {
    app: Router,
    /// The person who asks, always the same.
    who: String,
    events: Receiver<CrudEvent>,
    edges: Receiver<GraphEvent>,
}

impl Api {
    async fn new(graph: Arc<MockGraphStore>) -> Self {
        Self::over(mock_app_state_with_graph(graph)).await
    }

    /// [`Api::new`], on a server that knows what two texts have in common.
    async fn thinking(graph: Arc<MockGraphStore>) -> Self {
        let mut state = mock_app_state_with_graph(graph);
        let config = Arc::get_mut(&mut state.config).unwrap();
        config.embedding_provider = Some("http".into());
        config.embedding_url = Some(embeddings().await);
        config.embedding_dimensions = Some(WORDS.len());
        Self::over(state).await
    }

    /// [`Api::new`], on a server that can run a plan.
    async fn running(graph: Arc<MockGraphStore>) -> Self {
        Self::on(router_running(mock_app_state_with_graph(graph)).await)
    }

    async fn over(state: AppState) -> Self {
        Self::on(router_over(state).await)
    }

    fn on((app, bus): (Router, Arc<project_orchestrator::events::HybridEmitter>)) -> Self {
        Self {
            app,
            who: test_bearer_token(),
            events: bus.subscribe(),
            edges: bus.subscribe_graph(),
        }
    }

    /// The status, and the body: `null` when there is none, a text when it is no JSON.
    async fn ask(&self, method: &str, uri: &str, body: Option<Value>) -> (u16, Value) {
        self.prove("", method, uri, body).await
    }

    /// [`Api::ask`], by who has just opened the vault, and says so with `proof`.
    async fn prove(
        &self,
        proof: &str,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (u16, Value) {
        let request = Request::builder()
            .method(method)
            .uri(uri)
            .header("authorization", &self.who)
            .header("x-vault-proof", proof)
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

    /// The events since the last time, but the word that something waits for the user: it is grouped,
    /// and comes when its window closes.
    fn since(&mut self) -> Vec<Value> {
        let heard = std::iter::from_fn(|| self.events.try_recv().ok());
        let at_once = heard.filter(|e| e.entity_type != events::EntityType::AttentionChanged);
        at_once.map(|e| serde_json::to_value(e).unwrap()).collect()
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
        has_told(&self.since(), kind, action, id, &payload, project);
    }

    fn said(&mut self, kind: &str, action: &str, id: &Value, this: impl Fn(&Value) -> bool) {
        has_said(&self.since(), kind, action, id, this);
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

/// [`Api::told`], when several events are looked for in the same ones.
fn has_told(
    events: &[Value],
    kind: &str,
    action: &str,
    id: &Value,
    payload: &Value,
    project: Option<Uuid>,
) {
    has_said(events, kind, action, id, |event| {
        let of_project = event.get("project_id").and_then(Value::as_str);
        event["payload"] == *payload && of_project == project.map(|p| p.to_string()).as_deref()
    });
}

fn has_said(events: &[Value], kind: &str, action: &str, id: &Value, this: impl Fn(&Value) -> bool) {
    let of_it = |event: &&Value| {
        event["entity_type"] == kind && event["action"] == action && event["entity_id"] == *id
    };
    let of_it: Vec<&Value> = events.iter().filter(of_it).collect();
    assert!(
        matches!(of_it[..], [event] if this(event)),
        "{kind} {action}: {events:#?}"
    );
}

/// The words that a text is about, one dimension each: two texts are as alike as they share them.
const WORDS: [&str; 3] = ["plan", "cache", "lock"];

/// Where a server asks for its embeddings.
async fn embeddings() -> String {
    async fn of(Json(asked): Json<Value>) -> Json<Value> {
        let texts = match &asked["input"] {
            Value::Array(texts) => texts.clone(),
            text => vec![text.clone()],
        };
        let about =
            |text: &Value| WORDS.map(|word| f32::from(text.as_str().unwrap().contains(word)));
        let data = texts.iter().enumerate();
        let data = data.map(|(rank, text)| json!({"index": rank, "embedding": about(text)}));
        Json(json!({"object": "list", "model": "words", "data": data.collect::<Vec<_>>()}))
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = listener.local_addr().unwrap();
    let app = Router::new().fallback(post(of));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{at}/v1/embeddings")
}

fn error(status: StatusCode, message: &str) -> (u16, Value) {
    (status.as_u16(), json!({ "error": message }))
}

#[tokio::test]
async fn a_diagram_is_drawn_and_one_that_is_none_says_why() {
    let api = Api::new(Arc::new(MockGraphStore::new())).await;
    let draw = |text: &str| api.ask("POST", "/api/figures", Some(json!({ "text": text })));
    let (status, drawn) = draw("flowchart LR\n A[\"<script>\"] --> B").await;
    let svg = drawn["svg"].as_str().unwrap_or_default();
    assert_eq!(status, 200, "{drawn}");
    assert!(svg.starts_with("<svg") && !svg.contains("<script"), "{svg}");
    assert!(drawn["width"].as_f64() > Some(1.0) && drawn["height"].as_f64() > Some(1.0));
    let (status, why) = draw("bonjour").await;
    assert!(status == 400 && why["error"].is_string(), "{why}");
}

/// An agent looks at what it wrote before a person does.
#[tokio::test]
async fn a_scene_is_seen_and_one_that_is_wrong_says_all_that_is() {
    let api = Api::new(Arc::new(MockGraphStore::new())).await;
    let look = |body: Value| api.ask("POST", "/api/scenes/picture", Some(body));
    let scene = json!({"structure": {"measures": {"size": "lines"}, "things": [
        {"id": "chat"}, {"id": "manager", "in": "chat", "size": 40}, {"id": "plan", "in": "chat", "size": 9}]}});
    let (status, seen) = look(json!({"scene": scene.to_string()})).await;
    assert_eq!(status, 200, "{seen}");
    let png = seen["png"].as_str().unwrap();
    // How every PNG begins.
    assert!(png.starts_with("iVBORw0KGgo"), "{}", &png[..20]);
    assert_eq!(
        (&seen["width"], &seen["height"]),
        (&json!(960), &json!(540))
    );
    assert_eq!(seen["names"], json!(["chat", "manager", "plan"]));
    assert_eq!((&seen["unnamed"], &seen["unseen"]), (&json!(0), &json!([])));
    let (_, round) = look(json!({"scene": scene.to_string(), "around": 90})).await;
    assert_ne!(round["png"], seen["png"]);

    let wrong = json!({"structure": {"things": [{"id": "a", "colour": "red"}, {"id": "a"}]}});
    let (status, why) = look(json!({"scene": wrong.to_string()})).await;
    let why = why["error"].as_str().unwrap();
    assert!(status == 400 && why.matches("\n- ").count() >= 2, "{why}");
    let plan = r#"{"live":{"plan":"5e3c2a10-0000-4000-8000-000000000001"}}"#;
    assert_eq!(look(json!({"scene": plan})).await.0, 400);
    let code = r#"{"structure":{"code":{"project":"nowhere"}}}"#;
    assert_eq!(look(json!({"scene": code})).await.0, 404);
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

    let asked = json!({"version": "1.0.0", "title": "First", "target_date": "2027-01-01"});
    let (status, made) = api.ask("POST", &of_project, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "version": "1.0.0", "title": "First", "description": null, "status": "planned",
        "target_date": "2027-01-01T00:00:00Z", "released_at": null, "created_at": made["created_at"], "project_id": project.id,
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
    let shown = api.get(&released).await.1;
    assert_eq!(shown["total"], 1);
    // One that comes out is dated.
    assert!(shown["items"][0]["released_at"].is_string(), "{shown}");
    // It is withdrawn, then comes out again: it has the date of that day.
    for (status, is_out) in [("in_progress", false), ("released", true)] {
        let change = json!({ "status": status });
        assert_eq!(api.ask("PATCH", &one, Some(change)).await, done);
        api.since();
        let now = api.get(&one).await.1["release"].clone();
        assert_eq!(now["released_at"].is_string(), is_out, "{now}");
        assert_eq!(now["target_date"], "2027-01-01T00:00:00Z");
    }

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

    let asked = json!({"title": "Alpha", "target_date": "2027-01-01"});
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
    let shown = api.get(&closed).await.1;
    assert_eq!(shown["total"], 1);
    // One that ends is dated.
    assert!(shown["items"][0]["closed_at"].is_string(), "{shown}");
    // It goes on again: it has not ended, and nobody waits for a day any more. Then it ends again.
    let again = json!({"status": "open", "target_date": "", "closed_at": null});
    for (change, ended) in [(again, false), (json!({"status": "closed"}), true)] {
        assert_eq!(api.ask("PATCH", &one, Some(change)).await, done);
        api.since();
        let now = api.get(&one).await.1["milestone"].clone();
        assert_eq!(now["closed_at"].is_string(), ended, "{now}");
        assert_eq!(now["target_date"], Value::Null);
    }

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
    let plans = json!([{"id": plan.id, "title": "Test Plan", "status": "draft", "linked": true, "tasks": tasks}]);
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
async fn the_objectives_of_a_workspace_are_its_own_and_those_of_its_projects() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, elsewhere) = (test_project(), test_project_named("elsewhere"));
    let (plan, empty) = (test_plan(), test_plan());
    for it in [&project, &elsewhere] {
        graph.create_project(it).await.unwrap();
    }
    for it in [&plan, &empty] {
        graph.create_plan(it).await.unwrap();
    }
    let api = Api::new(graph).await;
    let named = Some(json!({"name": "Team"}));
    api.ask("POST", "/api/workspaces", named).await;
    let joins = Some(json!({"project_id": project.id}));
    api.ask("POST", "/api/workspaces/team/projects", joins)
        .await;

    let of_team = "/api/workspaces/team/milestones".to_string();
    let of_project = |id: Uuid| format!("/api/projects/{id}/milestones");
    let mut ids = HashMap::new();
    for (at, title, due) in [
        (&of_team, "Launch", Some("2027-03-01")),
        (&of_project(project.id), "Beta", Some("2027-01-31")),
        (&of_project(project.id), "Some day", None),
        (&of_project(project.id), "Done", None),
        (&of_project(elsewhere.id), "Not here", None),
    ] {
        let asked = json!({"title": title, "target_date": due, "tags": ["Spring"]});
        let made = api.ask("POST", at, Some(asked)).await.1;
        ids.insert(title, made["id"].as_str().unwrap().to_string());
    }
    let done = Some(json!({"status": "completed"}));
    let at = format!("/api/milestones/{}", ids["Done"]);
    api.ask("PATCH", &at, done).await;

    // What goes on by its date, what has none, what is over.
    let all = "/api/workspaces/team/objectives";
    for (asked, titles, total) in [
        ("", &["Beta", "Launch", "Some day", "Done"][..], 4),
        ("?limit=2&offset=1", &["Launch", "Some day"], 4),
        ("?status=completed,closed", &["Done"], 1),
        ("?search=%20LAUN", &["Launch"], 1),
        ("?search=spring", &["Launch"], 1),
        ("?of=workspace", &["Launch"], 1),
        ("?of=projects&status=open", &["Beta", "Some day"], 2),
    ] {
        let (status, page) = api.get(&format!("{all}{asked}")).await;
        assert_eq!((status, &page["total"]), (200, &json!(total)), "{asked}");
        let items = page["items"].as_array().unwrap();
        let shown: Vec<_> = items.iter().map(|it| it["title"].clone()).collect();
        assert_eq!(shown, titles, "{asked}");
    }
    let of_this = |id: Uuid| format!("{all}?project_id={id}");
    let page = api.get(&of_this(project.id)).await.1;
    assert_eq!(page["total"], 3);
    assert_eq!(page["items"][0]["project_id"], json!(project.id));
    let page = api.get(&of_this(elsewhere.id)).await.1;
    assert_eq!(page["total"], 0, "of no project of this workspace");
    let none = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    let nowhere = api.get("/api/workspaces/nowhere/objectives").await;
    assert_eq!(nowhere, none);

    // A plan that is linked is there before it has a task, and says what it goes toward.
    let (beta, launch) = (&ids["Beta"], &ids["Launch"]);
    let link = Some(json!({"plan_id": empty.id}));
    for one in [
        format!("/api/milestones/{beta}"),
        format!("/api/workspace-milestones/{launch}"),
    ] {
        api.ask("POST", &format!("{one}/plans"), link.clone()).await;
        let plans = api.get(&one).await.1["plans"].clone();
        let expected = json!({"id": empty.id, "title": "Test Plan", "status": "draft", "linked": true, "tasks": []});
        assert_eq!(plans, json!([expected]), "{one}");
    }
    let toward = |plan: Uuid| format!("/api/plans/{plan}/objectives");
    let (_, goals) = api.get(&toward(empty.id)).await;
    assert_eq!(
        (&goals[0]["id"], &goals[1]["id"]),
        (&json!(beta), &json!(launch))
    );
    assert_eq!(api.get(&toward(plan.id)).await, (200, json!([])));
    assert_eq!(api.get(&toward(Uuid::new_v4())).await.0, 404);
    let kinds = [("milestone", beta), ("workspace_milestone", launch)];
    for (kind, id) in kinds {
        let counted = api
            .get(&format!("/api/progress?kind={kind}&ids={id}"))
            .await;
        assert_eq!((counted.0, &counted.1[id]["total"]), (200, &json!(0)));
    }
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

    // A date that cannot be read is refused: it was kept as none. A day is a date.
    api.since();
    let soon = json!({"title": "Beta", "target_date": "soon"});
    let (status, why) = api.ask("POST", of_team, Some(soon)).await;
    assert_eq!(status, 422);
    assert!(why.to_string().contains("'soon' is no date"), "{why}");
    assert_eq!(api.get(of_team).await, (200, page(json!([]))));
    assert!(api.since().is_empty());
    let asked = json!({"title": "Beta", "target_date": "2027-01-31", "tags": ["x"]});
    let (status, made) = api.ask("POST", of_team, Some(asked)).await;
    let id = made["id"].clone();
    let whole = json!({
        "id": id, "workspace_id": workspace["id"], "title": "Beta", "description": null, "status": "open",
        "target_date": "2027-01-31T00:00:00+00:00", "closed_at": null, "created_at": made["created_at"], "tags": ["x"],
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
    // A malformed edit must leave both the resource and the event stream untouched.
    let before = api.get(&one).await;
    let malformed = json!({"title": "must not change", "target_date": "soon"});
    let (status, why) = api.ask("PATCH", &one, Some(malformed)).await;
    assert_eq!(status, 422);
    assert!(why.to_string().contains("'soon' is no date"), "{why}");
    assert_eq!(api.get(&one).await, before);
    assert!(api.since().is_empty());
    // A date that is not spoken of stays, an empty one takes it away.
    for (change, date) in [
        (json!({"target_date": null}), now["target_date"].clone()),
        (json!({"target_date": ""}), Value::Null),
    ] {
        let (_, now) = api.ask("PATCH", &one, Some(change)).await;
        assert_eq!(now["target_date"], date);
        api.told(kind, "updated", &id, Value::Null, None);
    }
    // It ends, then goes on again.
    for (status, ended) in [("completed", true), ("open", false)] {
        let change = Some(json!({ "status": status }));
        let (_, now) = api.ask("PATCH", &one, change).await;
        assert_eq!(now["closed_at"].is_string(), ended, "{now}");
        api.told(kind, "updated", &id, Value::Null, None);
    }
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

/// What a write says besides what its path names, for it to be well asked.
fn well_asked(path: &str) -> Value {
    let id = || Uuid::new_v4();
    let file = || json!({"entity_type": "File", "entity_id": "src/nowhere.rs"});
    match path {
        "/api/chat/llm-consents/{provider_id}"
        | "/api/projects/{slug}/llm-consent"
        | "/api/projects/{slug}/llm-consent/{provider_id}"
        | "/api/projects/{slug}/llm-consents"
        | "/api/projects/{slug}/llm-consents/{provider_id}"
        | "/api/projects/{slug}/network-tools/origins" => json!({"origin": "https://a.example"}),
        "/api/projects/{slug}/network-tools/browser" => json!({"allowed": true}),
        "/api/chat/sessions/{id}/anchors" => json!({"target_type": "plan", "target_id": id()}),
        "/api/chat/sessions/{id}/anchors/{anchor_id}" => {
            json!({"action": "promote", "role": "focus"})
        }
        "/api/chat/sessions/{id}/associate" => json!({"entity_type": "Plan", "entity_id": id()}),
        "/api/chat/sessions/{id}/discussed" => json!({"entities": [file()]}),
        "/api/chat/sessions/{id}/messages" => json!({"content": "hello"}),
        "/api/chat/sessions/{id}/permissions/{request_id}" => json!({"allow": true}),
        "/api/chat/sessions/{id}/switch-provider" => {
            json!({"provider": "nobody", "message": "go on"})
        }
        "/api/components/{id}/dependencies" => json!({"depends_on_id": id()}),
        "/api/components/{id}/project" => json!({"project_id": id()}),
        "/api/decisions/{decision_id}/affects" | "/api/feature-graphs/{id}/entities" => file(),
        "/api/notes/{note_id}/links" => {
            json!({"entity_type": "file", "entity_id": "src/nowhere.rs"})
        }
        "/api/epistemic/{id}/restore" | "/api/epistemic/{id}/retract" => json!({"cause": "why"}),
        "/api/execution-places/{placement_id}/confirm" => json!({"path": "/tmp/a"}),
        "/api/milestones/{milestone_id}/plans" => json!({"plan_id": id()}),
        "/api/workspace-milestones/{id}/plans" => json!({"plan_id": id()}),
        "/api/milestones/{milestone_id}/tasks" => json!({"task_id": id()}),
        "/api/workspace-milestones/{id}/tasks" => json!({"task_id": id()}),
        "/api/releases/{release_id}/tasks" => json!({"task_id": id()}),
        "/api/plans/{plan_id}/commits"
        | "/api/releases/{release_id}/commits"
        | "/api/tasks/{task_id}/commits" => json!({"commit_hash": "0123456"}),
        "/api/notes/{note_id}/invalidate" => json!({"reason": "why"}),
        "/api/notes/{note_id}/sharing/consent" => json!({"consent": "explicit_allow"}),
        "/api/notes/{note_id}/supersede" => {
            json!({"note_type": "tip", "content": "better", "project_id": id()})
        }
        "/api/personas/{persona_id}/files" => json!({"file_path": "src/nowhere.rs"}),
        "/api/personas/{persona_id}/functions" => json!({"function_name": "nothing"}),
        "/api/plans/{plan_id}/constraints" => {
            json!({"constraint_type": "security", "description": "d"})
        }
        "/api/plans/{plan_id}/project" => json!({"project_id": id()}),
        "/api/plans/{plan_id}/run" | "/api/plans/{plan_id}/tasks/{task_id}/delegate" => {
            json!({"cwd": "/tmp"})
        }
        "/api/plans/{plan_id}/run/budget" => json!({"max_cost_usd": 3}),
        "/api/plans/{plan_id}/runs/compare" => json!({"run_ids": [id(), id()]}),
        "/api/plans/{plan_id}/tasks" | "/api/tasks/{task_id}/steps" => json!({"description": "d"}),
        "/api/plans/{plan_id}/triggers" => {
            json!({"trigger_type": "schedule", "config": {"cron": "0 0 * * *"}})
        }
        "/api/projects/{project_id}/environments" => json!({"name": "prod"}),
        "/api/projects/{project_id}/milestones" | "/api/workspaces/{slug}/milestones" => {
            json!({"title": "t"})
        }
        "/api/projects/{project_id}/releases" => json!({"version": "1"}),
        "/api/protocols/runs/{run_id}/progress" => {
            json!({"state_name": "s", "sub_action": "a", "processed": 1, "total": 2, "elapsed_ms": 3})
        }
        "/api/protocols/runs/{run_id}/transition" => json!({"trigger": "t"}),
        "/api/protocols/{protocol_id}/link-skill" => json!({"skill_id": id()}),
        "/api/protocols/{protocol_id}/states" => json!({"name": "s"}),
        "/api/protocols/{protocol_id}/transitions" => {
            json!({"from_state": id(), "to_state": id(), "trigger": "t"})
        }
        "/api/reason/{tree_id}/feedback" => json!({"followed_nodes": [id()], "outcome": "success"}),
        "/api/registry/{id}/import" => json!({"project_id": id()}),
        "/api/resources/{id}/projects" => json!({"project_id": id(), "relation": "uses"}),
        "/api/rfcs/{rfc_id}/transition" => json!({"action": "propose"}),
        "/api/skills/{skill_id}/activate" => json!({"query": "q"}),
        "/api/skills/{skill_id}/members" => json!({"entity_type": "note", "entity_id": id()}),
        "/api/tasks/{task_id}/decisions" => json!({"description": "d", "rationale": "r"}),
        "/api/tasks/{task_id}/dependencies" => json!({"depends_on": [id()]}),
        "/api/tasks/{task_id}/execution-project" => json!({"project_id": id()}),
        "/api/vault/requests/{id}/answer" => json!({"action": "decline"}),
        "/api/vault/secrets/{name}" => json!({"value": "v"}),
        "/api/workspaces/{slug}/components" => json!({"name": "n", "component_type": "Service"}),
        "/api/workspaces/{slug}/projects" => json!({"project_id": id()}),
        "/api/workspaces/{slug}/resources" => {
            json!({"name": "n", "resource_type": "ApiContract", "file_path": "a.yml"})
        }
        _ => json!({}),
    }
}

/// Those that answer something else than 404, and why.
const SAID_OTHERWISE: [(&str, u16); 7] = [
    // Nothing runs there: they say that nothing was stopped.
    ("/api/chat/sessions/{id}/interrupt", 200),
    ("/api/chat/sessions/{id}/cancel-task/{task_id}", 409),
    ("/api/chat/sessions/{id}/cancel-tools", 409),
    // It says that nothing was applied.
    ("/api/reason/{tree_id}/feedback", 200),
    // Of this server: no account decides for everyone, its vault is locked, and it routes no conversation.
    ("/api/chat/llm-consents/{provider_id}", 403),
    ("/api/vault/secrets/{name}", 409),
    ("/api/chat/providers/{id}/quota", 501),
];

/// An agent that mixes two identifiers up has to know that nothing was done: a write that names what does not exist answers
/// 404, whichever store keeps the data. The list of the routes is that of the inventory: a new one is asked too.
async fn nothing_is_done_to_what_is_not_there(state: AppState) {
    let api = Api::on(router_running(state).await);
    let inventory = include_str!("../docs/parity/inventory.tsv").lines();
    let mut said = Vec::new();
    for route in inventory.filter(|line| line.starts_with("R\t")) {
        let mut route = route.split('\t').skip(1);
        let (path, method) = (route.next().unwrap(), route.next().unwrap());
        if !path.contains('{') || !["POST", "PUT", "PATCH"].contains(&method) {
            continue;
        }
        let named = path.split('/').map(|part| match part {
            "{slug}" | "{name}" => "nowhere".to_string(),
            part if part.starts_with('{') => Uuid::new_v4().to_string(),
            part => part.to_string(),
        });
        let uri = named.collect::<Vec<_>>().join("/");
        let otherwise = SAID_OTHERWISE.iter().find(|(at, _)| *at == path);
        if path == "/api/tasks/{task_id}/execution-project" && method == "PUT" {
            // Invalid input is rejected before resolving the task. The valid
            // request below must still reach the lookup and answer 404.
            let (malformed, _) = api.ask(method, &uri, Some(json!({}))).await;
            assert_eq!(malformed, 422);
        }
        let (status, answer) = api.ask(method, &uri, Some(well_asked(path))).await;
        if status != otherwise.map_or(404, |(_, status)| *status) {
            said.push(format!("{status} {method} {path} {answer}"));
        }
    }
    assert!(said.is_empty(), "{}", said.join("\n"));
}

#[tokio::test]
async fn what_is_not_there_is_never_said_to_be_done() {
    let graph = Arc::new(MockGraphStore::new());
    nothing_is_done_to_what_is_not_there(mock_app_state_with_graph(graph)).await;
}

#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn what_obrain_does_not_have_is_never_said_to_be_done() {
    let mut state = mock_app_state_with_graph(Arc::new(MockGraphStore::new()));
    state.neo4j =
        Arc::new(project_orchestrator::obrain::ObrainGraphStore::open_temporary().unwrap());
    nothing_is_done_to_what_is_not_there(state).await;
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

    // What is told changes, the rest stays, and it is found by its new words.
    let reworded = format!("{all}/search?q=file&project_slug={}", project.slug);
    assert_eq!(api.get(&reworded).await, (200, json!([])));
    let change = json!({"rationale": "one engine, one file", "status": "accepted"});
    let changed = api.ask("PATCH", &one(&first), Some(change.clone())).await;
    assert_eq!(changed, (204, Value::Null));
    api.told("decision", "updated", &first["id"], Value::Null, None);
    first["rationale"] = json!("one engine, one file");
    first["status"] = json!("accepted");
    assert_eq!(api.get(&one(&first)).await, (200, first.clone()));
    assert_eq!(api.get(&reworded).await, (200, json!([first])));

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
    let itself = format!("Decision {old} does not replace itself");
    let refused = api.ask("POST", &replaces(&first, &old), None).await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, &itself));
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
    assert_eq!(api.ask("PATCH", &one(&second), Some(change)).await, none);
    let searched = api.get(&format!("{all}/search?q=this-rs")).await;
    assert_eq!(searched, (200, json!([])));
    assert_eq!(api.get(&format!("{all}/none")).await.0, 400);
}

#[tokio::test]
async fn the_tasks() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, plan) = (test_project(), test_plan());
    graph.create_project(&project).await.unwrap();
    graph.create_plan(&plan).await.unwrap();
    graph
        .link_plan_to_project(plan.id, project.id)
        .await
        .unwrap();
    let mut api = Api::new(graph.clone()).await;
    let one = |task: &Value| format!("/api/tasks/{}", task["id"].as_str().unwrap());
    let of_plan = format!("/api/plans/{}/tasks", plan.id);

    // What is not said is empty.
    let asked = json!({"description": "port the plans"});
    let (status, first) = api.ask("POST", &of_plan, Some(asked)).await;
    let bare = json!({
        "id": first["id"], "title": null, "description": "port the plans", "status": "pending",
        "assigned_to": null, "priority": null, "tags": [], "acceptance_criteria": [], "affected_files": [],
        "estimated_complexity": null, "actual_complexity": null, "due_date": null, "estimated_minutes": null,
        "created_at": first["created_at"], "updated_at": first["created_at"], "started_at": null, "completed_at": null,
        "frustration_score": 0.0,
    });
    assert_eq!((status, &first), (200, &bare));
    let says = json!({"title": null, "plan_id": plan.id});
    api.told("task", "created", &first["id"], says, None);

    // With all that can be said, the steps and the tasks that it waits for.
    let asked = json!({
        "title": "tasks", "description": "port the tasks", "priority": 7, "tags": ["this-rs", "api"],
        "acceptance_criteria": ["same api"], "affected_files": ["src/modules/tasks.rs"],
        "depends_on": [first["id"]], "steps": [{"description": "read"}, {"description": "write", "verification": "ci"}],
        "estimated_complexity": 3, "due_date": "2027-01-15", "estimated_minutes": 90,
    });
    let (status, mut second) = api.ask("POST", &of_plan, Some(asked.clone())).await;
    assert_eq!(status, 200);
    for (said, value) in asked.as_object().unwrap() {
        if !["depends_on", "steps"].contains(&said.as_str()) {
            assert_eq!(&second[said], value, "{said}");
        }
    }
    let says = json!({"title": "tasks", "plan_id": plan.id});
    api.told("task", "created", &second["id"], says, None);
    let (status, whole) = api.get(&one(&second)).await;
    assert_eq!((status, &whole["task"]), (200, &second));
    assert_eq!(whole["depends_on"], json!([first["id"]]));
    let empty = (&whole["decisions"], &whole["modifies_files"]);
    assert_eq!(empty, (&json!([]), &json!([])));
    let steps = whole["steps"].as_array().unwrap().iter();
    let steps: Vec<Value> = steps
        .map(|s| json!([s["order"], s["description"], s["verification"], s["status"]]))
        .collect();
    let told = json!([[0, "read", null, "pending"], [1, "write", "ci", "pending"]]);
    assert_eq!(json!(steps), told);

    // All of them, each with its plan: by priority, then the first created.
    let listed = |task: &Value| {
        let mut item = task.clone();
        item["plan_id"] = json!(plan.id);
        item["plan_title"] = json!(plan.title);
        item["plan_status"] = json!("draft");
        item
    };
    let page = |tasks: &[&Value], total: usize, limit: usize, offset: usize, more: bool| {
        let items: Vec<Value> = tasks.iter().map(|task| listed(task)).collect();
        let page = json!({"items": items, "total": total, "limit": limit, "offset": offset, "has_more": more});
        (200, page)
    };
    let both = page(&[&second, &first], 2, 50, 0, false);
    assert_eq!(api.get("/api/tasks").await, both);
    let turned = api.get("/api/tasks?sort_by=priority&sort_order=asc").await;
    assert_eq!(turned, page(&[&first, &second], 2, 50, 0, false));
    let cut = api.get("/api/tasks?limit=1&offset=0").await;
    assert_eq!(cut, page(&[&second], 2, 1, 0, true));
    for only_second in [
        "priority_min=5".to_string(),
        "tags=this-rs,api".to_string(),
        format!("status=pending&priority_min=1&project_id={}", project.id),
        format!("priority_max=9&priority_min=2&plan_id={}", plan.id),
    ] {
        let found = api.get(&format!("/api/tasks?{only_second}")).await;
        assert_eq!(found, page(&[&second], 1, 50, 0, false), "{only_second}");
    }
    for nothing in [
        "status=completed",
        "tags=nowhere",
        "assigned_to=nobody",
        "workspace_slug=nowhere",
    ] {
        let found = api.get(&format!("/api/tasks?{nothing}")).await;
        assert_eq!(found, page(&[], 0, 50, 0, false), "{nothing}");
    }
    let too_many = error(StatusCode::BAD_REQUEST, "limit cannot exceed 100");
    assert_eq!(api.get("/api/tasks?limit=101").await, too_many);
    let sideways = error(
        StatusCode::BAD_REQUEST,
        "sort_order must be 'asc' or 'desc'",
    );
    assert_eq!(api.get("/api/tasks?sort_order=up").await, sideways);

    // Its plan, what it waits for and what waits for it.
    let of = |task: &Value, what: &str| format!("{}/{what}", one(task));
    let of_project = json!({"id": project.id, "name": project.name, "slug": project.slug});
    let its_plan = json!({
        "task_id": second["id"], "plan_id": plan.id, "plan_title": plan.title, "project": of_project,
    });
    assert_eq!(api.get(&of(&second, "plan")).await, (200, its_plan));
    assert_eq!(
        api.get(&of(&second, "blockers")).await,
        (200, json!([first]))
    );
    assert_eq!(api.get(&of(&second, "blocking")).await, (200, json!([])));
    assert_eq!(
        api.get(&of(&first, "blocking")).await,
        (200, json!([second]))
    );
    let edge = format!(
        "{}/{}",
        of(&second, "dependencies"),
        first["id"].as_str().unwrap()
    );
    let to_first = json!({"depends_on": first["id"]});
    assert_eq!(api.ask("DELETE", &edge, None).await, (204, Value::Null));
    api.told("task", "unlinked", &second["id"], to_first.clone(), None);
    assert_eq!(api.get(&of(&second, "blockers")).await, (200, json!([])));
    let again = json!({"depends_on": [first["id"]]});
    let linked = api
        .ask("POST", &of(&second, "dependencies"), Some(again))
        .await;
    assert_eq!(linked, (204, Value::Null));
    api.told("task", "linked", &second["id"], to_first, None);
    assert_eq!(
        api.get(&of(&second, "blockers")).await,
        (200, json!([first]))
    );

    // It waits for nothing that is not there, nor for itself, nor for one that waits for it.
    let nobody = Uuid::new_v4();
    let no_task = format!("Task {nobody} not found");
    let itself = second["id"].as_str().unwrap();
    let itself = format!("Task {itself} would wait for itself");
    for (waited, refused) in [
        (json!(nobody), error(StatusCode::NOT_FOUND, &no_task)),
        (
            second["id"].clone(),
            error(StatusCode::BAD_REQUEST, &itself),
        ),
    ] {
        let asked = json!({"depends_on": [waited]});
        let more = of(&second, "dependencies");
        assert_eq!(api.ask("POST", &more, Some(asked)).await, refused);
    }
    let (one_id, two_id) = (
        first["id"].as_str().unwrap(),
        second["id"].as_str().unwrap(),
    );
    let never = format!("Task {two_id} already waits for task {one_id}: neither could ever begin");
    let asked = json!({"depends_on": [two_id]});
    let refused = api
        .ask("POST", &of(&first, "dependencies"), Some(asked))
        .await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, &never));
    let waits = json!({"description": "d", "depends_on": [nobody]});
    let refused = api.ask("POST", &of_plan, Some(waits)).await;
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_task));
    assert_eq!(api.get("/api/tasks").await, both);

    // What is told changes, the rest stays. Clients are told what was asked.
    let change = json!({
        "title": "all the tasks", "assigned_to": "me", "tags": ["api"], "actual_complexity": 5,
        "acceptance_criteria": ["same api", "same events"], "affected_files": ["src/modules/mod.rs"],
        "due_date": "2027-02-01", "estimated_minutes": 45,
    });
    let changed = api.ask("PATCH", &one(&second), Some(change.clone())).await;
    assert_eq!(changed, (204, Value::Null));
    api.said("task", "updated", &second["id"], |e| {
        let mut told = change.as_object().unwrap().iter();
        told.all(|(said, value)| e["payload"][said] == *value)
    });
    let (_, whole) = api.get(&one(&second)).await;
    for (said, value) in change.as_object().unwrap() {
        second[said] = value.clone();
    }
    second["updated_at"] = whole["task"]["updated_at"].clone();
    assert!(second["updated_at"].is_string());
    assert_eq!(whole["task"], second);

    // Where it stands: what it was, and what it is.
    let started = json!({"status": "in_progress"});
    let changed = api.ask("PATCH", &one(&second), Some(started)).await;
    assert_eq!(changed, (204, Value::Null));
    let from_to = json!({"old_status": "pending", "new_status": "in_progress"});
    api.told("task", "status_changed", &second["id"], from_to, None);
    let (_, whole) = api.get(&one(&second)).await;
    assert_eq!(whole["task"]["status"], "in_progress");
    assert!(whole["task"]["started_at"].is_string());

    // The agent that works on it says that it is done: told like any other change.
    let done = json!({"task_id": second["id"], "success": true, "summary": "ported"});
    let heard = api.ask("POST", "/api/wake", Some(done)).await;
    assert_eq!(heard, (200, json!({"acknowledged": true})));
    api.said("task", "updated", &second["id"], |e| {
        e["payload"]["status"] == "completed"
    });
    let (_, whole) = api.get(&one(&second)).await;
    assert_eq!(whole["task"]["status"], "completed");

    // The model that works on it, by the name of an alias.
    let unknown = json!({"model_alias": "nobody"});
    let refused = api.ask("PATCH", &one(&first), Some(unknown)).await;
    let why = "model_alias 'nobody' is not defined (see /api/chat/model-aliases)";
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    let fast = json!([{"alias": "fast", "provider": "claude-code", "model": "small"}]);
    let defined = api
        .ask("PUT", "/api/chat/model-aliases", Some(fast.clone()))
        .await;
    assert_eq!(defined, (200, fast));
    // Set and shown, then left to the plan.
    for (alias, shown) in [("fast", json!("fast")), ("", Value::Null)] {
        let set = Some(json!({"model_alias": alias}));
        let set = api.ask("PATCH", &one(&first), set).await;
        assert_eq!(set, (204, Value::Null));
        assert_eq!(api.get(&one(&first)).await.1["task"]["model_alias"], shown);
    }

    // What goes with it, and what stays.
    let (_, decision) = api
        .ask(
            "POST",
            &of(&second, "decisions"),
            Some(json!({"description": "d", "rationale": "r"})),
        )
        .await;
    let gone = json!({
        "deleted": true, "steps_deleted": 2, "decisions_deleted": 0, "deleted_decision_ids": [],
        "detached_decision_ids": [decision["id"]],
    });
    assert_eq!(api.ask("DELETE", &one(&second), None).await, (200, gone));
    api.told("task", "deleted", &second["id"], Value::Null, None);
    let (_, kept) = api.get("/api/decisions?status=proposed").await;
    let mut of_project = decision;
    of_project["project_id"] = json!(project.id);
    assert_eq!(kept["items"], json!([of_project]));
    let gone = json!({
        "deleted": true, "steps_deleted": 0, "decisions_deleted": 0, "deleted_decision_ids": [],
        "detached_decision_ids": [],
    });
    assert_eq!(api.ask("DELETE", &one(&first), None).await, (200, gone));

    // What is not there.
    let none = error(StatusCode::NOT_FOUND, "Task not found");
    assert_eq!(api.get(&one(&second)).await, none);
    let refused = api
        .ask(
            "PATCH",
            &format!("/api/tasks/{nobody}"),
            Some(json!({"title": "x"})),
        )
        .await;
    let lost = format!("Task not found: {nobody}");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &lost));
    let refused = api.get(&format!("/api/tasks/{nobody}/plan")).await;
    let lost = format!("Task {nobody} belongs to no plan");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &lost));
    let content = json!({"description": "d"});
    let of_nobody = format!("/api/plans/{nobody}/tasks");
    let refused = api.ask("POST", &of_nobody, Some(content)).await;
    let no_plan = format!("Plan {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_plan));
    assert_eq!(api.ask("POST", &of_plan, Some(json!({}))).await.0, 422);
    assert_eq!(api.get("/api/tasks/none").await.0, 400);
}

#[tokio::test]
async fn the_steps_of_a_task() {
    let graph = Arc::new(MockGraphStore::new());
    let (plan, task) = (test_plan(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let of_task = format!("/api/tasks/{}/steps", task.id);
    let progress = format!("{of_task}/progress");
    assert_eq!(api.get(&of_task).await, (200, json!([])));
    let none = json!({"completed": 0, "total": 0, "percentage": 0.0});
    assert_eq!(api.get(&progress).await, (200, none));

    // One after the other.
    let mut steps = Vec::new();
    for (order, asked) in [
        json!({"description": "read"}),
        json!({"description": "write", "verification": "ci"}),
    ]
    .into_iter()
    .enumerate()
    {
        let (status, step) = api.ask("POST", &of_task, Some(asked.clone())).await;
        let whole = json!({
            "id": step["id"], "order": order, "description": asked["description"], "status": "pending",
            "verification": asked["verification"], "created_at": step["created_at"], "updated_at": step["created_at"],
            "completed_at": null,
        });
        assert_eq!((status, &step), (200, &whole));
        let says = json!({"task_id": task.id, "order": order});
        api.told("step", "created", &step["id"], says, None);
        steps.push(step);
    }
    assert_eq!(api.get(&of_task).await, (200, json!(steps)));
    let one = |step: &Value| format!("/api/steps/{}", step["id"].as_str().unwrap());
    assert_eq!(api.get(&one(&steps[0])).await, (200, steps[0].clone()));

    // What is told changes.
    let change = json!({"description": "read it all"});
    let changed = api.ask("PATCH", &one(&steps[0]), Some(change)).await;
    assert_eq!(changed, (204, Value::Null));
    let says = json!({"description": "read it all", "status": null, "verification": null});
    api.told("step", "updated", &steps[0]["id"], says, None);
    let (_, read) = api.get(&one(&steps[0])).await;
    assert_eq!(read["description"], "read it all");

    // Where it stands: what it was, and what it is.
    let done = json!({"status": "completed"});
    let changed = api.ask("PATCH", &one(&steps[0]), Some(done)).await;
    assert_eq!(changed, (204, Value::Null));
    let says = json!({
        "old_status": "pending", "new_status": "completed", "task_id": task.id, "plan_id": plan.id,
    });
    api.told("step", "status_changed", &steps[0]["id"], says, None);
    let (_, read) = api.get(&one(&steps[0])).await;
    assert!(read["status"] == "completed" && read["completed_at"].is_string());
    let half = json!({"completed": 1, "total": 2, "percentage": 50.0});
    assert_eq!(api.get(&progress).await, (200, half));

    let gone = api.ask("DELETE", &one(&steps[0]), None).await;
    assert_eq!(gone, (204, Value::Null));
    api.told("step", "deleted", &steps[0]["id"], Value::Null, None);
    assert_eq!(api.get(&of_task).await, (200, json!([steps[1]])));

    // The next one goes after the last, not in the place of the one that is gone.
    let more = json!({"description": "say"});
    let (_, next) = api.ask("POST", &of_task, Some(more)).await;
    assert_eq!(next["order"], 2);

    // What is not there.
    let none = error(StatusCode::NOT_FOUND, "Step not found");
    assert_eq!(api.get(&one(&steps[0])).await, none);
    let nobody = Uuid::new_v4();
    let content = Some(json!({"description": "d"}));
    let refused = api
        .ask("PATCH", &format!("/api/steps/{nobody}"), content.clone())
        .await;
    let lost = format!("Step not found: {nobody}");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &lost));
    let of_nobody = format!("/api/tasks/{nobody}/steps");
    let refused = api.ask("POST", &of_nobody, content).await;
    let no_task = format!("Task {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_task));
    assert_eq!(api.ask("POST", &of_task, Some(json!({}))).await.0, 422);
    assert_eq!(api.get("/api/steps/none").await.0, 400);
}

/// The prompt of a task is kept with it, and the agent that takes the task is given that one.
#[tokio::test]
async fn the_prompt_of_a_task_goes_when_the_task_changes() {
    let graph = Arc::new(MockGraphStore::new());
    let (plan, task) = (test_plan(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    let (step, gone) = (test_step(0, "a step"), test_step(1, "too many"));
    graph.create_step(task.id, &step).await.unwrap();
    graph.create_step(task.id, &gone).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let kept = || async {
        let task = graph.get_task(task.id).await.unwrap();
        task.unwrap().prompt_cache
    };
    let of_task = format!("/api/tasks/{}", task.id);
    let of_step = format!("/api/steps/{}", step.id);
    let of_gone = format!("/api/steps/{}", gone.id);
    let another = format!("{of_task}/steps");
    for (method, uri, body) in [
        ("PATCH", &of_task, json!({"acceptance_criteria": ["new"]})),
        ("PATCH", &of_task, json!({"description": "new"})),
        ("PATCH", &of_step, json!({"status": "skipped"})),
        ("PATCH", &of_step, json!({"description": "new"})),
        ("POST", &another, json!({"description": "another"})),
        ("DELETE", &of_gone, Value::Null),
    ] {
        let old = graph.update_task_enrichment(task.id, None, None, Some("the old one"));
        old.await.unwrap();
        let (status, _) = api.ask(method, uri, Some(body.clone())).await;
        assert!(status == 200 || status == 204, "{method} {uri}");
        assert_eq!(kept().await, None, "{method} {uri} {body}");
    }
    // It does not say where the task stands.
    let good = graph.update_task_enrichment(task.id, None, None, Some("still good"));
    good.await.unwrap();
    let started = json!({"status": "in_progress"});
    assert_eq!(api.ask("PATCH", &of_task, Some(started)).await.0, 204);
    assert_eq!(kept().await.as_deref(), Some("still good"));
}

#[tokio::test]
async fn the_plans() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/plans";
    let one = |plan: &Value| format!("{all}/{}", plan["id"].as_str().unwrap());
    let of = |plan: &Value, what: &str| format!("{}/{what}", one(plan));

    // For a project, with what it is held to; or for none.
    let asked = json!({
        "title": "migrate", "description": "to obrain", "priority": 8, "project_id": project.id,
        "constraints": [{"constraint_type": "style", "description": "rust only"}],
    });
    let (status, mut first) = api.ask("POST", all, Some(asked)).await;
    let whole = json!({
        "id": first["id"], "title": "migrate", "description": "to obrain", "status": "draft",
        "created_at": first["created_at"], "created_by": "orchestrator", "priority": 8, "project_id": project.id,
    });
    assert_eq!((status, &first), (200, &whole));
    let says = json!({"title": "migrate", "status": "draft"});
    api.told("plan", "created", &first["id"], says, Some(project.id));
    let asked = json!({"title": "tidy", "description": ""});
    let (status, second) = api.ask("POST", all, Some(asked)).await;
    let said = (&second["priority"], &second["project_id"]);
    assert_eq!((status, said), (200, (&json!(0), &Value::Null)));

    // The last made first, or as asked.
    let page = |plans: &[&Value], total: usize, limit: usize, offset: usize, more: bool| {
        let page = json!({"items": plans, "total": total, "limit": limit, "offset": offset, "has_more": more});
        (200, page)
    };
    let both = page(&[&second, &first], 2, 50, 0, false);
    assert_eq!(api.get(all).await, both);
    assert_eq!(api.get(&format!("{all}?project_id=")).await, both);
    let sorted = api
        .get(&format!("{all}?sort_by=priority&sort_order=desc&limit=1"))
        .await;
    assert_eq!(sorted, page(&[&first], 2, 1, 0, true));
    for only_first in [
        format!("project_id={}", project.id),
        "priority_min=5&priority_max=9".to_string(),
        "search=obrain&status=draft,approved".to_string(),
    ] {
        let found = api.get(&format!("{all}?{only_first}")).await;
        assert_eq!(found, page(&[&first], 1, 50, 0, false), "{only_first}");
    }
    for nothing in [
        "status=completed",
        "search=nowhere",
        "workspace_slug=nowhere",
    ] {
        let found = api.get(&format!("{all}?{nothing}")).await;
        assert_eq!(found, page(&[], 0, 50, 0, false), "{nothing}");
    }
    let unread = error(StatusCode::BAD_REQUEST, "Invalid project_id UUID");
    assert_eq!(api.get(&format!("{all}?project_id=none")).await, unread);
    let too_many = error(StatusCode::BAD_REQUEST, "limit cannot exceed 100");
    assert_eq!(api.get(&format!("{all}?limit=101")).await, too_many);

    // What is told changes, the rest stays. Where it stands: what it was, and what it is.
    let change = json!({"title": "migrate it all", "priority": 9});
    let changed = api.ask("PATCH", &one(&first), Some(change)).await;
    assert_eq!(changed, (204, Value::Null));
    let says = json!({"title": "migrate it all", "description": null, "priority": 9});
    api.told("plan", "updated", &first["id"], says, None);
    let approved = json!({"status": "approved"});
    let changed = api.ask("PATCH", &one(&first), Some(approved)).await;
    assert_eq!(changed, (204, Value::Null));
    let from_to = json!({"old_status": "draft", "new_status": "approved"});
    api.told("plan", "status_changed", &first["id"], from_to, None);
    first["title"] = json!("migrate it all");
    first["priority"] = json!(9);
    first["status"] = json!("approved");

    // The project that it is for.
    let project_of = of(&second, "project");
    let nobody = Uuid::new_v4();
    let lost = json!({"project_id": nobody});
    let refused = api.ask("PUT", &project_of, Some(lost)).await;
    let no_project = format!("Project {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_project));
    let asked = json!({"project_id": project.id});
    let of_nobody = format!("{all}/{nobody}");
    let project_of_nobody = format!("{of_nobody}/project");
    let refused = api
        .ask("PUT", &project_of_nobody, Some(asked.clone()))
        .await;
    let no_plan = format!("Plan {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_plan));
    let change = json!({"title": "nobody's"});
    let refused = api.ask("PATCH", &of_nobody, Some(change)).await;
    let no_plan = format!("Plan not found: {nobody}");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_plan));
    let linked = api.ask("PUT", &project_of, Some(asked.clone())).await;
    assert_eq!(linked, (204, Value::Null));
    api.told("plan", "linked", &second["id"], asked, None);
    let (_, read) = api.get(&one(&second)).await;
    assert_eq!(read["plan"]["project_id"], json!(project.id));
    let unlinked = api.ask("DELETE", &project_of, None).await;
    assert_eq!(unlinked, (204, Value::Null));
    api.told("plan", "unlinked", &second["id"], Value::Null, None);
    let (_, read) = api.get(&one(&second)).await;
    assert_eq!(
        read,
        json!({"plan": second, "tasks": [], "constraints": []})
    );

    // Its tasks, one after the other: what is to do next, in what order, and what goes together.
    let nothing = api.get(&of(&first, "next-task")).await;
    assert_eq!(nothing, (200, Value::Null));
    let mut tasks: Vec<Value> = Vec::new();
    for (title, waits) in [("read", false), ("write", true)] {
        let before: Vec<&Value> = tasks.iter().filter(|_| waits).map(|t| &t["id"]).collect();
        let asked = json!({
            "title": title, "description": "a task", "depends_on": before, "affected_files": ["src/a.rs"],
            "steps": [{"description": "a step"}],
        });
        let (status, task) = api.ask("POST", &of(&first, "tasks"), Some(asked)).await;
        assert_eq!(status, 200);
        tasks.push(task);
    }
    let (read, write) = (&tasks[0], &tasks[1]);
    assert_eq!(api.get(&of(&first, "next-task")).await, (200, read.clone()));
    let (status, whole) = api.get(&one(&first)).await;
    assert_eq!((status, &whole["plan"]), (200, &first));
    let listed = whole["tasks"].as_array().unwrap().iter();
    let listed: Vec<&Value> = listed.map(|details| &details["task"]).collect();
    assert_eq!(listed, [read, write]);
    let held = &whole["constraints"];
    assert_eq!(held.as_array().map(Vec::len), Some(1));
    assert_eq!(held[0]["description"], "rust only");

    let (status, path) = api.get(&of(&first, "critical-path")).await;
    assert_eq!((status, &path["length"]), (200, &json!(2)));
    let (status, graph) = api.get(&of(&first, "dependency-graph")).await;
    assert_eq!(status, 200);
    let edge = json!({"from": write["id"], "to": read["id"]});
    assert_eq!(graph["edges"], json!([edge]));
    let pair = [
        &graph["conflicts"][0]["task_a"],
        &graph["conflicts"][0]["task_b"],
    ];
    assert!(pair.contains(&&read["id"]) && pair.contains(&&write["id"]));
    assert_eq!(graph["feature_graphs"], json!([]));
    let node = graph["nodes"].as_array().unwrap().iter();
    let node = node.clone().find(|node| node["id"] == write["id"]).unwrap();
    let step = &node["steps"][0];
    let whole = json!({
        "id": write["id"], "title": "write", "description": "a task", "status": "pending", "priority": null,
        "tags": [], "affected_files": ["src/a.rs"], "assigned_to": null, "acceptance_criteria": [],
        "step_count": 1, "completed_step_count": 0, "note_count": 0, "decision_count": 0,
        "steps": [{"id": step["id"], "order": 0, "description": "a step", "status": step["status"]}],
        "session_count": 0, "active_session_count": 0, "child_session_count": 0, "discussed_files": [],
    });
    assert_eq!(node, &whole);
    let (status, waves) = api.get(&of(&first, "waves")).await;
    let order = waves["waves"].as_array().unwrap().iter();
    let order: Vec<&Value> = order.map(|wave| &wave["tasks"][0]["id"]).collect();
    assert_eq!((status, order), (200, vec![&read["id"], &write["id"]]));
    assert_eq!(waves["summary"]["total_tasks"], 2);

    // It goes with its tasks.
    let gone = api.ask("DELETE", &one(&first), None).await;
    assert_eq!(gone, (204, Value::Null));
    api.told("plan", "deleted", &first["id"], Value::Null, None);
    let none = error(StatusCode::NOT_FOUND, "Plan not found");
    assert_eq!(api.get(&one(&first)).await, none);
    let task = format!("/api/tasks/{}", read["id"].as_str().unwrap());
    assert_eq!(api.get(&task).await.0, 404);
    assert_eq!(
        api.ask("POST", all, Some(json!({"title": "t"}))).await.0,
        422
    );
    assert_eq!(api.get(&format!("{all}/none")).await.0, 400);
}

/// What someone means to do in a day, in order: each has their own.
#[tokio::test]
async fn the_day_of_someone() {
    let graph = Arc::new(MockGraphStore::new());
    let (plan, read, write) = (test_plan(), test_task(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &read).await.unwrap();
    graph.create_task(plan.id, &write).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let day = "/api/day-plan";
    let of_day = format!("{day}?date=2027-01-04");
    let empty = json!({"date": "2027-01-04", "tasks": []});
    assert_eq!(api.get(&of_day).await, (200, empty));

    let asked = json!({"date": "2027-01-04", "ids": [write.id, read.id]});
    assert_eq!(api.ask("PUT", day, Some(asked)).await, (204, Value::Null));
    let date = json!("2027-01-04");
    let says = json!({"date": date, "task_ids": [write.id, read.id]});
    api.told("day_plan", "updated", &date, says, None);
    let (_, first) = api.get(&of_day).await;
    let ids = |day: &Value| -> Vec<Value> {
        let tasks = day["tasks"].as_array().unwrap().iter();
        tasks.map(|task| task["id"].clone()).collect()
    };
    assert_eq!(ids(&first), [json!(write.id), json!(read.id)]);
    assert!(first["tasks"][0]["order"].as_u64() < first["tasks"][1]["order"].as_u64());

    // One more, one less: today when no day is told.
    let of_write = format!("{day}/tasks/{}?date=2027-01-04", write.id);
    assert_eq!(api.ask("DELETE", &of_write, None).await, (204, Value::Null));
    let to = json!({"entity_type": "task", "entity_id": write.id});
    api.said("day_plan", "unlinked", &date, |event| {
        event["related"] == to
    });
    assert_eq!(ids(&api.get(&of_day).await.1), [json!(read.id)]);
    assert_eq!(api.ask("POST", &of_write, None).await, (204, Value::Null));
    api.said("day_plan", "linked", &date, |event| event["related"] == to);
    assert_eq!(
        ids(&api.get(&of_day).await.1),
        [json!(read.id), json!(write.id)]
    );
    let to_today = api
        .ask("POST", &format!("{day}/tasks/{}", read.id), None)
        .await;
    assert_eq!(to_today, (204, Value::Null));
    let today = chrono::Utc::now().format("%Y-%m-%d");
    let (_, now) = api.get(&format!("{day}?date={today}")).await;
    assert_eq!(ids(&now), [json!(read.id)]);

    let unsaid = "missing 'date' query parameter (YYYY-MM-DD)";
    assert_eq!(api.get(day).await, error(StatusCode::BAD_REQUEST, unsaid));
    let unread = "invalid date 'monday', expected YYYY-MM-DD";
    let unread = error(StatusCode::BAD_REQUEST, unread);
    assert_eq!(api.get(&format!("{day}?date=monday")).await, unread);
    let asked = json!({"date": "2027-01-04", "ids": ["none"]});
    let refused = api.ask("PUT", day, Some(asked)).await;
    assert_eq!(
        refused,
        error(StatusCode::BAD_REQUEST, "invalid task id 'none'")
    );
}

#[tokio::test]
async fn the_personas() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/personas";
    let one = |persona: &Value| format!("{all}/{}", persona["id"].as_str().unwrap());
    let of = |persona: &Value, what: &str| format!("{}/{what}", one(persona));

    // For a project, or for all of them.
    let asked = json!({"project_id": project.id, "name": "storage", "description": "knows obrain", "timeout_secs": 60});
    let (status, mut first) = api.ask("POST", all, Some(asked)).await;
    let whole = json!({
        "id": first["id"], "project_id": project.id, "name": "storage", "description": "knows obrain",
        "status": "emerging", "complexity_default": null, "timeout_secs": 60, "max_cost_usd": null,
        "model_preference": null, "system_prompt_override": null, "energy": 0.5, "cohesion": 0.0,
        "activation_count": 0, "success_rate": 0.0, "avg_duration_secs": 0.0, "last_activated": null,
        "energy_boost_accumulated": 0.0, "energy_history": [], "origin": "manual",
        "created_at": first["created_at"], "updated_at": null,
    });
    assert_eq!((status, &first), (201, &whole));
    let says = json!({"name": "storage", "project_id": project.id, "origin": "Manual"});
    api.told("persona", "created", &first["id"], says, Some(project.id));
    let asked = json!({"name": "anyone", "origin": "imported"});
    let (status, global) = api.ask("POST", all, Some(asked)).await;
    assert_eq!((status, &global["origin"]), (201, &json!("imported")));

    let page = |personas: &[&Value], total: usize, limit: usize, offset: usize| {
        let more = offset + personas.len() < total;
        let page = json!({"items": personas, "total": total, "limit": limit, "offset": offset, "has_more": more});
        (200, page)
    };
    let of_project = format!("{all}?project_id={}", project.id);
    assert_eq!(api.get(&of_project).await, page(&[&first], 1, 50, 0));
    let archived = api
        .get(&format!("{of_project}&status=archived&limit=5"))
        .await;
    assert_eq!(archived, page(&[], 0, 5, 0));
    assert_eq!(api.get(&format!("{of_project}&status=whim")).await.0, 400);
    assert_eq!(api.get(&format!("{of_project}&limit=101")).await.0, 400);
    assert_eq!(api.get(all).await.0, 400);
    assert_eq!(
        api.get(&format!("{all}/global")).await,
        (200, json!([global]))
    );

    // What is told changes, within bounds; where it stands is told apart.
    let change =
        json!({"name": "store", "energy": 3.0, "cohesion": 0.25, "model_preference": "opus"});
    let (status, now) = api.ask("PUT", &one(&first), Some(change)).await;
    first["name"] = json!("store");
    first["energy"] = json!(1.0);
    first["cohesion"] = json!(0.25);
    first["model_preference"] = json!("opus");
    first["updated_at"] = now["updated_at"].clone();
    assert_eq!((status, &now), (200, &first));
    let says = json!({"name": "store", "energy": 1.0, "cohesion": 0.25});
    api.told("persona", "updated", &first["id"], says, Some(project.id));
    let (_, now) = api
        .ask("PUT", &one(&first), Some(json!({"status": "active"})))
        .await;
    let from_to = json!({"old_status": "Emerging", "new_status": "Active"});
    api.told(
        "persona",
        "status_changed",
        &first["id"],
        from_to,
        Some(project.id),
    );
    assert_eq!(api.get(&one(&first)).await, (200, now.clone()));
    first = now;

    // What it knows, what it uses, what it is made of.
    let task = test_task();
    graph.create_task(Uuid::new_v4(), &task).await.unwrap();
    let note = test_note(project.id, NoteType::Gotcha, "close the base");
    graph.create_note(&note).await.unwrap();
    let decision =
        json!({"description": "obrain", "rationale": "one engine", "chosen_option": "it"});
    let taken = format!("/api/tasks/{}/decisions", task.id);
    let (_, decision) = api.ask("POST", &taken, Some(decision)).await;
    let decision = decision["id"].as_str().unwrap().to_string();
    let skill = SkillNode::new(Some(project.id), "a skill");
    graph.create_skill(&skill).await.unwrap();
    let protocol = Protocol::new(Some(project.id), "a protocol", Uuid::new_v4());
    graph.upsert_protocol(&protocol).await.unwrap();
    let (skill, protocol) = (skill.id, protocol.id);
    let made = json!({"name": "a feature", "project_id": project.id});
    let (_, features) = api.ask("POST", "/api/feature-graphs", Some(made)).await;
    let features = features["id"].as_str().unwrap();
    let id = &first["id"];
    for (path, kind, to) in [
        (format!("notes/{}", note.id), "note", note.id.to_string()),
        (
            format!("decisions/{decision}"),
            "decision",
            decision.clone(),
        ),
        (format!("skills/{skill}"), "skill", skill.to_string()),
        (
            format!("protocols/{protocol}"),
            "protocol",
            protocol.to_string(),
        ),
        (
            format!("extends/{}", global["id"].as_str().unwrap()),
            "persona",
            global["id"].as_str().unwrap().into(),
        ),
    ] {
        let edge = of(&first, &path);
        let related = json!({"entity_type": kind, "entity_id": to});
        for (method, says) in [
            ("POST", "linked"),
            ("DELETE", "unlinked"),
            ("POST", "linked"),
        ] {
            let weight = (method == "POST").then(|| json!({"weight": 0.5}));
            assert_eq!(
                api.ask(method, &edge, weight).await,
                (204, Value::Null),
                "{method} {edge}"
            );
            api.said("persona", says, id, |event| event["related"] == related);
        }
    }
    for (what, name, to) in [
        ("files", "file_path", "src/obrain/a.rs"),
        ("functions", "function_name", "open"),
    ] {
        let known = of(&first, what);
        let related = json!({"entity_type": "resource", "entity_id": to});
        for (method, says) in [
            ("POST", "linked"),
            ("DELETE", "unlinked"),
            ("POST", "linked"),
        ] {
            let asked = json!({name: to});
            assert_eq!(
                api.ask(method, &known, Some(asked)).await,
                (204, Value::Null),
                "{method} {known}"
            );
            api.said("persona", says, id, |event| event["related"] == related);
        }
        let nameless = api.ask("POST", &known, Some(json!({name: " "}))).await;
        let why = format!("{name} cannot be empty");
        assert_eq!(nameless, error(StatusCode::BAD_REQUEST, &why));
    }
    let scoped = of(&first, &format!("feature-graphs/{features}"));
    let related = json!({"entity_type": "feature_graph", "entity_id": features});
    for (method, says) in [
        ("POST", "linked"),
        ("DELETE", "unlinked"),
        ("POST", "linked"),
    ] {
        assert_eq!(api.ask(method, &scoped, None).await, (204, Value::Null));
        api.said("persona", says, id, |event| event["related"] == related);
    }
    let itself = of(&first, &format!("extends/{}", id.as_str().unwrap()));
    let why = "A persona cannot extend itself";
    let refused = api.ask("POST", &itself, None).await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));

    let (status, whole) = api.get(&of(&first, "subgraph")).await;
    let weighs = |kind: &str, id: &str, weight: f64| json!([{"entity_type": kind, "entity_id": id, "weight": weight}]);
    assert_eq!((status, &whole["persona_name"]), (200, &json!("store")));
    assert_eq!(whole["files"], weighs("file", "src/obrain/a.rs", 1.0));
    assert_eq!(whole["functions"], weighs("function", "open", 1.0));
    assert_eq!(whole["notes"], weighs("note", &note.id.to_string(), 0.5));
    assert_eq!(whole["decisions"], weighs("decision", &decision, 0.5));
    assert_eq!(whole["skills"][0]["entity_id"], json!(skill));
    assert_eq!(whole["protocols"][0]["entity_id"], json!(protocol));
    assert_eq!(whole["parents"][0]["entity_id"], global["id"]);
    assert_eq!(whole["feature_graph_id"], json!(features));

    // Who knows a file: the one that does, or else the one that knows its neighbours.
    let who = |path: &str| {
        format!(
            "{all}/find-for-file?project_id={}&file_path={path}",
            project.id
        )
    };
    let (status, found) = api.get(&who("src/obrain/a.rs")).await;
    assert_eq!(
        (status, &found),
        (200, &json!([{"persona": first, "weight": 1.0}]))
    );
    assert_eq!(api.get(&who("src/obrain/c.rs")).await, (200, json!([])));
    let asked = json!({"file_path": "src/obrain/b.rs", "weight": 7.0});
    api.ask("POST", &of(&first, "files"), Some(asked)).await;
    let (_, found) = api.get(&who("src/obrain/c.rs")).await;
    assert_eq!(found[0]["persona"], first);
    assert!(found[0]["weight"].as_f64().unwrap() < 1.0);

    // What an agent is given of it. It is counted.
    let (status, given) = api.ask("POST", &of(&first, "activate"), None).await;
    let context = given["rendered_context"].as_str().unwrap().to_string();
    assert_eq!(
        (status, &given["notes_count"], &given["decisions_count"]),
        (200, &json!(1), &json!(1))
    );
    for said in [
        "# Persona: store\nknows obrain\n",
        "## Known Files\n",
        "- src/obrain/a.rs\n",
        "## Known Functions\n- open\n",
        "| w=0.5] close the base\n",
        "- [decision | w=0.5] obrain — rationale: one engine — chosen: it\n",
    ] {
        assert!(context.contains(said), "{said:?} in {context}");
    }
    let (_, now) = api.get(&one(&first)).await;
    assert!(now["activation_count"] == 1 && now["last_activated"].is_string());

    // It goes to another project with what it knows, but not what is of this one.
    let (status, package) = api
        .get(&of(&first, "export?source_project_name=here"))
        .await;
    assert_eq!((status, &package["schema_version"]), (200, &json!(1)));
    assert_eq!(package["persona"]["name"], "store");
    assert_eq!(package["source"]["project_name"], "here");
    let content = (
        &package["notes"][0]["content"],
        &package["decisions"][0]["description"],
    );
    assert_eq!(content, (&json!("close the base"), &json!("obrain")));
    let import = format!("{all}/import");
    let elsewhere = test_project_named("elsewhere");
    graph.create_project(&elsewhere).await.unwrap();
    let asked = json!({"project_id": elsewhere.id, "package": package});
    let (status, brought) = api.ask("POST", &import, Some(asked.clone())).await;
    let told = json!({
        "persona_id": brought["persona_id"], "persona_name": "store", "notes_imported": 1, "decisions_imported": 1,
        "skills_linked": 0,
    });
    assert_eq!((status, &brought), (201, &told));
    let says = json!({"name": "store", "project_id": elsewhere.id, "origin": "Imported"});
    let there = Some(elsewhere.id);
    let told = api.since();
    has_told(
        &told,
        "persona",
        "created",
        &brought["persona_id"],
        &says,
        there,
    );
    let copy = format!("{all}/{}", brought["persona_id"].as_str().unwrap());
    let (_, copied) = api.get(&copy).await;
    let said = (
        &copied["origin"],
        &copied["activation_count"],
        &copied["project_id"],
    );
    assert_eq!(said, (&json!("imported"), &json!(0), &json!(elsewhere.id)));
    let (_, whole) = api.get(&format!("{copy}/subgraph")).await;
    let weights = [
        &whole["notes"][0]["weight"],
        &whole["decisions"][0]["weight"],
    ];
    assert_eq!((weights, &whole["files"]), ([&json!(0.5); 2], &json!([])));
    // What it knows is told and found there, as if it had been written there.
    for (kind, id, says, found) in [
        (
            "note",
            &whole["notes"][0]["entity_id"],
            json!({"note_type": "gotcha"}),
            "notes/search?q=close",
        ),
        (
            "decision",
            &whole["decisions"][0]["entity_id"],
            json!({"description": "obrain"}),
            "decisions/search?q=obrain",
        ),
    ] {
        has_told(&told, kind, "created", id, &says, there);
        let (_, hits) = api
            .get(&format!("/api/{found}&project_slug={}", elsewhere.slug))
            .await;
        assert!(hits.to_string().contains(id.as_str().unwrap()), "{hits}");
    }
    let (status, again) = api.ask("POST", &import, Some(asked.clone())).await;
    assert_eq!(
        (status, &again["persona_id"]),
        (200, &brought["persona_id"])
    );
    let mut replaces = asked;
    replaces["conflict_strategy"] = json!("replace");
    let (status, new) = api.ask("POST", &import, Some(replaces.clone())).await;
    assert!(status == 201 && new["persona_id"] != brought["persona_id"]);
    let old = &brought["persona_id"];
    api.told("persona", "deleted", old, Value::Null, None);
    let nobody = Uuid::new_v4();
    replaces["project_id"] = json!(nobody);
    let refused = api.ask("POST", &import, Some(replaces)).await;
    let no_project = format!("Project {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &no_project));
    assert_eq!(api.get(&copy).await.0, 404);

    // Made from the code of a project, or found there.
    let files = ["src/api/a.rs", "src/api/b.rs", "tests/a.rs"].map(String::from);
    graph
        .project_files
        .write()
        .await
        .insert(project.id, files.to_vec());
    let build = format!("{all}/auto-build");
    let asked = json!({"project_id": project.id, "name": "api", "file_pattern": "src/api/**", "entry_function": "main"});
    let (status, built) = api.ask("POST", &build, Some(asked)).await;
    assert_eq!((status, &built["origin"]), (201, &json!("auto_build")));
    let says = json!({"name": "api", "project_id": project.id, "origin": "AutoBuild"});
    api.told("persona", "created", &built["id"], says, Some(project.id));
    assert_eq!(
        built["description"],
        "Auto-built persona from pattern 'src/api/**' + entry 'main'"
    );
    let (_, whole) = api.get(&of(&built, "subgraph")).await;
    assert_eq!(whole["files"].as_array().map(Vec::len), Some(2));
    assert_eq!(whole["functions"], weighs("function", "main", 1.0));
    let nothing = json!({"project_id": project.id, "name": "api"});
    let why = "at least one of file_pattern or entry_function is required";
    let refused = api.ask("POST", &build, Some(nothing)).await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    let here = format!("project_id={}", project.id);
    let kept = json!({"decayed": 0, "pruned": 0, "cohesion_updated": 0, "project_id": project.id});
    assert_eq!(
        api.ask("POST", &format!("{all}/maintain?{here}"), None)
            .await,
        (200, kept)
    );
    let none = json!({"proposals": [], "count": 0, "project_id": project.id});
    assert_eq!(
        api.ask("POST", &format!("{all}/detect?{here}"), None).await,
        (200, none)
    );
    let health = format!("{all}/learning-health");
    let (status, by_id) = api.get(&format!("{health}?{here}")).await;
    assert_eq!((status, &by_id["persona_count"]), (200, &json!(0)));
    let by_slug = api
        .get(&format!("{health}?project_slug={}", project.slug))
        .await;
    assert_eq!(by_slug, (200, by_id));
    let why = "Either project_id or project_slug is required";
    assert_eq!(api.get(&health).await, error(StatusCode::BAD_REQUEST, why));
    let lost = error(StatusCode::NOT_FOUND, "Project not found: nowhere");
    assert_eq!(
        api.get(&format!("{health}?project_slug=nowhere")).await,
        lost
    );

    // What cannot be, and what is not there.
    for (asked, why) in [
        (json!({"name": " "}), "name cannot be empty".to_string()),
        (
            json!({"name": "n".repeat(201)}),
            "name too long (201 > 200 chars)".into(),
        ),
        (
            json!({"name": "n", "description": "d".repeat(10_001)}),
            "description too long (10001 > 10000 chars)".into(),
        ),
        (
            json!({"name": "n", "system_prompt_override": "s".repeat(50_001)}),
            "system_prompt_override too long (50001 > 50000 chars)".into(),
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, &why);
        assert_eq!(api.ask("POST", all, Some(asked.clone())).await, refused);
        assert_eq!(api.ask("PUT", &one(&first), Some(asked)).await, refused);
    }
    assert_eq!(
        api.ask("DELETE", &one(&first), None).await,
        (204, Value::Null)
    );
    api.told("persona", "deleted", &first["id"], Value::Null, None);
    let lost = format!("Persona {} not found", first["id"].as_str().unwrap());
    let lost = error(StatusCode::NOT_FOUND, &lost);
    assert_eq!(api.get(&one(&first)).await, lost);
    assert_eq!(api.ask("DELETE", &one(&first), None).await, lost);
    assert_eq!(api.ask("PUT", &one(&first), Some(json!({}))).await, lost);
    assert_eq!(api.get(&of(&first, "export")).await, lost);
    assert_eq!(api.get(&of(&first, "subgraph")).await, lost);
    assert_eq!(api.ask("POST", &of(&first, "activate"), None).await, lost);
}

/// What a person has just written: what was asked, and the usual value of the rest.
fn a_new_note(note: &Value, asked: &Value) -> Value {
    let at = &note["created_at"];
    let mut whole = json!({
        "id": note["id"], "project_id": null, "status": "active", "importance": "medium", "scope": {"type": "project"},
        "tags": [], "anchors": [], "created_at": at, "created_by": "api", "author_kind": "human", "confidence": null,
        "human_confirmed_at": at, "human_confirmed_by": "api", "last_confirmed_at": at, "last_confirmed_by": "api",
        "staleness_score": 0.0, "energy": 1.0, "last_activated": at, "reactivation_count": 0, "last_reactivated": null,
        "freshness_pinged_at": null, "activation_count": 0, "scar_intensity": 0.0, "memory_horizon": "ephemeral",
        "supersedes": null, "superseded_by": null, "changes": note["changes"], "assertion_rule": null,
        "last_assertion_result": null, "revision_reason": null, "valid_from": null, "valid_until": null,
        "revision": null, "sharing_consent": "not_set",
    });
    for (said, value) in asked.as_object().unwrap() {
        whole[said] = value.clone();
    }
    whole
}

/// The contents of notes that come in no order.
fn contents(notes: &Value) -> Vec<&str> {
    let notes = notes.as_array().unwrap().iter();
    let mut contents: Vec<&str> = notes.map(|n| n["content"].as_str().unwrap()).collect();
    contents.sort_unstable();
    contents
}

#[tokio::test]
async fn the_notes() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let one = |note: &Value| format!("/api/notes/{}", note["id"].as_str().unwrap());
    let of = |note: &Value, what: &str| format!("{}/{what}", one(note));

    // What is not said has its usual value: a note of every project, which the person who writes it vouches for.
    let asked = json!({"note_type": "tip", "content": "read the plans first"});
    let (status, tip) = api.ask("POST", "/api/notes", Some(asked.clone())).await;
    assert_eq!((status, &tip), (201, &a_new_note(&tip, &asked)));
    let says = json!({"note_type": "tip"});
    api.told("note", "created", &tip["id"], says, None);
    assert!(api.drawn().is_empty());

    // With all that can be said. The graph of its project shows it.
    let mut asked = json!({
        "project_id": project.id, "note_type": "gotcha", "content": "the cache keeps src/lib.rs", "importance": "high",
        "scope": {"type": "file", "path": "src/lib.rs"}, "tags": ["cache", "sync"], "sharing_consent": "explicit_allow",
        "assertion_rule": {"check_type": "exists", "target": "src/lib.rs"},
    });
    let (status, gotcha) = api.ask("POST", "/api/notes", Some(asked.clone())).await;
    asked["memory_horizon"] = json!("operational");
    asked["assertion_rule"] = gotcha["assertion_rule"].clone();
    assert_eq!((status, &gotcha), (201, &a_new_note(&gotcha, &asked)));
    assert_eq!(gotcha["assertion_rule"]["target"], "src/lib.rs");
    let says = json!({"note_type": "gotcha"});
    api.told("note", "created", &gotcha["id"], says, Some(project.id));
    let shown = json!(["node_created", null, gotcha["id"], null, project.id]);
    assert_eq!(json!(api.drawn()), json!([shown]));
    assert_eq!(api.get(&one(&gotcha)).await, (200, gotcha.clone()));

    // An RFC that says nothing yet has the headings of one.
    let asked = json!({"note_type": "rfc", "content": " ", "project_id": project.id});
    let (status, rfc) = api.ask("POST", "/api/notes", Some(asked)).await;
    let headings = rfc["content"].as_str().unwrap();
    assert!(status == 201 && headings.starts_with("## Problem"));
    assert_eq!(
        api.ask("DELETE", &one(&rfc), None).await,
        (204, Value::Null)
    );
    let _ = api.drawn();

    // All of them, or those that a filter keeps.
    let page = |notes: &[&Value], total: usize| json!({"items": notes, "total": total, "limit": 50, "offset": 0, "has_more": false});
    let (status, all) = api.get("/api/notes").await;
    assert_eq!((status, &all["total"]), (200, &json!(2)));
    let both = ["read the plans first", "the cache keeps src/lib.rs"];
    assert_eq!(contents(&all["items"]), both);
    for only_gotcha in [
        "note_type=gotcha".to_string(),
        "importance=high".into(),
        "tags=cache,sync".into(),
        "search=cache".into(),
        format!("project_id={}&status=active,stale", project.id),
    ] {
        let found = api.get(&format!("/api/notes?{only_gotcha}")).await;
        assert_eq!(found, (200, page(&[&gotcha], 1)), "{only_gotcha}");
    }
    let of_project = format!("/api/projects/{}/notes", project.id);
    assert_eq!(api.get(&of_project).await, (200, page(&[&gotcha], 1)));
    let everywhere = api.get("/api/notes?global_only=true").await;
    assert_eq!(everywhere, (200, page(&[&tip], 1)));
    for none in [
        "status=archived",
        "min_staleness=0.5",
        "workspace_slug=nowhere",
        "tags=nowhere",
    ] {
        let found = api.get(&format!("/api/notes?{none}")).await;
        assert_eq!(found, (200, page(&[], 0)), "{none}");
    }
    let (_, cut) = api.get("/api/notes?limit=1&offset=1").await;
    let cut = json!([
        cut["items"].as_array().unwrap().len(),
        cut["total"],
        cut["has_more"]
    ]);
    assert_eq!(cut, json!([1, 2, false]));
    let too_many = error(StatusCode::BAD_REQUEST, "limit cannot exceed 100");
    assert_eq!(api.get("/api/notes?limit=101").await, too_many);
    assert_eq!(api.get(&format!("{of_project}?limit=101")).await, too_many);

    // Found by what they say, with the level that each is of.
    let hit = |note: &Value, scope: &str| json!([{"note": note, "score": 0.5, "highlights": null, "scope": scope}]);
    for (asked, found) in [
        ("search?q=plans", hit(&tip, "transverse")),
        ("search-semantic?query=plans", hit(&tip, "transverse")),
        (
            "search?q=cache&note_type=gotcha&status=active&importance=high&limit=3",
            hit(&gotcha, "project"),
        ),
        ("search?q=cache&note_type=tip", json!([])),
        ("search?q=nowhere", json!([])),
    ] {
        let found = (200, found);
        assert_eq!(
            api.get(&format!("/api/notes/{asked}")).await,
            found,
            "{asked}"
        );
    }
    let here = format!("/api/notes/search?q=cache&project_slug={}", project.slug);
    assert_eq!(api.get(&here).await, (200, hit(&gotcha, "project")));
    assert_eq!(
        api.get("/api/notes/search?q=cache&project_slug=nowhere")
            .await,
        (200, json!([]))
    );
    let lost = error(StatusCode::NOT_FOUND, "Project not found: nowhere");
    assert_eq!(
        api.get("/api/notes/search-semantic?query=cache&project_slug=nowhere")
            .await,
        lost
    );

    // What is told changes, the rest stays.
    let change = json!({"content": "the cache forgets", "importance": "critical", "status": "needs_review", "tags": ["cache"]});
    let mut gotcha = gotcha;
    for (said, value) in change.as_object().unwrap() {
        gotcha[said] = value.clone();
    }
    let changed = api.ask("PATCH", &one(&gotcha), Some(change)).await;
    assert_eq!(changed, (200, gotcha.clone()));
    api.told(
        "note",
        "updated",
        &gotcha["id"],
        Value::Null,
        Some(project.id),
    );
    assert_eq!(api.get(&one(&gotcha)).await, (200, gotcha.clone()));
    let found = api.get("/api/notes/search?q=forgets").await;
    assert_eq!(found, (200, hit(&gotcha, "project")));

    // Those that ask to be read again.
    let again = "/api/notes/needs-review";
    assert_eq!(api.get(again).await, (200, json!([gotcha])));
    let here = format!("{again}?project_id={}", project.id);
    assert_eq!(api.get(&here).await, (200, json!([gotcha])));
    assert_eq!(
        api.get(&format!("{again}?workspace_slug=nowhere")).await,
        (200, json!([]))
    );

    // Someone says that it still holds.
    let (status, confirmed) = api.ask("POST", &of(&gotcha, "confirm"), None).await;
    assert_eq!(
        (status, &confirmed["last_confirmed_by"]),
        (200, &json!("api"))
    );
    assert!(confirmed["last_confirmed_at"].as_str() > gotcha["last_confirmed_at"].as_str());
    let says = json!({"confirmed_by": "api"});
    api.told("note", "updated", &gotcha["id"], says, Some(project.id));
    let stronger = json!(["reinforcement", null, gotcha["id"], null, project.id]);
    assert_eq!(json!(api.drawn()), json!([stronger]));

    // Another takes its place, in the same project, by the same signature as any other, and says which it replaces.
    let mut asked = json!({"note_type": "gotcha", "content": "the cache is gone"});
    let instead = api
        .ask("POST", &of(&gotcha, "supersede"), Some(asked.clone()))
        .await;
    let (status, better) = instead;
    asked["project_id"] = json!(project.id);
    asked["supersedes"] = gotcha["id"].clone();
    asked["memory_horizon"] = json!("operational");
    assert_eq!((status, &better), (201, &a_new_note(&better, &asked)));
    let says = json!({"status": "archived", "superseded_by": better["id"]});
    api.told("note", "updated", &gotcha["id"], says, Some(project.id));
    let shown = json!(["node_created", null, better["id"], null, project.id]);
    assert_eq!(json!(api.drawn()), json!([shown]));
    let (_, replaced) = api.get(&one(&gotcha)).await;
    assert_eq!(replaced["superseded_by"], better["id"]);
    assert_eq!(api.get(&one(&better)).await.1["supersedes"], gotcha["id"]);

    // Or it does not hold any more.
    let why = json!({"reason": "the cache was a dream"});
    let (status, gone) = api.ask("POST", &of(&better, "invalidate"), Some(why)).await;
    assert_eq!((status, &gone["status"]), (200, &json!("obsolete")));
    let says = json!({"status": "obsolete", "reason": "the cache was a dream"});
    api.told("note", "updated", &better["id"], says, Some(project.id));

    // Its upkeep: nothing here is old enough.
    let kept = json!({"notes_updated": 0});
    assert_eq!(
        api.ask("POST", "/api/notes/update-staleness", None).await,
        (200, kept)
    );
    for (asked, half_life) in [(json!({}), 90.0), (json!({"half_life": 30.0}), 30.0)] {
        let kept = json!({"notes_updated": 0, "half_life_days": half_life});
        assert_eq!(
            api.ask("POST", "/api/notes/update-energy", Some(asked))
                .await,
            (200, kept)
        );
    }

    // What goes, and what is not there.
    assert_eq!(
        api.ask("DELETE", &one(&better), None).await,
        (204, Value::Null)
    );
    api.told(
        "note",
        "deleted",
        &better["id"],
        Value::Null,
        Some(project.id),
    );
    let gone = json!(["node_deleted", null, better["id"], null, project.id]);
    assert_eq!(json!(api.drawn()), json!([gone]));
    assert_eq!(api.get("/api/notes/search?q=gone").await, (200, json!([])));
    let lost = format!("Note {} not found", better["id"].as_str().unwrap());
    let lost = error(StatusCode::NOT_FOUND, &lost);
    assert_eq!(api.get(&one(&better)).await, lost);
    for (method, what, body) in [
        ("PATCH", one(&better), Some(json!({}))),
        ("DELETE", one(&better), None),
        ("POST", of(&better, "confirm"), None),
        (
            "POST",
            of(&better, "invalidate"),
            Some(json!({"reason": "r"})),
        ),
    ] {
        assert_eq!(api.ask(method, &what, body).await, lost, "{method} {what}");
    }
    assert_eq!(
        api.ask("POST", "/api/notes", Some(json!({"content": "c"})))
            .await
            .0,
        422
    );
    assert_eq!(api.get("/api/notes/none").await.0, 400);

    // Nothing is written of a project that is not there, in place of what is not, nor of what has to stay secret.
    let nobody = Uuid::new_v4();
    let tip = |content: &str, project: Value| json!({"note_type": "tip", "content": content, "project_id": project});
    let no_project = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nobody} not found"),
    );
    let secret = "it is at postgres://someone:hidden@db.example/app";
    let why = "Content contains secrets (H4-conn-string). Remove them before saving.";
    let told_why = error(StatusCode::BAD_REQUEST, why);
    let (all, old) = ("/api/notes".to_string(), of(&gotcha, "supersede"));
    for (method, what, body, refused) in [
        ("POST", &all, tip("t", json!(nobody)), &no_project),
        ("POST", &old, tip("t", json!(nobody)), &no_project),
        (
            "POST",
            &of(&better, "supersede"),
            tip("t", Value::Null),
            &lost,
        ),
        ("POST", &all, tip(secret, Value::Null), &told_why),
        ("POST", &old, tip(secret, Value::Null), &told_why),
        (
            "PATCH",
            &one(&gotcha),
            json!({ "content": secret }),
            &told_why,
        ),
    ] {
        let answered = api.ask(method, what, Some(body.clone())).await;
        assert_eq!(answered, *refused, "{method} {what} {body}");
    }
    assert_eq!(api.get("/api/notes").await.1["total"], json!(2));
}

#[tokio::test]
async fn what_a_note_is_about() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let (guide, elsewhere) = (
        test_note(project.id, NoteType::Guideline, "one lock at a time"),
        test_note(Uuid::new_v4(), NoteType::Tip, "of another project"),
    );
    for note in [&guide, &elsewhere] {
        graph.create_note(note).await.unwrap();
    }
    graph
        .link_note_to_entity(elsewhere.id, &EntityType::File, "src/lock.rs", None, None)
        .await
        .unwrap();
    let mut api = Api::new(graph.clone()).await;
    let links = format!("/api/notes/{}/links", guide.id);

    // A file is named from the root of the project, however it is given.
    let file =
        json!({"entity_type": "file", "entity_id": format!("{}/src/lock.rs", project.root_path)});
    assert_eq!(
        api.ask("POST", &links, Some(file)).await,
        (200, Value::Null)
    );
    let (id, says) = (
        json!(guide.id),
        json!({"entity_type": "file", "entity_id": "src/lock.rs"}),
    );
    api.told("note", "linked", &id, says.clone(), Some(project.id));
    let drawn = json!([
        "edge_created",
        "LINKED_TO",
        guide.id,
        "src/lock.rs",
        project.id
    ]);
    assert_eq!(json!(api.drawn()), json!([drawn]));
    let (_, whole) = api.get(&format!("/api/notes/{}", guide.id)).await;
    let anchors = whole["anchors"].as_array().unwrap().iter();
    let anchors: Vec<Value> = anchors
        .map(|a| json!([a["entity_type"], a["entity_id"], a["is_valid"]]))
        .collect();
    assert_eq!(json!(anchors), json!([["file", "src/lock.rs", true]]));

    // What is known of the file: what is said of it, and what comes to it, of its project alone.
    let guide_said = serde_json::to_value(&guide).unwrap();
    let (status, notes) = api.get("/api/entities/file/src%2Flock.rs/notes").await;
    assert_eq!(
        (status, contents(&notes)),
        (200, vec!["of another project", "one lock at a time"])
    );
    let about = "entity_type=file&entity_id=src/lock.rs";
    let (status, context) = api.get(&format!("/api/notes/context?{about}")).await;
    assert_eq!(status, 200);
    assert_eq!(
        contents(&context["direct_notes"]),
        ["of another project", "one lock at a time"]
    );
    let near = |note: &Value| json!({"note": note, "relevance_score": 0.5, "source_entity": "src/lock.rs", "propagation_path": [], "distance": 0, "scar_intensity": 0.0});
    let narrowed = format!("{about}&source_project_id={}", project.id);
    let own = json!([near(&guide_said)]);
    assert_eq!(
        api.get(&format!("/api/notes/propagated?{narrowed}")).await,
        (200, own.clone())
    );
    let far = format!("{narrowed}&max_depth=2&min_score=0.9&relation_types=IMPORTS,%20CALLS,&force_cross_project=true");
    assert_eq!(
        api.get(&format!("/api/notes/propagated?{far}")).await,
        (200, json!([]))
    );
    let known = json!({"notes": own, "decisions": [], "total_relations_traversed": 0, "relation_stats": [], "total_count": 1});
    assert_eq!(
        api.get(&format!("/api/notes/propagated-knowledge?{narrowed}"))
            .await,
        (200, known)
    );
    let (status, known) = api
        .get(&format!("/api/notes/context-knowledge?{about}"))
        .await;
    assert_eq!((status, &known["decisions"]), (200, &json!([])));
    assert_eq!(
        contents(&known["direct_notes"]),
        ["of another project", "one lock at a time"]
    );

    // No longer about it: what remains is what others say.
    let link = format!("{links}/file/src%2Flock.rs");
    assert_eq!(api.ask("DELETE", &link, None).await, (204, Value::Null));
    api.told("note", "unlinked", &id, says, Some(project.id));
    let erased = json!([
        "edge_removed",
        "LINKED_TO",
        guide.id,
        "src/lock.rs",
        project.id
    ]);
    assert_eq!(json!(api.drawn()), json!([erased]));
    let (_, notes) = api.get("/api/entities/file/src%2Flock.rs/notes").await;
    assert_eq!(contents(&notes), ["of another project"]);

    // One that is written with what it is about says so at once.
    let about_it = json!([{"entity_type": "file", "entity_id": "src/lock.rs"}]);
    let asked = json!({"note_type": "tip", "content": "try_lock never waits", "anchors": about_it});
    let (_, tip) = api.ask("POST", "/api/notes", Some(asked)).await;
    let anchor = &tip["anchors"][0];
    let anchor = json!([{"entity_type": anchor["entity_type"], "entity_id": anchor["entity_id"]}]);
    assert_eq!(anchor, about_it);
    let (_, notes) = api.get("/api/entities/file/src%2Flock.rs/notes").await;
    assert_eq!(
        contents(&notes),
        ["of another project", "try_lock never waits"]
    );

    // What cannot be.
    let unread = error(StatusCode::BAD_REQUEST, "Invalid entity type: moon");
    for asked in [
        "context",
        "propagated",
        "context-knowledge",
        "propagated-knowledge",
    ] {
        let asked = format!("/api/notes/{asked}?entity_type=moon&entity_id=x");
        assert_eq!(api.get(&asked).await, unread, "{asked}");
    }
    assert_eq!(api.get("/api/entities/moon/x/notes").await, unread);
    assert_eq!(
        api.ask("DELETE", &format!("{links}/moon/x"), None).await,
        unread
    );
    assert_eq!(api.get("/api/notes/context?entity_type=file").await.0, 400);
    let moon = json!({"entity_type": "moon", "entity_id": "x"});
    assert_eq!(api.ask("POST", &links, Some(moon)).await.0, 422);
    let nobody = Uuid::new_v4();
    let file = json!({"entity_type": "file", "entity_id": "src/lock.rs"});
    let of_nobody = format!("/api/notes/{nobody}/links");
    let lost = error(StatusCode::NOT_FOUND, &format!("Note {nobody} not found"));
    assert_eq!(api.ask("POST", &of_nobody, Some(file)).await, lost);
    let of_another = format!(
        "source_project_id {nobody} does not match the project {} that owns the entity",
        project.id
    );
    let of_another = error(StatusCode::BAD_REQUEST, &of_another);
    let its = format!(
        "entity_type=project&entity_id={}&source_project_id={nobody}",
        project.id
    );
    for asked in ["propagated", "propagated-knowledge"] {
        let asked = format!("/api/notes/{asked}?{its}");
        assert_eq!(api.get(&asked).await, of_another, "{asked}");
    }
}

#[tokio::test]
async fn a_note_goes_to_a_project_or_to_all_of_them() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let asked = json!({"note_type": "tip", "content": "write it down"});
    let (_, note) = api.ask("POST", "/api/notes", Some(asked)).await;
    let scope = format!("/api/notes/{}/scope", note["id"].as_str().unwrap());
    let here = format!("/api/notes/search?q=down&project_slug={}", project.slug);

    // Those who follow the project that it leaves hear of it, as those who follow the one that it goes to.
    for (of, seen) in [
        (json!(project.id), "node_created"),
        (Value::Null, "node_deleted"),
    ] {
        let moved = api
            .ask("POST", &scope, Some(json!({"project_id": of})))
            .await;
        assert_eq!(
            moved,
            (200, json!({"note_id": note["id"], "project_id": of}))
        );
        let (_, now) = api
            .get(&format!("/api/notes/{}", note["id"].as_str().unwrap()))
            .await;
        assert_eq!(now["project_id"], of);
        let (_, listed) = api
            .get(&format!("/api/projects/{}/notes", project.id))
            .await;
        let there = usize::from(!of.is_null());
        assert_eq!(listed["total"], json!(there));
        let (_, found) = api.get(&here).await;
        assert_eq!(found.as_array().unwrap().len(), there, "searched there");
        api.told(
            "note",
            "updated",
            &note["id"],
            json!({"project_id": of}),
            None,
        );
        let shown = json!([seen, null, note["id"], null, project.id]);
        assert_eq!(json!(api.drawn()), json!([shown]));
    }

    let nobody = Uuid::new_v4();
    let to_nobody = Some(json!({ "project_id": nobody }));
    let lost = format!("Project {nobody} not found");
    let lost = error(StatusCode::NOT_FOUND, &lost);
    assert_eq!(api.ask("POST", &scope, to_nobody).await, lost);
    let lost = error(StatusCode::NOT_FOUND, &format!("Note {nobody} not found"));
    let of_nobody = format!("/api/notes/{nobody}/scope");
    let refused = api.ask("POST", &of_nobody, Some(json!({}))).await;
    assert_eq!(refused, lost);
}

#[tokio::test]
async fn what_every_conversation_starts_from() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let its = format!("/api/knowledge/pinned-notes?project={}", project.slug);
    let scope = format!("project:{}", project.slug);
    let mut ids = vec![];
    for (content, project) in [
        ("ask before you erase", json!(project.id)),
        ("say what you saw", Value::Null),
    ] {
        let asked = json!({"note_type": "guideline", "content": content, "project_id": project});
        ids.push(api.ask("POST", "/api/notes", Some(asked)).await.1["id"].clone());
    }

    // Nothing, then what a person says, in order and once each.
    let none = json!({"scope": "global", "note_ids": []});
    assert_eq!(api.get("/api/knowledge/pinned-notes").await, (200, none));
    assert_eq!(
        api.get(&its).await,
        (200, json!({"scope": scope, "note_ids": []}))
    );
    let twice = json!({"note_ids": [ids[1], ids[0], ids[1]]});
    let pinned = (200, json!({"scope": scope, "note_ids": [ids[1], ids[0]]}));
    assert_eq!(api.ask("PUT", &its, Some(twice)).await, pinned);
    assert_eq!(api.get(&its).await, pinned);

    // Of the project or of all of them, no more than a prompt can hold.
    let elsewhere = test_note(Uuid::new_v4(), NoteType::Tip, "of another project");
    graph.create_note(&elsewhere).await.unwrap();
    let nobody = Uuid::new_v4();
    let crowd: Vec<Uuid> = (0..11).map(|_| Uuid::new_v4()).collect();
    for (asked, why) in [
        (
            json!([elsewhere.id]),
            format!(
                "pinned_note_out_of_scope: {} belongs to another project",
                elsewhere.id
            ),
        ),
        (json!([nobody]), format!("pinned_note_unknown: {nobody}")),
        (
            json!(crowd),
            "pinned_notes_too_many: at most 10 notes".into(),
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, &why);
        assert_eq!(
            api.ask("PUT", &its, Some(json!({"note_ids": asked}))).await,
            refused
        );
    }
    let lost = error(StatusCode::NOT_FOUND, "Project nowhere not found");
    let nowhere = "/api/knowledge/pinned-notes?project=nowhere";
    assert_eq!(
        api.ask("PUT", nowhere, Some(json!({"note_ids": []}))).await,
        lost
    );
    let everyones = api
        .ask(
            "PUT",
            "/api/knowledge/pinned-notes",
            Some(json!({"note_ids": []})),
        )
        .await;
    assert_eq!(everyones.0, 403);
    assert_eq!(api.get(&its).await, pinned);
    assert_eq!(
        api.ask("PUT", &its, Some(json!({"note_ids": []}))).await.0,
        200
    );
    assert_eq!(api.get(&its).await.1["note_ids"], json!([]));

    // What is asked of a person who has said nothing: the notes about the self, and what the prompt will carry of them.
    let core = "/api/knowledge/self-core";
    let (status, before) = api.get(core).await;
    let empty = json!([4, 300, 10, [], [], 0, "global"]);
    let said = |core: &Value| {
        let what = [
            "level",
            "note_char_cap",
            "max_notes",
            "pinned",
            "candidates",
            "slots_used",
            "scope",
        ];
        json!(what.map(|w| core[w].clone()))
    };
    assert_eq!((status, said(&before)), (200, empty));
    let asked = json!({"note_type": "guideline", "content": "I doubt", "importance": "critical", "tags": ["self"]});
    let (_, doubt) = api.ask("POST", "/api/notes", Some(asked)).await;
    let (_, after) = api.get(core).await;
    let candidate = &after["candidates"][0];
    let of_it = json!({
        "id": doubt["id"], "note_type": "guideline", "importance": "critical", "chars": 7, "entry": candidate["entry"],
        "lands": true,
    });
    assert_eq!(
        (&after["candidates"], &after["slots_used"]),
        (&json!([of_it]), &json!(1))
    );
    assert!(candidate["entry"].as_str().unwrap().contains("I doubt"));

    // A long note is cut, and the first that does not fit ends it.
    let long = json!({
        "note_type": "guideline", "content": "x".repeat(400), "importance": "critical", "tags": ["self"],
    });
    for _ in 0..4 {
        api.ask("POST", "/api/notes", Some(long.clone())).await;
    }
    let (_, crowded) = api.get(core).await;
    let candidates = crowded["candidates"].as_array().unwrap().iter();
    let lands: Vec<bool> = candidates.map(|c| c["lands"].as_bool().unwrap()).collect();
    let landed = lands.iter().filter(|l| **l).count();
    assert_eq!(
        (lands.len(), json!(landed)),
        (5, crowded["slots_used"].clone())
    );
    let budget = crowded["budget_chars"].as_u64().unwrap();
    let longest = crowded["candidates"].as_array().unwrap().iter();
    let longest = longest.map(|c| c["entry"].as_str().unwrap().len() as u64);
    let longest = longest.max().unwrap();
    assert!(longest < 340 && budget / longest >= 4 && landed >= 4);

    // What a person declares takes the place of what was proposed.
    let declared: Uuid = ids[1].as_str().unwrap().parse().unwrap();
    project_orchestrator::chat::stages::knowledge_injection::store_pinned_notes(
        graph.as_ref(),
        None,
        &[declared],
    )
    .await
    .unwrap();
    let (_, declared) = api.get(core).await;
    let first = &declared["pinned"][0];
    assert_eq!((&first["id"], &first["lands"]), (&ids[1], &json!(true)));
    assert_eq!(
        (&declared["candidates"], &declared["slots_used"]),
        (&json!([]), &json!(1))
    );
    let lost = error(StatusCode::NOT_FOUND, "Project nowhere not found");
    assert_eq!(api.get(&format!("{core}?project=nowhere")).await, lost);
    assert_eq!(
        api.get(&format!("{core}?project={}", project.slug)).await.0,
        200
    );
}

/// What a job says once it is over.
async fn over(api: &Api, job: &str) -> Value {
    for _ in 0..100 {
        let (status, said) = api.get(&format!("{job}/status")).await;
        assert_eq!(status, 200);
        if said["status"] != "running" {
            return said;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{job} does not end");
}

#[tokio::test]
async fn what_is_computed_behind_the_answer() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    for content in ["plan the lock", "lock the plan", "cache it"] {
        let note = test_note(project.id, NoteType::Tip, content);
        graph.create_note(&note).await.unwrap();
    }
    let api = Api::thinking(graph.clone()).await;

    let (embeddings, synapses) = (
        "/api/admin/backfill-embeddings",
        "/api/admin/backfill-synapses",
    );
    for (job, name) in [(embeddings, "backfill"), (synapses, "synapse backfill")] {
        let idle = (200, json!({"status": "idle"}));
        assert_eq!(api.get(&format!("{job}/status")).await, idle);
        let why = format!("No {name} job is currently running");
        let none = error(StatusCode::BAD_REQUEST, &why);
        assert_eq!(api.ask("DELETE", job, None).await, none);
    }
    for (job, asked, progress) in [
        (
            embeddings,
            json!({}),
            json!({"total": 3, "processed": 3, "errors": 0, "skipped": 0}),
        ),
        (
            synapses,
            json!({"batch_size": 2, "min_similarity": 0.9, "max_neighbors": 1}),
            json!({
                "total": 3, "processed": 3, "errors": 0, "skipped": 0, "synapses_created": 4, "energy_initialized": 0,
            }),
        ),
        (
            embeddings,
            json!({"batch_size": 1}),
            json!({"total": 0, "processed": 0, "errors": 0, "skipped": 0}),
        ),
    ] {
        let (status, started) = api.ask("POST", job, Some(asked)).await;
        let running = json!({"status": "running", "started_at": started["started_at"]});
        assert_eq!((status, &started), (202, &running));
        let done = over(&api, job).await;
        let expected = json!({
            "status": "completed", "progress": progress, "started_at": started["started_at"],
            "finished_at": done["finished_at"],
        });
        assert_eq!(done, expected);
        assert!(done["finished_at"].as_str() >= done["started_at"].as_str());
    }

    // It says why it failed.
    let mute = Api::new(graph).await;
    let started = mute.ask("POST", embeddings, Some(json!({}))).await;
    assert_eq!(started.0, 202);
    let failed = over(&mute, embeddings).await;
    let said = (&failed["status"], &failed["error"]);
    assert_eq!(
        said,
        (&json!("failed"), &json!("No embedding provider configured"))
    );
}

#[tokio::test]
async fn the_neurons_of_the_notes() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let [plan, lock, cache] = ["plan the work", "lock the door", "cache the rest"]
        .map(|content| test_note(project.id, NoteType::Tip, content));
    let elsewhere = test_note(Uuid::new_v4(), NoteType::Tip, "plan elsewhere");
    let mut of_all = test_note(project.id, NoteType::Tip, "of all of them");
    of_all.project_id = None;
    for note in [&plan, &lock, &cache, &elsewhere, &of_all] {
        graph.create_note(note).await.unwrap();
    }
    let mut api = Api::thinking(graph.clone()).await;
    let embeddings = "/api/admin/backfill-embeddings";
    api.ask("POST", embeddings, Some(json!({}))).await;
    over(&api, embeddings).await;

    // Two notes that were useful together: each is stronger, and so is what links them.
    let together = "/api/notes/neurons/reinforce";
    // One that is told twice was not useful twice.
    let asked = json!({"note_ids": [plan.id, lock.id, plan.id]});
    let stronger = json!({
        "neurons_boosted": 2, "synapses_reinforced": 2, "notes_wired": 2, "energy_boost": 0.2, "synapse_boost": 0.05,
    });
    assert_eq!(
        api.ask("POST", together, Some(asked)).await,
        (200, stronger)
    );
    let of = |id: Uuid| json!(["reinforcement", null, id, null, project.id]);
    assert_eq!(json!(api.drawn()), json!([of(plan.id), of(lock.id)]));
    let asked = json!({"note_ids": [plan.id, lock.id], "energy_boost": 0.5, "synapse_boost": 0.5});
    let (status, stronger) = api.ask("POST", together, Some(asked)).await;
    let boosts = (&stronger["energy_boost"], &stronger["synapse_boost"]);
    assert_eq!((status, boosts), (200, (&json!(0.5), &json!(0.5))));
    api.drawn();
    let nobody = Uuid::new_v4();
    let alone = format!("note {} has no project_id: cannot be reinforced", of_all.id);
    for (ids, status, why) in [
        (
            vec![],
            400,
            "note_ids must contain at least 2 distinct UUIDs (got 0)".to_string(),
        ),
        (
            vec![plan.id, plan.id],
            400,
            "note_ids must contain at least 2 distinct UUIDs (got 1)".into(),
        ),
        (
            vec![plan.id, elsewhere.id],
            400,
            "note_ids span several projects: reinforcement is per project".into(),
        ),
        (vec![of_all.id, plan.id], 400, alone),
        (
            vec![plan.id, nobody],
            404,
            format!("Note {nobody} not found"),
        ),
    ] {
        let refused = api
            .ask("POST", together, Some(json!({"note_ids": ids})))
            .await;
        assert_eq!(refused, (status, json!({"error": why})), "{ids:?}");
    }
    assert!(api.drawn().is_empty());

    // A thought: the note that the words wake up, then the one that it wakes up, through what links them.
    let thought = format!(
        "/api/notes/neurons/search?query=the%20plan&project_slug={}",
        project.slug
    );
    let (status, woken) = api.get(&thought).await;
    assert_eq!(status, 200);
    let (first, then) = (&woken["results"][0], &woken["results"][1]);
    let said = |of: &Value| {
        json!([
            of["id"],
            of["content"],
            of["source"]["type"],
            of["project_id"]
        ])
    };
    assert_eq!(
        said(first),
        json!([plan.id, "plan the work", "direct", project.id])
    );
    assert_eq!(
        said(then),
        json!([lock.id, "lock the door", "propagated", project.id])
    );
    assert_eq!(
        then["source"],
        json!({"type": "propagated", "via": plan.id, "hops": 1})
    );
    let mut whole = first
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    whole.sort_unstable();
    let fields = [
        "activation_score",
        "content",
        "energy",
        "id",
        "importance",
        "note_type",
        "project_id",
        "source",
        "tags",
    ];
    assert_eq!(whole, fields);
    let how = &woken["metadata"];
    let spread = json!({
        "total_activated": 2, "direct_matches": 1, "propagated_matches": 1, "query_time_ms": how["query_time_ms"],
        "max_hops": 2, "min_score": 0.1,
    });
    assert_eq!(how, &spread);

    // Those who look at the graph see it go: what the words woke up, what came of it, then the end.
    let mut phases = vec![];
    while phases.len() < 3 {
        let shown = tokio::time::timeout(Duration::from_secs(5), api.edges.recv()).await;
        let shown = serde_json::to_value(shown.unwrap().unwrap()).unwrap();
        assert_eq!(
            (&shown["type"], &shown["project_id"]),
            (&json!("activation"), &json!(project.id))
        );
        phases.push(shown["delta"].clone());
    }
    let (at_first, at_last) = (&first["activation_score"], &then["activation_score"]);
    let ids = (plan.id.to_string(), lock.id.to_string());
    let nothing = |phase: &str| {
        json!({
            "direct_ids": [], "propagated": [], "scores": {}, "active_edges": [], "query": "the plan", "phase": phase,
        })
    };
    let mut direct = nothing("direct");
    direct["direct_ids"] = json!([plan.id]);
    direct["scores"][&ids.0] = at_first.clone();
    let mut propagating = nothing("propagating");
    propagating["propagated"] = json!([{"id": lock.id, "via": plan.id, "score": at_last}]);
    propagating["scores"] = json!({ids.0.as_str(): at_first, ids.1.as_str(): at_last});
    propagating["active_edges"] = json!([format!("{}-{}", ids.0, ids.1)]);
    assert_eq!(phases, [direct, propagating, nothing("done")]);

    // Everywhere, without spreading, nothing is shown.
    let (_, everywhere) = api
        .get("/api/notes/neurons/search?query=plan&max_hops=0&max_results=5")
        .await;
    assert_eq!(everywhere["metadata"]["direct_matches"], 2);
    assert!(api.drawn().is_empty());
    let nowhere = "/api/notes/neurons/search?query=plan&project_slug=nowhere";
    let lost = error(StatusCode::NOT_FOUND, "Project not found: nowhere");
    assert_eq!(api.get(nowhere).await, lost);
    assert_eq!(api.get("/api/notes/neurons/search").await.0, 400);
    let mute = Api::new(graph.clone()).await;
    let why = "Spreading activation unavailable: no embedding provider configured";
    let mute = mute.get("/api/notes/neurons/search?query=plan").await;
    assert_eq!(mute, error(StatusCode::BAD_REQUEST, why));

    // What time does to what links them, and what is taken from them.
    let fade = "/api/notes/neurons/decay";
    for (asked, decay, prune) in [
        (json!({}), 0.01, 0.1),
        (
            json!({"decay_amount": 0.2, "prune_threshold": 0.05}),
            0.2,
            0.05,
        ),
    ] {
        let faded = json!({
            "synapses_decayed": 2, "synapses_pruned": 0, "decay_amount": decay, "prune_threshold": prune,
        });
        assert_eq!(api.ask("POST", fade, Some(asked)).await, (200, faded));
    }
    assert!(api.drawn().is_empty());
    let heal = "/api/notes/neurons/heal-scars";
    for (id, healed) in [(plan.id, true), (nobody, false)] {
        let asked = Some(json!({"node_id": id}));
        let answer = json!({"healed": healed, "node_id": id});
        assert_eq!(api.ask("POST", heal, asked).await, (200, answer));
    }
    let slept = json!({"promoted": 0, "archived": 0, "total_processed": 0});
    assert_eq!(
        api.ask("POST", "/api/notes/consolidate-memory", None).await,
        (200, slept)
    );

    // Counting is asked for, writing has to be.
    let (nowhere, machines) = (
        "/api/notes/neurons/archive-inactive",
        "/api/notes/purge-auto-observed",
    );
    let here = json!({"project_id": project.id, "dry_run": false});
    let (_, counted) = api.ask("POST", nowhere, Some(json!({}))).await;
    let said = [
        "dry_run",
        "project_id",
        "to_archive",
        "protected",
        "archived",
    ]
    .map(|f| counted[f].clone());
    assert_eq!(json!(said), json!([true, null, 0, 0, 0]));
    let archived = json!({
        "dry_run": false, "project_id": project.id, "to_archive": 0, "protected": 0, "archived": 0, "remaining": 0,
    });
    assert_eq!(
        api.ask("POST", nowhere, Some(here.clone())).await,
        (200, archived)
    );
    let (status, refused) = api
        .ask("POST", nowhere, Some(json!({"dry_run": false})))
        .await;
    let why = refused["error"].as_str().unwrap();
    assert!(status == 400 && why.starts_with("archive_inactive_requires_project"));
    let (_, counted) = api.ask("POST", machines, Some(json!({}))).await;
    let said = ["dry_run", "project_id", "before", "archived"].map(|f| counted[f].clone());
    assert_eq!(json!(said), json!([true, null, [], 0]));
    let purged = json!({"dry_run": false, "project_id": project.id, "before": [], "archived": 0, "after": []});
    assert_eq!(api.ask("POST", machines, Some(here)).await, (200, purged));
}

#[tokio::test]
async fn what_the_runs_taught() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut seen = vec![];
    for run in 0..4 {
        let mut note = test_note(
            project.id,
            NoteType::Observation,
            &format!("run {run}: committed by hand"),
        );
        note.tags = vec!["runner-feedback".into(), "runner-manual-action".into()];
        graph.create_note(&note).await.unwrap();
        seen.push(note.id.to_string());
    }
    let api = Api::new(graph.clone()).await;
    let analyze = "/api/admin/analyze-runner-feedback";
    let of_project = format!("{analyze}?project_id={}", project.id);
    for asked in [analyze, of_project.as_str()] {
        let (status, report) = api.ask("POST", asked, None).await;
        let counts = (&report["total_notes_analyzed"], &report["actionable_count"]);
        assert_eq!((status, counts), (200, (&json!(4), &json!(1))));
        let pattern = &report["patterns"][0];
        assert_eq!(
            (&pattern["count"], &pattern["is_actionable"]),
            (&json!(4), &json!(true))
        );
        let evidence = pattern["evidence_note_ids"].as_array().unwrap().iter();
        let mut evidence: Vec<&str> = evidence.map(|id| id.as_str().unwrap()).collect();
        evidence.sort_unstable();
        seen.sort_unstable();
        assert_eq!(evidence, seen);
    }
    let elsewhere = format!("{analyze}?project_id={}", Uuid::new_v4());
    let (_, nothing) = api.ask("POST", &elsewhere, None).await;
    assert_eq!(
        (&nothing["total_notes_analyzed"], &nothing["patterns"]),
        (&json!(0), &json!([]))
    );

    // Something can be done about it: an RFC says what, and gives its protocol once it is accepted.
    let of_project = Some(json!({"project_id": project.id}));
    let (status, proposed) = api
        .ask("POST", "/api/admin/generate-feedback-rfcs", of_project)
        .await;
    let rfc = proposed["rfc_ids"][0].clone();
    let expected = json!({"actionable_patterns": 1, "rfcs_created": 1, "rfc_ids": [rfc]});
    assert_eq!((status, &proposed), (200, &expected));
    let accept = |rfc: Value| Some(json!({"rfc_note_id": rfc, "project_id": project.id}));
    let apply = "/api/admin/apply-feedback-rfc";
    let (status, applied) = api.ask("POST", apply, accept(rfc.clone())).await;
    let of_it = (&applied["rfc_note_id"], &applied["project_id"]);
    assert_eq!((status, of_it), (200, (&rfc, &json!(project.id))));
    assert!(applied["protocol_spec"].is_object() && applied["trust"]["score"].is_number());
    let (_, accepted) = api
        .get(&format!("/api/notes/{}", rfc.as_str().unwrap()))
        .await;
    assert_eq!(accepted["status"], "archived");
    let lost = error(
        StatusCode::NOT_FOUND,
        "RFC note not found or not a valid runner-feedback RFC",
    );
    for no_rfc in [json!(seen[0]), json!(Uuid::new_v4())] {
        assert_eq!(api.ask("POST", apply, accept(no_rfc)).await, lost);
    }
}

/// A skill that has just been made: what was asked, and the usual value of the rest.
fn a_new_skill(skill: &Value, asked: &Value) -> Value {
    let at = &skill["created_at"];
    let mut whole = json!({
        "id": skill["id"], "project_id": null, "name": null, "description": "", "status": "emerging", "tags": [],
        "trigger_patterns": [], "context_template": null, "energy": 0.0, "cohesion": 0.0, "coverage": 0, "note_count": 0,
        "decision_count": 0, "activation_count": 0, "hit_rate": 0.0, "last_activated": null, "version": 1,
        "fingerprint": null, "imported_at": null, "is_validated": false, "created_at": at, "updated_at": at,
    });
    for (said, value) in asked.as_object().unwrap() {
        whole[said] = value.clone();
    }
    whole
}

#[tokio::test]
async fn the_skills() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, other) = (test_project(), test_project_named("other"));
    let decision = test_decision("one lock at a time", "two wait for each other");
    graph.create_project(&project).await.unwrap();
    graph.create_project(&other).await.unwrap();
    graph
        .create_decision_global(&decision, Some(project.id))
        .await
        .unwrap();
    let mut api = Api::new(graph.clone()).await;
    let asked = json!({"project_id": project.id, "note_type": "tip", "content": "a lock is held for a write"});
    let (_, note) = api.ask("POST", "/api/notes", Some(asked)).await;
    let (note, decision) = (note["id"].clone(), json!(decision.id));
    let all = "/api/skills";
    let one = |skill: &Value| format!("{all}/{}", skill["id"].as_str().unwrap());
    let of = |skill: &Value, what: &str| format!("{}/{what}", one(skill));
    let says = |skill: &Value| json!({"name": skill["name"], "project_id": skill["project_id"]});

    // Made with its name, or with all that can be said.
    let asked = json!({"project_id": project.id, "name": "rust"});
    let (status, rust) = api.ask("POST", all, Some(asked.clone())).await;
    assert_eq!((status, &rust), (201, &a_new_skill(&rust, &asked)));
    api.told(
        "skill",
        "created",
        &rust["id"],
        says(&rust),
        Some(project.id),
    );
    let trigger = |kind: &str, value: &str| json!({"pattern_type": kind, "pattern_value": value, "confidence_threshold": 0.6, "quality_score": null});
    let asked = json!({
        "project_id": project.id, "name": "locks", "description": "how the base is locked", "tags": ["db"],
        "trigger_patterns": [trigger("regex", "lock|mutex"), trigger("file_glob", "src/obrain/**")],
        "context_template": "Know this: {{notes}}",
    });
    let (status, mut locks) = api.ask("POST", all, Some(asked.clone())).await;
    assert_eq!((status, &locks), (201, &a_new_skill(&locks, &asked)));
    api.told(
        "skill",
        "created",
        &locks["id"],
        says(&locks),
        Some(project.id),
    );
    assert_eq!(api.get(&one(&locks)).await, (200, locks.clone()));

    // What is told changes, within its bounds; the rest stays.
    let change = json!({"name": "locking", "description": "d", "tags": ["db", "io"], "energy": 7.0, "cohesion": -1.0});
    let (status, changed) = api.ask("PUT", &one(&locks), Some(change)).await;
    for (said, value) in [
        ("name", json!("locking")),
        ("description", json!("d")),
        ("tags", json!(["db", "io"])),
        ("energy", json!(1.0)),
        ("cohesion", json!(0.0)),
        ("updated_at", changed["updated_at"].clone()),
    ] {
        locks[said] = value;
    }
    assert_eq!((status, &changed), (200, &locks));
    api.told(
        "skill",
        "updated",
        &locks["id"],
        says(&locks),
        Some(project.id),
    );

    // Where it stands: from a state to one that it can go to.
    let (status, active) = api
        .ask("PUT", &one(&locks), Some(json!({"status": "active"})))
        .await;
    assert_eq!((status, &active["status"]), (200, &json!("active")));
    let from_to = json!({"old_status": "emerging", "new_status": "active"});
    api.told(
        "skill",
        "status_changed",
        &locks["id"],
        from_to,
        Some(project.id),
    );
    for (status, why) in [
        ("emerging", "Invalid status transition: active → emerging"),
        ("nowhere", "Unknown skill status: nowhere"),
    ] {
        let refused = api
            .ask("PUT", &one(&locks), Some(json!({"status": status})))
            .await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }

    // Those of a project come with those of all of them.
    let names = |page: &Value| {
        let items = page["items"].as_array().unwrap().iter();
        let mut names: Vec<String> = items
            .map(|s| s["name"].as_str().unwrap().to_string())
            .collect();
        names.sort_unstable();
        names
    };
    let of_project = |more: &str| format!("{all}?project_id={}{more}", project.id);
    let (status, both) = api.get(&of_project("")).await;
    assert_eq!(
        (status, names(&both), &both["total"]),
        (200, vec!["locking".into(), "rust".into()], &json!(2))
    );
    let (_, one_active) = api
        .get(&of_project("&status=active&limit=5&offset=0"))
        .await;
    assert_eq!(
        (names(&one_active), &one_active["limit"]),
        (vec!["locking".to_string()], &json!(5))
    );
    let unknown = error(StatusCode::BAD_REQUEST, "Unknown skill status: nowhere");
    assert_eq!(api.get(&format!("{all}?status=nowhere")).await, unknown);
    assert_eq!(
        api.get(&format!("{all}?limit=101")).await,
        error(StatusCode::BAD_REQUEST, "limit cannot exceed 100")
    );
    assert_eq!(names(&api.get(all).await.1), Vec::<String>::new());
    // One can go to another project, or to all of them: those who follow the one that it leaves hear of it too.
    for (to, seen_elsewhere) in [
        (json!(other.id), true),
        (Value::Null, true),
        (json!(project.id), false),
    ] {
        let (status, moved) = api
            .ask("PUT", &one(&rust), Some(json!({"project_id": to})))
            .await;
        assert_eq!((status, &moved["project_id"]), (200, &to));
        api.told(
            "skill",
            "updated",
            &rust["id"],
            json!({"name": "rust", "project_id": to}),
            None,
        );
        let (_, elsewhere) = api.get(&format!("{all}?project_id={}", other.id)).await;
        assert_eq!(names(&elsewhere).len(), usize::from(seen_elsewhere), "{to}");
    }
    let nobody = Uuid::new_v4();
    let nowhere = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nobody} not found"),
    );
    let there = json!({"project_id": nobody, "name": "lost"});
    assert_eq!(
        api.ask("PUT", &one(&rust), Some(there.clone())).await,
        nowhere
    );
    assert_eq!(api.ask("POST", all, Some(there)).await, nowhere);
    assert_eq!(api.get(&one(&rust)).await.1["name"], "rust");

    // Its members: a note, a decision, once each.
    let members = of(&locks, "members");
    for (kind, id) in [("note", &note), ("decision", &decision)] {
        let asked = json!({"entity_type": kind, "entity_id": id});
        assert_eq!(
            api.ask("POST", &members, Some(asked)).await,
            (201, Value::Null)
        );
        api.said("skill", "linked", &locks["id"], |e| {
            e["related"] == json!({"entity_type": kind, "entity_id": id})
                && e["project_id"] == json!(project.id)
        });
    }
    let (status, its) = api.get(&members).await;
    let ids = (&its["notes"][0]["id"], &its["decisions"][0]["id"]);
    assert_eq!((status, ids), (200, (&note, &decision)));
    let counted = api.get(&one(&locks)).await.1;
    assert_eq!(
        (&counted["note_count"], &counted["decision_count"]),
        (&json!(1), &json!(1))
    );
    for (kind, called) in [("note", "Note"), ("decision", "Decision")] {
        let unknown = json!({"entity_type": kind, "entity_id": nobody});
        let refused = error(
            StatusCode::NOT_FOUND,
            &format!("{called} {nobody} not found"),
        );
        assert_eq!(api.ask("POST", &members, Some(unknown)).await, refused);
    }

    // The agents of the project are given what it knows, and those of another only once it is there.
    let calls = |project: Uuid| json!({"project_id": project, "tool_name": "Grep", "tool_input": {"pattern": "mutex"}});
    let hook = "/api/hooks/activate";
    let (status, given) = api.ask("POST", hook, Some(calls(project.id))).await;
    assert_eq!((status, &given["skill_id"]), (200, &locks["id"]));
    assert_eq!(api.ask("POST", hook, Some(calls(other.id))).await.0, 204);
    for (to, from) in [(other.id, project.id), (project.id, other.id)] {
        api.ask("PUT", &one(&locks), Some(json!({"project_id": to})))
            .await;
        assert_eq!(api.ask("POST", hook, Some(calls(from))).await.0, 204);
        let (status, given) = api.ask("POST", hook, Some(calls(to))).await;
        assert_eq!((status, &given["skill_id"]), (200, &locks["id"]));
    }

    // What it knows, for a question.
    let (status, known) = api
        .ask(
            "POST",
            &of(&locks, "activate"),
            Some(json!({"query": "may I lock?"})),
        )
        .await;
    assert_eq!((status, &known["skill"]["id"]), (200, &locks["id"]));
    assert_eq!(known["activated_notes"][0]["note"]["id"], note);
    assert_eq!(known["relevant_decisions"][0]["id"], decision);
    assert_eq!(
        (&known["context_text"], &known["confidence"]),
        (&json!("Know this: {{notes}}"), &json!(1.0))
    );
    let silent = api
        .ask("POST", &of(&locks, "activate"), Some(json!({"query": " "})))
        .await;
    assert_eq!(
        silent,
        error(StatusCode::BAD_REQUEST, "query cannot be empty")
    );

    // How it does, among those of its project.
    let (status, health) = api.get(&of(&locks, "health")).await;
    let fields = [
        "skill_id",
        "skill_name",
        "status",
        "note_count",
        "recommendation",
        "energy_percentile",
    ];
    let said = fields.map(|f| health[f].clone());
    let expected = json!([
        locks["id"],
        "locking",
        "active",
        1,
        "healthy",
        health["energy_percentile"]
    ]);
    assert_eq!((status, json!(said)), (200, expected));
    assert!(health["energy_percentile"].is_number());

    // Which of them answer a question, and why: none is left out.
    let asked = json!({"project_id": project.id, "query": " a mutex "});
    let (status, ranked) = api.ask("POST", &format!("{all}/search"), Some(asked)).await;
    assert_eq!(
        (status, &ranked["query"], &ranked["total"]),
        (200, &json!("a mutex"), &json!(2))
    );
    let first = &ranked["items"][0];
    assert_eq!(
        (&first["skill"]["id"], &first["trigger_score"]),
        (&locks["id"], &json!(0.6))
    );
    assert!(
        first["score"].as_f64() > ranked["items"][1]["score"].as_f64()
            && first["semantic_score"].is_number()
    );
    let by_note = json!({"project_id": project.id, "query": "held for a write", "limit": 1});
    let (_, ranked) = api
        .ask("POST", &format!("{all}/search"), Some(by_note))
        .await;
    let first = &ranked["items"][0];
    assert_eq!(
        (&first["skill"]["id"], &first["semantic_score"]),
        (&locks["id"], &json!(1.0))
    );
    let silent = api
        .ask(
            "POST",
            &format!("{all}/search"),
            Some(json!({"query": " "})),
        )
        .await;
    assert_eq!(
        silent,
        error(StatusCode::BAD_REQUEST, "query must not be empty")
    );

    // What leaves it.
    let id = note.as_str().unwrap();
    let member = format!("{members}/note/{id}");
    assert_eq!(api.ask("DELETE", &member, None).await, (204, Value::Null));
    api.said("skill", "unlinked", &locks["id"], |e| {
        e["related"] == json!({"entity_type": "note", "entity_id": id})
            && e["project_id"] == json!(project.id)
    });
    assert_eq!(api.get(&one(&locks)).await.1["note_count"], 0);
    let gone = format!(
        "Member {id} (note) not found in skill {}",
        locks["id"].as_str().unwrap()
    );
    assert_eq!(
        api.ask("DELETE", &member, None).await,
        error(StatusCode::NOT_FOUND, &gone)
    );
    let moon = error(
        StatusCode::BAD_REQUEST,
        "entity_type must be 'note' or 'decision'",
    );
    let asked = json!({"entity_type": "moon", "entity_id": id});
    assert_eq!(api.ask("POST", &members, Some(asked)).await, moon);
    assert_eq!(
        api.ask("DELETE", &format!("{members}/moon/{id}"), None)
            .await,
        moon
    );

    // What cannot be.
    let long = |n: usize| "x".repeat(n);
    let (tags, triggers) = (
        |tags: Vec<String>| json!({"name": "n", "tags": tags}),
        |trigger: Value| json!({"name": "n", "trigger_patterns": [trigger]}),
    );
    let mut unsure = trigger("regex", "a");
    unsure["confidence_threshold"] = json!(1.5);
    for (asked, why) in [
        (json!({"name": " "}), "name cannot be empty".to_string()),
        (
            json!({"name": long(201)}),
            "name too long (201 > 200 chars)".into(),
        ),
        (
            json!({"name": "n", "description": long(5001)}),
            "description too long (5001 > 5000 chars)".into(),
        ),
        (tags(vec!["t".into(); 51]), "too many tags (51 > 50)".into()),
        (
            tags(vec![long(101)]),
            "tags[0] too long (101 > 100 chars)".into(),
        ),
        (
            json!({"name": "n", "context_template": long(50_001)}),
            "context_template too long (50001 > 50000 chars)".into(),
        ),
        (
            triggers(trigger("mcp_action", " ")),
            "trigger_patterns[0]: mcp_action pattern must not be empty".into(),
        ),
        (
            triggers(unsure),
            "trigger_patterns[0]: confidence_threshold must be 0.0-1.0, got 1.5".into(),
        ),
        (
            triggers(trigger("regex", &long(501))),
            "trigger_patterns[0]: pattern too long (501 > 500 chars)".into(),
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, &why);
        let mut made = asked.clone();
        made["project_id"] = json!(project.id);
        assert_eq!(api.ask("POST", all, Some(made)).await, refused);
        assert_eq!(api.ask("PUT", &one(&locks), Some(asked)).await, refused);
    }
    let endless = "(a+)+$".repeat(80);
    for (kind, unread) in [("regex", "[a"), ("regex", &endless), ("file_glob", "a[")] {
        let made = json!({"project_id": project.id, "name": "n", "trigger_patterns": [trigger(kind, unread)]});
        let (status, refused) = api.ask("POST", all, Some(made)).await;
        let why = refused["error"].as_str().unwrap();
        assert!(
            status == 400 && why.starts_with("trigger_patterns[0]: invalid "),
            "{why}"
        );
    }
    let near = json!({"project_id": project.id, "name": "near", "trigger_patterns": [trigger("semantic", "[0.1]")]});
    assert_eq!(api.ask("POST", all, Some(near)).await.0, 201);

    // What goes, and what is not there.
    assert_eq!(
        api.ask("DELETE", &one(&rust), None).await,
        (204, Value::Null)
    );
    api.told(
        "skill",
        "deleted",
        &rust["id"],
        Value::Null,
        Some(project.id),
    );
    let lost = format!("Skill {} not found", rust["id"].as_str().unwrap());
    let lost = error(StatusCode::NOT_FOUND, &lost);
    let a_member = json!({"entity_type": "note", "entity_id": id});
    for (method, what, body) in [
        ("GET", one(&rust), None),
        ("PUT", one(&rust), Some(json!({}))),
        ("DELETE", one(&rust), None),
        ("GET", of(&rust, "members"), None),
        ("GET", of(&rust, "health"), None),
        ("GET", of(&rust, "export"), None),
        ("POST", of(&rust, "activate"), Some(json!({"query": "q"}))),
        ("POST", of(&rust, "split"), Some(json!({}))),
        ("POST", of(&rust, "members"), Some(a_member)),
    ] {
        assert_eq!(api.ask(method, &what, body).await, lost, "{method} {what}");
    }
}

#[tokio::test]
async fn a_skill_splits_and_others_become_one() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/skills";
    let merge = format!("{all}/merge");
    let make = |name: &str| json!({"project_id": project.id, "name": name});
    let went = json!({"old_status": "emerging", "new_status": "archived"});
    let (_, whole) = api.ask("POST", all, Some(make("whole"))).await;
    let at = format!("{all}/{}", whole["id"].as_str().unwrap());
    let mut notes = vec![];
    for i in 0..5 {
        let mut note = test_note(project.id, NoteType::Tip, &format!("rule {i}"));
        note.tags = vec!["db".into()];
        graph.create_note(&note).await.unwrap();
        if i == 3 {
            let refused = error(
                StatusCode::BAD_REQUEST,
                "Skill has 3 members, minimum 4 required for split",
            );
            assert_eq!(
                api.ask("POST", &format!("{at}/split"), Some(json!({})))
                    .await,
                refused
            );
        }
        let member = json!({"entity_type": "note", "entity_id": note.id});
        assert_eq!(
            api.ask("POST", &format!("{at}/members"), Some(member))
                .await
                .0,
            201
        );
        notes.push(note.id.to_string());
    }
    let decision = test_decision("keep it", "it works");
    graph
        .create_decision_global(&decision, Some(project.id))
        .await
        .unwrap();
    let member = json!({"entity_type": "decision", "entity_id": decision.id});
    assert_eq!(
        api.ask("POST", &format!("{at}/members"), Some(member))
            .await
            .0,
        201
    );

    // Found by itself, when its notes hold together in groups; or as it is told.
    for (asked, why) in [
        (json!({}), "No sub-clusters detected for this skill. Provide explicit sub_clusters or wait for cluster divergence."),
        (json!({"sub_clusters": [notes]}), "Need at least 2 sub-clusters for split"),
    ] {
        let refused = api.ask("POST", &format!("{at}/split"), Some(asked)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    let (id, nobody) = (whole["id"].as_str().unwrap(), Uuid::new_v4());
    for (parts, why) in [
        (json!([notes, []]), "sub_clusters[1] is empty".to_string()),
        (
            json!([[nobody], notes]),
            format!("sub_clusters[0]: note {nobody} is not in skill {id}"),
        ),
    ] {
        let refused = api
            .ask(
                "POST",
                &format!("{at}/split"),
                Some(json!({"sub_clusters": parts})),
            )
            .await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, &why));
    }
    let halves = json!({"sub_clusters": [notes[..2], notes[2..]]});
    let (status, split) = api
        .ask("POST", &format!("{at}/split"), Some(halves.clone()))
        .await;
    let parts = split["new_skill_ids"].clone();
    let expected = json!({
        "original_skill_id": whole["id"], "archived": true, "new_skill_ids": parts, "sub_cluster_count": 2,
    });
    assert_eq!((status, &split), (200, &expected));
    let says = json!({
        "action": "split", "original_skill_id": whole["id"], "new_skill_ids": parts, "sub_cluster_count": 2,
        "project_id": project.id,
    });
    let told = api.since();
    has_told(
        &told,
        "skill",
        "updated",
        &whole["id"],
        &says,
        Some(project.id),
    );
    has_told(
        &told,
        "skill",
        "status_changed",
        &whole["id"],
        &went,
        Some(project.id),
    );
    for part in parts.as_array().unwrap() {
        let (_, new) = api.get(&format!("{all}/{}", part.as_str().unwrap())).await;
        let says = json!({"name": new["name"], "project_id": project.id});
        has_told(&told, "skill", "created", part, &says, Some(project.id));
    }
    let (_, emptied) = api.get(&at).await;
    let left = ["status", "note_count", "decision_count"].map(|f| emptied[f].clone());
    assert_eq!(json!(left), json!(["archived", 0, 0]));
    let archived = error(StatusCode::BAD_REQUEST, "Cannot split an archived skill");
    assert_eq!(
        api.ask("POST", &format!("{at}/split"), Some(halves)).await,
        archived
    );
    let its = |part: &Value| format!("{all}/{}/members", part.as_str().unwrap());
    for (part, count) in [(&parts[0], 2), (&parts[1], 3)] {
        let (_, members) = api.get(&its(part)).await;
        assert_eq!(members["notes"].as_array().unwrap().len(), count);
        assert_eq!(members["decisions"][0]["id"], json!(decision.id));
        // What makes it come up is found behind the answer.
        let of_it = format!("{all}/{}", part.as_str().unwrap());
        let new = until(&api, &of_it, |s| s["trigger_patterns"] != json!([])).await;
        assert!(new["trigger_patterns"].to_string().contains("db"), "{new}");
        assert_eq!(
            (&new["note_count"], &new["decision_count"]),
            (&json!(count), &json!(1))
        );
    }

    // And back: the one that has the most energy takes what the other knew.
    let strong = format!("{all}/{}", parts[1].as_str().unwrap());
    assert_eq!(
        api.ask("PUT", &strong, Some(json!({"energy": 1.0})))
            .await
            .0,
        200
    );
    let weak = format!("{all}/{}", parts[0].as_str().unwrap());
    assert_eq!(
        api.ask("PUT", &weak, Some(json!({"energy": 0.1}))).await.0,
        200
    );
    let another = test_decision("and that", "it works too");
    graph
        .create_decision_global(&another, Some(project.id))
        .await
        .unwrap();
    let member = json!({"entity_type": "decision", "entity_id": another.id});
    assert_eq!(api.ask("POST", &its(&parts[0]), Some(member)).await.0, 201);
    let itself = json!({"skill_ids": [parts[1], parts[1]]});
    let alone = error(
        StatusCode::BAD_REQUEST,
        "Need at least 2 skill IDs to merge",
    );
    assert_eq!(api.ask("POST", &merge, Some(itself)).await, alone);
    api.since();
    let (status, merged) = api
        .ask(
            "POST",
            &merge,
            Some(json!({"skill_ids": [parts[0], parts[1], parts[0]]})),
        )
        .await;
    let expected = json!({"survivor_id": parts[1], "absorbed_ids": [parts[0]], "total_merged": 1});
    assert_eq!((status, &merged), (200, &expected));
    let says = json!({
        "action": "merge", "survivor_id": parts[1], "absorbed_ids": [parts[0]], "total_merged": 1,
        "project_id": project.id,
    });
    let told = api.since();
    has_told(
        &told,
        "skill",
        "updated",
        &parts[1],
        &says,
        Some(project.id),
    );
    has_told(
        &told,
        "skill",
        "status_changed",
        &parts[0],
        &went,
        Some(project.id),
    );
    let (_, members) = api.get(&its(&parts[1])).await;
    assert_eq!(members["notes"].as_array().unwrap().len(), 5);
    for (skill, holds) in [
        (&strong, json!(["emerging", 5, 2])),
        (&weak, json!(["archived", 0, 0])),
    ] {
        let (_, now) = api.get(skill).await;
        let now = ["status", "note_count", "decision_count"].map(|f| now[f].clone());
        assert_eq!(json!(now), holds);
    }

    // What cannot be one.
    let absorbed = parts[0].as_str().unwrap();
    for (ids, refused) in [
        (
            json!([parts[1]]),
            error(
                StatusCode::BAD_REQUEST,
                "Need at least 2 skill IDs to merge",
            ),
        ),
        (
            json!([parts[1], nobody]),
            error(StatusCode::NOT_FOUND, &format!("Skill {nobody} not found")),
        ),
        (
            json!([parts[1], parts[0]]),
            error(
                StatusCode::BAD_REQUEST,
                &format!("Skill {absorbed} is archived"),
            ),
        ),
    ] {
        assert_eq!(
            api.ask("POST", &merge, Some(json!({"skill_ids": ids})))
                .await,
            refused
        );
    }
    let elsewhere = test_project_named("elsewhere");
    graph.create_project(&elsewhere).await.unwrap();
    let (_, far) = api
        .ask(
            "POST",
            all,
            Some(json!({"project_id": elsewhere.id, "name": "far"})),
        )
        .await;
    let apart = error(
        StatusCode::BAD_REQUEST,
        "Cannot merge skills from different projects",
    );
    assert_eq!(
        api.ask(
            "POST",
            &merge,
            Some(json!({"skill_ids": [parts[1], far["id"]]}))
        )
        .await,
        apart
    );

    // One of every project has none to grow in.
    let mut of_all = vec![];
    for name in ["here", "there"] {
        let (_, skill) = api.ask("POST", all, Some(make(name))).await;
        let at = format!("{all}/{}", skill["id"].as_str().unwrap());
        api.ask("PUT", &at, Some(json!({"project_id": null}))).await;
        let nowhere = error(
            StatusCode::BAD_REQUEST,
            "a transverse skill has no project to evolve within",
        );
        assert_eq!(
            api.ask("POST", &format!("{at}/split"), Some(json!({})))
                .await,
            nowhere
        );
        of_all.push(skill["id"].clone());
    }
    let nowhere = error(
        StatusCode::BAD_REQUEST,
        "a transverse skill has no project to evolve within",
    );
    assert_eq!(
        api.ask("POST", &merge, Some(json!({"skill_ids": of_all})))
            .await,
        nowhere
    );
    for ids in [[&of_all[0], &parts[1]], [&parts[1], &of_all[0]]] {
        assert_eq!(
            api.ask("POST", &merge, Some(json!({"skill_ids": ids})))
                .await,
            apart
        );
    }
}

#[tokio::test]
async fn a_skill_goes_to_another_project() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, other) = (test_project(), test_project_named("other"));
    graph.create_project(&project).await.unwrap();
    graph.create_project(&other).await.unwrap();
    let note = test_note(project.id, NoteType::Gotcha, "the lock is not reentrant");
    graph.create_note(&note).await.unwrap();
    let mut api = Api::thinking(graph.clone()).await;
    let all = "/api/skills";
    let asked = json!({"project_id": project.id, "name": "locks", "description": "how to lock", "tags": ["db"]});
    let (_, locks) = api.ask("POST", all, Some(asked)).await;
    let at = format!("{all}/{}", locks["id"].as_str().unwrap());
    // What somebody denied is of the skill here, and stays here.
    let secret = test_note(project.id, NoteType::Tip, "ours alone");
    graph.create_note(&secret).await.unwrap();
    let mut choice = test_decision("Never told", "it is ours");
    choice.sharing_consent = SharingConsent::ExplicitDeny;
    let (_, task) = a_task_to_do(&api, project.id).await;
    let task = task.as_str().unwrap().parse().unwrap();
    graph.create_decision(task, &choice).await.unwrap();
    for (kind, id) in [
        ("note", note.id),
        ("note", secret.id),
        ("decision", choice.id),
    ] {
        let member = json!({"entity_type": kind, "entity_id": id});
        let to = format!("{at}/members");
        assert!(api.ask("POST", &to, Some(member)).await.0 < 300, "{kind}");
    }
    let denied = Some(json!({"consent": "explicit_deny"}));
    let to = format!("/api/notes/{}/sharing/consent", secret.id);
    assert_eq!(api.ask("PUT", &to, denied).await.0, 200);

    // Taken out, signed by the server that it comes from.
    let (status, package) = api
        .get(&format!("{at}/export?source_project_name=PO"))
        .await;
    let of = (
        &package["skill"]["name"],
        &package["metadata"]["source_project"],
    );
    assert_eq!((status, of), (200, (&json!("locks"), &json!("PO"))));
    let kept = json!([{"note_type": "gotcha", "importance": "medium", "content": "the lock is not reentrant", "tags": []}]);
    assert_eq!(package["notes"], kept);
    assert_eq!(package["decisions"], json!([]));
    assert!(package["signature"]["source_did"]
        .as_str()
        .unwrap()
        .starts_with("did:key:"));

    // Brought into another project, where its name has to be free, unless it is told what to do. One of every project
    // has it: it is not of that one.
    let (_, of_all) = api
        .ask(
            "POST",
            all,
            Some(json!({"project_id": project.id, "name": "Locks"})),
        )
        .await;
    let of_all = format!("{all}/{}", of_all["id"].as_str().unwrap());
    api.ask("PUT", &of_all, Some(json!({"project_id": null})))
        .await;
    let import = format!("{all}/import");
    let bring = |package: &Value, strategy: Value| json!({"project_id": other.id, "package": package, "conflict_strategy": strategy});
    let (status, brought) = api
        .ask("POST", &import, Some(bring(&package, Value::Null)))
        .await;
    let expected = json!({
        "skill_id": brought["skill_id"], "notes_created": 1, "decisions_imported": 0, "synapses_created": 0,
        "protocols_imported": 0, "episodes_imported": 0, "conflict": null, "was_merged": false, "source_project": "PO",
    });
    assert_eq!((status, &brought), (201, &expected));
    let told = api.since();
    let says = json!({"name": "locks", "project_id": other.id});
    has_told(
        &told,
        "skill",
        "created",
        &brought["skill_id"],
        &says,
        Some(other.id),
    );
    let there = brought["skill_id"].as_str().unwrap().to_string();
    let (_, twin) = api.get(&format!("{all}/{there}")).await;
    let said = ["name", "status", "note_count", "project_id"].map(|f| twin[f].clone());
    assert_eq!(json!(said), json!(["locks", "imported", 1, other.id]));
    let (_, members) = api.get(&format!("{all}/{there}/members")).await;
    assert_eq!(members["notes"][0]["content"], "the lock is not reentrant");
    let copy = &members["notes"][0]["id"];
    assert_ne!(copy, &json!(note.id));
    // What comes with it is known as if it had been written there: told, found by its words, compared by its sense.
    has_told(
        &told,
        "note",
        "created",
        copy,
        &json!({"note_type": "gotcha"}),
        Some(other.id),
    );
    let (_, found) = api
        .get(&format!(
            "/api/notes/search?q=reentrant&project_slug={}",
            other.slug
        ))
        .await;
    assert_eq!(found[0]["note"]["id"], *copy);
    let id = copy.as_str().unwrap().parse().unwrap();
    for _ in 0..100 {
        if graph.get_note_embedding(id).await.unwrap().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(graph.get_note_embedding(id).await.unwrap().is_some());
    let taken = format!(
        "Skill 'locks' already exists in project (id: {there}). Use Merge or Replace strategy to override."
    );
    for skip in [Value::Null, json!("skip")] {
        let refused = api.ask("POST", &import, Some(bring(&package, skip))).await;
        assert_eq!(refused, error(StatusCode::CONFLICT, &taken));
    }
    let (status, merged) = api
        .ask("POST", &import, Some(bring(&package, json!("merge"))))
        .await;
    let into = (
        &merged["skill_id"],
        &merged["was_merged"],
        &merged["conflict"]["strategy_applied"],
    );
    assert_eq!(
        (status, into),
        (201, (&json!(there), &json!(true), &json!("merge")))
    );
    api.told(
        "skill",
        "updated",
        &json!(there),
        says.clone(),
        Some(other.id),
    );
    let (status, instead) = api
        .ask("POST", &import, Some(bring(&package, json!("replace"))))
        .await;
    assert_eq!((status, &instead["was_merged"]), (201, &json!(false)));
    let told = api.since();
    has_told(
        &told,
        "skill",
        "created",
        &instead["skill_id"],
        &says,
        Some(other.id),
    );
    has_told(
        &told,
        "skill",
        "deleted",
        &json!(there),
        &Value::Null,
        Some(other.id),
    );
    assert_eq!(api.get(&format!("{all}/{there}")).await.0, 404);
    assert_eq!(api.get(&of_all).await.0, 200);
    let why = "Invalid conflict_strategy 'burn'. Must be: skip, merge, replace";
    let refused = api
        .ask("POST", &import, Some(bring(&package, json!("burn"))))
        .await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));

    // What is not a package that a server signed does not come in, and leaves nothing behind.
    let whole = |change: &dyn Fn(&mut SkillPackage)| {
        let mut package: SkillPackage = serde_json::from_value(package.clone()).unwrap();
        package.skill.name = "refused".into();
        change(&mut package);
        sign_package(&mut package, &InstanceIdentity::generate()).unwrap();
        json!(package)
    };
    let mut unsigned = package.clone();
    unsigned["signature"] = Value::Null;
    let mut rewritten = package.clone();
    rewritten["skill"]["name"] = json!("another");
    let machine = |state: &str, guard: Value| {
        json!({
            "name": "steps",
            "states": [{"name": "begin", "state_type": "start"}, {"name": "end", "state_type": state}],
            "transitions": [{"from_state": "begin", "to_state": "end", "trigger": "go", "guard_expr": guard}],
        })
    };
    let with = |protocol: Value| {
        whole(&|p| p.protocols = vec![serde_json::from_value(protocol.clone()).unwrap()])
    };
    let signed = "Package signature verification failed — refusing import: ";
    for (refused, why) in [
        (unsigned, format!("{signed}Package has no signature")),
        (rewritten, format!("{signed}Content hash mismatch")),
        (
            whole(&|p| p.notes.clear()),
            "Package validation failed: ".to_string(),
        ),
        (
            whole(&|p| p.notes[0].note_type = "whim".into()),
            "Package validation failed: Invalid note type 'whim'".into(),
        ),
        (
            with(machine("whim", Value::Null)),
            "Package validation failed: protocol 'steps': invalid state type".into(),
        ),
        (
            with(machine("terminal", json!("whim"))),
            "Package validation failed: protocol 'steps': transition 'go'".into(),
        ),
    ] {
        let (status, said) = api
            .ask("POST", &import, Some(bring(&refused, Value::Null)))
            .await;
        assert!(
            status == 400 && said["error"].as_str().unwrap().starts_with(&why),
            "{said}"
        );
    }
    let nobody = Uuid::new_v4();
    let nowhere = json!({"project_id": nobody, "package": package});
    let no_project = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nobody} not found"),
    );
    assert_eq!(api.ask("POST", &import, Some(nowhere)).await, no_project);
    let (_, there) = api.get(&format!("{all}?project_id={}", other.id)).await;
    assert_eq!(there["total"], 2, "{there}");

    // How its agents go from step to step comes with it.
    let (status, brought) = api
        .ask(
            "POST",
            &import,
            Some(bring(&with(machine("terminal", Value::Null)), Value::Null)),
        )
        .await;
    assert_eq!((status, &brought["protocols_imported"]), (201, &json!(1)));
    let (_, protocols) = api
        .get(&format!("/api/protocols?project_id={}", other.id))
        .await;
    let steps = protocols["items"][0]["id"].clone();
    let says = json!({
        "name": "steps", "project_id": other.id, "category": "business", "skill_id": brought["skill_id"],
    });
    api.told("protocol", "created", &steps, says, Some(other.id));
    let (_, steps) = api
        .get(&format!("/api/protocols/{}", steps.as_str().unwrap()))
        .await;
    let ends = [&steps["states"], &steps["transitions"]].map(|of| of.as_array().unwrap().len());
    assert_eq!(ends, [2, 1]);

    // Shown to everyone, with what it is worth, and brought from there.
    let publish = json!({"skill_id": locks["id"], "project_id": project.id});
    let (status, shown) = api
        .ask("POST", "/api/registry/publish", Some(publish))
        .await;
    let said = [
        "name",
        "description",
        "tags",
        "source_project_name",
        "note_count",
        "import_count",
        "is_remote",
    ];
    let said = said.map(|f| shown[f].clone());
    let expected = json!(["locks", "how to lock", ["db"], project.name, 1, 0, false]);
    assert_eq!((status, json!(said)), (201, expected));
    let page = |items: Value, total: usize| json!({"items": items, "total": total, "limit": 50, "offset": 0, "has_more": false});
    for (asked, found) in [
        ("", true),
        ("?query=LOCK", true),
        ("?tags=db,%20&min_trust=0", true),
        ("?query=nowhere", false),
        ("?tags=nowhere", false),
        ("?min_trust=1.1", false),
    ] {
        let found = if found {
            page(json!([shown]), 1)
        } else {
            page(json!([]), 0)
        };
        assert_eq!(
            api.get(&format!("/api/registry/search{asked}")).await,
            (200, found),
            "{asked}"
        );
    }
    let entry = format!("/api/registry/{}", shown["id"].as_str().unwrap());
    let (status, published) = api.get(&entry).await;
    assert_eq!(
        (status, &published["package"]["skill"]["name"]),
        (200, &json!("locks"))
    );
    assert_eq!(published["source_project_id"], json!(project.id));
    let asked = json!({"project_id": other.id, "conflict_strategy": "replace"});
    let (status, brought) = api
        .ask("POST", &format!("{entry}/import"), Some(asked))
        .await;
    assert_eq!((status, &brought["notes_created"]), (201, &json!(1)));
    assert_eq!(api.get(&entry).await.1["import_count"], 1);
    let (status, refused) = api
        .ask(
            "POST",
            &format!("{entry}/import"),
            Some(json!({"project_id": other.id})),
        )
        .await;
    assert!(
        status == 409
            && refused["error"]
                .as_str()
                .unwrap()
                .contains("already exists")
    );

    // What is not there, and what is of another.
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Published skill {nobody} not found"),
    );
    assert_eq!(api.get(&format!("/api/registry/{nobody}")).await, lost);
    let into = json!({"project_id": other.id});
    assert_eq!(
        api.ask(
            "POST",
            &format!("/api/registry/{nobody}/import"),
            Some(into)
        )
        .await,
        lost
    );
    for (skill, of, refused) in [
        (
            json!(nobody),
            project.id,
            error(StatusCode::NOT_FOUND, &format!("Skill {nobody} not found")),
        ),
        (
            locks["id"].clone(),
            other.id,
            error(
                StatusCode::BAD_REQUEST,
                &format!(
                    "Skill {} does not belong to project {}",
                    locks["id"].as_str().unwrap(),
                    other.id
                ),
            ),
        ),
    ] {
        let publish = json!({"skill_id": skill, "project_id": of});
        assert_eq!(
            api.ask("POST", "/api/registry/publish", Some(publish))
                .await,
            refused
        );
    }

    // A server that knows another shows what is there too, and brings it from there; it does without when it is mute.
    let far = shown_by_another(json!(published)).await;
    for (there, seen) in [(far, 2), ("http://127.0.0.1:1".into(), 1)] {
        let near = Arc::new(MockGraphStore::new());
        near.create_project(&other).await.unwrap();
        let mut state = mock_app_state_with_graph(near);
        Arc::get_mut(&mut state.config).unwrap().registry_remote_url = Some(there);
        let near = Api::over(state).await;
        let (_, mine) = near
            .ask(
                "POST",
                all,
                Some(json!({"project_id": other.id, "name": "mine"})),
            )
            .await;
        let publish = json!({"skill_id": mine["id"], "project_id": other.id});
        near.ask("POST", "/api/registry/publish", Some(publish))
            .await;
        let (status, both) = near.get("/api/registry/search").await;
        let far = both["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["is_remote"] == true);
        assert_eq!(
            (status, &both["total"], far.count()),
            (200, &json!(seen), seen - 1)
        );

        let entry = format!("{entry}/import");
        let (status, brought) = near
            .ask("POST", &entry, Some(json!({"project_id": other.id})))
            .await;
        match seen {
            2 => assert_eq!(
                (status, &brought["source_project"]),
                (201, &json!(project.name))
            ),
            _ => assert_eq!(status, 404),
        }
    }
}

/// Where another server shows a skill.
async fn shown_by_another(published: Value) -> String {
    let one = published.clone();
    let mut summary = published;
    for (field, value) in [("note_count", json!(1)), ("protocol_count", json!(0))] {
        summary[field] = value;
    }
    let page = json!({"items": [summary], "total": 1});
    let app = Router::new()
        .route("/api/registry/search", get(|| async move { Json(page) }))
        .route("/api/registry/{id}", get(|| async move { Json(one) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{at}")
}

/// What the API answers once it is so: some of it is computed behind the answer.
async fn until(api: &Api, uri: &str, so: impl Fn(&Value) -> bool) -> Value {
    for _ in 0..100 {
        let (status, said) = api.get(uri).await;
        assert_eq!(status, 200);
        if so(&said) {
            return said;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{uri} does not change")
}

#[tokio::test]
async fn the_protocols() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, other) = (test_project(), test_project_named("other"));
    graph.create_project(&project).await.unwrap();
    graph.create_project(&other).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/protocols";
    let one = |protocol: &Value| format!("{all}/{}", protocol["id"].as_str().unwrap());
    let of = |protocol: &Value, what: &str| format!("{}/{what}", one(protocol));
    let here = Some(project.id);

    // Made with its name, or with all that can be said, its states included.
    let (status, bare) = api
        .ask(
            "POST",
            all,
            Some(json!({"project_id": project.id, "name": "bare"})),
        )
        .await;
    let whole = json!({
        "id": bare["id"], "project_id": project.id, "name": "bare", "description": "", "skill_id": null,
        "entry_state": bare["entry_state"], "terminal_states": [], "protocol_category": "business",
        "trigger_mode": "manual", "trigger_config": null, "relevance_vector": null, "last_triggered_at": null,
        "created_at": bare["created_at"], "updated_at": bare["created_at"], "states": [], "transitions": [],
    });
    assert_eq!((status, &bare), (201, &whole));
    let says = json!({
        "name": "bare", "project_id": project.id, "category": "business", "states_count": 0, "transitions_count": 0,
    });
    api.told("protocol", "created", &bare["id"], says, here);
    let near =
        json!({"phase": 0.5, "structure": 0.5, "domain": 0.5, "resource": 0.5, "lifecycle": 0.5});
    let asked = json!({
        "project_id": project.id, "name": "sync", "description": "after a sync", "protocol_category": "system",
        "trigger_mode": "event", "trigger_config": {"events": ["post_sync"]}, "relevance_vector": near,
        "states": [
            {"name": "begin", "state_type": "start", "description": "first"},
            {"name": "work", "action": "do_it"},
            {"name": "end", "state_type": "terminal"},
        ],
    });
    let (status, sync) = api.ask("POST", all, Some(asked.clone())).await;
    let kept = [
        "description",
        "protocol_category",
        "trigger_mode",
        "relevance_vector",
    ];
    assert_eq!(status, 201);
    for said in kept {
        assert_eq!(sync[said], asked[said]);
    }
    assert_eq!(sync["trigger_config"]["events"], json!(["post_sync"]));
    let states = sync["states"].as_array().unwrap();
    assert_eq!((states.len(), &sync["entry_state"]), (3, &states[0]["id"]));
    assert_eq!(sync["terminal_states"], json!([states[2]["id"]]));
    let work = json!({
        "id": states[1]["id"], "protocol_id": sync["id"], "name": "work", "description": "", "action": "do_it",
        "state_type": "intermediate",
    });
    assert_eq!(states[1], work);
    let (_, read) = api.get(&one(&sync)).await;
    assert_eq!(
        (&read["name"], read["states"].as_array().unwrap().len()),
        (&json!("sync"), 3)
    );

    // What cannot be.
    let long = |n: usize| "x".repeat(n);
    for (said, why) in [
        (json!({"name": " "}), "name cannot be empty".to_string()),
        (
            json!({"name": long(201)}),
            "name too long (201 > 200 chars)".into(),
        ),
        (
            json!({"description": long(5001)}),
            "description too long (5001 > 5000 chars)".into(),
        ),
        (
            json!({"protocol_category": "whim"}),
            "Unknown protocol category: whim".into(),
        ),
        (
            json!({"trigger_mode": "whim"}),
            "Unknown trigger mode: whim".into(),
        ),
        (
            json!({"trigger_config": {"schedule": "whim"}}),
            "unsupported trigger_config.schedule 'whim': accepted values are hourly, daily, weekly"
                .into(),
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, &why);
        let mut made = json!({"project_id": project.id, "name": "refused"});
        for (field, value) in said.as_object().unwrap() {
            made[field] = value.clone();
        }
        assert_eq!(api.ask("POST", all, Some(made)).await, refused);
        assert_eq!(api.ask("PUT", &one(&bare), Some(said)).await, refused);
    }
    for (state, why) in [
        (json!({"name": " "}), "state name cannot be empty"),
        (
            json!({"name": "a", "state_type": "whim"}),
            "Unknown state type: whim",
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, why);
        let made = json!({"project_id": project.id, "name": "refused", "states": [state]});
        assert_eq!(api.ask("POST", all, Some(made)).await, refused);
        assert_eq!(
            api.ask("POST", &of(&bare, "states"), Some(state)).await,
            refused
        );
    }
    let taken = format!(
        "Protocol 'sync' already exists in this project (id: {})",
        sync["id"].as_str().unwrap()
    );
    let taken = error(StatusCode::CONFLICT, &taken);
    assert_eq!(api.ask("POST", all, Some(asked)).await, taken);
    assert_eq!(
        api.ask("PUT", &one(&bare), Some(json!({"name": "sync"})))
            .await,
        taken
    );
    let nobody = Uuid::new_v4();
    let nowhere = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nobody} not found"),
    );
    let there = json!({"project_id": nobody, "name": "lost"});
    assert_eq!(api.ask("POST", all, Some(there.clone())).await, nowhere);
    assert_eq!(api.ask("PUT", &one(&bare), Some(there)).await, nowhere);

    // How it goes can be told with its states, by their names. What cannot be read leaves nothing behind.
    let go = |from: &str, to: &str, trigger: &str| json!({"from_state": from, "to_state": to, "trigger": trigger});
    let walk = |way: Value| {
        json!({
            "project_id": project.id, "name": "walk", "transitions": [way],
            "states": [
                {"name": "begin", "state_type": "start", "prompt_fragment": "first", "available_tools": ["note"]},
                {"name": "end", "state_type": "terminal"},
            ],
        })
    };
    let mut unread = go("begin", "end", "go");
    unread["guard_expr"] = json!("whim");
    for (way, why) in [
        (go("begin", "end", " "), "trigger cannot be empty"),
        (
            go("nowhere", "end", "go"),
            "transition from_state 'nowhere' not found in states",
        ),
        (
            go("begin", "nowhere", "go"),
            "transition to_state 'nowhere' not found in states",
        ),
        (
            go("end", "begin", "go"),
            "Cannot add transition from terminal state 'end'",
        ),
        (unread, "guard_expr is not a valid guard"),
    ] {
        let (status, refused) = api.ask("POST", all, Some(walk(way))).await;
        assert!(
            status == 400 && refused["error"].as_str().unwrap().starts_with(why),
            "{refused}"
        );
    }
    let twins =
        json!({"project_id": project.id, "name": "walk", "states": [{"name": "a"}, {"name": "a"}]});
    let refused = error(StatusCode::BAD_REQUEST, "duplicate state names found");
    assert_eq!(api.ask("POST", all, Some(twins)).await, refused);
    let of_nobody = json!({"project_id": project.id, "name": "walk", "skill_id": nobody});
    let no_skill = error(StatusCode::NOT_FOUND, &format!("Skill {nobody} not found"));
    assert_eq!(api.ask("POST", all, Some(of_nobody)).await, no_skill);
    let (status, walks) = api
        .ask("POST", all, Some(walk(go("begin", "end", "go"))))
        .await;
    let way = ["from_state", "to_state", "trigger"].map(|f| walks["transitions"][0][f].clone());
    let ends = [0, 1].map(|i| walks["states"][i]["id"].clone());
    assert_eq!((status, json!(way)), (201, json!([ends[0], ends[1], "go"])));
    assert_eq!(walks["states"][0]["prompt_fragment"], "first");
    assert_eq!(api.ask("DELETE", &one(&walks), None).await.0, 204);

    // Those of a project.
    let names = |page: &Value| {
        let items = page["items"].as_array().unwrap().iter();
        let mut names: Vec<String> = items
            .map(|p| p["name"].as_str().unwrap().to_string())
            .collect();
        names.sort_unstable();
        names
    };
    let (status, both) = api.get(&format!("{all}?project_id={}", project.id)).await;
    assert_eq!(
        (status, names(&both), &both["total"]),
        (200, vec!["bare".into(), "sync".into()], &json!(2))
    );
    let of_system = format!("{all}?project_id={}&category=system&limit=1", project.id);
    assert_eq!(names(&api.get(&of_system).await.1), ["sync"]);
    let unknown = error(StatusCode::BAD_REQUEST, "Unknown protocol category: whim");
    assert_eq!(
        api.get(&format!("{all}?project_id={}&category=whim", project.id))
            .await,
        unknown
    );
    assert_eq!(api.get(all).await.0, 400);

    // What is told changes; the rest stays.
    let change = json!({"name": "steps", "description": "d", "trigger_mode": "auto", "protocol_category": "system"});
    let (status, steps) = api.ask("PUT", &one(&bare), Some(change)).await;
    let now = [
        "name",
        "description",
        "trigger_mode",
        "protocol_category",
        "entry_state",
    ]
    .map(|f| steps[f].clone());
    let expected = json!(["steps", "d", "auto", "system", bare["entry_state"]]);
    assert_eq!((status, json!(now)), (200, expected));
    let says = json!({"name": "steps", "project_id": project.id});
    api.told("protocol", "updated", &bare["id"], says, here);

    // It can go to another project, or to all of them: those who follow the one that it leaves hear of it too.
    for to in [json!(other.id), Value::Null, json!(project.id)] {
        let (status, moved) = api
            .ask("PUT", &one(&bare), Some(json!({"project_id": to})))
            .await;
        assert_eq!((status, &moved["project_id"]), (200, &to));
        api.told(
            "protocol",
            "updated",
            &bare["id"],
            json!({"name": "steps", "project_id": to}),
            None,
        );
        assert_eq!(api.get(&one(&bare)).await.1["project_id"], to);
    }

    // Its states, and how it goes from one to the next.
    let add = |name: &str, kind: &str| json!({"name": name, "state_type": kind});
    let mut asked = add("begin", "start");
    for (said, value) in [
        ("prompt_fragment", json!("first")),
        ("available_tools", json!(["note"])),
        ("forbidden_actions", json!(["push"])),
    ] {
        asked[said] = value;
    }
    let (status, begin) = api.ask("POST", &of(&bare, "states"), Some(asked)).await;
    let whole = json!({
        "id": begin["id"], "protocol_id": bare["id"], "name": "begin", "description": "", "action": null,
        "state_type": "start", "prompt_fragment": "first", "available_tools": ["note"], "forbidden_actions": ["push"],
    });
    assert_eq!((status, &begin), (201, &whole));
    api.said("protocol", "linked", &bare["id"], |e| {
        e["related"] == json!({"entity_type": "protocol", "entity_id": begin["id"]})
            && e["project_id"] == json!(project.id)
    });
    let inner = json!({"name": "inner", "sub_protocol_id": nobody});
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Protocol {nobody} not found"),
    );
    assert_eq!(
        api.ask("POST", &of(&bare, "states"), Some(inner)).await,
        lost
    );
    let (_, work) = api
        .ask("POST", &of(&bare, "states"), Some(json!({"name": "work"})))
        .await;
    let (_, end) = api
        .ask("POST", &of(&bare, "states"), Some(add("end", "terminal")))
        .await;
    let (_, now) = api.get(&one(&bare)).await;
    assert_eq!(
        (&now["entry_state"], &now["terminal_states"]),
        (&begin["id"], &json!([end["id"]]))
    );
    let (status, states) = api.get(&of(&bare, "states")).await;
    assert_eq!((status, states.as_array().unwrap().len()), (200, 3));

    let goes = |from: &Value, to: &Value, trigger: &str| go(id_of(from), id_of(to), trigger);
    api.since();
    let mut asked = goes(&begin, &work, "go");
    asked["guard"] = json!("when it can");
    asked["guard_expr"] = json!({"kind": "state_visited", "state": "begin"});
    let (status, first) = api
        .ask("POST", &of(&bare, "transitions"), Some(asked))
        .await;
    let whole = json!({
        "id": first["id"], "protocol_id": bare["id"], "from_state": begin["id"], "to_state": work["id"],
        "trigger": "go", "guard": "when it can", "guard_expr": {"kind": "state_visited", "state": "begin"},
    });
    assert_eq!((status, &first), (201, &whole));
    api.said("protocol", "linked", &bare["id"], |e| {
        e["related"] == json!({"entity_type": "protocol", "entity_id": first["id"]})
            && e["project_id"] == json!(project.id)
    });
    let (_, last) = api
        .ask(
            "POST",
            &of(&bare, "transitions"),
            Some(goes(&work, &end, "finish")),
        )
        .await;
    let (status, both) = api.get(&of(&bare, "transitions")).await;
    assert_eq!((status, both.as_array().unwrap().len()), (200, 2));
    let stranger = json!({"id": Uuid::new_v4()});
    let named = |state: &Value| state["id"].as_str().unwrap().to_string();
    let mut unread = goes(&begin, &work, "x");
    unread["guard_expr"] = json!("whim");
    for (asked, why) in [
        (
            goes(&begin, &work, " "),
            "trigger cannot be empty".to_string(),
        ),
        (
            goes(&begin, &work, &long(501)),
            "trigger too long (501 > 500 chars)".into(),
        ),
        (
            goes(&end, &work, "x"),
            "Cannot add transition from terminal state 'end'".into(),
        ),
        (
            goes(&work, &begin, "x"),
            "Cannot add transition to start state 'begin'".into(),
        ),
        (
            goes(&stranger, &work, "x"),
            format!("from_state {} not found in protocol", named(&stranger)),
        ),
        (
            goes(&work, &stranger, "x"),
            format!("to_state {} not found in protocol", named(&stranger)),
        ),
        (unread, "guard_expr is not a valid guard".into()),
    ] {
        let (status, refused) = api
            .ask("POST", &of(&bare, "transitions"), Some(asked))
            .await;
        assert!(
            status == 400 && refused["error"].as_str().unwrap().starts_with(&why),
            "{refused}"
        );
    }

    // The skill that it is for.
    api.since();
    let (_, skill) = api
        .ask(
            "POST",
            "/api/skills",
            Some(json!({"project_id": project.id, "name": "s"})),
        )
        .await;
    let link = json!({"skill_id": skill["id"]});
    let (status, linked) = api
        .ask("POST", &of(&bare, "link-skill"), Some(link.clone()))
        .await;
    assert_eq!((status, &linked["skill_id"]), (200, &skill["id"]));
    api.said("protocol", "linked", &bare["id"], |e| {
        e["related"] == json!({"entity_type": "skill", "entity_id": skill["id"]})
            && e["project_id"] == json!(project.id)
    });

    let of_nobody = Some(json!({"skill_id": nobody}));
    assert_eq!(
        api.ask("POST", &of(&bare, "link-skill"), of_nobody).await,
        no_skill
    );

    // What goes: a part of it through its own path alone, and a state with the ways that lead to it.
    api.since();
    let gone = |what: &str, it: &Value| {
        error(
            StatusCode::NOT_FOUND,
            &format!("{what} {} not found", named(it)),
        )
    };
    for (what, it, called) in [
        ("transitions", &last, "ProtocolTransition"),
        ("states", &work, "ProtocolState"),
    ] {
        let part = format!("{what}/{}", named(it));
        assert_eq!(
            api.ask("DELETE", &of(&sync, &part), None).await,
            gone(called, it)
        );
        assert_eq!(
            api.ask("DELETE", &of(&bare, &part), None).await,
            (204, Value::Null)
        );
        let told = api.since();
        let parts = if what == "states" {
            vec![it, &first]
        } else {
            vec![it]
        };
        for part in parts {
            let unlinked = told
                .iter()
                .filter(|e| e["action"] == "unlinked" && e["project_id"] == json!(project.id));
            let related = json!({"entity_type": "protocol", "entity_id": part["id"]});
            assert_eq!(
                unlinked.filter(|e| e["related"] == related).count(),
                1,
                "{told:#?}"
            );
        }
        assert_eq!(
            api.ask("DELETE", &of(&bare, &part), None).await,
            gone(called, it)
        );
    }
    assert_eq!(api.get(&of(&bare, "transitions")).await, (200, json!([])));
    let (_, again) = api
        .ask("POST", &of(&bare, "states"), Some(add("again", "start")))
        .await;
    for (it, entry, ends) in [
        (&again, &begin["id"], json!([end["id"]])),
        (&end, &begin["id"], json!([])),
    ] {
        assert_eq!(
            api.ask("DELETE", &of(&bare, &format!("states/{}", named(it))), None)
                .await
                .0,
            204
        );
        let (_, now) = api.get(&one(&bare)).await;
        assert_eq!(
            (&now["entry_state"], &now["terminal_states"]),
            (entry, &ends)
        );
    }
    api.since();
    assert_eq!(
        api.ask("DELETE", &one(&bare), None).await,
        (204, Value::Null)
    );
    api.told("protocol", "deleted", &bare["id"], Value::Null, here);
    let lost = gone("Protocol", &bare);
    let state = Some(json!({"name": "a"}));
    for (method, what, body) in [
        ("GET", one(&bare), None),
        ("PUT", one(&bare), Some(json!({}))),
        ("DELETE", one(&bare), None),
        ("GET", of(&bare, "states"), None),
        ("GET", of(&bare, "transitions"), None),
        (
            "DELETE",
            of(&bare, &format!("states/{}", named(&begin))),
            None,
        ),
        (
            "DELETE",
            of(&bare, &format!("transitions/{}", named(&first))),
            None,
        ),
        ("POST", of(&bare, "states"), state),
        (
            "POST",
            of(&bare, "transitions"),
            Some(goes(&begin, &work, "x")),
        ),
        ("POST", of(&bare, "link-skill"), Some(link)),
    ] {
        assert_eq!(api.ask(method, &what, body).await, lost, "{method} {what}");
    }
}

fn id_of(it: &Value) -> &str {
    it["id"].as_str().unwrap()
}

/// What makes a protocol at once: three states, how it goes from one to the next, and what is known of the second.
fn steps(project: Uuid, name: &str, note: Uuid) -> Value {
    json!({
        "project_id": project, "name": name, "description": "step by step", "category": "system",
        "notes": [{"note_id": note, "state_name": "work"}],
        "states": [
            {"name": "begin", "state_type": "start"},
            {"name": "work", "prompt_fragment": "with care", "available_tools": ["note"], "forbidden_actions": ["push"]},
            {"name": "end", "state_type": "terminal"},
        ],
        "transitions": [
            {"from_state": "begin", "to_state": "work", "trigger": "go"},
            {"from_state": "work", "to_state": "end", "trigger": "finish"},
        ],
        "triggers": [{"pattern_type": "regex", "pattern_value": "stepwise", "confidence_threshold": 0.6}],
    })
}

#[tokio::test]
async fn a_protocol_is_made_at_once_and_ranked() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let note = test_note(project.id, NoteType::Tip, "one step at a time");
    graph.create_note(&note).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/protocols";
    let compose = format!("{all}/compose");
    let here = Some(project.id);
    let asked = |change: Value| {
        let mut asked = steps(project.id, "steps", note.id);
        for (said, value) in change.as_object().unwrap() {
            asked[said] = value.clone();
        }
        asked
    };

    let call = json!({"project_id": project.id, "tool_name": "Grep", "tool_input": {"pattern": "stepwise"}});
    assert_eq!(
        api.ask("POST", "/api/hooks/activate", Some(call)).await.0,
        204
    );

    // Itself, its states, how it goes, and a skill that knows the notes.
    let (status, made) = api.ask("POST", &compose, Some(asked(json!({})))).await;
    let whole = json!({
        "protocol_id": made["protocol_id"], "skill_id": made["skill_id"], "states_created": 3,
        "transitions_created": 2, "notes_linked": 1,
    });
    assert_eq!((status, &made), (201, &whole));
    let says = json!({
        "name": "steps", "project_id": project.id, "skill_id": made["skill_id"], "states_created": 3,
        "transitions_created": 2, "notes_linked": 1, "composed": true,
    });
    let told = api.since();
    has_told(
        &told,
        "protocol",
        "created",
        &made["protocol_id"],
        &says,
        here,
    );
    let says = json!({"name": "Skill: steps", "project_id": project.id});
    has_told(&told, "skill", "created", &made["skill_id"], &says, here);
    // Its skill comes up at once, whatever the agents were given before.
    let call = json!({"project_id": project.id, "tool_name": "Grep", "tool_input": {"pattern": "stepwise"}});
    let (status, given) = api
        .ask("POST", "/api/hooks/activate", Some(call.clone()))
        .await;
    assert_eq!((status, &given["skill_id"]), (200, &made["skill_id"]));
    let at = format!("{all}/{}", made["protocol_id"].as_str().unwrap());
    let (_, read) = api.get(&at).await;
    let said = ["name", "description", "protocol_category", "skill_id"].map(|f| read[f].clone());
    assert_eq!(
        json!(said),
        json!(["steps", "step by step", "system", made["skill_id"]])
    );
    let states = read["states"].as_array().unwrap();
    let named = |name: &str| states.iter().find(|s| s["name"] == name).unwrap();
    assert_eq!(
        (&read["entry_state"], &read["terminal_states"][0]),
        (&named("begin")["id"], &named("end")["id"])
    );
    let work = ["prompt_fragment", "available_tools", "forbidden_actions"]
        .map(|f| named("work")[f].clone());
    assert_eq!(json!(work), json!(["with care", ["note"], ["push"]]));
    let mut goes: Vec<[Value; 3]> = read["transitions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| ["from_state", "trigger", "to_state"].map(|f| t[f].clone()))
        .collect();
    goes.sort_by_key(|t| t[1].as_str().unwrap().to_string());
    let [begin, work, end] = ["begin", "work", "end"].map(|name| named(name)["id"].clone());
    assert_eq!(
        goes,
        [
            [work.clone(), json!("finish"), end],
            [begin, json!("go"), work]
        ]
    );
    let skill = format!("/api/skills/{}", made["skill_id"].as_str().unwrap());
    let (_, known) = api.get(&skill).await;
    let said = ["name", "description", "status", "energy", "note_count"].map(|f| known[f].clone());
    assert_eq!(
        json!(said),
        json!(["Skill: steps", "step by step", "active", 0.8, 1])
    );

    // What cannot be: nothing of it is left behind, its skill neither.
    let taken = format!(
        "Protocol 'steps' already exists in this project (id: {})",
        made["protocol_id"].as_str().unwrap()
    );
    assert_eq!(
        api.ask("POST", &compose, Some(asked(json!({})))).await,
        error(StatusCode::CONFLICT, &taken)
    );
    let goes = |from: &str, to: &str| json!({"transitions": [{"from_state": from, "to_state": to, "trigger": "go"}]});
    let twice = json!({"from_state": "begin", "to_state": "work", "trigger": "go"});
    for (change, why) in [
        (json!({"name": " "}), "name cannot be empty"),
        (
            json!({"name": "x".repeat(201)}),
            "name too long (201 > 200 chars)",
        ),
        (
            json!({"states": [], "transitions": [], "notes": []}),
            "at least one state is required",
        ),
        (
            json!({"states": [{"name": "a"}, {"name": "a"}]}),
            "duplicate state names found",
        ),
        (
            goes("nowhere", "work"),
            "transition from_state 'nowhere' not found in states",
        ),
        (
            goes("work", "nowhere"),
            "transition to_state 'nowhere' not found in states",
        ),
        (
            json!({"notes": [{"note_id": note.id, "state_name": "nowhere"}]}),
            "note binding state_name 'nowhere' not found in states",
        ),
        (
            json!({"transitions": [twice, twice]}),
            "duplicate transition: from 'begin' with trigger 'go' appears multiple times",
        ),
        (
            json!({"transitions": [twice]}),
            "state 'end' is unreachable from the start state",
        ),
        (
            json!({"states": [{"name": "work", "state_type": "start"}], "transitions": []}),
            "protocol must have at least one terminal state",
        ),
        (
            json!({"category": "whim"}),
            "Unknown protocol category: whim",
        ),
        (
            json!({"description": "x".repeat(5001)}),
            "description too long (5001 > 5000 chars)",
        ),
        (
            json!({"states": [{"name": " "}]}),
            "state name cannot be empty",
        ),
        (
            json!({"states": [{"name": "a", "state_type": "whim"}]}),
            "Unknown state type: whim",
        ),
        (
            json!({"transitions": [{"from_state": "begin", "to_state": "work", "trigger": ""}]}),
            "trigger cannot be empty",
        ),
        (
            json!({"transitions": [{"from_state": "begin", "to_state": "work", "trigger": "go", "guard_expr": "whim"}]}),
            "guard_expr is not a valid guard",
        ),
        (
            goes("work", "begin"),
            "Cannot add transition to start state 'begin'",
        ),
        (
            json!({"triggers": [{"pattern_type": "regex", "pattern_value": "[a", "confidence_threshold": 0.6}]}),
            "triggers[0]: invalid regex '[a'",
        ),
    ] {
        let mut asked = asked(change);
        if asked["name"] == "steps" {
            asked["name"] = json!("refused");
        }
        let (status, refused) = api.ask("POST", &compose, Some(asked)).await;
        assert!(
            status == 400 && refused["error"].as_str().unwrap().contains(why),
            "{refused}"
        );
    }
    let nobody = Uuid::new_v4();
    for (change, called) in [
        (
            json!({"notes": [{"note_id": nobody, "state_name": "work"}]}),
            "Note",
        ),
        (json!({"project_id": nobody}), "Project"),
        (
            json!({"states": [{"name": "work", "sub_protocol_id": nobody}]}),
            "Protocol",
        ),
    ] {
        let mut asked = asked(change);
        asked["name"] = json!("refused");
        let lost = error(
            StatusCode::NOT_FOUND,
            &format!("{called} {nobody} not found"),
        );
        assert_eq!(api.ask("POST", &compose, Some(asked)).await, lost);
    }
    for there in ["skills", "protocols"] {
        assert_eq!(
            api.get(&format!("/api/{there}?project_id={}", project.id))
                .await
                .1["total"],
            1,
            "{there}"
        );
    }

    // What is wrong in those that are there. One of every project counts once.
    let bare = json!({"project_id": project.id, "name": "bare", "states": [{"name": "a", "state_type": "start"}, {"name": "b"}]});
    let (_, bare) = api.ask("POST", all, Some(bare)).await;
    let bare_at = format!("{all}/{}", bare["id"].as_str().unwrap());
    api.ask("PUT", &bare_at, Some(json!({"project_id": null})))
        .await;
    graph
        .create_project(&test_project_named("another"))
        .await
        .unwrap();
    for uri in [
        format!("{all}/validate?project_id={}", project.id),
        format!("{all}/validate"),
    ] {
        let expected = json!({
            "total_validated": 2, "invalid_count": 1, "valid_count": 1, "invalid_protocols": [{
                "protocol_id": bare["id"], "protocol_name": "bare", "project_id": null,
                "violations": [{"type": "no_terminal_state"}, {"type": "unreachable_state", "state": "b"}],
            }],
        });
        assert_eq!(api.get(&uri).await, (200, expected));
    }

    // Which of them a moment asks for: told, or read in a plan.
    let route = format!("{all}/route?project_id={}", project.id);
    let told = "phase=planning&domain=0.9&resource=2&structure=0.1&lifecycle=0";
    let (status, ranked) = api.get(&format!("{route}&{told}")).await;
    let context =
        json!({"phase": 0.25, "structure": 0.1, "domain": 0.9, "resource": 1.0, "lifecycle": 0.0});
    assert_eq!(
        (status, &ranked["context"], &ranked["total_evaluated"]),
        (200, &context, &json!(2))
    );
    let first = &ranked["results"][0];
    assert_eq!(
        (
            &first["affinity"]["score"],
            first["affinity"]["dimensions"].as_array().unwrap().len()
        ),
        (&json!(0.62), 5)
    );
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    let mut done = test_task();
    done.status = TaskStatus::Completed;
    done.affected_files = vec!["a.rs".into(), "b.rs".into()];
    graph.create_task(plan.id, &done).await.unwrap();
    graph.create_task(plan.id, &test_task()).await.unwrap();
    let (_, ranked) = api
        .get(&format!("{route}&plan_id={}&phase=review", plan.id))
        .await;
    assert_eq!(
        (&ranked["context"]["phase"], &ranked["context"]["lifecycle"]),
        (&json!(0.75), &json!(0.5))
    );
    assert!(ranked["context"]["structure"].as_f64().unwrap() > 0.0);
    let no_plan = error(StatusCode::NOT_FOUND, &format!("Plan {nobody} not found"));
    assert_eq!(api.get(&format!("{route}&plan_id={nobody}")).await, no_plan);
    let (_, of_all) = api.get(&format!("{all}/route?project_id={nobody}")).await;
    assert_eq!(
        (
            &of_all["results"][0]["protocol_name"],
            &of_all["total_evaluated"]
        ),
        (&json!("bare"), &json!(1))
    );

    let simulate = format!("{all}/simulate");
    let middle =
        json!({"phase": 0.5, "structure": 0.5, "domain": 0.5, "resource": 0.5, "lifecycle": 0.5});
    let asked = json!({"protocol_id": made["protocol_id"], "context": middle});
    let (status, alike) = api.ask("POST", &simulate, Some(asked)).await;
    let said = (
        &alike["score"],
        &alike["would_activate"],
        &alike["context_used"],
    );
    assert_eq!((status, said), (200, (&json!(1.0), &json!(true), &middle)));
    let asked = json!({"protocol_id": made["protocol_id"], "plan_id": plan.id});
    let (_, planned) = api.ask("POST", &simulate, Some(asked)).await;
    assert_eq!(
        (
            &planned["context_used"]["lifecycle"],
            &planned["context_used"]["resource"]
        ),
        (&json!(0.5), &json!(1.0))
    );
    let (_, usual) = api
        .ask(
            "POST",
            &simulate,
            Some(json!({"protocol_id": made["protocol_id"]})),
        )
        .await;
    // As it goes on the wire: `0.9500000000000001`, which is read as such.
    assert!((usual["score"].as_f64().unwrap() - 0.95).abs() < 1e-9);
    assert_eq!(usual["dimensions"].as_array().unwrap().len(), 5);
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Protocol {nobody} not found"),
    );
    assert_eq!(
        api.ask("POST", &simulate, Some(json!({"protocol_id": nobody})))
            .await,
        lost
    );
    let asked = json!({"protocol_id": made["protocol_id"], "plan_id": nobody});
    assert_eq!(api.ask("POST", &simulate, Some(asked)).await, no_plan);
}

#[tokio::test]
async fn a_protocol_runs() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let note = test_note(project.id, NoteType::Tip, "one step at a time");
    graph.create_note(&note).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/protocols";
    let (_, made) = api
        .ask(
            "POST",
            &format!("{all}/compose"),
            Some(steps(project.id, "steps", note.id)),
        )
        .await;
    let protocol = &made["protocol_id"];
    let its = format!("{all}/{}/runs", protocol.as_str().unwrap());
    let (_, states) = api
        .get(&format!("{all}/{}/states", protocol.as_str().unwrap()))
        .await;
    let state = |name: &str| {
        states
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == name)
            .unwrap()["id"]
            .clone()
    };
    let one = |run: &Value| format!("{all}/runs/{}", run["id"].as_str().unwrap());
    let of = |run: &Value, what: &str| format!("{}/{what}", one(run));
    api.since();

    // One at a time.
    let plan = Uuid::new_v4();
    let (status, run) = api.ask("POST", &its, Some(json!({"plan_id": plan}))).await;
    let begun = &run["started_at"];
    let whole = json!({
        "id": run["id"], "protocol_id": protocol, "plan_id": plan, "task_id": null, "current_state": state("begin"),
        "states_visited": [{"state_id": state("begin"), "state_name": "begin", "entered_at": begun, "trigger": null}],
        "status": "running", "started_at": begun, "completed_at": null, "error": null, "triggered_by": "manual",
        "depth": 0, "version": 0, "runner_managed": false,
    });
    assert_eq!((status, &run), (201, &whole));
    let says =
        json!({"protocol_id": protocol, "current_state": state("begin"), "status": "running"});
    let here = json!(project.id);
    api.said("protocol_run", "created", &run["id"], |e| {
        e["payload"] == says && e["project_id"] == here
    });
    let busy = format!(
        "Skipped: concurrent run already running for protocol {}",
        protocol.as_str().unwrap()
    );
    assert_eq!(
        api.ask("POST", &its, Some(json!({}))).await,
        error(StatusCode::CONFLICT, &busy)
    );
    let mut read = run.clone();
    read["children_count"] = json!(0);
    assert_eq!(api.get(&one(&run)).await, (200, read));
    assert_eq!(api.get(&of(&run, "children")).await, (200, json!([])));
    let mut tree = run.clone();
    tree["children"] = json!([]);
    assert_eq!(api.get(&of(&run, "tree")).await, (200, tree));

    // From a state to the next: what does not apply is told, and it stays where it is.
    let fire = |trigger: &str| Some(json!({"trigger": trigger}));
    let (status, stays) = api.ask("POST", &of(&run, "transition"), fire("fly")).await;
    let why = "No transition found from state begin with trigger 'fly' (it can: go)";
    let expected = json!({
        "success": false, "current_state": state("begin"), "current_state_name": "begin", "run_completed": false,
        "status": "running", "error": why,
    });
    assert_eq!((status, &stays), (200, &expected));
    for (trigger, name, ends, now) in [
        ("go", "work", false, "running"),
        ("finish", "end", true, "completed"),
    ] {
        let (status, goes) = api
            .ask("POST", &of(&run, "transition"), fire(trigger))
            .await;
        let expected = json!({
            "success": true, "current_state": state(name), "current_state_name": name, "run_completed": ends,
            "status": now, "error": null,
        });
        assert_eq!((status, &goes), (200, &expected));
        api.said("protocol_run", "updated", &run["id"], |e| {
            let said = [
                "trigger",
                "current_state",
                "current_state_name",
                "run_completed",
                "status",
            ];
            let said = json!(said.map(|f| e["payload"][f].clone()));
            let of = (&e["payload"]["protocol_id"], &e["project_id"]);
            said == json!([trigger, state(name), name, ends, now]) && of == (protocol, &here)
        });
        if !ends {
            let done = json!({"state_name": "work", "sub_action": "a", "processed": 1, "total": 2, "elapsed_ms": 5});
            assert_eq!(
                api.ask("POST", &of(&run, "progress"), Some(done)).await,
                (202, Value::Null)
            );
            let says = json!({
                "run_id": run["id"], "state_name": "work", "sub_action": "a", "processed": 1, "total": 2,
                "display": "1/2", "elapsed_ms": 5,
            });
            api.said("protocol_run", "progress", &run["id"], |e| {
                e["payload"] == says && e["project_id"] == here
            });
        }
    }
    let (_, late) = api
        .ask("POST", &of(&run, "transition"), fire("finish"))
        .await;
    let why = "Run is not active (status: completed). Cannot fire transition.";
    assert_eq!(
        (&late["success"], &late["error"]),
        (&json!(false), &json!(why))
    );
    let ended = run["id"].as_str().unwrap();
    for (what, why) in [
        (
            "cancel",
            format!("Cannot cancel run {ended} — status is already: completed"),
        ),
        (
            "fail",
            format!("Cannot fail run {ended} — status is already: completed"),
        ),
        (
            "progress",
            "Cannot report progress on a completed run".into(),
        ),
    ] {
        let body = json!({"state_name": "work", "sub_action": "a", "processed": 1, "total": 2});
        let refused = api.ask("POST", &of(&run, what), Some(body)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, &why));
    }

    // Ended before its end.
    let mut ended = vec![json!(run["id"])];
    for (what, body, says) in [
        ("cancel", json!({}), json!({"status": "cancelled"})),
        (
            "fail",
            json!({"error": "no disk"}),
            json!({"status": "failed", "error": "no disk"}),
        ),
        (
            "fail",
            json!({}),
            json!({"status": "failed", "error": "Unknown error"}),
        ),
    ] {
        let (_, run) = api.ask("POST", &its, Some(json!({}))).await;
        let (status, now) = api.ask("POST", &of(&run, what), Some(body)).await;
        let error = says.get("error").unwrap_or(&Value::Null);
        assert_eq!(
            (status, &now["status"], &now["error"]),
            (200, &says["status"], error)
        );
        assert!(now["completed_at"].is_string());
        api.said("protocol_run", "updated", &run["id"], |e| {
            let said = says
                .as_object()
                .unwrap()
                .iter()
                .all(|(said, value)| e["payload"][said] == *value);
            said && (&e["payload"]["protocol_id"], &e["project_id"]) == (protocol, &here)
        });
        ended.push(run["id"].clone());
    }

    // Those of a protocol, and all of them.
    let ids = |page: &Value| {
        let mut ids: Vec<String> = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect();
        ids.sort_unstable();
        ids
    };
    let mut every: Vec<String> = ended
        .iter()
        .map(|id| id.as_str().unwrap().to_string())
        .collect();
    every.sort_unstable();
    for (uri, found) in [
        (its.clone(), every.clone()),
        (
            format!("{its}?status=cancelled"),
            vec![ended[1].as_str().unwrap().to_string()],
        ),
        (format!("{all}/runs"), every.clone()),
        (
            format!("{all}/runs?status=%20&project_id={}", project.id),
            every.clone(),
        ),
        (
            format!("{all}/runs?status=completed"),
            vec![ended[0].as_str().unwrap().to_string()],
        ),
        (format!("{all}/runs?status=running"), vec![]),
        (format!("{all}/runs?project_id={}", Uuid::new_v4()), vec![]),
    ] {
        let (status, page) = api.get(&uri).await;
        assert_eq!(
            (status, ids(&page), &page["total"]),
            (200, found.clone(), &json!(found.len())),
            "{uri}"
        );
    }
    let (_, page) = api.get(&format!("{all}/runs?limit=3&offset=1")).await;
    let said = ["limit", "offset", "total", "has_more"].map(|f| page[f].clone());
    assert_eq!(
        (json!(said), ids(&page).len()),
        (json!([3, 1, 4, false]), 3)
    );
    let unknown = error(StatusCode::BAD_REQUEST, "Invalid run status: whim");
    assert_eq!(api.get(&format!("{all}/runs?status=whim")).await, unknown);
    assert_eq!(api.get(&format!("{its}?status=whim")).await, unknown);

    // What goes, and what is not there.
    assert_eq!(
        api.ask("DELETE", &one(&run), None).await,
        (204, Value::Null)
    );
    api.told(
        "protocol_run",
        "deleted",
        &run["id"],
        Value::Null,
        Some(project.id),
    );
    let id = run["id"].as_str().unwrap();
    for (method, what, body) in [
        ("GET", "", None),
        ("GET", "/tree", None),
        ("GET", "/children", None),
        ("DELETE", "", None),
        (
            "POST",
            "/progress",
            Some(json!({"state_name": "a", "sub_action": "a", "processed": 0, "total": 0})),
        ),
        ("POST", "/cancel", Some(json!({}))),
        ("POST", "/fail", Some(json!({}))),
        ("POST", "/transition", fire("go")),
    ] {
        let (status, refused) = api.ask(method, &format!("{}{what}", one(&run)), body).await;
        let why = refused["error"].as_str().unwrap();
        assert!(
            status == 404 && why.starts_with("ProtocolRun") && why.contains(id),
            "{method} {what}: {why}"
        );
    }
    let nobody = Uuid::new_v4();
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Protocol not found: {nobody}"),
    );
    assert_eq!(
        api.ask("POST", &format!("{all}/{nobody}/runs"), Some(json!({})))
            .await,
        lost
    );
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Protocol {nobody} not found"),
    );
    assert_eq!(api.get(&format!("{all}/{nobody}/runs")).await, lost);
}

/// A state of a protocol can be another protocol: its run goes with that of the first.
#[tokio::test]
async fn a_protocol_runs_in_another() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let note = test_note(project.id, NoteType::Tip, "one step at a time");
    graph.create_note(&note).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/protocols";
    let compose = format!("{all}/compose");
    let (_, inner) = api
        .ask("POST", &compose, Some(steps(project.id, "inner", note.id)))
        .await;
    let mut asked = steps(project.id, "outer", note.id);
    asked["states"][1]["sub_protocol_id"] = inner["protocol_id"].clone();
    asked["transitions"][1]["trigger"] = json!("child_completed");
    let (_, outer) = api.ask("POST", &compose, Some(asked)).await;
    let its = format!("{all}/{}/runs", outer["protocol_id"].as_str().unwrap());
    let of = |run: &Value, what: &str| format!("{all}/runs/{}{what}", run.as_str().unwrap());
    let fire = |trigger: &str| Some(json!({"trigger": trigger}));

    let (_, run) = api.ask("POST", &its, Some(json!({}))).await;
    let run = &run["id"];
    let (_, goes) = api.ask("POST", &of(run, "/transition"), fire("go")).await;
    let child = &goes["child_run_id"];
    let (_, read) = api.get(&of(child, "")).await;
    let said = ["parent_run_id", "protocol_id", "depth", "status"].map(|f| read[f].clone());
    assert_eq!(
        json!(said),
        json!([run, inner["protocol_id"], 1, "running"])
    );
    assert_eq!(api.get(&of(run, "")).await.1["children_count"], 1);
    let (_, children) = api.get(&of(run, "/children")).await;
    assert_eq!(children[0]["id"], *child);
    let (_, tree) = api.get(&of(run, "/tree")).await;
    assert_eq!((&tree["id"], &tree["children"][0]["id"]), (run, child));

    // It ends: the one that it goes with goes on.
    api.ask("POST", &of(child, "/transition"), fire("go")).await;
    api.since();
    let (_, ends) = api
        .ask("POST", &of(child, "/transition"), fire("finish"))
        .await;
    let done = json!({
        "parent_run_id": run, "child_run_id": child, "protocol_id": inner["protocol_id"], "status": "completed",
    });
    assert_eq!(
        (&ends["run_completed"], &ends["child_completion"]),
        (&json!(true), &done)
    );
    let told = api.since();
    let says = json!({
        "event": "child_completed", "parent_run_id": run, "child_run_id": child, "protocol_id": inner["protocol_id"],
        "child_status": "completed",
    });
    assert!(
        told.iter()
            .any(|e| e["entity_id"] == *run && e["payload"] == says),
        "{told:#?}"
    );
    // Where that leaves the other is told as well.
    let goes_on = |told: &[Value], status: &str, trigger: &str| {
        let of_it = told
            .iter()
            .filter(|e| e["entity_id"] == *run && e["project_id"] == json!(project.id));
        let said = ["protocol_id", "status", "trigger", "run_completed"];
        let mut said = of_it.map(|e| json!(said.map(|f| e["payload"][f].clone())));
        said.any(|said| said == json!([outer["protocol_id"], status, trigger, true]))
    };
    assert!(goes_on(&told, "completed", "child_completed"), "{told:#?}");
    assert_eq!(api.get(&of(run, "")).await.1["status"], "completed");

    // It fails: so does the other.
    let (_, run) = api.ask("POST", &its, Some(json!({}))).await;
    let run = &run["id"];
    let (_, goes) = api.ask("POST", &of(run, "/transition"), fire("go")).await;
    let child = &goes["child_run_id"];
    api.since();
    let (status, _) = api
        .ask(
            "POST",
            &of(child, "/fail"),
            Some(json!({"error": "no disk"})),
        )
        .await;
    assert_eq!(status, 200);
    let told = api.since();
    let says = json!({
        "event": "child_failed", "parent_run_id": run, "child_run_id": child, "protocol_id": inner["protocol_id"],
        "child_status": "failed",
    });
    assert!(
        told.iter()
            .any(|e| e["entity_id"] == *run && e["payload"] == says),
        "{told:#?}"
    );
    let stopped = told
        .iter()
        .filter(|e| e["entity_id"] == *run && e["payload"]["status"] == "failed");
    assert_eq!(stopped.count(), 1, "{told:#?}");
    let (_, now) = api.get(&of(run, "")).await;
    let why = format!("Child run failed: {}", child.as_str().unwrap());
    assert_eq!(
        (&now["status"], &now["error"]),
        (&json!("failed"), &json!(why))
    );

    // One can be told to go with another, once: not in itself.
    let (_, run) = api
        .ask("POST", &its, Some(json!({"plan_id": Uuid::new_v4()})))
        .await;
    let with = |parent: &Value| Some(json!({"parent_run_id": parent}));
    let inner = format!("{all}/{}/runs", inner["protocol_id"].as_str().unwrap());
    let (status, child) = api.ask("POST", &inner, with(&run["id"])).await;
    let said = ["parent_run_id", "plan_id", "depth"].map(|f| child[f].clone());
    assert_eq!(
        (status, json!(said)),
        (201, json!([run["id"], run["plan_id"], 1]))
    );
    let (status, refused) = api.ask("POST", &its, with(&child["id"])).await;
    assert!(
        status == 400
            && refused["error"]
                .as_str()
                .unwrap()
                .starts_with("Cycle detected"),
        "{refused}"
    );
    let nobody = json!(Uuid::new_v4());
    let lost = format!("ProtocolRun {} not found", nobody.as_str().unwrap());
    assert_eq!(
        api.ask("POST", &inner, with(&nobody)).await,
        error(StatusCode::NOT_FOUND, &lost)
    );
}

#[tokio::test]
async fn the_rfcs() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/rfcs";
    let one = |rfc: &Value| format!("{all}/{}", rfc["id"].as_str().unwrap());
    let go = |action: &str| Some(json!({"action": action}));
    let why = json!([{"title": "Why", "content": "it is slow"}, {"title": "How", "content": "with a cache"}]);

    // Written, listed, read: a note, which says where it stands.
    let asked = json!({"title": "A cache", "sections": why, "importance": "high", "tags": ["perf"], "project_id": project.id});
    let (status, rfc) = api.ask("POST", all, Some(asked)).await;
    let whole = json!({
        "id": rfc["id"], "title": "A cache", "status": "draft", "importance": "high", "sections": why,
        "protocol_run_id": null, "current_state": null, "created_at": rfc["created_at"], "updated_at": null,
        "created_by": "api", "tags": ["perf"],
        // Its life has yet to begin: these are the steps that would begin it.
        "available_transitions": [
            {"trigger": "propose", "target_state": "proposed", "guard": null},
            {"trigger": "supersede", "target_state": "superseded", "guard": null},
        ],
    });
    assert_eq!((status, &rfc), (201, &whole));
    api.said("note", "created", &rfc["id"], |e| {
        e["project_id"] == json!(project.id)
    });
    assert_eq!(api.get(&one(&rfc)).await, (200, whole.clone()));
    let (_, bare) = api
        .ask("POST", all, Some(json!({"title": "Bare", "sections": []})))
        .await;
    assert_eq!(
        (&bare["importance"], &bare["tags"]),
        (&json!("medium"), &json!([]))
    );
    let none = Value::Null;
    assert_eq!(bare["available_transitions"], none, "no project, no life");
    let titles = |page: &Value| {
        let mut titles: Vec<String> = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["title"].as_str().unwrap().to_string())
            .collect();
        titles.sort_unstable();
        titles
    };
    for (asked, found) in [
        ("", vec!["A cache", "Bare"]),
        ("?importance=high", vec!["A cache"]),
        ("?status=draft", vec!["A cache", "Bare"]),
        ("?status=accepted", vec![]),
        ("?status=&importance=medium", vec!["Bare"]),
        ("?search=CACHE", vec!["A cache"]),
        ("?search=slow", vec!["A cache"]),
        ("?search=Perf", vec!["A cache"]),
        ("?search=bar&status=draft", vec!["Bare"]),
        // The name of a field of the note is not a word of what it says.
        ("?search=sections", vec![]),
        (&format!("?project_id={}", project.id), vec!["A cache"]),
    ] {
        let (status, page) = api.get(&format!("{all}{asked}")).await;
        assert_eq!(
            (status, titles(&page), &page["total"]),
            (
                200,
                found.iter().map(|t| t.to_string()).collect(),
                &json!(found.len())
            ),
            "{asked}"
        );
    }
    for looked_for in ["", "&search=a"] {
        let page = format!("{all}?limit=1&offset=1{looked_for}");
        let (_, page) = api.get(&page).await;
        let said = ["limit", "offset", "total", "has_more"].map(|f| page[f].clone());
        assert_eq!(
            (json!(said), page["items"].as_array().unwrap().len()),
            (json!([1, 1, 2, false]), 1)
        );
    }
    // A list says what can come next of each when it is asked for it, and as one alone does.
    let next = |page: &Value, title: &str| {
        let rfcs = page["items"].as_array().unwrap();
        let rfc = rfcs.iter().find(|it| it["title"] == title).unwrap();
        rfc.get("available_transitions").cloned()
    };
    let (_, page) = api.get(&format!("{all}?transitions=true")).await;
    let expected = Some(whole["available_transitions"].clone());
    assert_eq!(
        (next(&page, "A cache"), next(&page, "Bare")),
        (expected, None)
    );
    let (_, page) = api.get(all).await;
    assert_eq!(next(&page, "A cache"), None);

    // What is told changes.
    let how = json!([{"title": "How", "content": "with two"}]);
    for (change, now) in [
        (
            json!({"title": "Two caches"}),
            json!(["Two caches", why, "high", ["perf"]]),
        ),
        (
            json!({"sections": how, "importance": "low"}),
            json!(["Two caches", how, "low", ["perf"]]),
        ),
        (
            json!({"tags": ["io"]}),
            json!(["Two caches", how, "low", ["io"]]),
        ),
    ] {
        let (status, changed) = api.ask("PATCH", &one(&rfc), Some(change)).await;
        let said = ["title", "sections", "importance", "tags"].map(|f| changed[f].clone());
        assert_eq!(
            (status, json!(said), &changed["status"]),
            (200, now, &json!("draft"))
        );
        assert_eq!(api.get(&one(&rfc)).await.1["title"], "Two caches");
        api.said("note", "updated", &rfc["id"], |e| {
            e["project_id"] == json!(project.id)
        });
    }

    // What says nothing, or nothing that is known, is refused, and nothing is written.
    let written = |what: Value| {
        let mut rfc = json!({"title": "x", "sections": [], "project_id": project.id});
        rfc.as_object_mut()
            .unwrap()
            .extend(what.as_object().unwrap().clone());
        Some(rfc)
    };
    let nowhere = Uuid::new_v4();
    let empty = "title cannot be empty";
    let whim = "Unknown importance level: whim";
    let at = one(&rfc);
    for (method, at, body, status, why) in [
        (
            "POST",
            all,
            written(json!({"title": " "})),
            StatusCode::BAD_REQUEST,
            empty,
        ),
        (
            "POST",
            all,
            written(json!({"importance": "whim"})),
            StatusCode::BAD_REQUEST,
            whim,
        ),
        (
            "POST",
            all,
            written(json!({"project_id": nowhere})),
            StatusCode::NOT_FOUND,
            &format!("Project {nowhere} not found"),
        ),
        (
            "PATCH",
            &at,
            Some(json!({"title": ""})),
            StatusCode::BAD_REQUEST,
            empty,
        ),
        (
            "PATCH",
            &at,
            Some(json!({"importance": "whim"})),
            StatusCode::BAD_REQUEST,
            whim,
        ),
        (
            "GET",
            &format!("{all}?importance=whim"),
            None,
            StatusCode::BAD_REQUEST,
            whim,
        ),
    ] {
        assert_eq!(api.ask(method, at, body).await, error(status, why));
    }
    assert_eq!(api.get(all).await.1["total"], 2);
    assert_eq!(api.since(), Vec::<Value>::new());

    // One that was written as a note has its title in its first heading, or none, and keeps what it says.
    let write =
        |content: &str| json!({"project_id": project.id, "note_type": "rfc", "content": content});
    for (content, title) in [
        ("# RFC — Locks\n\nWhy", "Locks"),
        ("Why\n## RFC: Locks\nHow", "Locks"),
        ("## Fewer locks", "Fewer locks"),
        ("no heading", "Untitled RFC"),
    ] {
        let (_, note) = api.ask("POST", "/api/notes", Some(write(content))).await;
        let (status, read) = api.get(&one(&note)).await;
        let sections = json!([{"title": "Content", "content": content}]);
        assert_eq!(
            (status, &read["title"], &read["sections"]),
            (200, &json!(title), &sections)
        );
        let (_, page) = api
            .get(&format!("{all}?status=draft&project_id={}", project.id))
            .await;
        assert_eq!(page["total"], 2);
        let (_, renamed) = api
            .ask("PATCH", &one(&note), Some(json!({"title": "No lock"})))
            .await;
        assert_eq!(
            (&renamed["title"], &renamed["sections"]),
            (&json!("No lock"), &sections)
        );
        assert_eq!(api.ask("DELETE", &one(&note), None).await.0, 204);
    }

    // It lives: each step says what can come next. The protocol of its life is made with the first one.
    api.since();
    let (status, proposed) = api
        .ask("POST", &format!("{}/transition", one(&rfc)), go("propose"))
        .await;
    let run = proposed["protocol_run_id"].clone();
    assert_eq!(
        (status, &proposed["status"], &proposed["current_state"]),
        (200, &json!("proposed"), &json!("proposed"))
    );
    assert_eq!(proposed["tags"], json!(["io"]));
    let told = api.since();
    has_said(&told, "protocol_run", "updated", &run, |e| {
        let said = ["status", "trigger", "run_completed"].map(|f| e["payload"][f].clone());
        json!(said) == json!(["running", "propose", false]) && e["project_id"] == json!(project.id)
    });
    assert!(
        told.iter()
            .any(|e| e["entity_id"] == rfc["id"] && e["action"] == "updated"),
        "{told:#?}"
    );
    assert_eq!(api.get(&one(&rfc)).await, (200, proposed.clone()));
    let mut next: Vec<[Value; 3]> = proposed["available_transitions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| ["trigger", "target_state", "guard"].map(|f| t[f].clone()))
        .collect();
    next.sort_by_key(|t| t[0].as_str().unwrap().to_string());
    let expected = json!([
        ["reject", "rejected", null],
        ["submit_review", "under_review", null],
        ["supersede", "superseded", null]
    ]);
    assert_eq!(json!(next), expected);
    let (_, page) = api.get(&format!("{all}?status=proposed")).await;
    assert_eq!(
        (titles(&page), &page["items"][0]["current_state"]),
        (vec!["Two caches".to_string()], &json!("proposed"))
    );
    assert_eq!(page["items"][0].get("available_transitions"), None);
    let (status, refused) = api
        .ask("POST", &format!("{}/transition", one(&rfc)), go("fly"))
        .await;
    let can = "No transition found from state proposed with trigger 'fly' (it can: reject, submit_review, supersede)";
    assert_eq!((status, refused), error(StatusCode::BAD_REQUEST, can));
    for (action, state) in [
        ("submit_review", "under_review"),
        ("revise", "draft"),
        ("propose", "proposed"),
        ("submit_review", "under_review"),
        ("accept", "accepted"),
        ("start_planning", "planning"),
        ("start_work", "in_progress"),
        ("replan", "planning"),
        ("start_work", "in_progress"),
        ("complete", "implemented"),
    ] {
        let (status, now) = api
            .ask("POST", &format!("{}/transition", one(&rfc)), go(action))
            .await;
        let said = (
            &now["current_state"],
            &now["status"],
            &now["protocol_run_id"],
        );
        assert_eq!(
            (status, said),
            (200, (&json!(state), &json!(state), &run)),
            "{action}"
        );
    }
    let (_, done) = api.get(&one(&rfc)).await;
    assert_eq!(
        (&done["status"], done.get("available_transitions")),
        (&json!("implemented"), None)
    );
    let late = api
        .ask(
            "POST",
            &format!("{}/transition", one(&rfc)),
            go("supersede"),
        )
        .await;
    let ended = "Run is not active (status: completed). Cannot fire transition.";
    assert_eq!(late, error(StatusCode::BAD_REQUEST, ended));
    let nowhere = api
        .ask("POST", &format!("{}/transition", one(&bare)), go("propose"))
        .await;
    let homeless = "RFC has no project_id — cannot find rfc-lifecycle protocol";
    assert_eq!(nowhere, error(StatusCode::BAD_REQUEST, homeless));

    // What goes, and what is no RFC.
    assert_eq!(
        api.ask("DELETE", &one(&rfc), None).await,
        (204, Value::Null)
    );
    let (_, tip) = api
        .ask(
            "POST",
            "/api/notes",
            Some(json!({"project_id": project.id, "note_type": "tip", "content": "x"})),
        )
        .await;
    for it in [&rfc, &tip] {
        let lost = error(
            StatusCode::NOT_FOUND,
            &format!("RFC {} not found", it["id"].as_str().unwrap()),
        );
        for (method, what, body) in [
            ("GET", "", None),
            ("PATCH", "", Some(json!({"title": "x"}))),
            ("DELETE", "", None),
            ("POST", "/transition", go("propose")),
        ] {
            assert_eq!(
                api.ask(method, &format!("{}{what}", one(it)), body).await,
                lost,
                "{method} {what}"
            );
        }
    }
}

#[tokio::test]
async fn each_rfc_has_a_life_of_its_own() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let id = |of: &Value, what: &str| of[what].as_str().unwrap().to_string();
    let one = |rfc: &Value| format!("/api/rfcs/{}", id(rfc, "id"));
    let step = |rfc: &Value| format!("{}/transition", one(rfc));
    let run = |rfc: &Value| format!("/api/protocols/runs/{}", id(rfc, "protocol_run_id"));
    let go = |action: &str| Some(json!({"action": action}));
    let stands =
        |rfc: &Value| ["status", "current_state"].map(|f| rfc[f].as_str().unwrap().to_string());
    let rfc = |title: &str| Some(json!({"title": title, "sections": [], "project_id": project.id}));
    let note = |tags: &[&str]| {
        Some(json!({
            "project_id": project.id, "note_type": "rfc", "content": "# Locks", "tags": tags,
        }))
    };

    // Two first steps at once, in a project that has no protocol yet: one protocol, and two runs of it.
    let (_, a) = api.ask("POST", "/api/rfcs", rfc("a")).await;
    let (_, b) = api.ask("POST", "/api/rfcs", rfc("b")).await;
    let (at_a, at_b) = (step(&a), step(&b));
    let ((of_a, a), (of_b, b)) = tokio::join!(
        api.ask("POST", &at_a, go("propose")),
        api.ask("POST", &at_b, go("propose"))
    );
    assert_eq!(
        (of_a, of_b, stands(&a), stands(&b)),
        (
            200,
            200,
            ["proposed", "proposed"].map(String::from),
            ["proposed", "proposed"].map(String::from)
        )
    );
    assert_ne!(run(&a), run(&b));
    let (_, protocols) = api
        .get(&format!("/api/protocols?project_id={}", project.id))
        .await;
    assert_eq!(
        (&protocols["total"], &protocols["items"][0]["name"]),
        (&json!(1), &json!("rfc-lifecycle"))
    );

    // From then on an RFC lives as soon as it is written, as a note too, and where it says that it stands.
    let (_, c) = api.ask("POST", "/api/rfcs", rfc("c")).await;
    assert_eq!(stands(&c), ["draft", "draft"].map(String::from));
    let next = |rfc: &Value| {
        let next = rfc["available_transitions"].as_array().unwrap();
        let mut next: Vec<String> = next.iter().map(|t| id(t, "trigger")).collect();
        next.sort_unstable();
        next.join(" ")
    };
    assert_eq!(next(&c), "propose supersede");
    let (_, written) = api
        .ask(
            "POST",
            "/api/notes",
            note(&["rfc-status:under_review", "rfc-run:mine", "io"]),
        )
        .await;
    assert_eq!(written["tags"].as_array().unwrap().len(), 3, "{written}");
    let (_, d) = api.get(&one(&written)).await;
    assert_eq!(
        (stands(&d), next(&d), &d["tags"]),
        (
            ["under_review", "under_review"].map(String::from),
            "accept reject revise supersede".into(),
            &json!(["io"])
        )
    );

    // Its author does not say where it is, nor which run is its own.
    let mine = json!({"tags": ["rfc-status:accepted", "rfc-run:mine", "io"]});
    let (_, changed) = api.ask("PATCH", &one(&c), Some(mine)).await;
    assert_eq!(
        (stands(&changed), run(&changed), &changed["tags"]),
        (stands(&c), run(&c), &json!(["io"]))
    );

    // One whose run is moved by its own route follows: those who look for the RFCs that wait find it.
    api.since();
    let (status, moved) = api
        .ask(
            "POST",
            &format!("{}/transition", run(&a)),
            Some(json!({"trigger": "submit_review"})),
        )
        .await;
    assert_eq!((status, &moved["success"]), (200, &json!(true)));
    api.said("note", "updated", &a["id"], |e| {
        e["project_id"] == json!(project.id)
    });
    let titles = |page: &Value| {
        let mut titles: Vec<String> = page["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| id(r, "title"))
            .collect();
        titles.sort_unstable();
        titles.join(" ")
    };
    for (status, found) in [
        ("draft", "c"),
        ("proposed", "b"),
        ("under_review", "Locks a"),
    ] {
        let (_, page) = api.get(&format!("/api/rfcs?status={status}")).await;
        assert_eq!(titles(&page), found, "{status}");
    }
    let (_, page) = api.get("/api/rfcs?transitions=true").await;
    for it in page["items"].as_array().unwrap() {
        let (_, alone) = api.get(&one(it)).await;
        assert_eq!(it, &alone);
        assert!(!next(it).is_empty());
    }

    // They wait for someone: they are not at work, as the run of another protocol is.
    let tip = test_note(project.id, NoteType::Tip, "one step at a time");
    graph.create_note(&tip).await.unwrap();
    let (_, other) = api
        .ask(
            "POST",
            "/api/protocols/compose",
            Some(steps(project.id, "sync", tip.id)),
        )
        .await;
    let its = format!("/api/protocols/{}/runs", id(&other, "protocol_id"));
    let (_, working) = api.ask("POST", &its, Some(json!({}))).await;
    let (_, attention) = api.get("/api/attention").await;
    let threads: Vec<&Value> = attention["threads"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| &t["id"])
        .collect();
    assert_eq!(threads, [&working["id"]]);
    let mut waiting: Vec<[Value; 2]> = attention["thinking"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["kind"] == "rfc")
        .map(|item| ["title", "status"].map(|f| item[f].clone()))
        .collect();
    waiting.sort_by_key(|item| item[0].to_string());
    assert_eq!(
        json!(waiting),
        json!([
            ["Locks", "under_review"],
            ["a", "under_review"],
            ["b", "proposed"]
        ])
    );
    let (_, active) = api.get("/api/activity/snapshot").await;
    assert_eq!(
        (
            &active["counts"]["protocol_runs"],
            &active["protocol_runs"][0]["run_id"]
        ),
        (&json!(1), &working["id"])
    );

    // A run that failed goes on. One that is gone, or whose protocol is, begins again where the RFC stands.
    api.ask(
        "POST",
        &format!("{}/fail", run(&a)),
        Some(json!({"error": "no disk"})),
    )
    .await;
    let (status, a) = api.ask("POST", &step(&a), go("accept")).await;
    assert_eq!(
        (status, stands(&a)),
        (200, ["accepted", "accepted"].map(String::from))
    );
    assert_eq!(api.ask("DELETE", &run(&a), None).await.0, 204);
    let (status, again) = api.ask("POST", &step(&a), go("start_planning")).await;
    assert_eq!(
        (status, stands(&again)),
        (200, ["planning", "planning"].map(String::from))
    );
    assert_ne!(run(&again), run(&a));
    let life = format!("/api/protocols/{}", id(&protocols["items"][0], "id"));
    assert_eq!(api.ask("DELETE", &life, None).await.0, 204);
    let (status, a) = api.ask("POST", &step(&a), go("start_work")).await;
    assert_eq!(
        (status, stands(&a)),
        (200, ["in_progress", "in_progress"].map(String::from))
    );

    // Its life ends with it, whichever way it goes.
    for (rfc, at) in [(&a, one(&a)), (&d, format!("/api/notes/{}", id(&d, "id")))] {
        api.since();
        assert_eq!(api.ask("DELETE", &at, None).await.0, 204);
        let told = api.since();
        has_said(&told, "note", "deleted", &rfc["id"], |_| true);
        has_said(
            &told,
            "protocol_run",
            "updated",
            &rfc["protocol_run_id"],
            |e| e["payload"]["status"] == "cancelled" && e["project_id"] == json!(project.id),
        );
        assert_eq!(api.get(&run(rfc)).await.1["status"], "cancelled");
    }
}

/// A plan that can run: its project is in a repository, and the only task of the plan is `task`.
async fn a_plan_to_run(
    graph: &MockGraphStore,
    task: TaskStatus,
) -> (tempfile::TempDir, Uuid, Uuid, Uuid) {
    let dir = tempfile::tempdir().unwrap();
    let mut git = std::process::Command::new("git");
    let git = git.args(["init", "-q"]).current_dir(dir.path()).status();
    assert!(git.unwrap().success());
    let mut project = test_project();
    project.root_path = dir.path().to_string_lossy().into_owned();
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let mut one = test_task();
    one.status = task;
    graph.create_task(plan.id, &one).await.unwrap();
    (dir, project.id, plan.id, one.id)
}

/// The run that this server says is under way, as another task of it would.
async fn under_way(run: Option<RunnerState>) {
    *runner::RUNNER_STATE.write().await = run;
    runner::RUNNER_CANCEL.store(false, Ordering::SeqCst);
    runner::runner::RUNNER_BUDGET.store(0, Ordering::Relaxed);
}

// A live router and real Obrain, without a listener or a provider. The
// completed task is intentional: no attempt must run, even on a restart.
#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn plan_run_http_survives_obrain_restart() {
    use project_orchestrator::obrain::{Creation, ObrainGraphStore};
    use std::{env, fs, process::Command};
    const ROOT: &str = "PO_TEST_PLAN_HTTP_DIR";
    const NAME: &str = "plan_run_http_survives_obrain_restart";
    let Some(root) = env::var_os(ROOT) else {
        let dir = tempfile::tempdir().unwrap();
        let dir_path = dir.path().canonicalize().unwrap();
        for phase in ["post", "read"] {
            let child = Command::new(env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env_clear()
                .env("PATH", env::var_os("PATH").unwrap())
                .env("HOME", &dir_path)
                .env("TMPDIR", &dir_path)
                .env("XDG_CONFIG_HOME", &dir_path)
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env(ROOT, &dir_path)
                .env("PO_TEST_PLAN_HTTP_PHASE", phase)
                .output()
                .unwrap();
            assert!(
                child.status.success(),
                "{phase}: {}\n{}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
            assert!(dir_path.join(phase).is_file(), "missing {phase} receipt");
        }
        return;
    };
    let root = std::path::PathBuf::from(root);
    let phase = env::var("PO_TEST_PLAN_HTTP_PHASE").unwrap();
    let posting = phase == "post";
    let mode = if posting {
        Creation::Permise
    } else {
        Creation::Interdite
    };
    let graph = Arc::new(ObrainGraphStore::open(root.join("base"), mode).unwrap());
    assert!(graph.rapport_d_ouverture().en_quarantaine.is_empty());
    let cwd = root.join("checkout");
    let mut state = test_helpers::mock_app_state();
    state.neo4j = graph.clone();
    let api = Api::on(router_running(state).await);
    let receipt = root.join("run.json");
    let (plan, task, id, request): (Uuid, Uuid, Uuid, Value) = if posting {
        fs::create_dir(&cwd).unwrap();
        assert!(Command::new("git")
            .current_dir(&cwd)
            .args(["init", "-q", "-b", "main"])
            .status()
            .unwrap()
            .success());
        let mut project = test_project();
        project.root_path = cwd.to_str().unwrap().to_owned();
        graph.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = Some(project.id);
        plan.status = PlanStatus::Approved;
        graph.create_plan(&plan).await.unwrap();
        let mut task = test_task();
        task.status = TaskStatus::Completed;
        graph.create_task(plan.id, &task).await.unwrap();
        let waves = graph.compute_waves(plan.id).await.unwrap();
        let rows: Vec<_> = waves.waves.iter().flat_map(|w| &w.tasks).collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, task.id);
        assert_eq!(rows[0].status, TaskStatus::Completed);
        let path = format!("/api/plans/{}/run", plan.id);
        // Confirm the exact review state exposed to a client. Completing
        // a task here must not have changed the plan's explicit approval.
        let (status, shown) = api.get(&format!("/api/plans/{}", plan.id)).await;
        assert_eq!(status, 200);
        assert_eq!(shown["plan"]["status"], "approved");
        assert_eq!(shown["plan"]["project_id"], json!(project.id));
        assert_eq!(shown["tasks"][0]["task"]["id"], json!(task.id));
        assert_eq!(shown["tasks"][0]["task"]["status"], "completed");
        assert_eq!(shown["tasks"][0]["depends_on"], json!([]));
        let (status, target) = api
            .get(&format!("/api/tasks/{}/execution-project", task.id))
            .await;
        assert_eq!(status, 200);
        assert_eq!(target["effective_project_id"], json!(project.id));
        let request = json!({
            "cwd": cwd, "project_slug": project.slug, "triggered_by": "manual",
            "max_cost_usd": 2.5, "max_tokens": 44,
            "expected_plan": {
                "primary_project_id": project.id, "multi_project": false,
                "tasks": [{"task_id": task.id, "project_id": target["effective_project_id"],
                    "status": "completed", "depends_on": []}]
            }
        });
        let mut stale = request.clone();
        stale["expected_multi_project_scope"] = json!({"primary_project_id": project.id,
            "tasks": [{"task_id": task.id, "project_id": project.id}]});
        let (status, reason) = api.ask("POST", &path, Some(stale)).await;
        assert_eq!(status, 400, "{reason}");
        assert!(reason["error"]
            .as_str()
            .unwrap()
            .contains("expected a multi-project run"));
        assert_eq!(api.get(&format!("{path}s")).await, (200, json!([])));
        let reviewed = &request["expected_plan"]["tasks"][0];
        for (field, value) in [
            ("/cwd", json!(".")),
            ("/project_slug", json!("other")),
            ("/max_cost_usd", json!(0)),
            ("/max_cost_usd", json!(-1)),
            ("/max_cost_usd", Value::Null),
            ("/max_tokens", json!(0)),
            ("/max_tokens", Value::Null),
            ("/expected_plan/primary_project_id", json!(Uuid::nil())),
            ("/expected_plan/multi_project", json!(true)),
            ("/expected_plan/tasks", json!([])),
            ("/expected_plan/tasks", json!([reviewed, reviewed])),
            ("/expected_plan/tasks/0/task_id", json!(Uuid::nil())),
            ("/expected_plan/tasks/0/project_id", json!(Uuid::nil())),
            ("/expected_plan/tasks/0/status", json!("pending")),
            ("/expected_plan/tasks/0/depends_on", json!([Uuid::nil()])),
        ] {
            let mut changed = request.clone();
            *changed.pointer_mut(field).unwrap() = value;
            let (status, reason) = api.ask("POST", &path, Some(changed)).await;
            assert_eq!(status, 400, "{field}: {reason}");
            assert!(reason["error"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(runner::RUNNER_STATE.read().await.is_none());
            assert_eq!(
                graph.get_plan(plan.id).await.unwrap().unwrap().status,
                PlanStatus::Approved
            );
            assert_eq!(api.get(&format!("{path}s")).await, (200, json!([])));
        }
        let (status, start) = api.ask("POST", &path, Some(request.clone())).await;
        assert_eq!(status, 202, "{start}");
        let id: Uuid = serde_json::from_value(start["run_id"].clone()).unwrap();
        assert_eq!(
            start,
            json!({"run_id": id, "plan_id": plan.id, "total_waves": 1, "total_tasks": 1})
        );
        tokio::time::timeout(Duration::from_secs(30), async {
            while runner::is_plan_run_live(id).await {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        let ids = (plan.id, task.id, id, request);
        fs::write(&receipt, serde_json::to_vec(&ids).unwrap()).unwrap();
        ids
    } else {
        assert_eq!(phase, "read");
        assert!(runner::RUNNER_STATE.read().await.is_none());
        serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap()
    };
    // A replay of the exact accepted body must now fail, including in
    // the fresh process where the runner has no in-memory state.
    let (status, reason) = api
        .ask("POST", &format!("/api/plans/{plan}/run"), Some(request))
        .await;
    assert_eq!(status, 400, "{reason}");
    assert!(reason["error"]
        .as_str()
        .unwrap()
        .contains("plan is not approved"));
    if !posting {
        assert!(runner::RUNNER_STATE.read().await.is_none());
    }
    let path = format!("/api/runs/{id}");
    let (status, saved) = api.get(&path).await;
    assert_eq!(status, 200);
    assert_eq!(saved["run_id"], json!(id));
    assert_eq!(saved["plan_id"], json!(plan));
    assert_eq!(saved["status"], "completed", "{saved}");
    assert_eq!(saved["completed_tasks"], json!([task]));
    assert_eq!(saved["cwd"], json!(cwd));
    assert_eq!(saved["limits"]["budget"]["max_cost_usd"], 2.5);
    assert_eq!(saved["limits"]["budget"]["max_tokens"], Value::Null);
    assert_eq!(saved["limits"]["session_max_tokens"], 44);
    assert_eq!(
        api.get(&format!("/api/plans/{plan}/runs")).await,
        (200, json!([saved]))
    );
    assert_eq!(
        api.get(&format!("{path}/agent-executions")).await,
        (200, json!([]))
    );
    assert_eq!(
        graph.get_plan(plan).await.unwrap().unwrap().status,
        PlanStatus::Completed
    );
    drop(api);
    graph.close().await.unwrap();
    fs::write(root.join(phase), b"ok").unwrap();
}

#[tokio::test]
async fn a_plan_runs() {
    let _alone = alone_with_the_runner().await;
    under_way(None).await;
    let graph = Arc::new(MockGraphStore::new());
    let (dir, _, plan, done) = a_plan_to_run(&graph, TaskStatus::Completed).await;
    let other = test_plan();
    graph.create_plan(&other).await.unwrap();
    let mut api = Api::running(graph.clone()).await;
    let of = |plan: Uuid, what: &str| format!("/api/plans/{plan}/{what}");
    let cwd = json!(dir.path());
    let started = |more: Value| {
        let mut asked = json!({"cwd": cwd});
        asked
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        Some(asked)
    };

    // Nothing runs: there is nothing to stop, nor whose budget to change.
    let idle = json!({
        "running": false, "run_id": null, "plan_id": null, "status": null, "current_wave": null, "current_task_id": null,
        "current_task_title": null, "active_agents": [], "progress_pct": 0.0, "tasks_completed": 0, "tasks_total": 0,
        "elapsed_secs": 0.0, "cost_usd": 0.0, "max_cost_usd": 0.0, "notional_usd": 0.0, "tokens_used": 0, "max_tokens": null,
    });
    assert_eq!(api.get(&of(plan, "run/status")).await, (200, idle.clone()));
    let budget = |usd: Value| Some(json!({"max_cost_usd": usd}));
    for (method, what, body) in [
        ("POST", "run/cancel", None),
        ("POST", "run/force-cancel", None),
        ("PATCH", "run/budget", budget(json!(3))),
    ] {
        assert_eq!(
            api.ask(method, &of(plan, what), body).await,
            error(StatusCode::NOT_FOUND, "No active run"),
            "{what}"
        );
    }
    assert_eq!(
        api.ask("PATCH", &of(plan, "run/budget"), budget(json!(0)))
            .await,
        error(StatusCode::BAD_REQUEST, "max_cost_usd must be positive")
    );
    assert_eq!(
        api.ask(
            "POST",
            &of(plan, "run"),
            started(json!({"provider": "nobody"}))
        )
        .await,
        error(StatusCode::NOT_FOUND, "unknown provider instance 'nobody'")
    );

    // It starts, once: one run at a time, whatever the plan.
    let (status, start) = api
        .ask(
            "POST",
            &of(plan, "run"),
            started(json!({"max_cost_usd": 2.5})),
        )
        .await;
    let run = start["run_id"].clone();
    assert_eq!(
        (status, &start),
        (
            202,
            &json!({"run_id": run, "plan_id": plan, "total_waves": 1, "total_tasks": 1})
        )
    );
    api.said("runner", "created", &run, |e| {
        let said =
            ["event", "plan_id", "total_tasks", "total_waves"].map(|f| e["payload"][f].clone());
        json!(said) == json!(["plan_started", plan, 1, 1])
    });
    let ended = until(&api, &of(plan, "runs"), |runs| {
        runs[0]["status"] != "running"
    })
    .await;
    let said = [
        "run_id",
        "plan_id",
        "status",
        "total_tasks",
        "completed_tasks",
        "failed_tasks",
        "triggered_by",
        "cwd",
    ];
    // The runner persists the canonical checkout, including on macOS
    // where the temporary directory can use the /var -> /private/var alias.
    let saved_cwd = dir.path().canonicalize().unwrap();
    assert_eq!(
        json!(said.map(|f| ended[0][f].clone())),
        json!([run, plan, "completed", 1, [done], [], "manual", saved_cwd])
    );
    let one = format!("/api/runs/{}", run.as_str().unwrap());
    let (status, read) = api.get(&one).await;
    assert_eq!((status, &read), (200, &ended[0]));
    let (_, now) = api.get(&of(plan, "run/status")).await;
    let said = [
        "running",
        "run_id",
        "status",
        "progress_pct",
        "tasks_completed",
        "tasks_total",
    ]
    .map(|f| now[f].clone());
    assert_eq!(json!(said), json!([false, run, "completed", 100.0, 1, 1]));
    assert_eq!(
        api.get(&of(other.id, "run/status")).await,
        (200, idle.clone())
    );
    assert_eq!(
        api.get(&format!("/api/plans/{plan}")).await.1["plan"]["status"],
        "completed"
    );

    // Another one, which goes on: what it costs at most can change, and it can be told to stop, by its plan alone.
    let mut going = RunnerState::new(
        Uuid::new_v4(),
        other.id,
        4,
        TriggerSource::Chat { session_id: None },
    );
    going.current_wave = 2;
    going.completed_tasks = vec![Uuid::new_v4()];
    going.cost_usd = 0.75;
    graph.create_plan_run(&going).await.unwrap();
    under_way(Some(going.clone())).await;
    let busy = format!(
        "Plan {} already has an active run: {} (status: running). Cancel it first.",
        other.id, going.run_id
    );
    assert_eq!(
        api.ask("POST", &of(other.id, "run"), started(json!({})))
            .await,
        error(StatusCode::CONFLICT, &busy)
    );
    let busy = format!(
        "Plan {plan} not started: another plan run is active (run {} of plan {}), one run at a time.", going.run_id, other.id
    );
    assert_eq!(
        api.ask("POST", &of(plan, "run"), started(json!({}))).await,
        error(StatusCode::CONFLICT, &busy)
    );
    for (method, what, body) in [
        ("POST", "run/cancel", None),
        ("POST", "run/force-cancel", None),
        ("PATCH", "run/budget", budget(json!(3))),
    ] {
        let none = format!("No active run for plan {plan}");
        assert_eq!(
            api.ask(method, &of(plan, what), body).await,
            error(StatusCode::NOT_FOUND, &none),
            "{what}"
        );
    }
    let changed = json!({"updated": true, "run_id": going.run_id, "max_cost_usd": 3.5});
    assert_eq!(
        api.ask("PATCH", &of(other.id, "run/budget"), budget(json!(3.5)))
            .await,
        (200, changed)
    );
    let saved = graph.get_plan_run(going.run_id).await.unwrap().unwrap();
    assert_eq!(saved.limits.unwrap().budget.max_cost_usd, 3.5);
    assert_eq!(saved.cost_usd, going.cost_usd);
    let (_, now) = api.get(&of(other.id, "run/status")).await;
    let said = [
        "running",
        "run_id",
        "status",
        "current_wave",
        "progress_pct",
        "tasks_completed",
        "tasks_total",
        "max_cost_usd",
        "cost_usd",
    ];
    assert_eq!(
        json!(said.map(|f| now[f].clone())),
        json!([true, going.run_id, "running", 2, 25.0, 1, 4, 3.5, 0.75])
    );
    let (_, live) = api.get(&format!("/api/runs/{}", going.run_id)).await;
    let said = [
        "status",
        "current_wave",
        "tasks_completed",
        "progress_pct",
        "cost_usd",
        "triggered_by",
    ]
    .map(|f| live[f].clone());
    assert_eq!(
        json!(said),
        json!(["running", 2, 1, 25.0, 0.75, {"chat": {"session_id": null}}])
    );
    let told = json!({"cancelled": true, "run_id": going.run_id});
    assert_eq!(
        api.ask("POST", &of(other.id, "run/cancel"), None).await,
        (200, told)
    );
    assert!(runner::RUNNER_CANCEL.load(Ordering::SeqCst));
    let told = json!({"force_cancelled": true, "run_id": going.run_id});
    assert_eq!(
        api.ask("POST", &of(other.id, "run/force-cancel"), None)
            .await,
        (200, told)
    );
    assert_eq!(api.get(&of(other.id, "run/status")).await, (200, idle));
    assert_eq!(
        api.get(&format!("/api/runs/{}", going.run_id)).await.1["status"],
        "cancelled"
    );
    assert_eq!(
        graph
            .get_plan_run(going.run_id)
            .await
            .unwrap()
            .unwrap()
            .status,
        PlanRunStatus::Cancelled
    );
    under_way(None).await;
}

#[tokio::test]
async fn what_the_runs_of_a_plan_were() {
    let graph = Arc::new(MockGraphStore::new());
    let (plan, other) = (test_plan(), test_plan());
    graph.create_plan(&plan).await.unwrap();
    graph.create_plan(&other).await.unwrap();
    let mut runs = Vec::new();
    for (days_ago, of, status, usd) in [
        (3, &plan, PlanRunStatus::Completed, 1.0),
        (2, &plan, PlanRunStatus::Failed, 2.0),
        (1, &other, PlanRunStatus::Completed, 4.0),
        (0, &plan, PlanRunStatus::Completed, 3.0),
    ] {
        let mut run = RunnerState::new(Uuid::new_v4(), of.id, 2, TriggerSource::Manual);
        run.started_at = chrono::Utc::now() - chrono::Duration::days(days_ago);
        run.finalize(status);
        run.cost_usd = usd;
        graph.create_plan_run(&run).await.unwrap();
        runs.push(run);
    }
    let api = Api::new(graph.clone()).await;
    let ids = |listed: &Value| -> Vec<Value> {
        listed
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["run_id"].clone())
            .collect()
    };
    let expected =
        |which: &[usize]| -> Vec<Value> { which.iter().map(|i| json!(runs[*i].run_id)).collect() };

    // The latest first: those of a plan, or all of them, which say of what.
    let its = format!("/api/plans/{}/runs", plan.id);
    for (asked, found) in [
        (its.clone(), &[3, 1, 0][..]),
        (format!("{its}?limit=2"), &[3, 1]),
        ("/api/runs".into(), &[3, 2, 1, 0]),
        ("/api/runs?limit=2&offset=1".into(), &[2, 1]),
        ("/api/runs?offset=9".into(), &[]),
        (format!("/api/plans/{}/runs", Uuid::new_v4()), &[]),
    ] {
        let (status, listed) = api.get(&asked).await;
        assert_eq!((status, ids(&listed)), (200, expected(found)), "{asked}");
    }
    let (_, listed) = api.get("/api/runs?limit=1").await;
    let mut whole = serde_json::to_value(&runs[3]).unwrap();
    assert_eq!(api.get(&its).await.1[0], whole);
    whole["plan_title"] = json!(plan.title);
    assert_eq!(listed[0], whole);
    let nowhere = Uuid::new_v4();
    let lost = error(StatusCode::NOT_FOUND, &format!("Run {nowhere} not found"));
    assert_eq!(api.get(&format!("/api/runs/{nowhere}")).await, lost);
    let one = format!("/api/runs/{}", runs[0].run_id);
    assert_eq!(api.get(&one).await.1["cost_usd"], 1.0);

    // What its agents did, and what its gates said: nothing yet.
    let agent = an_agent_ran(
        runs[0].run_id,
        chrono::Utc::now(),
        "claude-code",
        "opus",
        0.5,
    );
    graph
        .create_agent_execution(&serde_json::from_value(agent.clone()).unwrap())
        .await
        .unwrap();
    let (status, agents) = api.get(&format!("{one}/agent-executions")).await;
    assert_eq!((status, agents.as_array().unwrap().len()), (200, 1));
    for (said, value) in agent.as_object().unwrap() {
        assert_eq!(&agents[0][said], value, "{said}");
    }
    assert_eq!(
        api.get(&format!("{one}/gates")).await,
        (200, json!({"run_id": runs[0].run_id, "gates": []}))
    );
    let nothing = json!({"build": 0.0, "tests": 0.0, "coverage": 0.0, "steps": 0.0});
    let nothing = json!({
        "run_id": runs[0].run_id, "score": 0.0, "delta": null, "dimensions": nothing, "trend": "unknown",
        "total_checkpoints": 0, "best_score": 0.0, "worst_score": 0.0,
    });
    assert_eq!(api.get(&format!("{one}/progress")).await, (200, nothing));

    // One next to the other, and what the next one should be.
    let compared = format!("{its}/compare");
    let these = |which: &[usize]| Some(json!({"run_ids": expected(which)}));
    let (status, both) = api.ask("POST", &compared, these(&[0, 3])).await;
    let cost = json!({"values": [1.0, 3.0], "min": 1.0, "max": 3.0, "avg": 2.0, "trend": both["dimensions"]["cost"]["trend"]});
    assert_eq!((status, &both["dimensions"]["cost"]), (200, &cost));
    let few = error(
        StatusCode::BAD_REQUEST,
        "At least 2 run_ids required for comparison",
    );
    assert_eq!(api.ask("POST", &compared, these(&[0])).await, few);
    let (elsewhere, here) = (runs[2].run_id, plan.id);
    let foreign = format!("Run {elsewhere} belongs to plan {}, not {here}", other.id);
    assert_eq!(
        api.ask("POST", &compared, these(&[0, 2])).await,
        error(StatusCode::BAD_REQUEST, &foreign)
    );
    let one_is_lost = Some(json!({"run_ids": [runs[0].run_id, nowhere]}));
    assert_eq!(api.ask("POST", &compared, one_is_lost).await, lost);
    let (status, next) = api.ask("POST", &format!("{its}/predict"), None).await;
    let known: Vec<&String> = next.as_object().unwrap().keys().collect();
    assert_eq!(status, 200);
    assert_eq!(
        known,
        [
            "anomalies",
            "confidence",
            "estimated_cost_usd",
            "estimated_duration_secs",
            "success_probability",
            "suggestions"
        ]
    );
    let (_, first) = api
        .ask(
            "POST",
            &format!(
                "/api/plans/{}/runs/predict",
                test_plan_without_runs(&graph).await
            ),
            None,
        )
        .await;
    assert_eq!(
        first["suggestions"],
        json!(["No historical runs available for prediction"])
    );
}

/// What an agent did in a run, as the store keeps it.
fn an_agent_ran(
    run: Uuid,
    at: chrono::DateTime<chrono::Utc>,
    provider: &str,
    model: &str,
    usd: f64,
) -> Value {
    json!({
        "id": Uuid::new_v4(), "run_id": run, "task_id": Uuid::new_v4(), "session_id": null, "started_at": at,
        "completed_at": null, "cost_usd": usd, "duration_secs": 12.0, "status": "completed", "tools_used": "{}",
        "files_modified": [], "commits": [], "persona_profile": "", "vector_json": null, "report_json": null,
        "provider_id": provider, "model": model, "cost_basis": "reported",
    })
}

async fn test_plan_without_runs(graph: &MockGraphStore) -> Uuid {
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    plan.id
}

#[tokio::test]
async fn a_task_that_failed_is_tried_again() {
    let _alone = alone_with_the_runner().await;
    under_way(None).await;
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, _, plan, failed) = a_plan_to_run(&graph, TaskStatus::Failed).await;
    let (_dir, _, other, _) = a_plan_to_run(&graph, TaskStatus::Completed).await;
    let again = |plan: Uuid, task: Uuid| format!("/api/plans/{plan}/run/tasks/{task}/retry");
    let of = |status: TaskStatus| {
        let graph = graph.clone();
        async move {
            let mut task = test_task();
            task.status = status;
            graph.create_task(plan, &task).await.unwrap();
            task.id
        }
    };
    let status = |task: Uuid| {
        let graph = graph.clone();
        async move { graph.get_task(task).await.unwrap().unwrap().status }
    };

    // A server that runs nothing says so before it touches the task.
    let idle = Api::new(graph.clone()).await;
    assert_eq!(
        idle.ask("POST", &again(plan, failed), None).await,
        error(
            StatusCode::NOT_IMPLEMENTED,
            "the chat is not enabled on this server"
        )
    );
    let api = Api::running(graph.clone()).await;
    let lost = format!("Task {failed} not found in plan {other}");
    assert_eq!(
        api.ask("POST", &again(other, failed), None).await,
        error(StatusCode::NOT_FOUND, &lost)
    );
    for (is, says) in [
        (TaskStatus::Pending, "Pending"),
        (TaskStatus::InProgress, "InProgress"),
        (TaskStatus::Completed, "Completed"),
    ] {
        let task = of(is.clone()).await;
        let why = format!("Task {task} is {says}, only failed tasks can be retried");
        assert_eq!(
            api.ask("POST", &again(plan, task), None).await,
            error(StatusCode::CONFLICT, &why)
        );
        assert_eq!(status(task).await, is);
    }
    let going = RunnerState::new(Uuid::new_v4(), plan, 1, TriggerSource::Manual);
    graph.create_plan_run(&going).await.unwrap();
    let why = format!(
        "Plan {plan} has an active run ({}); wait for it to finish or cancel it before retrying a task", going.run_id
    );
    assert_eq!(
        api.ask("POST", &again(plan, failed), None).await,
        error(StatusCode::CONFLICT, &why)
    );
    assert_eq!(status(failed).await, TaskStatus::Failed);
    under_way(None).await;
}

#[tokio::test]
async fn what_the_agents_cost() {
    let graph = Arc::new(MockGraphStore::new());
    let day = |day: u32| {
        format!("2026-03-{day:02}T12:00:00Z")
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
    };
    // The last one is out of the days that are asked for; the one before it is old, and says neither its model nor why
    // it cost that.
    for (at, provider, model, class, route, usd, basis) in [
        (
            2,
            "claude-code",
            json!("opus"),
            json!("complex"),
            "default",
            2.0,
            json!("reported"),
        ),
        (
            3,
            "deepseek",
            json!("ds-chat"),
            json!("simple"),
            "project_rule",
            0.5,
            json!("priced"),
        ),
        (
            4,
            "claude-code",
            json!("opus"),
            json!("simple"),
            "default",
            3.0,
            json!("subscription"),
        ),
        (
            5,
            "local",
            json!("llama"),
            json!(null),
            "run",
            99.0,
            json!("unknown"),
        ),
        (
            6,
            "claude-code",
            json!(null),
            json!(null),
            "default",
            0.25,
            json!(null),
        ),
        (
            20,
            "claude-code",
            json!("opus"),
            json!("simple"),
            "default",
            1000.0,
            json!("reported"),
        ),
    ] {
        let mut ran = an_agent_ran(Uuid::new_v4(), day(at), provider, "", usd);
        let more = json!({
            "model": model, "task_class": class, "routed_by": route, "cost_basis": basis, "input_tokens": 100,
            "output_tokens": 10, "verification_passed": true,
        });
        ran.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        graph
            .create_agent_execution(&serde_json::from_value(ran).unwrap())
            .await
            .unwrap();
    }
    let api = Api::new(graph).await;
    let all = "/api/runner/cost-breakdown";
    let days = "from=2026-03-01T00:00:00Z&to=2026-03-10T00:00:00Z";

    // What was paid, what would have been, and how many are not known: never added up.
    for (asked, by, found) in [
        (
            days.into(),
            "model",
            json!([
                ["ds-chat", 1, 0.5, 0.0, 0],
                ["llama", 1, 0.0, 0.0, 1],
                ["opus", 2, 2.0, 3.0, 0],
                ["unknown", 1, 0.25, 0.0, 0]
            ]),
        ),
        (
            format!("group_by=provider&{days}"),
            "provider",
            json!([
                ["claude-code", 3, 2.25, 3.0, 0],
                ["deepseek", 1, 0.5, 0.0, 0],
                ["local", 1, 0.0, 0.0, 1]
            ]),
        ),
        (
            format!("group_by=task_class&{days}"),
            "task_class",
            json!([
                ["complex", 1, 2.0, 0.0, 0],
                ["simple", 2, 0.5, 3.0, 0],
                ["unclassified", 2, 0.25, 0.0, 1]
            ]),
        ),
        (
            format!("group_by=routed_by&{days}"),
            "routed_by",
            json!([
                ["default", 3, 2.25, 3.0, 0],
                ["project_rule", 1, 0.5, 0.0, 0],
                ["run", 1, 0.0, 0.0, 1]
            ]),
        ),
        ("group_by=&from=&to=".into(), "model", json!([])),
    ] {
        let (status, costs) = api.get(&format!("{all}?{asked}")).await;
        let groups = costs["groups"].as_array().unwrap().iter();
        let cost = |group: &Value| {
            ["marginal_usd", "notional_usd", "unknown_count"].map(|f| group["cost"][f].clone())
        };
        let groups: Vec<Value> = groups
            .map(|g| {
                let [paid, notional, unknown] = cost(g);
                json!([g["key"], g["executions"], paid, notional, unknown])
            })
            .collect();
        assert_eq!(
            (status, &costs["group_by"], json!(groups)),
            (200, &json!(by), found),
            "{asked} {costs}"
        );
    }
    let (_, costs) = api.get(&format!("{all}?{days}")).await;
    let opus = &costs["groups"][2];
    assert_eq!(opus["tokens"], json!({"input": 200, "output": 20}));
    assert_eq!(
        json!([
            opus["verified_first_attempt_rate"],
            opus["median_duration_secs"]
        ]),
        json!([1.0, 12.0])
    );

    // The last thirty days, when it does not say.
    let (_, costs) = api.get(all).await;
    let at = |of: &str| {
        costs[of]
            .as_str()
            .unwrap()
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
    };
    assert_eq!(at("to") - at("from"), chrono::Duration::days(30));
    for (asked, why) in [
        (
            "group_by=whim",
            "unknown group_by 'whim' (expected one of: model, provider, task_class, routed_by)",
        ),
        (
            "from=yesterday",
            "'from' is not an RFC 3339 date: premature end of input",
        ),
        (
            "from=2026-03-02T00:00:00Z&to=2026-03-01T00:00:00Z",
            "'from' (2026-03-02 00:00:00 UTC) must be before 'to' (2026-03-01 00:00:00 UTC)",
        ),
    ] {
        assert_eq!(
            api.get(&format!("{all}?{asked}")).await,
            error(StatusCode::BAD_REQUEST, why)
        );
    }
}

#[tokio::test]
async fn the_pull_request_of_a_plan() {
    let graph = Arc::new(MockGraphStore::new());
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    let api = Api::new(graph).await;
    let of = |plan: Uuid| format!("/api/plans/{plan}/run/auto-pr");
    let early = format!(
        "Plan is not completed (status: {:?}). Cannot create PR.",
        plan.status
    );
    assert_eq!(
        api.ask("POST", &of(plan.id), None).await,
        error(StatusCode::BAD_REQUEST, &early)
    );
    let nowhere = Uuid::new_v4();
    let lost = format!("Plan {nowhere} not found");
    assert_eq!(
        api.ask("POST", &of(nowhere), None).await,
        error(StatusCode::NOT_FOUND, &lost)
    );
}

#[tokio::test]
async fn the_triggers_of_a_plan() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let its = format!("/api/plans/{}/triggers", plan.id);
    let one = |trigger: &Value, what: &str| {
        format!("/api/triggers/{}{what}", trigger["id"].as_str().unwrap())
    };
    assert_eq!(api.get(&its).await, (200, json!([])));

    // Made by someone, in whose name its runs will be; what it keeps secret is not told back.
    let asked = json!({"trigger_type": "webhook", "config": {"secret": "not to be told"}, "cooldown_secs": 90});
    let (status, hook) = api.ask("POST", &its, Some(asked)).await;
    let whole = json!({
        "id": hook["id"], "plan_id": plan.id, "trigger_type": "webhook", "config": {"secret": "[redacted]"},
        "enabled": true, "cooldown_secs": 90, "last_fired": null, "fire_count": 0, "created_at": hook["created_at"],
        "author": hook["author"], "disabled_reason": null, "approved_mark": null,
    });
    assert_eq!((status, &hook), (200, &whole));
    assert_eq!(
        json!([hook["author"]["name"], hook["author"]["third_party"]]),
        json!(["Test User", false])
    );
    api.said("trigger", "created", &hook["id"], |e| {
        e["payload"] == json!({"plan_id": plan.id, "trigger_type": "webhook"})
    });
    let (status, nightly) = api
        .ask(
            "POST",
            &its,
            Some(json!({"config": {"cron": "0 3 * * 1-5"}})),
        )
        .await;
    assert_eq!(
        (status, &nightly["trigger_type"], &nightly["cooldown_secs"]),
        (200, &json!("schedule"), &json!(0))
    );
    let (_, listed) = api.get(&its).await;
    let mut listed = listed.as_array().unwrap().clone();
    listed.sort_by_key(|trigger| trigger["created_at"].to_string());
    assert_eq!(listed, [hook.clone(), nightly.clone()]);
    for (asked, why) in [
        (
            json!({}),
            "A schedule trigger needs config.cron (5 fields, UTC)",
        ),
        (
            json!({"trigger_type": "whim"}),
            "Invalid trigger_type: whim. Must be schedule, webhook, event, or chat.",
        ),
        (
            json!({"trigger_type": "webhook", "config": {"source": "github"}}),
            "a webhook trigger with a source needs config.secret_ref = \"vault:<name>\"",
        ),
    ] {
        assert_eq!(
            api.ask("POST", &its, Some(asked)).await,
            error(StatusCode::BAD_REQUEST, why)
        );
    }
    let (status, refused) = api
        .ask(
            "POST",
            &its,
            Some(json!({"config": {"cron": "61 * * * *"}})),
        )
        .await;
    assert!(
        status == 400
            && refused["error"]
                .as_str()
                .unwrap()
                .starts_with("invalid cron '61 * * * *'"),
        "{refused}"
    );

    // It can be put to rest.
    api.since();
    for (what, enabled) in [("/disable", false), ("/enable", true)] {
        let (status, now) = api.ask("POST", &one(&nightly, what), None).await;
        assert_eq!(
            (status, &now["enabled"], &now["id"]),
            (200, &json!(enabled), &nightly["id"])
        );
        api.said("trigger", "updated", &nightly["id"], |e| {
            e["payload"] == json!({"enabled": enabled})
        });
    }
    let lost = json!({"id": Uuid::new_v4()});
    let why = error(
        StatusCode::NOT_FOUND,
        &format!("Trigger {} not found", lost["id"].as_str().unwrap()),
    );
    for what in ["/disable", "/enable"] {
        assert_eq!(
            api.ask("POST", &one(&lost, what), None).await,
            why,
            "{what}"
        );
    }

    // What it was told, and what came of it.
    assert_eq!(api.get(&one(&nightly, "/firings")).await, (200, json!([])));
    let firing = TriggerFiring {
        id: Uuid::new_v4(),
        trigger_id: serde_json::from_value(nightly["id"].clone()).unwrap(),
        plan_run_id: None,
        fired_at: chrono::Utc::now(),
        source_payload: None,
        start_error: Some("no disk".into()),
    };
    graph.record_trigger_firing(&firing).await.unwrap();
    let (status, firings) = api.get(&one(&nightly, "/firings?limit=5")).await;
    assert_eq!(
        (status, &firings[0]["id"], &firings[0]["start_error"]),
        (200, &json!(firing.id), &json!("no disk"))
    );
    assert_eq!(
        api.get(&one(&nightly, "/firings?limit=0")).await,
        (200, json!([]))
    );

    // It goes.
    api.since();
    let gone = json!({"deleted": true, "trigger_id": nightly["id"]});
    assert_eq!(
        api.ask("DELETE", &one(&nightly, ""), None).await,
        (200, gone)
    );
    api.said("trigger", "deleted", &nightly["id"], |_| true);
    assert_eq!(api.get(&its).await.1.as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn a_plan_runs_when_a_hook_is_called() {
    let _alone = alone_with_the_runner().await;
    under_way(None).await;
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, _, plan, _) = a_plan_to_run(&graph, TaskStatus::Completed).await;
    let api = Api::running(graph.clone()).await;
    let idle = Api::new(graph.clone()).await;
    let hook = |config: Value| {
        let (api, its) = (&api, format!("/api/plans/{plan}/triggers"));
        async move {
            let asked = json!({"trigger_type": "webhook", "config": config});
            let (status, made) = api.ask("POST", &its, Some(asked)).await;
            assert_eq!(status, 200, "{made}");
            made["id"].as_str().unwrap().to_string()
        }
    };
    let at = |hook: &str| format!("/api/webhooks/{hook}");
    let push = |branch: &str| Some(json!({"ref": format!("refs/heads/{branch}")}));

    // The run starts, and the firing names it. The same call again starts nothing.
    let plain = hook(json!({})).await;
    let (status, fired) = api.ask("POST", &at(&plain), push("main")).await;
    let said = ["status", "trigger_id"].map(|f| fired[f].clone());
    assert_eq!(
        (status, json!(said)),
        (200, json!(["fired", plain])),
        "{fired}"
    );
    let run = format!("/api/runs/{}", fired["plan_run_id"].as_str().unwrap());
    let ran = until(&api, &run, |run| run["status"] != "running").await;
    assert_eq!(
        (&ran["status"], &ran["plan_id"]),
        (&json!("completed"), &json!(plan))
    );
    assert_eq!(ran["triggered_by"]["webhook"]["trigger_id"], json!(plain));
    let (_, firings) = api.get(&format!("/api/triggers/{plain}/firings")).await;
    assert_eq!(
        json!([firings[0]["id"], firings[0]["plan_run_id"]]),
        json!([fired["firing_id"], fired["plan_run_id"]])
    );
    let skipped = json!({"status": "skipped", "reason": "Trigger guards not met (disabled, cooldown, or active run)"});
    assert_eq!(
        api.ask("POST", &at(&plain), push("main")).await,
        (200, skipped)
    );

    let mut rested = graph
        .get_trigger(plain.parse().unwrap())
        .await
        .unwrap()
        .unwrap();
    rested.last_fired = None;
    graph.create_trigger(&rested).await.unwrap();
    let twice = json!({"status": "duplicate", "reason": "This delivery was already handled"});
    assert_eq!(
        api.ask("POST", &at(&plain), push("main")).await,
        (200, twice)
    );

    // Those that it is not for are left out.
    let picky = hook(json!({"branch_pattern": "^main$"})).await;
    let left =
        json!({"status": "filtered", "reason": "Branch 'dev' does not match pattern '^main$'"});
    assert_eq!(api.ask("POST", &at(&picky), push("dev")).await, (200, left));
    let picky = hook(json!({"event_filter": ["release"]})).await;
    let left = json!({"status": "filtered", "reason": "Event '' not in filter [\"release\"]"});
    assert_eq!(
        api.ask("POST", &at(&picky), push("main")).await,
        (200, left)
    );

    // It cannot start: the firing says why, not the answer.
    let vain = hook(json!({})).await;
    let (status, failed) = idle.ask("POST", &at(&vain), push("main")).await;
    assert_eq!((status, &failed["status"]), (200, &json!("start_failed")));
    assert_eq!(
        failed["error"],
        "the plan run could not start; the reason is recorded in the trigger's firing"
    );
    let (_, firings) = api.get(&format!("/api/triggers/{vain}/firings")).await;
    assert!(
        firings[0]["start_error"].is_string() && firings[0]["plan_run_id"].is_null(),
        "{firings}"
    );

    // Who calls signs, when there is a secret; one whose secret is in the vault has another door.
    let signed = hook(json!({"secret": "a-long-enough-secret-0123"})).await;
    assert_eq!(
        api.ask("POST", &at(&signed), push("main")).await,
        error(StatusCode::UNAUTHORIZED, "Invalid webhook signature")
    );
    let public = hook(json!({"source": "github", "secret_ref": "vault:k"})).await;
    let why = format!(
        "Trigger {public} declares a `source`: it is received only by POST /hooks/events/{{source}}/{public} (signed), not by /api/webhooks"
    );
    assert_eq!(
        api.ask("POST", &at(&public), push("main")).await,
        error(StatusCode::BAD_REQUEST, &why)
    );
    let asked = json!({"config": {"cron": "0 3 * * *"}});
    let (_, nightly) = api
        .ask("POST", &format!("/api/plans/{plan}/triggers"), Some(asked))
        .await;
    let nightly = nightly["id"].as_str().unwrap();
    let why = format!("Trigger {nightly} is not a webhook trigger (type: Schedule)");
    assert_eq!(
        api.ask("POST", &at(nightly), push("main")).await,
        error(StatusCode::BAD_REQUEST, &why)
    );
    let nowhere = Uuid::new_v4().to_string();
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Trigger {nowhere} not found"),
    );
    assert_eq!(api.ask("POST", &at(&nowhere), push("main")).await, lost);
    under_way(None).await;
}

#[tokio::test]
async fn a_run_says_how_it_goes_and_stays_as_it_ended() {
    let _alone = alone_with_the_runner().await;
    under_way(None).await;
    let graph = Arc::new(MockGraphStore::new());
    let (dir, project, plan, done) = a_plan_to_run(&graph, TaskStatus::Completed).await;
    let empty = test_plan_without_runs(&graph).await;
    let mut api = Api::running(graph.clone()).await;
    let of = |plan: Uuid, what: &str| format!("/api/plans/{plan}/{what}");
    let asked = || Some(json!({"cwd": dir.path()}));

    // A plan that cannot run says why.
    let nowhere = Uuid::new_v4();
    let lost = error(StatusCode::NOT_FOUND, &format!("Plan {nowhere} not found"));
    assert_eq!(api.ask("POST", &of(nowhere, "run"), asked()).await, lost);
    let nothing = error(
        StatusCode::BAD_REQUEST,
        &format!("Plan {empty} has no tasks to execute"),
    );
    assert_eq!(api.ask("POST", &of(empty, "run"), asked()).await, nothing);
    assert_eq!(api.since(), Vec::<Value>::new());

    // Those who follow its project hear that it starts, that it ends, and where the plan is then.
    let (_, start) = api.ask("POST", &of(plan, "run"), asked()).await;
    let run = start["run_id"].clone();
    let one = format!("/api/runs/{}", run.as_str().unwrap());
    until(&api, &one, |run| run["status"] != "running").await;
    let mut told = api.since();
    for _ in 0..100 {
        if told
            .iter()
            .any(|e| e["payload"]["new_status"] == "completed")
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        told.extend(api.since());
    }
    let here = |e: &Value| e["project_id"] == json!(project);
    assert!(told.iter().all(here), "{told:#?}");
    has_said(&told, "runner", "created", &run, |e| {
        json!([e["payload"]["event"], e["payload"]["plan_title"]])
            == json!(["plan_started", "Test Plan"])
    });
    let ended = |told: &[Value], run: &Value, status: &str, tasks: usize| {
        let ends = told
            .iter()
            .filter(|e| e["entity_id"] == *run && e["payload"]["event"] == "plan_completed");
        let ends: Vec<Value> = ends
            .map(|e| {
                json!([
                    e["action"],
                    e["payload"]["status"],
                    e["payload"]["tasks_completed"]
                ])
            })
            .collect();
        assert_eq!(ends, [json!(["updated", status, tasks])], "{told:#?}");
    };
    ended(&told, &run, "completed", 1);
    let was = |told: &[Value], plan: Uuid| -> Vec<Value> {
        let of_it = told
            .iter()
            .filter(|e| e["entity_type"] == "plan" && e["entity_id"] == json!(plan));
        of_it.map(|e| json!([e["action"], e["payload"]])).collect()
    };
    let moved = |from: &str, to: &str| {
        [
            json!(["updated", {"status": to}]),
            json!(["status_changed", {"old_status": from, "new_status": to}]),
        ]
    };
    let expected = [
        moved("draft", "in_progress"),
        moved("in_progress", "completed"),
    ]
    .concat();
    assert_eq!(was(&told, plan), expected);
    assert_eq!(api.get(&one).await.1["project_id"], json!(project));

    // Once it is over there is nothing to stop: it stays as it ended, and so does the plan.
    let over = error(
        StatusCode::NOT_FOUND,
        &format!("No active run for plan {plan}"),
    );
    for (method, what, body) in [
        ("POST", "run/cancel", None),
        ("POST", "run/force-cancel", None),
        ("PATCH", "run/budget", Some(json!({"max_cost_usd": 3}))),
    ] {
        assert_eq!(api.ask(method, &of(plan, what), body).await, over, "{what}");
    }
    assert_eq!(api.get(&one).await.1["status"], "completed");
    assert_eq!(
        api.get(&of(plan, "run/status")).await.1["status"],
        "completed"
    );
    assert_eq!(
        api.get(&format!("/api/plans/{plan}")).await.1["plan"]["status"],
        "completed"
    );
    assert_eq!(api.since(), Vec::<Value>::new());

    // One that is taken away does not speak for itself: it is told that it ended.
    let mut stuck = RunnerState::new(Uuid::new_v4(), plan, 1, TriggerSource::Manual);
    (stuck.project_id, stuck.completed_tasks) = (Some(project), vec![done]);
    graph.create_plan_run(&stuck).await.unwrap();
    under_way(Some(stuck.clone())).await;
    assert_eq!(
        api.ask("POST", &of(plan, "run/force-cancel"), None).await.0,
        200
    );
    let told = api.since();
    assert!(told.iter().all(here), "{told:#?}");
    ended(&told, &json!(stuck.run_id), "cancelled", 1);
    assert_eq!(was(&told, plan), moved("completed", "cancelled"));
    under_way(None).await;
}

#[tokio::test]
async fn a_task_is_not_taken_up_again_while_another_plan_runs() {
    let _alone = alone_with_the_runner().await;
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, _, plan, failed) = a_plan_to_run(&graph, TaskStatus::Failed).await;
    let other = RunnerState::new(Uuid::new_v4(), Uuid::new_v4(), 1, TriggerSource::Manual);
    under_way(Some(other.clone())).await;
    let api = Api::running(graph.clone()).await;
    let busy = format!(
        "Plan {plan} not started: another plan run is active (run {} of plan {}), one run at a time.",
        other.run_id, other.plan_id
    );
    let again = format!("/api/plans/{plan}/run/tasks/{failed}/retry");
    assert_eq!(
        api.ask("POST", &again, None).await,
        error(StatusCode::CONFLICT, &busy)
    );
    assert_eq!(
        graph.get_task(failed).await.unwrap().unwrap().status,
        TaskStatus::Failed
    );
    under_way(None).await;
}

#[tokio::test]
async fn the_runs_that_are_asked_for_are_known() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let (status, workspace) = api
        .ask("POST", "/api/workspaces", Some(json!({"name": "Here"})))
        .await;
    assert!(status < 300, "{workspace}");
    let slug = workspace["slug"].as_str().unwrap();
    let elsewhere = test_plan_without_runs(&graph).await;
    let mut ids = Vec::new();
    for (of, status) in [
        (plan.id, PlanRunStatus::Completed),
        (plan.id, PlanRunStatus::Failed),
        (elsewhere, PlanRunStatus::Completed),
    ] {
        let mut run = RunnerState::new(Uuid::new_v4(), of, 1, TriggerSource::Manual);
        run.finalize(status);
        graph.create_plan_run(&run).await.unwrap();
        ids.push(run.run_id);
    }
    let inside = json!({"project_id": project.id});
    let (status, said) = api
        .ask(
            "POST",
            &format!("/api/workspaces/{slug}/projects"),
            Some(inside),
        )
        .await;
    assert!(status < 300, "{said}");
    for (asked, found) in [
        ("?status=completed".into(), vec![ids[2], ids[0]]),
        ("?status=".into(), vec![ids[2], ids[1], ids[0]]),
        (format!("?workspace_slug={slug}"), vec![ids[1], ids[0]]),
        (
            format!("?workspace_slug={slug}&status=failed"),
            vec![ids[1]],
        ),
        ("?workspace_slug=nowhere".into(), vec![]),
    ] {
        let (status, runs) = api.get(&format!("/api/runs{asked}")).await;
        let runs: Vec<Value> = runs
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["run_id"].clone())
            .collect();
        assert_eq!((status, json!(runs)), (200, json!(found)), "{asked}");
    }
    let whim = error(StatusCode::BAD_REQUEST, "Unknown run status: whim");
    assert_eq!(api.get("/api/runs?status=whim").await, whim);

    let nowhere = Uuid::new_v4();
    let lost = error(StatusCode::NOT_FOUND, &format!("Run {nowhere} not found"));
    for what in ["", "/agent-executions", "/gates", "/progress"] {
        assert_eq!(
            api.get(&format!("/api/runs/{nowhere}{what}")).await,
            lost,
            "{what}"
        );
    }
    let lost = error(StatusCode::NOT_FOUND, &format!("Plan {nowhere} not found"));
    assert_eq!(
        api.ask("POST", &format!("/api/plans/{nowhere}/runs/predict"), None)
            .await,
        lost
    );
    let some = Some(json!({"run_ids": [ids[0], ids[1], "the last one"]}));
    assert_eq!(
        api.ask(
            "POST",
            &format!("/api/plans/{}/runs/compare", plan.id),
            some
        )
        .await
        .0,
        422
    );

    // A pull request is opened from where the plan ran.
    let mut done = test_plan();
    done.status = PlanStatus::Completed;
    graph.create_plan(&done).await.unwrap();
    let why = "no directory is known for this plan: it never ran, and goes with no project";
    let asked = format!("/api/plans/{}/run/auto-pr", done.id);
    assert_eq!(
        api.ask("POST", &asked, None).await,
        error(StatusCode::BAD_REQUEST, why)
    );
}

#[tokio::test]
async fn a_trigger_goes_with_a_plan_and_can_be_read() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let its = |plan: Uuid| format!("/api/plans/{plan}/triggers");
    let nightly = || Some(json!({"config": {"cron": "0 3 * * *"}}));

    let nowhere = Uuid::new_v4();
    let lost = error(StatusCode::NOT_FOUND, &format!("Plan {nowhere} not found"));
    assert_eq!(api.ask("POST", &its(nowhere), nightly()).await, lost);
    // What could not be read would be for every call, or for none.
    let hook = |config: Value| Some(json!({"trigger_type": "webhook", "config": config}));
    let list = "config.event_filter must be a list of event names";
    for (config, why) in [
        (json!({"event_filter": "push"}), list),
        (json!({"event_filter": [1]}), list),
        (
            json!({"branch_pattern": 1}),
            "config.branch_pattern must be a text",
        ),
    ] {
        assert_eq!(
            api.ask("POST", &its(plan.id), hook(config)).await,
            error(StatusCode::BAD_REQUEST, why)
        );
    }
    let (status, refused) = api
        .ask("POST", &its(plan.id), hook(json!({"branch_pattern": "("})))
        .await;
    assert!(
        status == 400
            && refused["error"]
                .as_str()
                .unwrap()
                .starts_with("invalid config.branch_pattern: "),
        "{refused}"
    );
    assert_eq!(api.since(), Vec::<Value>::new());
    assert_eq!(api.get(&its(plan.id)).await, (200, json!([])));

    // Those who follow its project hear of it.
    let here = Some(project.id);
    let (_, trigger) = api.ask("POST", &its(plan.id), nightly()).await;
    api.told(
        "trigger",
        "created",
        &trigger["id"],
        json!({"plan_id": plan.id, "trigger_type": "schedule"}),
        here,
    );
    let one = |id: &str, what: &str| format!("/api/triggers/{id}{what}");
    let id = trigger["id"].as_str().unwrap();
    for (what, enabled) in [("/disable", false), ("/enable", true)] {
        api.ask("POST", &one(id, what), None).await;
        api.told(
            "trigger",
            "updated",
            &trigger["id"],
            json!({"enabled": enabled}),
            here,
        );
    }
    assert_eq!(api.ask("DELETE", &one(id, ""), None).await.0, 200);
    api.said("trigger", "deleted", &trigger["id"], |e| {
        e["project_id"] == json!(project.id)
    });

    // One that is not there does not go, and has fired nothing.
    let lost = error(StatusCode::NOT_FOUND, &format!("Trigger {id} not found"));
    assert_eq!(api.ask("DELETE", &one(id, ""), None).await, lost);
    assert_eq!(api.get(&one(id, "/firings")).await, lost);
    assert_eq!(api.since(), Vec::<Value>::new());
}

/// A page of a list.
fn page_of(items: Value, total: usize, limit: usize, offset: usize) -> (u16, Value) {
    let more = offset + items.as_array().unwrap().len() < total;
    let page =
        json!({"items": items, "total": total, "limit": limit, "offset": offset, "has_more": more});
    (200, page)
}

#[tokio::test]
async fn the_projects() {
    let graph = Arc::new(MockGraphStore::new());
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/projects";
    assert_eq!(api.get(all).await, page_of(json!([]), 0, 50, 0));

    let asked = json!({"name": "My  Project!", "description": "what it is for", "root_path": " /none/here "});
    let (status, made) = api.ask("POST", all, Some(asked)).await;
    let id = made["id"].clone();
    let mut whole = json!({
        "id": id, "name": "My  Project!", "slug": "my-project", "root_path": "/none/here", "profile": "software",
        "description": "what it is for", "created_at": made["created_at"], "last_synced": null,
        "file_count": 0, "plan_count": 0,
    });
    assert_eq!((status, &made), (200, &whole));
    let kind = "project";
    let says = json!({"name": "My  Project!", "slug": "my-project", "root_path": "/none/here", "profile": "software"});
    api.told(kind, "created", &id, says, None);
    // Every project has the protocols that a conversation goes by.
    let of_project = format!("/api/protocols?project_id={}", id.as_str().unwrap());
    until(&api, &of_project, |said| said["total"] != 0).await;

    // One without code.
    let asked =
        json!({"name": "Q3", "slug": "third.quarter", "profile": "work", "root_path": "  "});
    let (status, work) = api.ask("POST", all, Some(asked)).await;
    assert_eq!((status, &work["slug"]), (200, &json!("third.quarter")));
    assert_eq!(
        (&work["root_path"], &work["profile"], &work["description"]),
        (&Value::Null, &json!("work"), &Value::Null)
    );
    assert_eq!(
        api.get(&format!("{all}/third.quarter")).await,
        (200, work.clone())
    );

    // What it holds is counted.
    let project: Uuid = id.as_str().unwrap().parse().unwrap();
    for path in ["/none/here/a.rs", "/none/here/b.rs"] {
        let file = FileNode {
            path: path.into(),
            language: "rust".into(),
            hash: path.into(),
            last_parsed: "2026-01-02T03:04:05Z".parse().unwrap(),
            project_id: Some(project),
        };
        graph.upsert_file(&file).await.unwrap();
        graph.link_file_to_project(path, project).await.unwrap();
    }
    let mut plan = test_plan();
    plan.project_id = Some(project);
    graph.create_plan(&plan).await.unwrap();
    (whole["file_count"], whole["plan_count"]) = (json!(2), json!(1));
    let one = format!("{all}/my-project");
    assert_eq!(api.get(&one).await, (200, whole.clone()));

    // By name from the last, unless it is said otherwise.
    assert_eq!(api.get(all).await, page_of(json!([work, whole]), 2, 50, 0));
    for (asked, found, total) in [
        ("?sort_order=asc", json!([whole, work]), 2),
        (
            "?sort_by=created_at&sort_order=asc",
            json!([whole, work]),
            2,
        ),
        ("?limit=1&offset=1", json!([whole]), 2),
        ("?search=IT%20IS", json!([whole]), 1),
        ("?search=nowhere", json!([]), 0),
    ] {
        let said = api.get(&format!("{all}{asked}")).await;
        let (limit, offset) = match asked.starts_with("?limit") {
            true => (1, 1),
            false => (50, 0),
        };
        assert_eq!(said, page_of(found, total, limit, offset), "{asked}");
    }

    let done = (204, Value::Null);
    let change = json!({"name": "Its name", "description": "else", "root_path": "/none/there", "profile": "work"});
    assert_eq!(api.ask("PATCH", &one, Some(change)).await, done);
    let events = api.since();
    has_said(&events, kind, "updated", &id, |event| {
        let says = &event["payload"];
        (&says["name"], &says["root_path"], &says["profile"])
            == (&json!("Its name"), &json!("/none/there"), &json!("work"))
    });
    for (field, now) in [
        ("name", "Its name"),
        ("description", "else"),
        ("root_path", "/none/there"),
        ("profile", "work"),
    ] {
        whole[field] = json!(now);
    }
    assert_eq!(api.get(&one).await, (200, whole.clone()));
    // What is not said stays; no path at all is said by an empty one.
    assert_eq!(
        api.ask("PATCH", &one, Some(json!({"root_path": ""}))).await,
        done
    );
    whole["root_path"] = Value::Null;
    assert_eq!(api.get(&one).await, (200, whole.clone()));

    let taken = json!({"name": "x", "slug": "my-project"});
    let why = "Project with slug 'my-project' already exists";
    assert_eq!(
        api.ask("POST", all, Some(taken)).await,
        error(StatusCode::BAD_REQUEST, why)
    );
    for unread in [
        json!({"name": "x", "profile": "hobby"}),
        json!({"slug": "x"}),
    ] {
        assert_eq!(api.ask("POST", all, Some(unread)).await.0, 422);
    }
    for (asked, why) in [
        ("limit=101", "limit cannot exceed 100"),
        ("sort_order=up", "sort_order must be 'asc' or 'desc'"),
    ] {
        let refused = api.get(&format!("{all}?{asked}")).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    // What cannot be counted is not nothing.
    graph
        .fail_reads
        .lock()
        .unwrap()
        .insert("count_project_files");
    assert_eq!((api.get(all).await.0, api.get(&one).await.0), (500, 500));
    graph.fail_reads.lock().unwrap().clear();

    api.since();
    assert_eq!(api.ask("DELETE", &one, None).await, done);
    api.told(kind, "deleted", &id, json!({"slug": "my-project"}), None);
    assert_eq!(api.get(all).await, page_of(json!([work]), 1, 50, 0));
    assert_eq!(api.get(&format!("/api/plans/{}", plan.id)).await.0, 404);
    let none = error(StatusCode::NOT_FOUND, "Project 'my-project' not found");
    for (method, path, body) in [
        ("GET", "", None),
        ("PATCH", "", Some(json!({"name": "x"}))),
        ("DELETE", "", None),
        ("GET", "/plans", None),
        ("GET", "/code/search?q=x", None),
        ("POST", "/sync", None),
    ] {
        let said = api.ask(method, &format!("{one}{path}"), body).await;
        assert_eq!(said, none, "{method} {path}");
    }
}

#[tokio::test]
async fn what_a_project_holds() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut plans = [(); 3].map(|()| test_plan());
    for (rank, plan) in plans.iter_mut().enumerate() {
        plan.project_id = Some(project.id);
        plan.priority = rank as i32;
    }
    plans[1].status = PlanStatus::Completed;
    for plan in &plans {
        graph.create_plan(plan).await.unwrap();
    }
    graph.create_plan(&test_plan()).await.unwrap();
    let search = Arc::new(MockSearchStore::new());
    let code = |path: &str, language: &str, project_slug: &str| CodeDocument {
        id: path.into(),
        path: path.into(),
        language: language.into(),
        symbols: vec!["take_a_lock".into()],
        docstrings: "Locks".into(),
        signatures: vec!["fn take_a_lock()".into()],
        imports: vec![],
        project_id: project.id.to_string(),
        project_slug: project_slug.into(),
    };
    let here = [
        code("a.rs", "rust", &project.slug),
        code("b.py", "python", &project.slug),
    ];
    for document in here.iter().chain([&code("c.rs", "rust", "elsewhere")]) {
        search.index_code(document).await.unwrap();
    }
    let mut state = mock_app_state_with_graph(graph.clone());
    state.meili = search.clone();
    let api = Api::over(state).await;
    let of = |path: &str| format!("/api/projects/{}{path}", project.slug);

    let ids = |said: (u16, Value)| {
        assert_eq!(said.0, 200, "{}", said.1);
        let ids = said.1["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|plan| plan["id"].clone());
        (
            ids.collect::<Vec<_>>(),
            said.1["total"].clone(),
            said.1["limit"].clone(),
            said.1["has_more"].clone(),
        )
    };
    let [low, mid, high] = plans.each_ref().map(|plan| json!(plan.id));
    let (found, total, limit, more) = ids(api.get(&of("/plans")).await);
    assert_eq!(
        (found, total, limit, more),
        (
            vec![high.clone(), mid.clone(), low.clone()],
            json!(3),
            json!(50),
            json!(false)
        )
    );
    let (found, total, limit, more) = ids(api.get(&of("/plans?limit=1&offset=1")).await);
    assert_eq!(
        (found, total, limit, more),
        (vec![mid.clone()], json!(3), json!(1), json!(true))
    );
    let (found, total, ..) = ids(api.get(&of("/plans?status=completed")).await);
    assert_eq!((found, total), (vec![mid.clone()], json!(1)));
    let (found, total, ..) = ids(api.get(&of("/plans?status=draft,%20completed")).await);
    assert_eq!((found, total), (vec![high, mid, low], json!(3)));

    let searched = api.get(&of("/code/search?q=lock")).await;
    assert_eq!(searched, (200, json!(here)));
    assert_eq!(
        api.get(&of("/code/search?q=lock&language=python")).await,
        (200, json!([here[1]]))
    );
    assert_eq!(
        api.get(&of("/code/search?q=lock&limit=1")).await,
        (200, json!([here[0]]))
    );
    assert_eq!(api.get(&of("/code/search")).await.0, 400);

    let (status, level) = api.get(&of("/scaffolding")).await;
    assert_eq!((status, &level["is_overridden"]), (200, &json!(false)));
    let put = |level: Value| {
        api.ask(
            "PUT",
            "/api/projects/test-project/scaffolding",
            Some(json!({"level": level})),
        )
    };
    let (status, set) = put(json!(1)).await;
    assert_eq!(
        (status, &set["level"], &set["is_overridden"]),
        (200, &json!(1), &json!(true))
    );
    assert_eq!(api.get(&of("/scaffolding")).await, (200, set));
    let refused = put(json!(5)).await;
    assert_eq!(
        refused,
        error(StatusCode::BAD_REQUEST, "Scaffolding level must be 0-4")
    );
    assert_eq!(put(Value::Null).await, (200, level));
    assert_eq!(api.get("/api/projects/none/scaffolding").await.0, 404);

    // It goes with its code, and nothing else does.
    assert_eq!(api.ask("DELETE", &of(""), None).await.0, 204);
    let left = search.code_documents.read().await.clone();
    assert_eq!(json!(left), json!([code("c.rs", "rust", "elsewhere")]));
}

#[tokio::test]
async fn where_the_work_of_a_project_is() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let [mut first, second] = [(); 2].map(|()| test_task());
    first.status = TaskStatus::Completed;
    for task in [&first, &second] {
        graph.create_task(plan.id, task).await.unwrap();
    }
    graph
        .add_task_dependency(second.id, first.id)
        .await
        .unwrap();
    let api = Api::new(graph.clone()).await;
    let (status, milestone) = api
        .ask(
            "POST",
            &format!("/api/projects/{}/milestones", project.id),
            Some(json!({"title": "alpha"})),
        )
        .await;
    assert_eq!(status, 200, "{milestone}");
    let of_milestone = format!(
        "/api/milestones/{}/tasks",
        milestone["id"].as_str().unwrap()
    );
    let linked = api
        .ask("POST", &of_milestone, Some(json!({"task_id": first.id})))
        .await;
    assert!(linked.0 < 300, "{linked:?}");
    let (status, release) = api
        .ask(
            "POST",
            &format!("/api/projects/{}/releases", project.id),
            Some(json!({"version": "1.0"})),
        )
        .await;
    assert_eq!(status, 200, "{release}");

    let (status, roadmap) = api
        .get(&format!("/api/projects/{}/roadmap", project.id))
        .await;
    assert_eq!(status, 200);
    let progress = json!({
        "total_tasks": 2, "completed_tasks": 1, "in_progress_tasks": 0, "pending_tasks": 1, "percentage": 50.0,
    });
    assert_eq!(roadmap["progress"], progress);
    let [of_the_milestone] = &roadmap["milestones"].as_array().unwrap()[..] else {
        panic!("{roadmap}")
    };
    assert_eq!(of_the_milestone["milestone"]["id"], milestone["id"]);
    assert_eq!(of_the_milestone["tasks"][0]["id"], json!(first.id));
    assert_eq!(
        (
            &of_the_milestone["progress"]["total"],
            &of_the_milestone["progress"]["completed"]
        ),
        (&json!(1), &json!(1))
    );
    let of_the_release = &roadmap["releases"][0];
    assert_eq!(of_the_release["release"]["id"], release["id"]);
    assert_eq!(
        (&of_the_release["tasks"], &of_the_release["commits"]),
        (&json!([]), &json!([]))
    );
    assert_eq!(
        roadmap["dependency_graph"]["edges"],
        json!([{"from": second.id, "to": first.id}])
    );
    assert_eq!(
        roadmap["dependency_graph"]["nodes"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let by_slug = api
        .get(&format!("/api/projects/{}/roadmap", project.slug))
        .await;
    assert_eq!((by_slug.0, &by_slug.1["progress"]), (200, &progress));
    let none = error(StatusCode::NOT_FOUND, "Project 'none' not found");
    assert_eq!(api.get("/api/projects/none/roadmap").await, none);

    let counts = json!({
        "total": 2, "completed": 1, "in_progress": 0, "blocked": 0, "pending": 1, "failed": 0, "interrupted": 0,
        "percentage": 50.0,
    });
    let nobody = Uuid::new_v4();
    for (kind, id) in [("plan", plan.id), ("project", project.id)] {
        let said = api
            .get(&format!("/api/progress?kind={kind}&ids={id}"))
            .await;
        assert_eq!(said, (200, json!({ id.to_string(): counts })), "{kind}");
    }
    let of_milestone = format!(
        "/api/progress?kind=milestone&ids={}",
        milestone["id"].as_str().unwrap()
    );
    let said = api.get(&of_milestone).await.1;
    assert_eq!(
        said[milestone["id"].as_str().unwrap()]["percentage"],
        json!(100.0)
    );
    let several = api
        .get(&format!(
            "/api/progress?kind=plan&ids={nobody},%20{}",
            plan.id
        ))
        .await;
    assert_eq!((several.0, &several.1[plan.id.to_string()]), (200, &counts));
    assert_eq!(
        several.1[nobody.to_string()]["total"],
        0,
        "it is there, with nothing"
    );
    assert_eq!(
        api.get("/api/progress?kind=plan&ids=").await,
        (200, json!({}))
    );
    let unread = error(StatusCode::BAD_REQUEST, "Invalid UUID: x");
    assert_eq!(api.get("/api/progress?kind=plan&ids=x").await, unread);
    let many = vec![nobody.to_string(); 201].join(",");
    let refused = error(StatusCode::BAD_REQUEST, "At most 200 ids per request");
    assert_eq!(
        api.get(&format!("/api/progress?kind=plan&ids={many}"))
            .await,
        refused
    );
    assert_eq!(api.get("/api/progress?kind=whim&ids=").await.0, 400);
}

/// A project whose code is on the disk: a file that calls another.
async fn a_project_with_code(graph: &MockGraphStore) -> (tempfile::TempDir, ProjectNode) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("main.rs"),
        "mod lock;\nfn main() { lock::take(); }\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("lock.rs"), "pub fn take() {}\n").unwrap();
    let mut project = test_project();
    project.root_path = dir
        .path()
        .canonicalize()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    graph.create_project(&project).await.unwrap();
    (dir, project)
}

#[tokio::test]
async fn the_code_of_a_project_is_read() {
    let graph = Arc::new(MockGraphStore::new());
    let (dir, project) = a_project_with_code(&graph).await;
    let mut api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}", project.slug);
    let sync = format!("{one}/sync");

    let read = |synced: u32, skipped: u32, deleted: u32| json!({"files_synced": synced, "files_skipped": skipped, "files_deleted": deleted, "errors": 0});
    let without_symbols = |mut said: (u16, Value)| {
        said.1.as_object_mut().unwrap().remove("symbols_deleted");
        said
    };
    let said = api.ask("POST", &sync, None).await;
    assert_eq!(without_symbols(said), (200, read(2, 0, 0)));
    let id = json!(project.id);
    api.said("project", "synced", &id, |event| {
        let says = &event["payload"];
        let first = (
            &says["is_first_sync"],
            &says["files_parsed"],
            &says["files_skipped"],
        );
        first == (&json!(true), &json!(2), &json!(0)) && event["project_id"] == id
    });
    assert!(api.get(&one).await.1["last_synced"].is_string());
    // What did not change is not read again, unless it is asked for.
    let said = api.ask("POST", &sync, None).await;
    assert_eq!(without_symbols(said), (200, read(0, 2, 0)));
    api.said("project", "synced", &id, |event| {
        event["payload"]["is_first_sync"] == false
    });
    let said = api.ask("POST", &format!("{sync}?force=true"), None).await;
    assert_eq!(without_symbols(said), (200, read(2, 0, 0)));

    // By its path, for that project or for none.
    std::fs::write(
        dir.path().join("lock.rs"),
        "pub fn take() {}\npub fn free() {}\n",
    )
    .unwrap();
    let asked = json!({"path": project.root_path, "project_id": project.id});
    let said = api.ask("POST", "/api/sync", Some(asked)).await;
    assert_eq!(without_symbols(said), (200, read(1, 1, 0)));
    let elsewhere = tempfile::tempdir().unwrap();
    std::fs::write(elsewhere.path().join("alone.rs"), "fn alone() {}\n").unwrap();
    let path = elsewhere.path().canonicalize().unwrap();
    let said = api
        .ask("POST", "/api/sync", Some(json!({ "path": path })))
        .await;
    assert_eq!(without_symbols(said), (200, read(1, 0, 0)));
    let nobody = Uuid::new_v4();
    let asked = |id: &str| json!({"path": path, "project_id": id});
    let said = api.ask("POST", "/api/sync", Some(asked("x"))).await;
    assert_eq!(
        said,
        error(StatusCode::BAD_REQUEST, "Invalid project_id: x")
    );
    let said = api
        .ask("POST", "/api/sync", Some(asked(&nobody.to_string())))
        .await;
    assert_eq!(
        said,
        error(
            StatusCode::NOT_FOUND,
            &format!("Project not found: {nobody}")
        )
    );

    // One without code has nothing to read.
    let asked = json!({"name": "Papers", "profile": "work"});
    assert_eq!(api.ask("POST", "/api/projects", Some(asked)).await.0, 200);
    let mut nothing = read(0, 0, 0);
    nothing["skipped_reason"] = json!("project has no root_path; nothing to sync");
    let said = api.ask("POST", "/api/projects/papers/sync", None).await;
    assert_eq!(without_symbols(said), (200, nothing));
    assert_eq!(
        api.get("/api/projects/papers").await.1["last_synced"],
        Value::Null
    );
}

#[tokio::test]
async fn the_code_that_is_watched() {
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, project) = a_project_with_code(&graph).await;
    let api = Api::new(graph.clone()).await;
    let watch = "/api/watch";
    let nothing = json!({"running": false, "watched_paths": [], "watched_projects": []});
    assert_eq!(api.get(watch).await, (200, nothing.clone()));

    let asked = json!({"path": project.root_path, "project_id": project.id});
    let it = json!({"project_id": project.id, "slug": project.slug, "path": project.root_path});
    let on =
        json!({"running": true, "watched_paths": [project.root_path], "watched_projects": [it]});
    assert_eq!(
        api.ask("POST", watch, Some(asked.clone())).await,
        (200, on.clone())
    );
    assert_eq!(api.get(watch).await, (200, on.clone()));
    let kept = || async {
        graph
            .get_project(project.id)
            .await
            .unwrap()
            .unwrap()
            .watch_enabled
    };
    assert!(kept().await);
    let one = format!("{watch}?project_id={}", project.id);
    assert_eq!(api.ask("DELETE", &one, None).await, (200, nothing.clone()));
    assert!(
        !kept().await,
        "it is not watched again when the server starts"
    );
    assert_eq!(api.get(watch).await, (200, nothing.clone()));

    // All of them, and what goes with no project.
    let elsewhere = tempfile::tempdir().unwrap();
    let path = elsewhere.path().canonicalize().unwrap();
    assert_eq!(api.ask("POST", watch, Some(asked)).await, (200, on));
    let (status, both) = api.ask("POST", watch, Some(json!({ "path": path }))).await;
    assert_eq!(
        (status, both["watched_paths"].as_array().unwrap().len()),
        (200, 2)
    );
    assert_eq!(both["watched_projects"], json!([it]));
    assert!(kept().await);
    assert_eq!(api.ask("DELETE", watch, None).await, (200, nothing));
    assert!(!kept().await);
}

#[tokio::test]
async fn how_a_project_is_named_and_found() {
    let graph = Arc::new(MockGraphStore::new());
    let mut api = Api::new(graph.clone()).await;
    let all = "/api/projects";
    let asked = json!({"name": "Night Owl", "slug": "bird.rs", "description": "it hoots"});
    let (_, made) = api.ask("POST", all, Some(asked)).await;
    assert_eq!(
        api.ask("POST", all, Some(json!({"name": "Day"}))).await.0,
        200
    );
    for words in ["night", "BIRD.RS", "hoots"] {
        let (_, found) = api.get(&format!("{all}?search={words}")).await;
        assert_eq!(found["items"], json!([made]), "{words}");
    }

    let one = format!("{all}/bird.rs");
    api.since();
    let none = json!({ "description": null });
    let done = (204, Value::Null);
    assert_eq!(api.ask("PATCH", &one, Some(none.clone())).await, done);
    api.told("project", "updated", &made["id"], none, None);
    assert_eq!(api.get(&one).await.1["description"], Value::Null);

    // It has to have a name, a place in a path, and code that is found from anywhere.
    for (asked, why) in [
        (json!({"name": " "}), "name cannot be empty"),
        (json!({"name": "!!!"}), "this name gives no slug: say one (`slug`)"),
        (
            json!({"name": "x", "slug": "a/b"}),
            "Invalid slug 'a/b': it is a part of a path, without spaces, '/', '\\', '?', '#' or '%'",
        ),
        (
            json!({"name": "x", "root_path": "src"}),
            "root_path must be a whole path, from the root or from `~`: 'src' is not",
        ),
    ] {
        let refused = api.ask("POST", all, Some(asked)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    for asked in [json!({"name": ""}), json!({"root_path": "."})] {
        assert_eq!(api.ask("PATCH", &one, Some(asked)).await.0, 400);
    }
    assert_eq!(
        api.get(&format!("{one}/plans?limit=5000")).await.1["limit"],
        100
    );
    let nobody = Uuid::new_v4();
    let refused = api.get(&format!("{all}/{nobody}/roadmap")).await;
    let why = format!("Project {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &why));
}

/// A request can be cut: its caller goes away, or it lasts for more than a minute.
#[tokio::test]
async fn what_takes_long_goes_to_its_end() {
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, project) = a_project_with_code(&graph).await;
    let mut api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}", project.slug);
    let id = json!(project.id);
    let sync = format!("{one}/sync");
    for (method, uri, told) in [("POST", &sync, "synced"), ("DELETE", &one, "deleted")] {
        {
            // What is written of a project waits until nobody looks at them any more.
            let _looked_at = graph.projects.read().await;
            let asked = api.ask(method, uri, None);
            let cut = tokio::time::timeout(Duration::from_millis(500), asked).await;
            assert!(cut.is_err(), "{cut:?}");
        }
        let mut events = Vec::new();
        for _ in 0..100 {
            events.extend(api.since());
            if events
                .iter()
                .any(|e| e["action"] == told && e["entity_type"] == "project")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        has_said(&events, "project", told, &id, |_| true);
        let (status, now) = api.get(&one).await;
        match told {
            "synced" => assert!(
                now["last_synced"].is_string() && now["file_count"] == 2,
                "{now}"
            ),
            _ => assert_eq!(status, 404),
        }
    }
}

#[tokio::test]
async fn a_directory_says_nothing_of_the_rest_of_its_project() {
    let graph = Arc::new(MockGraphStore::new());
    let (dir, project) = a_project_with_code(&graph).await;
    std::fs::create_dir(dir.path().join("in")).unwrap();
    for name in ["a", "b"] {
        std::fs::write(
            dir.path().join(format!("in/{name}.rs")),
            format!("fn {name}() {{}}\n"),
        )
        .unwrap();
    }
    let api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}", project.slug);
    assert_eq!(
        api.ask("POST", &format!("{one}/sync"), None).await.1["files_synced"],
        4
    );

    std::fs::remove_file(dir.path().join("in/b.rs")).unwrap();
    let inside = json!({"path": format!("{}/in", project.root_path), "project_id": project.id});
    let (status, said) = api.ask("POST", "/api/sync", Some(inside)).await;
    let counts =
        ["files_synced", "files_skipped", "files_deleted"].map(|count| said[count].clone());
    assert_eq!((status, counts), (200, [0, 1, 1].map(Value::from)));
    assert_eq!(api.get(&one).await.1["file_count"], 3);

    let elsewhere = tempfile::tempdir().unwrap();
    let path = elsewhere.path().canonicalize().unwrap();
    let path = path.to_str().unwrap();
    let outside = format!(
        "'{path}' is not in the directory of project '{}' ({})",
        project.slug, project.root_path
    );
    let relative = "path must be a whole path, from the root or from `~`: 'src' is not";
    for (asked, why) in [
        (
            json!({"path": path, "project_id": project.id}),
            outside.as_str(),
        ),
        (json!({"path": "/none"}), "No directory at '/none'"),
        (json!({"path": "src"}), relative),
    ] {
        let refused = api.ask("POST", "/api/sync", Some(asked)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    assert_eq!(api.get(&one).await.1["file_count"], 3);

    // One whose directory is not there was not read.
    let asked = json!({"name": "Gone", "root_path": "/none"});
    assert_eq!(api.ask("POST", "/api/projects", Some(asked)).await.0, 200);
    let (status, said) = api.ask("POST", "/api/projects/gone/sync", None).await;
    let why = json!("no directory at /none; nothing to sync");
    assert_eq!((status, &said["skipped_reason"]), (200, &why));
    assert_eq!(
        api.get("/api/projects/gone").await.1["last_synced"],
        Value::Null
    );
}

#[tokio::test]
async fn a_project_that_is_made_or_moved_is_read() {
    let graph = Arc::new(MockGraphStore::new());
    let mut api = Api::new(graph.clone()).await;
    let [here, there] = [(); 2].map(|()| tempfile::tempdir().unwrap());
    let [here, there] = [("here.rs", &here), ("there.rs", &there)].map(|(file, dir)| {
        std::fs::write(dir.path().join(file), "fn at() {}\n").unwrap();
        dir.path()
            .canonicalize()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    });
    let files = || async { graph.files.read().await.keys().cloned().collect::<Vec<_>>() };

    let asked = json!({"name": "Nomad", "root_path": here});
    let (_, made) = api.ask("POST", "/api/projects", Some(asked)).await;
    let one = "/api/projects/nomad";
    let now = until(&api, one, |said| said["last_synced"] != Value::Null).await;
    assert_eq!(
        (&now["file_count"], files().await),
        (&json!(1), vec![format!("{here}/here.rs")])
    );
    let watched = |path: &str| json!([{"project_id": made["id"], "slug": "nomad", "path": path}]);
    assert_eq!(
        api.get("/api/watch").await.1["watched_projects"],
        watched(&here)
    );

    let moved = api
        .ask("PATCH", one, Some(json!({ "root_path": there })))
        .await;
    assert_eq!(moved.0, 204);
    let read = now["last_synced"].clone();
    let now = until(&api, one, |said| said["last_synced"] != read).await;
    assert_eq!(
        (&now["file_count"], files().await),
        (&json!(1), vec![format!("{there}/there.rs")])
    );
    assert_eq!(
        api.get("/api/watch").await.1["watched_projects"],
        watched(&there)
    );

    // Without code any more, it is not watched.
    assert_eq!(
        api.ask("PATCH", one, Some(json!({"root_path": ""})))
            .await
            .0,
        204
    );
    until(&api, "/api/watch", |said| said["running"] == false).await;
    let kinds = api.since();
    let synced = kinds
        .iter()
        .filter(|e| e["entity_type"] == "project" && e["action"] == "synced");
    assert_eq!(synced.count(), 2, "{kinds:#?}");
}

/// What is known of a file once it is written: the system may not be listening yet the first time.
async fn once_written(graph: &MockGraphStore, file: &Path) -> FileNode {
    let path = file.to_str().unwrap();
    let known = || async { graph.files.read().await.get(path).cloned() };
    let before = known().await;
    tokio::time::sleep(Duration::from_millis(250)).await;
    for turn in 0..6 {
        std::fs::write(file, format!("fn written() {{}} // {turn} {before:?}\n")).unwrap();
        for _ in 0..50 {
            let now = known()
                .await
                .filter(|now| before.as_ref().is_none_or(|b| b.hash != now.hash));
            if let Some(now) = now {
                return now;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    panic!("{path} is not read")
}

#[tokio::test]
async fn what_is_watched_is_what_is_said() {
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, project) = a_project_with_code(&graph).await;
    let api = Api::new(graph.clone()).await;
    let watch = "/api/watch";
    let elsewhere = tempfile::tempdir().unwrap();
    let elsewhere = elsewhere.path().canonicalize().unwrap();
    let nobody = Uuid::new_v4();
    for (asked, status, why) in [
        (
            json!({ "project_id": nobody }),
            404,
            format!("Project not found: {nobody}"),
        ),
        (
            json!({"path": project.root_path, "project_id": "x"}),
            400,
            "Invalid project_id: x".into(),
        ),
        (
            json!({"path": "/none"}),
            400,
            "No directory at '/none'".into(),
        ),
        (
            json!({}),
            400,
            "say what to watch: a `path`, or a `project_id`".into(),
        ),
        (
            json!({"path": elsewhere, "project_id": project.id}),
            400,
            format!(
                "'{}' is not in the directory of project '{}' ({})",
                elsewhere.display(),
                project.slug,
                project.root_path
            ),
        ),
    ] {
        let refused = api.ask("POST", watch, Some(asked)).await;
        assert_eq!(refused, (status, json!({ "error": why })));
    }
    let unread = api
        .ask("DELETE", &format!("{watch}?project_id=x"), None)
        .await;
    assert_eq!(
        unread,
        error(StatusCode::BAD_REQUEST, "Invalid project_id: x")
    );
    assert_eq!(api.get(watch).await.1["running"], false);

    // Its directory does not have to be said, and that it is watched does not have to be kept.
    let fails = &graph.mock_fail_set_watch_enabled;
    fails.store(true, Ordering::SeqCst);
    let (status, on) = api
        .ask("POST", watch, Some(json!({"project_id": project.id})))
        .await;
    assert_eq!(
        (status, &on["watched_paths"]),
        (200, &json!([project.root_path]))
    );
    let of_it = Path::new(&project.root_path).join("of_it.rs");
    let read = once_written(&graph, &of_it).await;
    assert_eq!(read.project_id, Some(project.id));

    // While it runs, one comes and the other goes: nothing is read there any more, for no project either.
    let (_, both) = api
        .ask("POST", watch, Some(json!({ "path": elsewhere })))
        .await;
    assert_eq!(both["watched_paths"].as_array().unwrap().len(), 2);
    let gone = api
        .ask(
            "DELETE",
            &format!("{watch}?project_id={}", project.id),
            None,
        )
        .await;
    assert_eq!(
        (gone.0, &gone.1["watched_paths"]),
        (200, &json!([elsewhere]))
    );
    std::fs::write(&of_it, "fn changed() {}\n").unwrap();
    assert_eq!(
        once_written(&graph, &elsewhere.join("alone.rs"))
            .await
            .project_id,
        None
    );
    let still = graph.files.read().await[of_it.to_str().unwrap()].clone();
    assert_eq!(
        (still.hash, still.project_id),
        (read.hash, Some(project.id))
    );
}

// ============================================================================
// The graphs
// ============================================================================

/// The labels of the nodes of this kind that a graph shows, in order.
fn shown<'a>(graph: &'a Value, kind: &str) -> Vec<&'a str> {
    let nodes = graph["nodes"].as_array().unwrap().iter();
    let mut labels: Vec<_> = nodes
        .filter(|node| node["type"] == kind)
        .map(|node| node["label"].as_str().unwrap())
        .collect();
    labels.sort_unstable();
    labels
}

/// The edges of a graph: what, from, to, in order.
fn drawn(graph: &Value) -> Vec<[String; 3]> {
    let text = |said: &Value| said.as_str().unwrap().to_string();
    let edges = graph["edges"].as_array().unwrap().iter();
    let edges = edges.map(|e| [&e["type"], &e["source"], &e["target"]].map(text));
    let mut edges: Vec<_> = edges.collect();
    edges.sort();
    edges
}

fn edge(kind: &str, from: impl ToString, to: impl ToString) -> [String; 3] {
    [kind.to_string(), from.to_string(), to.to_string()]
}

/// A project of three files, `main` in one community with `lib`, and `odd` in another.
async fn a_project_to_draw(graph: &MockGraphStore, name: &str) -> (ProjectNode, [String; 3]) {
    let project = test_project_named(name);
    graph.create_project(&project).await.unwrap();
    let files = ["main", "lib", "odd"].map(|file| format!("{}/{file}.rs", project.root_path));
    let nodes = files.clone().map(|path| FileNode {
        path,
        language: "rust".to_string(),
        hash: "h".to_string(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    });
    graph.batch_upsert_files(&nodes).await.unwrap();
    for (to, of) in [(&files[1], "crate::lib"), (&files[2], "crate::odd")] {
        let imports = graph.create_import_relationship(&files[0], to, of);
        imports.await.unwrap();
    }
    for (file, name, line) in [(&files[0], "run", 3), (&files[2], "stop", 7)] {
        let function = serde_json::from_value(json!({
            "name": name, "visibility": "public", "params": [], "return_type": null, "generics": [],
            "is_async": false, "is_unsafe": false, "complexity": 1, "file_path": file,
            "line_start": line, "line_end": line, "docstring": null,
        }));
        graph.upsert_function(&function.unwrap()).await.unwrap();
    }
    let run = format!("{}::run", files[0]);
    let calls = graph.create_call_relationship(&run, "stop", Some(project.id), 1.0, "");
    calls.await.unwrap();
    let about = [(0, 0.5, "core"), (0, 0.3, "core"), (1, 0.2, "rest")];
    let about = std::iter::zip(&files, about).map(|(path, (community_id, pagerank, label))| {
        FileAnalyticsUpdate {
            path: path.clone(),
            pagerank,
            betweenness: 0.1,
            community_id,
            community_label: label.to_string(),
            clustering_coefficient: 0.0,
            component_id: 0,
        }
    });
    let about: Vec<_> = about.collect();
    graph.batch_update_file_analytics(&about).await.unwrap();
    (project, files)
}

#[tokio::test]
async fn the_code_of_a_project_is_drawn() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, [main, lib, odd]) = a_project_to_draw(&graph, "Drawn").await;
    let api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}/graph", project.slug);

    // The code, when nothing is said.
    let (status, code) = api.get(&one).await;
    assert_eq!(status, 200);
    let keys: Vec<_> = code.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["communities", "edges", "nodes", "stats"]);
    let of_main = json!({
        "id": main, "type": "file", "label": "main.rs", "layer": "code",
        "attributes": {
            "language": "rust", "pagerank": 0.5, "betweenness": 0.1, "community_id": 0,
            "community_label": "core", "imports": 2, "dependents": 0,
        },
    });
    let of_run = json!({
        "id": format!("{main}:run:3"), "type": "function", "label": "run", "layer": "code",
        "attributes": {"file_path": main, "visibility": "public", "line_start": 3},
    });
    let nodes = code["nodes"].as_array().unwrap();
    assert!(
        nodes.contains(&of_main) && nodes.contains(&of_run),
        "{code:#}"
    );
    assert_eq!(shown(&code, "file"), ["lib.rs", "main.rs", "odd.rs"]);
    let (run, stop) = (format!("{main}:run:3"), format!("{odd}:stop:7"));
    let edges = [
        edge("CALLS", &run, &stop),
        edge("CONTAINS", &main, &run),
        edge("CONTAINS", &odd, &stop),
        edge("IMPORTS", &main, &lib),
        edge("IMPORTS", &main, &odd),
    ];
    assert_eq!(drawn(&code), edges);
    let link = json!({"source": main, "target": lib, "type": "IMPORTS", "layer": "code"});
    assert!(code["edges"].as_array().unwrap().contains(&link));
    assert_eq!(code["stats"], json!({"code": {"nodes": 5, "edges": 5}}));
    let communities = code["communities"].as_array().unwrap();
    let core = communities.iter().find(|c| c["id"] == 0).unwrap();
    assert_eq!(
        (&core["label"], &core["file_count"]),
        (&json!("core"), &json!(2))
    );
    assert_eq!(communities.len(), 2);

    // As many nodes as are asked for, the files first.
    let (_, few) = api.get(&format!("{one}?limit=2")).await;
    assert_eq!(
        (shown(&few, "file").len(), shown(&few, "function").len()),
        (2, 0)
    );
    let nobody = api.get("/api/projects/nobody/graph").await;
    assert_eq!(nobody.0, 404);
    for (asked, why) in [
        (
            "since=yesterday",
            "Invalid `since`: 'yesterday' is not an ISO 8601 / RFC 3339 date-time (expected e.g. 2026-11-02T10:00:00Z)",
        ),
        (
            "since=2026-11-02T10:00:00Z&updated_after=2026-11-02T11:00:00Z",
            "`since` and `updated_after` are aliases but carry different values",
        ),
    ] {
        let refused = api.get(&format!("{one}?{asked}")).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    assert_eq!(
        api.get(&format!("{one}?include_deleted=perhaps")).await.0,
        400
    );
}

#[tokio::test]
async fn a_community_is_drawn_without_the_symbols_of_the_others() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, [main, lib, _]) = a_project_to_draw(&graph, "Community").await;
    let api = Api::new(graph).await;
    let core = format!("/api/projects/{}/graph?community=0", project.slug);
    let (_, core) = api.get(&core).await;
    let functions = shown(&core, "function");
    assert_eq!(
        (shown(&core, "file"), functions),
        (vec!["lib.rs", "main.rs"], vec!["run"])
    );
    let run = format!("{main}:run:3");
    assert_eq!(
        drawn(&core),
        [edge("CONTAINS", &main, run), edge("IMPORTS", main, lib)]
    );
}

/// The work of a project and what is known of it, with a link of each kind; and every edge of its graph.
async fn all_that_is_drawn(
    graph: &MockGraphStore,
    project: &ProjectNode,
    [main, lib, odd]: &[String; 3],
) -> Vec<[String; 3]> {
    let id = project.id;
    let mut plan = test_plan();
    (plan.project_id, plan.status) = (Some(id), PlanStatus::InProgress);
    graph.create_plan(&plan).await.unwrap();
    let mut task = test_task();
    (task.title, task.status) = (Some("the task".to_string()), TaskStatus::InProgress);
    graph.create_task(plan.id, &task).await.unwrap();
    let step = test_step(1, "a step");
    graph.create_step(task.id, &step).await.unwrap();
    let [of_plan, of_task] = ["c1", "c2"].map(|hash| test_commit(hash, "feat: it\n\nwhy"));
    for commit in [&of_plan, &of_task] {
        graph.create_commit(commit).await.unwrap();
        let files = [lib.clone().into()];
        graph
            .create_commit_touches(&commit.hash, &files)
            .await
            .unwrap();
    }
    graph.link_commit_to_plan("c1", plan.id).await.unwrap();
    graph.link_commit_to_task("c2", task.id).await.unwrap();
    let constraint = test_constraint(ConstraintType::Security, "no secret in the logs");
    graph.create_constraint(plan.id, &constraint).await.unwrap();

    let [note, other, gone] =
        ["a note", "another", "gone"].map(|said| test_note(id, NoteType::Gotcha, said));
    for note in [&note, &other, &gone] {
        graph.create_note(note).await.unwrap();
    }
    let obsolete = Some(NoteStatus::Obsolete);
    let gone = graph.update_note(gone.id, None, None, obsolete, None, None);
    gone.await.unwrap();
    for (kind, to) in [
        (EntityType::File, main.clone()),
        (EntityType::Function, format!("{main}:run:3")),
        (EntityType::Task, task.id.to_string()),
    ] {
        let linked = graph.link_note_to_entity(note.id, &kind, &to, None, None);
        linked.await.unwrap();
    }
    graph
        .create_synapses(note.id, &[(other.id, 0.8)])
        .await
        .unwrap();
    let decision = test_decision("which lock", "one writer");
    graph.create_decision(task.id, &decision).await.unwrap();
    let affects = graph.add_decision_affects(decision.id, "File", odd, Some("less"));
    affects.await.unwrap();

    let skill = SkillNode::new(Some(id), "a skill");
    graph.create_skill(&skill).await.unwrap();
    let member = graph.add_skill_member(skill.id, "note", note.id);
    member.await.unwrap();
    let states = ["start", "end"].map(|name| (Uuid::new_v4(), name));
    let mut protocol = Protocol::new(Some(id), "a protocol", states[0].0);
    protocol.skill_id = Some(skill.id);
    graph.upsert_protocol(&protocol).await.unwrap();
    for (state, name) in states {
        let mut node = ProtocolState::new(protocol.id, name);
        node.id = state;
        graph.upsert_protocol_state(&node).await.unwrap();
    }
    let next = ProtocolTransition::new(protocol.id, states[0].0, states[1].0, "done");
    graph.upsert_protocol_transition(&next).await.unwrap();
    let feature: FeatureGraphNode = serde_json::from_value(json!({
        "id": Uuid::new_v4(), "name": "a feature", "description": null, "project_id": id,
        "created_at": chrono::Utc::now(), "updated_at": chrono::Utc::now(), "entity_count": 2,
        "entry_function": "run", "build_depth": null, "include_relations": null,
    }))
    .unwrap();
    graph.create_feature_graph(&feature).await.unwrap();
    for (kind, member) in [("file", main.as_str()), ("function", "run")] {
        let role = Some("entry_point");
        let added = graph.add_entity_to_feature_graph(feature.id, kind, member, role, None);
        added.await.unwrap();
    }
    let parent = test_chat_session(Some(&project.slug));
    let mut child = test_chat_session(Some(&project.slug));
    let by = json!({"type": "conversation", "parent_session_id": parent.id});
    child.spawned_by = Some(by.to_string());
    for session in [&parent, &child] {
        graph.create_chat_session(session).await.unwrap();
    }
    let said = [("File", main.clone()), ("Task", task.id.to_string())];
    let said = said.map(|(kind, id)| (kind.to_string(), id));
    graph.add_discussed(parent.id, &said).await.unwrap();

    let mut all = vec![
        edge("IMPORTS", main, lib),
        edge("IMPORTS", main, odd),
        edge("CONTAINS", main, format!("{main}:run:3")),
        edge("CONTAINS", odd, format!("{odd}:stop:7")),
        edge("CALLS", format!("{main}:run:3"), format!("{odd}:stop:7")),
        edge("INCLUDES_ENTITY", feature.id, main),
        edge("INCLUDES_ENTITY", feature.id, format!("{main}:run:3")),
        edge("LINKED_TO", note.id, main),
        edge("LINKED_TO", note.id, format!("{main}:run:3")),
        edge("LINKED_TO", note.id, task.id),
        edge("AFFECTS", decision.id, odd),
        edge("CONSTRAINED_BY", plan.id, constraint.id),
        edge("SYNAPSE", note.id.min(other.id), note.id.max(other.id)),
        edge("HAS_MEMBER", skill.id, note.id),
        edge("HAS_STATE", protocol.id, states[0].0),
        edge("HAS_STATE", protocol.id, states[1].0),
        edge("TRANSITION", states[0].0, states[1].0),
        edge("BELONGS_TO_SKILL", protocol.id, skill.id),
        edge("HAS_TASK", plan.id, task.id),
        edge("HAS_STEP", task.id, step.id),
        edge("RESULTED_IN", plan.id, "c1"),
        edge("RESOLVED_BY", task.id, "c2"),
        edge("TOUCHES", "c1", lib),
        edge("TOUCHES", "c2", lib),
        edge("SPAWNED_BY", child.id, parent.id),
        edge("DISCUSSED", parent.id, main),
        edge("DISCUSSED", parent.id, task.id),
    ];
    all.sort();
    all
}

const ALL_LAYERS: &str = "code,fabric,knowledge,neural,skills,behavioral,pm,chat";

#[tokio::test]
async fn every_layer_of_a_project_is_drawn_and_linked_to_the_others() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, files) = a_project_to_draw(&graph, "Layers").await;
    let all = all_that_is_drawn(&graph, &project, &files).await;
    let api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}/graph", project.slug);

    let (_, whole) = api.get(&format!("{one}?layers={ALL_LAYERS}")).await;
    assert_eq!(drawn(&whole), all);
    for (kind, labels) in [
        ("note", vec!["a note", "another"]),
        ("decision", vec!["which lock"]),
        ("constraint", vec!["no secret in the logs"]),
        ("task", vec!["the task"]),
        ("commit", vec!["feat: it", "feat: it"]),
        ("protocol_state", vec!["end", "start"]),
        ("feature_graph", vec!["a feature"]),
    ] {
        assert_eq!(shown(&whole, kind), labels);
    }
    let of = |kind: &str| {
        let nodes = whole["nodes"].as_array().unwrap();
        nodes.iter().find(|n| n["type"] == kind).unwrap()["attributes"].clone()
    };
    // A status is that of the API, not of the store.
    assert_eq!(
        [&of("plan")["status"], &of("task")["status"]],
        ["in_progress"; 2]
    );
    assert_eq!(
        (&of("step")["status"], &of("step")["order"]),
        (&json!("pending"), &json!(1))
    );
    let counted: u64 = whole["stats"]
        .as_object()
        .unwrap()
        .values()
        .map(|l| l["nodes"].as_u64().unwrap())
        .sum();
    assert_eq!(counted as usize, whole["nodes"].as_array().unwrap().len());

    // The screens ask for the code, then for the rest: nothing of what links them is lost.
    let mut in_turn = Vec::new();
    for layers in ["code,fabric", "pm,knowledge,neural,skills,behavioral,chat"] {
        let (_, some) = api.get(&format!("{one}?layers={layers}")).await;
        in_turn.extend(drawn(&some));
    }
    in_turn.sort();
    assert_eq!(in_turn, all);

    let refused = api.get(&format!("{one}?layers=code,planning")).await;
    let why = "Unknown layer 'planning'. Valid layers: code, fabric, knowledge, neural, skills, behavioral, pm, chat";
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));

    // A layer that cannot be read is not an empty one: who follows the graph would erase it.
    graph.fail_reads.lock().unwrap().insert("list_notes");
    let failed = api
        .get(&format!("{one}?layers=knowledge&include_deleted=1"))
        .await;
    assert_eq!(failed.0, 500);
}

#[tokio::test]
async fn every_kind_has_its_share_of_a_graph() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, files) = a_project_to_draw(&graph, "Shares").await;
    all_that_is_drawn(&graph, &project, &files).await;
    for n in 0..60 {
        let note = test_note(project.id, NoteType::Tip, &format!("more {n}"));
        graph.create_note(&note).await.unwrap();
    }
    let api = Api::new(graph).await;
    // They are all there when there is room.
    let all = format!("/api/projects/{}/graph?layers=knowledge", project.slug);
    assert_eq!(shown(&api.get(&all).await.1, "note").len(), 62);
    let few = format!(
        "/api/projects/{}/graph?layers=knowledge,pm&limit=6",
        project.slug
    );
    let (_, few) = api.get(&few).await;
    let count = |kind| shown(&few, kind).len();
    let known = ["note", "decision", "constraint"].map(count);
    assert_eq!(known, [4, 1, 1]);
    let work = ["plan", "task", "step", "commit"].map(count);
    assert_eq!(work, [1, 1, 1, 2]);
    assert_eq!(few["stats"]["knowledge"]["nodes"], 6);
}

/// It is somewhere on the graph as soon as it starts, before it discussed anything.
#[tokio::test]
async fn an_agent_that_works_now_is_on_the_graph_of_its_project() {
    use project_orchestrator::graph::drawing::{draw, Asked, Layer};
    let graph = MockGraphStore::new();
    let project = test_project_named("Alive");
    graph.create_project(&project).await.unwrap();
    let here = test_chat_session(Some(&project.slug));
    let elsewhere = test_chat_session(Some("another"));
    for session in [&here, &elsewhere] {
        graph.create_chat_session(session).await.unwrap();
    }
    let mut asked = Asked {
        layers: [Layer::Chat].into(),
        limit: 10,
        community: None,
        live: Vec::new(),
    };
    let quiet = draw(&graph, &project, &asked).await.unwrap();
    assert!(quiet.nodes.is_empty(), "it discussed nothing");
    asked.live = vec![here.id, elsewhere.id, Uuid::new_v4()];
    let alive = draw(&graph, &project, &asked).await.unwrap();
    let ids: Vec<_> = alive.nodes.iter().map(|n| n.id.clone()).collect();
    assert_eq!(ids, [here.id.to_string()]);
}

#[tokio::test]
async fn what_changed_of_a_graph_is_told() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Followed");
    graph.create_project(&project).await.unwrap();
    let notes = ["kept", "changed", "gone"].map(|n| test_note(project.id, NoteType::Tip, n));
    for note in &notes {
        graph.create_note(note).await.unwrap();
    }
    let skill = SkillNode::new(Some(project.id), "steady");
    graph.create_skill(&skill).await.unwrap();
    let [kept, changed, gone] = notes.map(|n| n.id);
    graph.create_synapses(kept, &[(gone, 0.5)]).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let one = format!(
        "/api/projects/{}/graph?layers=knowledge,neural,skills",
        project.slug
    );
    let since = |answer: &Value, more: &str| {
        let cursor = answer["synced_at"].as_str().unwrap().replace(':', "%3A");
        format!("{one}&since={cursor}{more}")
    };

    let (_, first) = api.get(&format!("{one}&include_deleted=true")).await;
    assert_eq!(first["nodes"].as_array().unwrap().len(), 4);
    let nothing = (&json!(true), &json!([]), &json!([]));
    let told = |answer: &Value| {
        ["deletions_tracked", "deleted_nodes", "deleted_edges"].map(|k| answer[k].clone())
    };
    let [known, nodes, edges] = told(&first);
    assert_eq!((&known, &nodes, &edges), nothing);

    // One says something else, one goes with its link, and a link comes between two that do not move.
    let content = Some("changed since".to_string());
    let rewritten = graph.update_note(changed, content, None, None, None, None);
    rewritten.await.unwrap();
    graph.delete_note(gone).await.unwrap();
    graph.delete_synapses(gone).await.unwrap();
    graph
        .create_synapses(kept, &[(changed, 0.4)])
        .await
        .unwrap();
    let (_, second) = api.get(&since(&first, "&include_deleted=1")).await;
    assert_eq!(shown(&second, "note"), ["changed since"]);
    assert_eq!(
        shown(&second, "skill"),
        Vec::<&str>::new(),
        "it did not change"
    );
    let [_, from, to] = &drawn(&second)[0];
    let ends = [kept, changed].map(|id| id.to_string());
    assert!(drawn(&second).len() == 1 && ends.contains(from) && ends.contains(to));
    let [known, nodes, edges] = told(&second);
    assert_eq!(
        (known, nodes),
        (json!(true), json!([{"id": gone, "deleted": true}]))
    );
    let edges = edges.as_array().unwrap();
    assert_eq!(
        (edges.len(), &edges[0]["type"]),
        (1, &json!("SYNAPSE")),
        "{edges:?}"
    );
    assert_eq!(second["since"], first["synced_at"]);
    assert!(second["synced_at"].as_str() > first["synced_at"].as_str());

    // Nothing since. And what is gone is only told to who asks for it.
    let (_, third) = api.get(&since(&second, "")).await;
    assert_eq!((&third["nodes"], &third["edges"]), (&json!([]), &json!([])));
    assert_eq!(told(&third), [Value::Null, Value::Null, Value::Null]);

    // A date that is no cursor: what is gone since is not known.
    let (_, by_date) = api
        .get(&format!(
            "{one}&updated_after=2020-01-01T00:00:00Z&include_deleted=on"
        ))
        .await;
    assert_eq!(by_date["deletions_tracked"], false);
    assert_eq!(by_date["nodes"].as_array().unwrap().len(), 3);
    assert_eq!(by_date["untracked_nodes"], 1, "a skill carries no date");
}

#[tokio::test]
async fn a_workspace_is_drawn_with_all_its_projects() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = WorkspaceNode {
        slug: "together".to_string(),
        ..test_workspace()
    };
    graph.create_workspace(&workspace).await.unwrap();
    let mut slugs = Vec::new();
    for name in ["One", "Two"] {
        let (project, files) = a_project_to_draw(&graph, name).await;
        graph
            .add_project_to_workspace(workspace.id, project.id)
            .await
            .unwrap();
        slugs.push((project, files));
    }
    let api = Api::new(graph.clone()).await;
    let all = "/api/workspaces/together/graph";
    let (status, whole) = api.get(&format!("{all}?include_deleted=1")).await;
    assert_eq!(status, 200);
    let (one, [main, ..]) = &slugs[0];
    let ids: Vec<_> = whole["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| &n["id"])
        .collect();
    let of_one = json!(format!("{}::{main}", one.slug));
    let node = whole["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["id"] == of_one);
    let of_it = &node.unwrap_or_else(|| panic!("{ids:?}"))["attributes"];
    assert_eq!(
        (&of_it["project_slug"], &of_it["project_name"]),
        (&json!(one.slug), &json!("One"))
    );
    assert_eq!(of_it["language"], "rust");
    assert_eq!((ids.len(), drawn(&whole).len()), (10, 10));
    assert_eq!(whole["stats"], json!({"code": {"nodes": 10, "edges": 10}}));
    assert_eq!(whole["cross_project_edges"], json!([]));
    let its_files = whole["communities"][0]["key_files"].as_array().unwrap();
    assert!(
        its_files.iter().all(|f| f.as_str().unwrap().contains("::")),
        "{its_files:?}"
    );
    let counted = |answer: &Value| {
        let of = |p: &Value| {
            [
                p["slug"].clone(),
                p["node_count"].clone(),
                p["edge_count"].clone(),
            ]
        };
        let mut projects: Vec<_> = answer["projects"]
            .as_array()
            .unwrap()
            .iter()
            .map(of)
            .collect();
        projects.sort_by_key(|p| p[0].to_string());
        projects
    };
    let projects: Vec<_> = slugs
        .iter()
        .map(|(p, _)| [json!(p.slug), json!(5), json!(5)])
        .collect();
    assert_eq!(counted(&whole), projects);

    // Since: what changed, and each project still says all that it holds.
    let cursor = whole["synced_at"].as_str().unwrap().replace(':', "%3A");
    let (_, after) = api
        .get(&format!("{all}?since={cursor}&include_deleted=1"))
        .await;
    assert_eq!(
        (&after["nodes"], &after["deleted_nodes"]),
        (&json!([]), &json!([]))
    );
    assert_eq!(counted(&after), projects);
    let nobody = api.get("/api/workspaces/nobody/graph").await;
    assert_eq!(nobody.0, 404);
}

#[tokio::test]
async fn what_is_around_something() {
    let graph = Arc::new(MockGraphStore::new());
    // A note with five synapses, weaker and weaker; the first leads to one that is about a file.
    let mut around = InMemoryGraph::default();
    let node = |id: &str, kind: &str, weight| RawNode {
        id: id.into(),
        node_type: kind.into(),
        label: format!("label {id}"),
        subtitle: None,
        weight,
    };
    for n in 0..=5 {
        around.add_node(node(&format!("n{n}"), "note", 0.5));
    }
    around.add_node(node("src/lib.rs", "file", 0.9));
    for (to, weight) in [
        ("n1", 0.9),
        ("n2", 0.8),
        ("n3", 0.7),
        ("n4", 0.6),
        ("n5", 0.1),
    ] {
        around.add_edge("n0", to, "SYNAPSE", weight);
    }
    around.add_edge("n1", "src/lib.rs", "LINKED_TO", 1.0);
    *graph.neighborhood_graph.write().await = around;
    let api = Api::new(graph).await;
    let of = "/api/graph/neighborhood?entity_type=note&entity_id=n0";
    let ids = |answer: &Value| -> Vec<String> {
        let nodes = answer["nodes"].as_array().unwrap().iter();
        nodes
            .map(|n| n["id"].as_str().unwrap().to_string())
            .collect()
    };

    let (status, all) = api.get(of).await;
    assert_eq!(
        (status, &all["center"]),
        (200, &json!({"id": "n0", "type": "note"}))
    );
    let first = &all["nodes"][0];
    assert_eq!([&first["id"], &first["layer"]], ["n0", "knowledge"]);
    assert_eq!(
        (&first["depth"], &all["truncated"]),
        (&json!(0), &json!(false))
    );
    let stats = &all["stats"];
    assert_eq!(stats["by_type"], json!({"note": 6, "file": 1}));
    assert_eq!(
        (&stats["by_rel"]["SYNAPSE"], &stats["total_before_limit"]),
        (&json!(5), &json!(7))
    );
    assert_eq!(
        (&all["params"]["depth"], &all["params"]["limit"]),
        (&json!(2), &json!(120))
    );
    let file = all["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["id"] == "src/lib.rs");
    assert_eq!(file.unwrap()["depth"], 2);

    // The bounds, the strongest first, and the weight from which a link is followed.
    let (_, least) = api.get(&format!("{of}&depth=0&limit=0")).await;
    assert_eq!(
        (ids(&least), &least["truncated"]),
        (vec!["n0".to_string()], &json!(true))
    );
    assert_eq!(
        (&least["params"]["depth"], &least["params"]["limit"]),
        (&json!(1), &json!(1))
    );
    let (_, most) = api.get(&format!("{of}&depth=99&limit=100000")).await;
    assert_eq!(
        (&most["params"]["depth"], &most["params"]["limit"]),
        (&json!(3), &json!(400))
    );
    assert_eq!(
        ids(&api.get(&format!("{of}&limit=3")).await.1),
        ["n0", "n1", "n2"]
    );
    let (_, strong) = api.get(&format!("{of}&min_weight=0.65")).await;
    assert!(ids(&strong).contains(&"n3".into()) && !ids(&strong).contains(&"n4".into()));

    // Through the layers that are asked for; what each holds around is told of them all.
    let (_, neural) = api.get(&format!("{of}&layers=neural&depth=3")).await;
    assert!(!ids(&neural).contains(&"src/lib.rs".to_string()));
    let of_file = "/api/graph/neighborhood?entity_type=file&entity_id=src%2Flib.rs&layers=neural";
    let (_, of_file) = api.get(of_file).await;
    assert_eq!(ids(&of_file), ["src/lib.rs"]);
    let layers = json!({"code": 0, "knowledge": 1, "planning": 0, "neural": 1, "behavioral": 0});
    assert_eq!(of_file["stats"]["by_layer"], layers);

    let ask = |kind: &str, id: &str, more: &str| {
        let uri = format!("/api/graph/neighborhood?entity_type={kind}&entity_id={id}{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let unsupported = ask("chat_event", "x", "").await;
    let why = unsupported.1["error"].as_str().unwrap();
    assert!(
        unsupported.0 == 400
            && why.starts_with("Unsupported entity_type 'chat_event'. Supported: ")
    );
    assert_eq!(
        ask("note", "%20", "").await,
        error(StatusCode::BAD_REQUEST, "entity_id is required")
    );
    let fabric = ask("note", "n0", "&layers=code,fabric").await;
    let why = "Unknown layer 'fabric'. Valid layers: code, knowledge, planning, neural, behavioral";
    assert_eq!(fabric, error(StatusCode::BAD_REQUEST, why));
    let lost = error(StatusCode::NOT_FOUND, "note 'lost' not found");
    assert_eq!(ask("note", "lost", "").await, lost);
}

#[tokio::test]
async fn how_one_thing_led_to_another_and_what_the_base_is_made_of() {
    let api = Api::new(Arc::new(MockGraphStore::new())).await;
    let path = |from: &str, to: &str, more: &str| {
        let uri =
            format!("/api/graph/path?from_label={from}&from_id=a&to_label={to}&to_id=a{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, way) = path("Task", "Decision", "&max_depth=2").await;
    assert_eq!((status, &way["max_depth"]), (200, &json!(2)));
    // The store in memory holds no chain of causes: it cannot say that the ends are there.
    assert_eq!(
        (&way["endpoints_found"], &way["nodes"]),
        (&json!(false), &json!([]))
    );
    let same = error(
        StatusCode::BAD_REQUEST,
        "from and to must be two distinct nodes",
    );
    assert_eq!(path("Task", "Task", "").await, same);
    let (status, why) = path("Task)%20DETACH%20DELETE%20(n", "Decision", "").await;
    let why = why["error"].as_str().unwrap();
    assert!(
        status == 400 && why.contains("is not a causal anchor"),
        "{why}"
    );

    let (status, schema) = api.get("/api/graph/schema").await;
    assert_eq!((status, schema["labels"].is_array()), (200, true));
}

#[tokio::test]
async fn what_belongs_to_no_project_is_drawn_apart() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Served");
    graph.create_project(&project).await.unwrap();
    let skill = SkillNode::new(None, "for all");
    graph.create_skill(&skill).await.unwrap();
    let mut global = Vec::new();
    for n in 0..3 {
        let mut note = test_note(project.id, NoteType::Pattern, &format!("of nobody {n}"));
        note.project_id = None;
        graph.create_note(&note).await.unwrap();
        let member = graph.add_skill_member(skill.id, "note", note.id);
        member.await.unwrap();
        global.push(note.id);
    }
    let its_own = [0, 1].map(|n| test_note(project.id, NoteType::Tip, &format!("its own {n}")));
    for note in &its_own {
        graph.create_note(note).await.unwrap();
    }
    let api = Api::new(graph.clone()).await;
    let read = || async { api.get("/api/graph/transverse").await.1 };
    let links = |weight| [(its_own[0].id, weight), (its_own[1].id, weight)];

    // Two notes of the skill reach the project, by two links each: that is two, and not enough.
    graph.create_synapses(global[0], &links(0.4)).await.unwrap();
    graph.create_synapses(global[1], &links(0.4)).await.unwrap();
    let before = read().await;
    assert_eq!(
        (&before["total"], &before["carriers"]),
        (&json!(4), &json!([]))
    );
    assert_eq!(
        shown(&before, "note"),
        ["of nobody 0", "of nobody 1", "of nobody 2"]
    );
    let nodes = before["nodes"].as_array().unwrap();
    assert!(
        nodes.iter().all(|n| n["attributes"]["scope"] == "global"),
        "{nodes:?}"
    );
    assert_eq!(shown(&before, "skill"), ["for all"]);

    graph.create_synapses(global[2], &links(0.4)).await.unwrap();
    let after = read().await;
    let carrier = &after["carriers"][0];
    assert_eq!(
        (&carrier["skill_id"], &carrier["project_id"]),
        (&json!(skill.id), &json!(project.id))
    );
    let weight = carrier["weight"].as_f64().unwrap();
    assert!(
        carrier["notes"] == 3 && (weight - 0.4).abs() < 1e-9,
        "{carrier}"
    );
}

/// An overview with nothing in it, to be told what there is.
fn nothing_known() -> Value {
    json!({
        "code": {"files": 0, "functions": 0, "communities": 0, "hotspots": [], "orphans": 0},
        "knowledge": {"notes": 0, "decisions": 0, "stale_count": 0, "types_distribution": {}},
        "fabric": {"co_changed_pairs": 0},
        "neural": {"active_synapses": 0, "avg_energy": 0.0, "weak_synapses_ratio": 0.0,
                   "dead_notes_count": 0},
        "skills": {"total": 0, "active": 0, "emerging": 0, "avg_cohesion": 0.0, "total_activations": 0},
        "behavioral": {"protocols": 0, "states": 0, "transitions": 0, "system_protocols": 0,
                       "business_protocols": 0, "skill_linked": 0},
        "pm": {"plans": 0, "tasks": 0, "tasks_completed": 0, "tasks_in_progress": 0, "steps": 0,
               "milestones": 0, "releases": 0, "completion_rate": 0.0},
        "chat": {"sessions": 0, "total_messages": 0, "total_cost_usd": 0.0, "discussed_entity_count": 0},
    })
}

#[tokio::test]
async fn what_is_known_of_a_project_in_numbers() {
    let graph = Arc::new(MockGraphStore::new());
    let empty = test_project_named("Empty");
    graph.create_project(&empty).await.unwrap();
    let (project, files) = a_project_to_draw(&graph, "Counted").await;
    all_that_is_drawn(&graph, &project, &files).await;
    let lonely = FileNode {
        path: format!("{}/alone.md", project.root_path),
        language: "markdown".to_string(),
        hash: "h".to_string(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    graph.batch_upsert_files(&[lonely]).await.unwrap();
    let mut old = test_note(project.id, NoteType::Tip, "an old one");
    old.status = NoteStatus::NeedsReview;
    graph.create_note(&old).await.unwrap();
    // Nothing of another project.
    let theirs = test_note(empty.id, NoteType::Tip, "theirs");
    let mut done = test_task();
    done.status = TaskStatus::Completed;
    let (plans, _) = graph
        .list_plans_for_project(project.id, None, 1, 0)
        .await
        .unwrap();
    graph.create_task(plans[0].id, &done).await.unwrap();
    let mut talk = test_chat_session(Some(&project.slug));
    (talk.message_count, talk.total_cost_usd) = (7, Some(1.5));
    graph.create_chat_session(&talk).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let read = |slug: &str| format!("/api/projects/{slug}/intelligence/summary");

    assert_eq!(
        api.get(&read(&empty.slug)).await,
        (200, nothing_known()),
        "of a project that holds nothing"
    );
    graph.create_note(&theirs).await.unwrap();
    let mut expected = nothing_known();
    for (part, says) in [
        (
            "code",
            json!({"files": 4, "functions": 2, "communities": 2, "hotspots": [], "orphans": 1}),
        ),
        (
            "knowledge",
            json!({"notes": 4, "decisions": 1, "stale_count": 1,
                   "types_distribution": {"gotcha": 3, "tip": 1}}),
        ),
        (
            "skills",
            json!({"total": 1, "active": 0, "emerging": 1, "avg_cohesion": 0.0, "total_activations": 0}),
        ),
        (
            "behavioral",
            json!({"protocols": 1, "states": 2, "transitions": 1, "system_protocols": 0,
                   "business_protocols": 1, "skill_linked": 1}),
        ),
        (
            "pm",
            json!({"plans": 1, "tasks": 2, "tasks_completed": 1, "tasks_in_progress": 1, "steps": 1,
                   "milestones": 0, "releases": 0, "completion_rate": 0.5}),
        ),
        (
            "chat",
            json!({"sessions": 3, "total_messages": 7, "total_cost_usd": 1.5,
                   "discussed_entity_count": 2}),
        ),
    ] {
        expected[part] = says;
    }
    assert_eq!(api.get(&read(&project.slug)).await, (200, expected));

    let missing = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
    assert_eq!(api.get(&read("nowhere")).await, missing);
    // What cannot be read is not nothing.
    let unread = "count_project";
    graph.fail_reads.lock().unwrap().insert(unread);
    assert_eq!(api.get(&read(&project.slug)).await.0, 500);
}

#[tokio::test]
async fn what_is_known_of_the_projects_of_a_workspace_together() {
    let graph = Arc::new(MockGraphStore::new());
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    let projects = ["First", "Second"].map(test_project_named);
    for project in &projects {
        graph.create_project(project).await.unwrap();
        let added = graph.add_project_to_workspace(workspace.id, project.id);
        added.await.unwrap();
    }
    // One skill in the first, three in the second, one for all: it is there once.
    let skill = |project: Option<Uuid>, cohesion, activations| {
        let mut skill = SkillNode::new(project, "a skill");
        (skill.cohesion, skill.activation_count) = (cohesion, activations);
        skill
    };
    let [one, other] = [Some(projects[0].id), Some(projects[1].id)];
    for skill in [
        skill(one, 0.9, 1),
        skill(other, 0.1, 2),
        skill(other, 0.1, 2),
        skill(other, 0.1, 2),
        skill(None, 0.8, 10),
    ] {
        graph.create_skill(&skill).await.unwrap();
    }
    for project in [one, None] {
        let start = Uuid::new_v4();
        let protocol = Protocol::new(project, "a protocol", start);
        graph.upsert_protocol(&protocol).await.unwrap();
        let mut state = ProtocolState::new(protocol.id, "start");
        state.id = start;
        graph.upsert_protocol_state(&state).await.unwrap();
    }
    // One task of one is done, and none of three.
    for (project, statuses) in [
        (one, vec![TaskStatus::Completed]),
        (other, vec![TaskStatus::Pending; 3]),
    ] {
        let mut plan = test_plan();
        plan.project_id = project;
        graph.create_plan(&plan).await.unwrap();
        for status in statuses {
            let mut task = test_task();
            task.status = status;
            graph.create_task(plan.id, &task).await.unwrap();
        }
    }
    let api = Api::new(graph.clone()).await;
    let all = format!("/api/workspaces/{}/intelligence/summary", workspace.slug);
    let (status, known) = api.get(&all).await;
    assert_eq!(status, 200, "{known}");

    let together = &known["aggregated"];
    let skills = json!({"total": 5, "active": 0, "emerging": 5, "avg_cohesion": 0.4, "total_activations": 17});
    let near = |a: &Value, b: f64| (a.as_f64().unwrap() - b).abs() < 1e-9;
    assert!(near(&together["skills"]["avg_cohesion"], 0.4));
    for said in ["total", "emerging", "total_activations"] {
        assert_eq!(together["skills"][said], skills[said], "{said}");
    }
    let behavioral = &together["behavioral"];
    let counted = ["protocols", "states", "business_protocols"].map(|said| &behavioral[said]);
    assert_eq!(counted, [2; 3]);
    let work = &together["pm"];
    assert_eq!((&work["tasks"], &work["plans"]), (&json!(4), &json!(2)));
    assert!(near(&work["completion_rate"], 0.25));

    let each = known["per_project"].as_array().unwrap();
    let mut named: Vec<_> = each.iter().map(|p| p["project_name"].clone()).collect();
    named.sort_by_key(Value::to_string);
    assert_eq!(named, ["First", "Second"]);
    for told in each {
        let slug = told["project_slug"].as_str().unwrap();
        let alone = format!("/api/projects/{slug}/intelligence/summary");
        assert_eq!(told["summary"], api.get(&alone).await.1);
        let project = projects.iter().find(|p| p.slug == slug).unwrap();
        assert_eq!(told["project_id"], json!(project.id));
    }

    // It is asked for at every look: what was read is kept for a while.
    let more = test_note(projects[0].id, NoteType::Tip, "one more");
    graph.create_note(&more).await.unwrap();
    assert_eq!(api.get(&all).await, (200, known));

    let missing = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    assert_eq!(
        api.get("/api/workspaces/nowhere/intelligence/summary")
            .await,
        missing
    );
    // A project that cannot be read is not left out in silence.
    let afresh = Api::new(graph.clone()).await;
    let unread = "count_project";
    graph.fail_reads.lock().unwrap().insert(unread);
    assert_eq!(afresh.get(&all).await.0, 500);
}

#[tokio::test]
async fn the_notes_of_a_project_as_points() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Points");
    graph.create_project(&project).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let all = format!("/api/projects/{}/embeddings/projection", project.slug);

    let none = json!({"points": [], "synapses": [], "skills": [], "dimensions": 0,
                      "projection_dimensions": 2, "method": "none", "point_limit": 5000});
    assert_eq!(api.get(&all).await, (200, none));

    let mut ids = Vec::new();
    let write = |n: usize, status| {
        let mut note = test_note(project.id, NoteType::Tip, &format!("note {n}"));
        (note.status, note.tags, note.energy) = (status, vec!["a tag".to_string()], 0.7);
        let graph = &graph;
        async move {
            graph.create_note(&note).await.unwrap();
            let alike = [n as f32, 1.0, (n * n) as f32];
            let known = graph.set_note_embedding(note.id, &alike, "a model");
            known.await.unwrap();
            note.id
        }
    };
    for n in 0..3 {
        ids.push(write(n, NoteStatus::Active).await);
    }
    // Nobody looks for this one any more.
    let gone = write(9, NoteStatus::Obsolete).await;
    let (_, few) = api.get(&all).await;
    let said = ["method", "dimensions", "projection_dimensions"].map(|said| few[said].clone());
    assert_eq!(said, [json!("circular_fallback"), json!(3), json!(2)]);
    let mut shown: Vec<_> = few["points"].as_array().unwrap().clone();
    assert_eq!(shown.len(), 3);
    let first = shown.remove(0);
    ids.sort();
    let expected = json!({"id": ids[0], "type": "note", "x": 10.0, "y": 0.0, "energy": 0.7,
                          "importance": "medium", "tags": ["a tag"],
                          "content_preview": first["content_preview"]});
    assert_eq!(first, expected);

    for n in 3..8 {
        ids.push(write(n, NoteStatus::NeedsReview).await);
    }
    ids.sort();
    let [one, two] = [ids[0], ids[1]];
    let near = [(one, 0.4), (gone, 0.9)];
    graph.create_synapses(two, &near).await.unwrap();
    let [seen, unseen] = ["seen", "unseen"].map(|name| SkillNode::new(Some(project.id), name));
    for (skill, members) in [(&seen, vec![one, two, gone]), (&unseen, vec![gone])] {
        graph.create_skill(skill).await.unwrap();
        for member in members {
            let added = graph.add_skill_member(skill.id, "note", member);
            added.await.unwrap();
        }
    }
    let (_, many) = api.get(&format!("{all}?dimensions=3")).await;
    assert_eq!(many["method"], "umap");
    let points = many["points"].as_array().unwrap();
    let of: Vec<_> = points.iter().map(|p| p["id"].clone()).collect();
    assert_eq!(json!(of), json!(ids), "those that count, in order");
    let place = |n: usize| ["x", "y", "z"].map(|axis| points[n][axis].as_f64().unwrap());
    let synapses = json!([{"source": one, "target": two, "weight": 0.4}]);
    assert_eq!(many["synapses"], synapses, "each once, between those shown");
    let skills = many["skills"].as_array().unwrap();
    assert_eq!(skills.len(), 1, "{skills:?}");
    let (its, members) = (&skills[0], &skills[0]["member_ids"]);
    assert_eq!(
        (&its["name"], members),
        (&json!("seen"), &json!([one, two]))
    );
    let (a, b) = (place(0), place(1));
    for (axis, said) in ["centroid_x", "centroid_y", "centroid_z"]
        .iter()
        .enumerate()
    {
        let middle = (a[axis] + b[axis]) / 2.0;
        assert!((its[said].as_f64().unwrap() - middle).abs() < 1e-9);
    }

    // The places are drawn at random: they are those of the first look.
    let again = api.get(&format!("{all}?dimensions=3")).await;
    assert_eq!(again, (200, many));

    let refused = api.get(&format!("{all}?dimensions=4")).await;
    let why = "dimensions must be 2 or 3";
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    let missing = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
    assert_eq!(
        api.get("/api/projects/nowhere/embeddings/projection").await,
        missing
    );
}

/// A project that is not well: its three files at risk, and one of each thing that nothing is linked to.
async fn a_project_to_mend(graph: &MockGraphStore) -> ProjectNode {
    let (project, [main, ..]) = a_project_to_draw(graph, "Worn").await;
    let mut plan = test_plan();
    (plan.project_id, plan.status) = (Some(project.id), PlanStatus::InProgress);
    graph.create_plan(&plan).await.unwrap();
    for status in [TaskStatus::Completed, TaskStatus::Pending] {
        let mut task = test_task();
        task.status = status;
        graph.create_task(plan.id, &task).await.unwrap();
        let decision = test_decision("what it affects is not said", "why");
        graph.create_decision(task.id, &decision).await.unwrap();
        // The files of the first one are known.
        let known = task.status == TaskStatus::Completed;
        let commit = test_commit(if known { "known" } else { "unknown" }, "a commit");
        graph.create_commit(&commit).await.unwrap();
        let led = graph.link_commit_to_task(&commit.hash, task.id);
        led.await.unwrap();
        if known {
            let touched = [main.clone().into()];
            let touches = graph.create_commit_touches(&commit.hash, &touched);
            touches.await.unwrap();
        }
    }
    let mut later = test_plan();
    later.project_id = Some(project.id);
    graph.create_plan(&later).await.unwrap();
    let mut note = test_note(project.id, NoteType::Gotcha, "about nothing, and it hurt");
    note.scar_intensity = 1.0;
    graph.create_note(&note).await.unwrap();
    let empty = SkillNode::new(Some(project.id), "empty");
    graph.create_skill(&empty).await.unwrap();
    project
}

/// The protocol that keeps a project up, when it is due every day.
fn a_daily_upkeep(project: Option<Uuid>) -> Protocol {
    let mut upkeep = Protocol::new(project, "auto-maintenance", Uuid::new_v4());
    upkeep.trigger_mode = TriggerMode::Scheduled;
    upkeep.trigger_config = Some(TriggerConfig {
        events: vec![],
        schedule: Some("daily".to_string()),
        conditions: vec![],
    });
    upkeep
}

#[tokio::test]
async fn how_a_project_is() {
    let graph = Arc::new(MockGraphStore::new());
    let project = a_project_to_mend(&graph).await;
    let api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}/health-dashboard", project.slug);

    let (status, health) = api.get(&one).await;
    assert_eq!(status, 200, "{health}");
    let gaps = json!({"total_gaps": 5, "orphan_notes_count": 1, "skills_without_members_count": 1,
                      "commits_without_touches_count": 1, "decisions_without_affects_count": 2});
    assert_eq!(health["audit_gaps"], gaps);
    assert_eq!(health["risk_top10"].as_array().unwrap().len(), 3);
    let balance = &health["homeostasis"];
    assert!(balance["pain_score"].as_f64().unwrap() > 0.0, "{balance}");
    let worn = &balance["ratios"][1];
    let said = ["name", "value", "severity", "distance"].map(|said| worn[said].clone());
    let expected = [
        json!("scar_load"),
        json!(1.0),
        json!("critical"),
        json!(0.8),
    ];
    assert_eq!(said, expected);
    let nobody = ["latest_health_report", "auto_maintenance_status"].map(|said| &health[said]);
    assert_eq!(nobody, [&Value::Null; 2], "nothing keeps it up");
    assert_eq!(health["unread"], json!([]));

    // The last report, cut between two letters; and the last run of its own protocol, not of the one for all.
    for (day, said) in [(1, "é".repeat(300)), (0, "an older one".to_string())] {
        let mut report = test_note(project.id, NoteType::Observation, &format!("a{said}"));
        report.tags = vec!["health-check".to_string()];
        report.created_at = chrono::Utc::now() + chrono::TimeDelta::days(day);
        graph.create_note(&report).await.unwrap();
    }
    let for_all = a_daily_upkeep(None);
    graph.upsert_protocol(&for_all).await.unwrap();
    let (_, health) = api.get(&one).await;
    let last = &health["latest_health_report"]["content_preview"];
    assert_eq!(*last, format!("a{}...", "é".repeat(249)));
    let never = json!({"protocol_id": for_all.id, "last_run_id": null, "last_run_status": null,
                       "last_run_date": null});
    assert_eq!(health["auto_maintenance_status"], never);
    let its_own = a_daily_upkeep(Some(project.id));
    graph.upsert_protocol(&its_own).await.unwrap();
    let run = ProtocolRun::new(its_own.id, its_own.entry_state, "start");
    graph.create_protocol_run(&run).await.unwrap();
    let (_, health) = api.get(&one).await;
    let ran = json!({"protocol_id": its_own.id, "last_run_id": run.id, "last_run_status": "running",
                     "last_run_date": run.started_at.to_rfc3339()});
    assert_eq!(health["auto_maintenance_status"], ran);

    // One part that cannot be read does not take the others with it, and is named.
    let unread = "compute_risk_scores";
    graph.fail_reads.lock().unwrap().insert(unread);
    let (status, health) = api.get(&one).await;
    let said = (&health["risk_top10"], &health["unread"]);
    assert_eq!(
        (status, said),
        (200, (&Value::Null, &json!(["risk_top10"])))
    );
    // The two reports are about nothing either.
    assert_eq!(health["audit_gaps"]["total_gaps"], 7);

    let missing = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
    assert_eq!(
        api.get("/api/projects/nowhere/health-dashboard").await,
        missing
    );
}

#[tokio::test]
async fn what_to_do_about_a_project() {
    let graph = Arc::new(MockGraphStore::new());
    let project = a_project_to_mend(&graph).await;
    let api = Api::new(graph.clone()).await;
    let one = format!("/api/projects/{}/auto-roadmap", project.slug);

    let (status, told) = api.get(&one).await;
    assert_eq!(status, 200, "{told}");
    let issues = told["issues"].as_array().unwrap();
    let mut seen: Vec<_> = issues
        .iter()
        .map(|i| ["issue_type", "severity", "actionability"].map(|said| i[said].as_str().unwrap()))
        .collect();
    let grave = |severity: &str| {
        ["critical", "high", "medium", "low"]
            .iter()
            .position(|s| *s == severity)
    };
    assert!(
        seen.is_sorted_by_key(|i| grave(i[1])),
        "the gravest first: {seen:?}"
    );
    let mut counts = serde_json::Map::new();
    for [_, severity, _] in &seen {
        let count = counts.entry(*severity).or_insert(json!(0));
        *count = json!(count.as_u64().unwrap() + 1);
    }
    assert_eq!(told["issue_counts"], Value::from(counts));
    seen.retain(|i| i[0] != "high_risk_file");
    seen.sort();
    let expected = [
        ["commits_without_touches", "low", "auto_fix"],
        ["empty_skills", "low", "auto_fix"],
        ["homeostasis_imbalance", "high", "agent_fix"],
        ["orphan_notes", "low", "auto_fix"],
        ["unlinked_decisions", "medium", "agent_fix"],
    ];
    assert_eq!(seen, expected);
    let about = |kind: &str| issues.iter().find(|i| i["issue_type"] == kind).unwrap();
    let decisions = "2 architectural decisions without AFFECTS relations";
    assert_eq!(about("unlinked_decisions")["description"], decisions);
    // The remedy that the measure knows, when it knows one.
    let remedy = "High scar density — consider reviewing scarred notes";
    assert_eq!(about("homeostasis_imbalance")["recommended_action"], remedy);
    let risky = about("high_risk_file");
    let file = risky["affected_files"][0].as_str().unwrap();
    let says = risky["description"].as_str().unwrap();
    assert!(
        says.starts_with(&format!("High-risk file: {file} (score=")),
        "{says}"
    );
    assert!(
        says.contains("knowledge_gap=1.00") && !says.contains(", )"),
        "{says}"
    );
    assert_eq!(risky["actionability"], "agent_fix");

    // Of its plans, the one under way.
    let plans = told["remediation_plans"].as_array().unwrap();
    let under_way = json!({"plan_id": plans[0]["plan_id"], "title": "Test Plan", "status": "in_progress",
                           "progress_pct": 50.0, "task_count": 2, "completed_count": 1});
    assert_eq!(plans, &[under_way]);
    let quiet = (
        &told["health_trend"],
        &told["next_scheduled_run"],
        &told["unread"],
    );
    assert_eq!(quiet, (&json!([]), &Value::Null, &json!([])));

    // What the server writes of the health of a project is what is read here.
    let health = format!("/api/projects/{}/health-dashboard", project.slug);
    let (_, health) = api.get(&health).await;
    let reported = api
        .ask(
            "POST",
            "/api/admin/persist-health-report",
            Some(json!({"project_id": project.id})),
        )
        .await;
    assert_eq!(reported.0, 200, "{}", reported.1);
    let audited = api
        .ask(
            "POST",
            "/api/admin/audit-gaps",
            Some(json!({"project_id": project.id})),
        )
        .await;
    let said = ["total_gaps", "relationship_type_counts"].map(|said| &audited.1[said]);
    assert_eq!((audited.0, said), (200, [&json!(5), &json!([])]));
    let mut upkeep = a_daily_upkeep(Some(project.id));
    let last = chrono::Utc::now() - chrono::TimeDelta::hours(1);
    upkeep.last_triggered_at = Some(last);
    graph.upsert_protocol(&upkeep).await.unwrap();
    let (_, told) = api.get(&one).await;
    let trend = told["health_trend"].as_array().unwrap();
    assert_eq!(trend.len(), 1);
    assert_eq!(trend[0]["total_gaps"], 5);
    let pain = health["homeostasis"]["pain_score"].as_f64().unwrap();
    let said = trend[0]["pain_score"].as_f64().unwrap();
    assert!((said - pain).abs() < 0.01, "{said} of {pain}");
    let next = last + chrono::TimeDelta::days(1);
    assert_eq!(told["next_scheduled_run"], next.to_rfc3339());

    let unread = "audit_knowledge_gaps";
    graph.fail_reads.lock().unwrap().insert(unread);
    let (_, told) = api.get(&one).await;
    assert_eq!(told["unread"], json!(["gaps"]));
    let issues = told["issues"].as_array().unwrap();
    assert!(issues.iter().any(|i| i["issue_type"] == "high_risk_file"));

    let missing = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
    assert_eq!(api.get("/api/projects/nowhere/auto-roadmap").await, missing);
}

/// Asks for something to be done for a project.
async fn kept(api: &Api, what: &str, project: Uuid) -> Value {
    let on = json!({ "project_id": project });
    let (status, says) = api
        .ask("POST", &format!("/api/admin/{what}"), Some(on))
        .await;
    assert_eq!(status, 200, "{what}: {says}");
    says
}

/// These fields of an answer, in this order.
fn of<const N: usize>(says: &Value, fields: [&str; N]) -> [Value; N] {
    fields.map(|field| says[field].clone())
}

#[tokio::test]
async fn the_scores_of_a_project_are_computed_again() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, _) = a_project_to_draw(&graph, "Scored").await;
    let mut api = Api::new(graph.clone()).await;
    api.drawn();
    let says = kept(&api, "update-fabric-scores", project.id).await;
    let scored = [
        "nodes_updated",
        "risk_scores_computed",
        "fabric_scores_computed",
    ];
    assert_eq!(of(&says, scored), [json!(3), json!(3), json!(true)]);
    for field in [
        "communities",
        "components",
        "churn_scores_computed",
        "computation_ms",
    ] {
        assert!(says[field].is_u64(), "{field}: {says}");
    }
    let told = api.drawn();
    let told: Vec<_> = told
        .iter()
        .map(|[kind, .., of]| (kind.clone(), of.clone()))
        .collect();
    let of_it = json!(project.id);
    let expected = ["scores_updated", "community_changed"].map(|kind| (json!(kind), of_it.clone()));
    assert_eq!(told, expected);

    // What was not computed is not said to be.
    let unread = "compute_knowledge_density";
    graph.fail_reads.lock().unwrap().insert(unread);
    let on = json!({"project_id": project.id});
    let failed = api.ask("POST", "/api/admin/update-fabric-scores", Some(on));
    assert_eq!(failed.await.0, 500);

    let nowhere = Uuid::new_v4();
    let missing = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nowhere} not found"),
    );
    let on = json!({ "project_id": nowhere });
    for what in [
        "update-fabric-scores",
        "audit-gaps",
        "detect-skills",
        "reconstruct-knowledge",
    ] {
        let uri = format!("/api/admin/{what}");
        let asked = api.ask("POST", &uri, Some(on.clone())).await;
        assert_eq!(asked, missing, "{what}");
    }
    let stagnation = format!("/api/admin/detect-stagnation/{nowhere}");
    assert_eq!(api.get(&stagnation).await, missing);
    // One that cannot be read is not all of them.
    let unread = json!({"project_id": "the first one"});
    let asked = api.ask("POST", "/api/admin/reconstruct-knowledge", Some(unread));
    assert_eq!(asked.await.0, 422);
}

#[tokio::test]
async fn what_a_project_was_never_told_of() {
    let graph = Arc::new(MockGraphStore::new());
    let (dir, project) = a_project_with_code(&graph).await;
    let git = |args: &[&str]| {
        let mut git = std::process::Command::new("git");
        for (name, value) in [("NAME", "someone"), ("EMAIL", "s@example.org")] {
            git.env(format!("GIT_AUTHOR_{name}"), value);
            git.env(format!("GIT_COMMITTER_{name}"), value);
        }
        let done = git.args(args).current_dir(dir.path()).status();
        assert!(done.unwrap().success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["add", "."]);
    git(&["commit", "-q", "-m", "the first"]);
    let api = Api::new(graph.clone()).await;

    let touches = format!("/api/projects/{}/backfill-touches", project.slug);
    let (status, says) = api.ask("POST", &touches, None).await;
    let read = ["commits_parsed", "commits_backfilled", "touches_created"];
    assert_eq!(
        (status, of(&says, read)),
        (200, [json!(1), json!(1), json!(2)])
    );

    let says = kept(&api, "bootstrap-knowledge-fabric", project.id).await;
    let steps = |of: &str| -> Vec<Value> {
        let steps = says[of].as_array().unwrap().iter();
        steps.map(|step| step["step"].clone()).collect()
    };
    // Nothing here says what a text means.
    let done = [
        "backfill_touches",
        "reindex_decisions",
        "backfill_discussed",
        "update_fabric_scores",
    ];
    assert_eq!(steps("steps_completed"), done);
    assert_eq!(steps("steps_failed"), ["backfill_decision_embeddings"]);
    let why = &says["steps_failed"][0]["error"];
    assert_eq!(why, "step failed (see server logs)");

    // Without a directory of its own, it has no history: that of the server is not its.
    let mut nomad = test_project_named("Nomad");
    nomad.root_path = String::new();
    graph.create_project(&nomad).await.unwrap();
    let says = kept(&api, "bootstrap-knowledge-fabric", nomad.id).await;
    assert_eq!(says["steps_failed"][0]["step"], "backfill_touches");
    let why = "Project 'nomad' has no root_path: there is no git history to backfill";
    let refused = api.ask("POST", "/api/projects/nomad/backfill-touches", None);
    assert_eq!(refused.await, error(StatusCode::BAD_REQUEST, why));
    let missing = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
    let asked = api.ask("POST", "/api/projects/nowhere/backfill-touches", None);
    assert_eq!(asked.await, missing);
}

#[tokio::test]
async fn the_knowledge_of_a_project_is_linked_to_its_code() {
    let graph = Arc::new(MockGraphStore::new());
    let [project, other] = ["Linked", "Unlinked"].map(test_project_named);
    for project in [&project, &other] {
        graph.create_project(project).await.unwrap();
    }
    let [run, stop, wait] =
        ["run", "stop", "wait"].map(|file| format!("{}/src/{file}.rs", project.root_path));
    let files = [&run, &stop, &wait].map(|path| FileNode {
        path: path.clone(),
        language: "rust".to_string(),
        hash: "h".to_string(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    });
    graph.batch_upsert_files(&files).await.unwrap();
    // More of them than a list gives when nobody says how many.
    for file in ["run", "stop"].into_iter().chain(["wait"; 50]) {
        let text = format!("beware of `src/{file}.rs`");
        let note = test_note(project.id, NoteType::Gotcha, &text);
        graph.create_note(&note).await.unwrap();
    }
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let task = test_task();
    graph.create_task(plan.id, &task).await.unwrap();
    let decision = test_decision("we keep `src/run.rs` small", "why not");
    graph.create_decision(task.id, &decision).await.unwrap();
    let api = Api::new(graph.clone()).await;

    let says = kept(&api, "auto-anchor-notes", project.id).await;
    let anchored = ["notes_processed", "anchors_created", "root_path_resolved"];
    let root = json!(project.root_path);
    assert_eq!(of(&says, anchored), [json!(52), json!(52), root]);

    let counts = [
        "projects_processed",
        "projects_failed",
        "decisions_processed",
        "affects_created",
    ];
    let says = kept(&api, "reconstruct-knowledge", project.id).await;
    assert_eq!(of(&says, counts), [json!(1), json!([]), json!(1), json!(1)]);
    assert!(says["notes_processed"] == 52 && says["semantic_linked"].is_u64());
    let everything = api.ask("POST", "/api/admin/reconstruct-knowledge", Some(json!({})));
    let (_, says) = everything.await;
    assert_eq!(of(&says, counts), [json!(2), json!([]), json!(1), json!(1)]);

    // The files that are built alike bring their notes closer: those of this project.
    let mut foreign = test_note(other.id, NoteType::Tip, "of the other");
    foreign.last_activated = None;
    graph.create_note(&foreign).await.unwrap();
    let linked = graph.link_note_to_entity(foreign.id, &EntityType::File, &run, None, None);
    linked.await.unwrap();
    let alike = IsomorphicGroup {
        wl_hash: 1,
        members: vec![run, stop],
        size: 2,
    };
    graph.isomorphic_groups.write().await.push(alike);
    let says = kept(&api, "reinforce-isomorphic", project.id).await;
    let grouped = [
        "isomorphic_groups_found",
        "groups_with_notes",
        "synapses_reinforced",
    ];
    assert_eq!(of(&says, grouped), [json!(1), json!(1), json!(2)]);
    let synapses = graph.get_synapses(foreign.id).await.unwrap();
    assert!(synapses.is_empty(), "{synapses:?}");
    let foreign = graph.get_note(foreign.id).await.unwrap().unwrap();
    assert_eq!(foreign.last_activated, None);
}

#[tokio::test]
async fn the_skills_of_a_project_are_kept_up() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Skilled");
    graph.create_project(&project).await.unwrap();
    let skill = SkillNode::new(Some(project.id), "made by hand");
    graph.create_skill(&skill).await.unwrap();
    let api = Api::new(graph.clone()).await;

    // Its notes make none: those that it has are not lost for that.
    let on = json!({"project_id": project.id, "force": true});
    let (status, says) = api.ask("POST", "/api/admin/detect-skills", Some(on)).await;
    let detected = ["status", "skills_detected", "skill_ids"];
    let nothing = [json!("InsufficientData"), json!(0), json!([])];
    assert_eq!((status, of(&says, detected)), (200, nothing));
    assert!(says["elapsed_ms"].is_u64() && says["message"].is_string());
    let there = graph.get_skills_for_project(project.id).await.unwrap();
    assert_eq!(there.len(), 1);

    for what in ["detect-skill-fission", "detect-skill-fusion"] {
        let says = kept(&api, what, project.id).await;
        assert_eq!(of(&says, ["count", "candidates"]), [json!(0), json!([])]);
    }
    let keep = |level: &str| {
        let on = json!({"project_id": project.id, "level": level});
        let api = &api;
        async move {
            api.ask("POST", "/api/admin/skill-maintenance", Some(on))
                .await
        }
    };
    let says = kept(&api, "skill-maintenance", project.id).await;
    assert_eq!(says["level"], "daily", "when it is not said");
    let tracked = ["success_rate", "delta_skill_count", "delta_note_count"];
    assert!(
        tracked
            .iter()
            .all(|said| says["tracking"][said].is_number()),
        "{says}"
    );
    for level in ["hourly", "weekly", "full"] {
        let (status, says) = keep(level).await;
        assert_eq!((status, &says["level"]), (200, &json!(level)));
    }
    let why = "Invalid maintenance level: 'yearly'. Expected: hourly, daily, weekly, full";
    assert_eq!(keep("yearly").await, error(StatusCode::BAD_REQUEST, why));

    let one = |what: &str| format!("/api/admin/{what}/{}", project.id);
    let (status, says) = api.ask("POST", &one("deep-maintenance"), None).await;
    assert_eq!(
        (status, says["stagnation"].is_object()),
        (200, true),
        "{says}"
    );
    let (status, says) = api.get(&one("detect-stagnation")).await;
    assert_eq!(
        (status, says["is_stagnating"].is_boolean()),
        (200, true),
        "{says}"
    );
    let (status, says) = api.get(&one("learning-metrics")).await;
    assert_eq!((status, says.is_object()), (200, true), "{says}");
    let (status, says) = api.ask("POST", &one("seed-prompt-fragments"), None).await;
    assert_eq!(
        (status, says["protocols_missing"].is_array()),
        (200, true),
        "{says}"
    );
}

#[tokio::test]
async fn what_the_whole_base_lacks_is_computed() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Whole");
    graph.create_project(&project).await.unwrap();
    let state = mock_app_state_with_graph(graph.clone());
    let search = state.meili.clone();
    let api = Api::over(state).await;
    let mut plan = test_plan();
    plan.project_id = Some(project.id);
    graph.create_plan(&plan).await.unwrap();
    let task = test_task();
    graph.create_task(plan.id, &task).await.unwrap();
    let [of_task, of_project, global] =
        ["of a task", "of the project", "of nobody"].map(|text| test_decision(text, "why"));
    graph.create_decision(task.id, &of_task).await.unwrap();
    for (decision, project) in [(&of_project, Some(project.id)), (&global, None)] {
        let created = graph.create_decision_global(decision, project);
        created.await.unwrap();
    }
    let post = |what: &str| {
        let uri = format!("/api/admin/{what}");
        let api = &api;
        async move { api.ask("POST", &uri, None).await }
    };

    // Those of no task too.
    let (status, says) = post("reindex-decisions").await;
    let told = ["decisions_processed", "decisions_indexed"];
    assert_eq!((status, of(&says, told)), (200, [json!(3), json!(3)]));
    let slug = Some(project.slug.as_str());
    let found = search.search_decisions_in_project("of the project", 10, slug);
    let found: Vec<_> = found.await.unwrap().into_iter().map(|d| d.id).collect();
    assert_eq!(found, [of_project.id.to_string()]);
    let (status, says) = post("backfill-decision-project-slugs").await;
    let told = ["decisions_processed", "decisions_updated"];
    assert_eq!((status, of(&says, told)), (200, [json!(3), json!(3)]));
    // Nothing here says what a text means.
    assert_eq!(post("backfill-decision-embeddings").await.0, 500);
    let (status, says) = post("backfill-discussed").await;
    let told = ["sessions_processed", "entities_found", "relations_created"];
    assert_eq!(
        (status, of(&says, told)),
        (200, [json!(0), json!(0), json!(0)])
    );

    for (what, said) in [
        ("cleanup-cross-project-calls", "deleted_count"),
        ("cleanup-builtin-calls", "deleted_count"),
        ("migrate-calls-confidence", "updated_count"),
        ("cleanup-sync-data", "deleted_count"),
    ] {
        let (status, says) = post(what).await;
        assert_eq!((status, &says[said]), (200, &json!(0)), "{what}: {says}");
    }
    let stats = json!({"code_documents": 0, "is_indexing": false});
    assert_eq!(api.get("/api/meilisearch/stats").await, (200, stats));
    let gone = api.ask("DELETE", "/api/meilisearch/orphans", None).await;
    let says = json!({"success": true, "message": "Orphan documents deleted"});
    assert_eq!(gone, (200, says));
}

#[tokio::test]
async fn the_health_of_a_project_is_reported() {
    let graph = Arc::new(MockGraphStore::new());
    let project = a_project_to_mend(&graph).await;
    let (other, _) = a_project_to_draw(&graph, "Fine").await;
    let mut api = Api::new(graph.clone()).await;
    // The last report of all is not of this project.
    kept(&api, "persist-health-report", other.id).await;
    api.since();
    let first = kept(&api, "persist-health-report", project.id).await;
    assert_eq!(first["delta"], Value::Null, "it is its first");
    let gaps = json!({"total": 5, "orphan_notes": 1, "decisions_without_affects": 2,
                      "commits_without_touches": 1, "skills_without_members": 1});
    assert_eq!(first["report"]["gaps"], gaps);
    api.said("note", "created", &first["note_id"], |_| true);
    let id = first["note_id"].as_str().unwrap();
    let (_, note) = api.get(&format!("/api/notes/{id}")).await;
    let said = note["content"].as_str().unwrap();
    for line in [
        "- Total gaps: 5",
        "- Decisions without AFFECTS: 2",
        "- Pain score: 0.4",
    ] {
        assert!(said.contains(line), "{line}: {said}");
    }
    let tags = note["tags"].as_array().unwrap();
    assert_eq!(tags[..2], ["health-check", "auto-generated"]);

    // One thing more to mend.
    let more = test_note(project.id, NoteType::Tip, "about nothing either");
    graph.create_note(&more).await.unwrap();
    let second = kept(&api, "persist-health-report", project.id).await;
    let delta = &second["delta"]["metrics"];
    let changed = |of: &str| ["previous", "current"].map(|at| delta[of][at].as_f64().unwrap());
    assert_eq!(changed("total_gaps"), [5.0, 6.0]);
    assert_eq!(changed("god_functions"), [0.0, 0.0]);
    let id = second["note_id"].as_str().unwrap();
    let (_, note) = api.get(&format!("/api/notes/{id}")).await;
    let said = note["content"].as_str().unwrap();
    assert!(
        said.contains("- total_gaps: 5 → 6 (+20.0%) ⚠️ Degrading"),
        "{said}"
    );
}

/// The upkeep that a protocol asks for is done, as when a person does.
#[tokio::test]
async fn a_project_keeps_itself_up() {
    let graph = Arc::new(MockGraphStore::new());
    let (_dir, project) = a_project_with_code(&graph).await;
    let ids = [0; 3].map(|_| Uuid::new_v4());
    let mut upkeep = Protocol::new(Some(project.id), "auto-maintenance", ids[0]);
    upkeep.protocol_category = ProtocolCategory::System;
    upkeep.trigger_mode = TriggerMode::Event;
    upkeep.trigger_config = Some(TriggerConfig {
        events: vec!["post_sync".to_string()],
        schedule: None,
        conditions: vec![],
    });
    graph.upsert_protocol(&upkeep).await.unwrap();
    let actions = [
        ("health_check", Some("admin(persist_health_report)")),
        (
            "auto_fix",
            Some("admin(update_fabric_scores) + admin(dance)"),
        ),
        ("maintained", None),
    ];
    for (id, (name, action)) in std::iter::zip(ids, actions) {
        let mut state = ProtocolState::new(upkeep.id, name);
        (state.id, state.action) = (id, action.map(str::to_string));
        if action.is_none() {
            state.state_type = StateType::Terminal;
        }
        graph.upsert_protocol_state(&state).await.unwrap();
    }
    for way in ids.windows(2) {
        let next = ProtocolTransition::new(upkeep.id, way[0], way[1], "done");
        graph.upsert_protocol_transition(&next).await.unwrap();
    }
    let api = Api::new(graph.clone()).await;
    let read = format!("/api/projects/{}/sync", project.slug);
    assert_eq!(api.ask("POST", &read, None).await.0, 200);

    let runs = format!("/api/protocols/{}/runs", upkeep.id);
    let ended = |runs: &Value| runs["items"][0]["status"] == "completed";
    let ran = until(&api, &runs, ended).await;
    // What nobody knows how to do is said, and holds nothing back.
    let why = "auto_fix: FAILED: admin(dance) — no such action";
    assert_eq!(ran["items"][0]["error"], why);
    let health = format!("/api/projects/{}/health-dashboard", project.slug);
    let (_, health) = api.get(&health).await;
    let report = &health["latest_health_report"]["content_preview"];
    assert!(
        report.as_str().unwrap().starts_with("## Health Report"),
        "{health}"
    );
}

#[tokio::test]
async fn a_feature_is_made_by_hand() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, [main, ..]) = a_project_to_draw(&graph, "Featured").await;
    let mut api = Api::new(graph.clone()).await;
    let new = json!({"name": "starting", "description": "how it starts", "project_id": project.id});
    let (status, feature) = api.ask("POST", "/api/feature-graphs", Some(new)).await;
    let says = ["name", "description", "project_id", "entity_count"];
    let made = [
        json!("starting"),
        json!("how it starts"),
        json!(project.id),
        json!(0),
    ];
    assert_eq!((status, of(&feature, says)), (200, made));
    assert!(feature["created_at"].is_string());
    let its = |action: &str, heard: &[Value], id: &Value| {
        let of_it = json!({"name": "starting", "project_id": project.id});
        has_said(heard, "feature_graph", action, id, |e| {
            e["payload"] == of_it && e["project_id"] == json!(project.id)
        });
    };
    its("created", &api.since(), &feature["id"]);
    let one = format!("/api/feature-graphs/{}", feature["id"].as_str().unwrap());

    let entities = format!("{one}/entities");
    let add = |kind: &str, id: &str, role: Option<&str>| {
        let asked = json!({"entity_type": kind, "entity_id": id, "role": role});
        let (api, entities) = (&api, &entities);
        async move { api.ask("POST", entities, Some(asked)).await }
    };
    let (status, says) = add("function", "run", Some("entry_point")).await;
    let added = json!({"added": true, "feature_graph_id": feature["id"], "entity_type": "function",
                       "entity_id": "run", "role": "entry_point"});
    assert_eq!((status, says), (200, added));
    // From the directory of its project, and as the code is kept.
    let (status, says) = add("File", "main.rs", None).await;
    assert_eq!((status, &says["entity_id"]), (200, &json!(main)));
    // No role leaves the one that it has.
    assert_eq!(add("function", "run", None).await.0, 200);
    let nothing = format!(
        "No function 'nothing' in the code of project {}",
        project.id
    );
    assert_eq!(
        add("function", "nothing", None).await,
        error(StatusCode::NOT_FOUND, &nothing)
    );
    let unknown = "A feature includes no 'dance': it is one of file, function, struct, trait, enum";
    assert_eq!(
        add("dance", "run", None).await,
        error(StatusCode::BAD_REQUEST, unknown)
    );

    // With what the code says of each.
    let (status, says) = api.get(&one).await;
    let counted = ["entity_count", "relations", "entry_function"];
    assert_eq!(
        (status, of(&says, counted)),
        (200, [json!(2), json!([]), Value::Null])
    );
    let run = json!({"entity_type": "Function", "entity_id": "run", "name": "run", "role": "entry_point",
                     "file_path": main, "line_start": 3, "signature": "pub fn run()",
                     "visibility": "public"});
    let file = json!({"entity_type": "File", "entity_id": main, "name": main, "file_path": main});
    assert_eq!(says["entities"], json!([run, file]));
    let (_, all) = api
        .get(&format!("/api/feature-graphs?project_id={}", project.id))
        .await;
    let listed = &all["feature_graphs"][0];
    assert_eq!(
        (&all["count"], &listed["entity_count"]),
        (&json!(1), &json!(2))
    );
    let elsewhere = format!("/api/feature-graphs?project_id={}", Uuid::new_v4());
    let none = json!({"feature_graphs": [], "count": 0});
    assert_eq!(api.get(&elsewhere).await, (200, none));

    let heard = api.since();
    let updated = heard.iter().filter(|e| e["action"] == "updated").count();
    assert_eq!(updated, 3, "one for each that was added: {heard:?}");
    let gone = api.ask("DELETE", &one, None).await;
    assert_eq!(gone, (200, json!({"deleted": true})));
    its("deleted", &api.since(), &feature["id"]);
    let again = api.ask("DELETE", &one, None).await;
    assert_eq!(again, (200, json!({"deleted": false})));
    assert!(api.since().is_empty());

    let id = feature["id"].as_str().unwrap();
    let missing = error(
        StatusCode::NOT_FOUND,
        &format!("Feature graph {id} not found"),
    );
    for of in ["", "/statistics", "/overlapping"] {
        assert_eq!(api.get(&format!("{one}{of}")).await, missing, "{of}");
    }
    let run = json!({"entity_type": "function", "entity_id": "run"});
    assert_eq!(api.ask("POST", &entities, Some(run)).await, missing);
    let nameless = json!({"name": " ", "project_id": project.id});
    let refused = api.ask("POST", "/api/feature-graphs", Some(nameless)).await;
    let why = "the name of a feature cannot be empty";
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    let nowhere = Uuid::new_v4();
    let of_nobody = json!({"name": "lost", "project_id": nowhere});
    let refused = api
        .ask("POST", "/api/feature-graphs", Some(of_nobody))
        .await;
    let why = format!("Project {nowhere} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &why));
}

#[tokio::test]
async fn a_feature_is_found_around_a_function() {
    let graph = Arc::new(MockGraphStore::new());
    let (project, [main, lib, odd]) = a_project_to_draw(&graph, "Built").await;
    let mut api = Api::new(graph.clone()).await;
    let around = |function: &str, more: Value| {
        let mut asked =
            json!({"name": function, "project_id": project.id, "entry_function": function});
        for (field, value) in more.as_object().into_iter().flatten() {
            asked[field] = value.clone();
        }
        asked
    };
    let build = "/api/feature-graphs/auto-build";
    let (status, run) = api.ask("POST", build, Some(around("run", json!({})))).await;
    let asked = [
        "name",
        "entry_function",
        "build_depth",
        "include_relations",
        "entity_count",
    ];
    let kept = [json!("run"), json!("run"), json!(2), Value::Null, json!(5)];
    assert_eq!((status, of(&run, asked)), (200, kept));
    let entities = run["entities"].as_array().unwrap().iter();
    let included: Vec<_> = entities
        .map(|e| of(e, ["entity_type", "entity_id", "role"]))
        .collect();
    let mut files = [&main, &lib, &odd];
    files.sort();
    let mut all = vec![
        ["Function", "run", "entry_point"],
        ["Function", "stop", "core_logic"],
    ];
    all.extend(files.map(|file| ["File", file, "support"]));
    assert_eq!(json!(included), json!(all));
    api.said("feature_graph", "created", &run["id"], |e| {
        e["project_id"] == json!(project.id)
    });

    // Only what it is asked to follow; and what it was asked is kept, for when the code changes.
    let calls = json!({"depth": 9, "include_relations": [], "filter_community": false});
    let (_, stop) = api.ask("POST", build, Some(around("stop", calls))).await;
    let asked = ["build_depth", "include_relations", "filter_community"];
    assert_eq!(of(&stop, asked), [json!(5), json!([]), json!(false)]);
    let nowhere = api
        .ask("POST", build, Some(around("nowhere", json!({}))))
        .await;
    let why = format!(
        "No function 'nowhere' in the code of project {}",
        project.id
    );
    assert_eq!(nowhere, error(StatusCode::NOT_FOUND, &why));

    let [a, b] = [&run, &stop].map(|feature| feature["id"].as_str().unwrap());
    let (status, measured) = api
        .get(&format!("/api/feature-graphs/{a}/statistics"))
        .await;
    let counts = json!({"Function": 2, "File": 3});
    assert_eq!((status, &measured["entity_breakdown"]), (200, &counts));
    let compare = |a: &str, b: &str| format!("/api/feature-graphs/compare?id_a={a}&id_b={b}");
    let (status, compared) = api.get(&compare(a, b)).await;
    let shared = compared["shared_entities"].as_array().unwrap().len();
    assert_eq!((status, compared["similarity"].is_f64()), (200, true));
    let missing = error(
        StatusCode::NOT_FOUND,
        "One or both feature graphs not found",
    );
    let nobody = Uuid::new_v4().to_string();
    assert_eq!(api.get(&compare(a, &nobody)).await, missing);
    let near = format!("/api/feature-graphs/{a}/overlapping");
    let (status, close) = api.get(&near).await;
    assert_eq!((status, &close["count"]), (200, &json!(1)));
    let other = &close["overlapping"][0];
    assert_eq!(
        (&other["id"], &other["shared_count"]),
        (&stop["id"], &json!(shared))
    );
    let (_, none) = api.get(&format!("{near}?min_overlap=1.1")).await;
    assert_eq!(none, json!({"overlapping": [], "count": 0}));
}

/// A project on the disk: functions that call each other from file to file, a type with a trait, classes in another
/// language, and a file that nothing is linked to. It has been read.
async fn a_project_to_explore() -> (tempfile::TempDir, ProjectNode, Arc<MockGraphStore>, Api) {
    let graph = Arc::new(MockGraphStore::new());
    let dir = tempfile::tempdir().unwrap();
    let files = [
        (
            "src/run.rs",
            "use crate::start::start;\n\npub fn run() {\n    start();\n}\n",
        ),
        (
            "src/start.rs",
            "use crate::lock::until_free;\n\npub fn start() {\n    until_free();\n}\n",
        ),
        (
            "src/lock.rs",
            "pub trait Taken {\n    fn take(&self);\n}\npub enum Level {\n    Low,\n}\n/// One at a time.\npub struct Lock;\n\
             impl Taken for Lock {\n    fn take(&self) {}\n}\n/// Until it is free.\npub fn until_free() {}\n",
        ),
        (
            "web/shapes.ts",
            "export interface Drawn {\n  draw(): void;\n}\nexport class Shape {}\n\
             export class Round extends Shape implements Drawn {\n  draw(): void {}\n}\n",
        ),
        ("notes/old.rs", "pub const OLD: u32 = 1;\n"),
    ];
    for (file, says) in files {
        let path = dir.path().join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, says).unwrap();
    }
    let mut project = test_project();
    let root = dir.path().canonicalize().unwrap();
    project.root_path = root.to_string_lossy().into_owned();
    graph.create_project(&project).await.unwrap();
    let api = Api::new(graph.clone()).await;
    let sync = format!("/api/projects/{}/sync", project.slug);
    let (status, said) = api.ask("POST", &sync, None).await;
    assert_eq!((status, &said["files_synced"]), (200, &json!(5)), "{said}");
    // Its graph is analysed behind the answer: once that is over, each test says what the analysis finds.
    let analysed = async {
        let read = || graph.get_project(project.id);
        while read()
            .await
            .unwrap()
            .unwrap()
            .analytics_computed_at
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let analysed = tokio::time::timeout(Duration::from_secs(20), analysed);
    analysed.await.expect("the project is analysed");
    graph.file_analytics.write().await.clear();
    (dir, project, graph, api)
}

/// What each of these says of itself.
fn each<'a>(of: &'a Value, says: &str) -> Vec<&'a Value> {
    of.as_array()
        .unwrap()
        .iter()
        .map(|one| &one[says])
        .collect()
}

#[tokio::test]
async fn what_is_searched_in_the_code() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let (slug, lock) = (&project.slug, format!("{}/src/lock.rs", project.root_path));

    // By either name of what is searched.
    let (status, found) = api.get("/api/code/search?query=free").await;
    assert_eq!(
        (status, each(&found["hits"], "score").len()),
        (200, 1),
        "{found}"
    );
    let hit = &found["hits"][0]["document"];
    assert_eq!(
        (&hit["path"], &hit["project_slug"]),
        (&json!(lock), &json!(slug))
    );
    assert_eq!(found["ranked"]["items"][0]["path"], json!(lock));
    assert_eq!(found["ranked"]["total_candidates"], 1);
    assert_eq!(
        api.get("/api/code/search?q=free").await,
        (200, found.clone())
    );
    // Or by both, as some do.
    let both = "/api/code/search?q=other&query=free";
    assert_eq!(api.get(both).await, (200, found));
    assert_eq!(api.get("/api/code/search?limit=3").await.0, 400);
    assert_eq!(api.get("/api/code/search").await.0, 400);

    let mut group = test_workspace();
    group.slug = "group".into();
    graph.create_workspace(&group).await.unwrap();
    let belongs = graph.add_project_to_workspace(group.id, project.id);
    belongs.await.unwrap();
    let paths = |said: (u16, Value)| {
        assert_eq!(said.0, 200, "{}", said.1);
        let hits = said.1["hits"].as_array().unwrap().iter();
        let path = |hit: &Value| hit["document"]["path"].as_str().unwrap().to_string();
        hits.map(path).collect::<Vec<_>>()
    };
    let at = std::slice::from_ref(&lock);
    let none: [String; 0] = [];
    for (within, expected) in [
        (format!("project_slug={slug}"), at),
        ("workspace_slug=group".to_string(), at),
        ("language=rust".to_string(), at),
        ("language=typescript".to_string(), &none),
        // From the directory of the project, or from the root.
        (format!("project_slug={slug}&path_prefix=src/"), at),
        (format!("project_slug={slug}&path_prefix=web/"), &none),
        ("workspace_slug=group&path_prefix=src/".to_string(), at),
        (format!("path_prefix={}/src", project.root_path), at),
        (format!("path_prefix={}/web", project.root_path), &none),
        ("limit=0".to_string(), &none),
    ] {
        let found = paths(api.get(&format!("/api/code/search?q=free&{within}")).await);
        assert_eq!(found, expected, "{within}");
    }
    for (who, why) in [
        ("project_slug", "Project 'nobody' not found"),
        ("workspace_slug", "Workspace 'nobody' not found"),
    ] {
        let said = api
            .get(&format!("/api/code/search?q=free&{who}=nobody"))
            .await;
        assert_eq!(said, error(StatusCode::NOT_FOUND, why));
    }

    // In a project, the files alone.
    let here = format!("/api/projects/{slug}/code/search?q=free");
    let (status, files) = api.get(&here).await;
    assert_eq!((status, each(&files, "path")), (200, vec![&json!(lock)]));
    let elsewhere = api.get(&format!("{here}&path_prefix=web")).await;
    assert_eq!(elsewhere, (200, json!([])));

    // What looks like it, by either name of what is given.
    let like = [
        json!({"snippet": "free"}),
        json!({"code_snippet": "free", "project_slug": slug}),
    ];
    for given in like {
        let (status, similar) = api.ask("POST", "/api/code/similar", Some(given)).await;
        assert_eq!((status, each(&similar, "path")), (200, vec![&json!(lock)]));
        assert!(similar[0]["snippet"]
            .as_str()
            .unwrap()
            .contains("Until it is free"));
    }
    let given = json!({"snippet": "free", "project_slug": "nobody"});
    assert_eq!(
        api.ask("POST", "/api/code/similar", Some(given)).await.0,
        404
    );
}

#[tokio::test]
async fn what_a_file_holds_and_what_is_linked_to_it() {
    let (_dir, project, _, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let symbols = "/api/code/symbols";
    let (status, lock) = api
        .get(&format!(
            "{symbols}/src%2Flock.rs?project_slug=test-project"
        ))
        .await;
    assert_eq!(
        (status, &lock["path"], &lock["language"]),
        (200, &json!(at("src/lock.rs")), &json!("rust"))
    );
    let mut functions = each(&lock["functions"], "name");
    functions.sort_by_key(|name| name.to_string());
    assert_eq!(functions, ["take", "until_free"]);
    let of = |kind: &str, name: &str| {
        let named = lock[kind]
            .as_array()
            .unwrap()
            .iter()
            .find(|one| one["name"] == name);
        named.unwrap().clone()
    };
    let until_free = json!({"name": "until_free", "signature": "fn until_free()", "line": 13, "is_async": false, "is_public": true,
        "complexity": 1, "docstring": "Until it is free."});
    assert_eq!(of("functions", "until_free"), until_free);
    let held = json!({"name": "Lock", "line": 8, "is_public": true, "docstring": "One at a time."});
    assert_eq!(lock["structs"], json!([held]));
    assert_eq!(
        (&lock["traits"], &lock["enums"]),
        (&json!(["Taken"]), &json!(["Level"]))
    );
    let (_, start) = api
        .get(&format!(
            "{symbols}/src%2Fstart.rs?project_slug=test-project"
        ))
        .await;
    assert_eq!(start["imports"], json!(["crate::lock::until_free"]));

    // The same file: from the root, or by the end of its path when it is the only one that has it.
    let whole = at("src/lock.rs").replace('/', "%2F");
    for path in [whole.as_str(), "lock.rs", "src/lock.rs"] {
        assert_eq!(
            api.get(&format!("{symbols}/{path}")).await,
            (200, lock.clone()),
            "{path}"
        );
    }
    for uri in ["symbols/none.rs", "dependencies/none.rs"] {
        let (status, why) = api.get(&format!("/api/code/{uri}")).await;
        let why = why["error"].as_str().unwrap_or_default().to_string();
        assert!(
            status == 404 && why.starts_with("file not found in graph: 'none.rs'"),
            "{status} {why}"
        );
        assert_eq!(
            api.get(&format!("/api/code/{uri}?project_slug=nobody"))
                .await
                .0,
            404
        );
    }

    let linked = |file: &'static str| {
        let uri = format!("/api/code/dependencies/{}", file.replace('/', "%2F"));
        let api = &api;
        async move { api.get(&uri).await }
    };
    let rust = |file: &str| json!({"path": at(file), "language": "rust"});
    let lock = json!({"imports": [], "imported_by": [rust("src/start.rs")],
        "impact_radius": [at("src/start.rs"), at("src/run.rs")]});
    assert_eq!(linked("src/lock.rs").await, (200, lock));
    let run = json!({"imports": [rust("src/start.rs")], "imported_by": [], "impact_radius": []});
    assert_eq!(linked("src/run.rs").await, (200, run));
}

#[tokio::test]
async fn who_calls_a_function() {
    let (_dir, project, _, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let calls = |more: &str| {
        let uri = format!("/api/code/callgraph?function={more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, found) = calls("until_free").await;
    let one_away = |name: &str| json!({"name": name, "file_path": at(&format!("src/{name}.rs")), "confidence": 0.9, "reason": "import-resolved"});
    let place = json!({"file_path": at("src/lock.rs"), "line": 13});
    let expected = json!({"name": "until_free", "file_path": place["file_path"], "line": 13, "defined_in": [place], "depth": 2,
        "callers": ["start", "run"], "callees": [], "caller_details": [one_away("start")]});
    assert_eq!((status, &found), (200, &expected));
    assert_eq!(
        calls("until_free&project_slug=test-project").await,
        (200, expected)
    );
    let (_, near) = calls("until_free&depth=1").await;
    assert_eq!(
        (&near["callers"], &near["depth"]),
        (&json!(["start"]), &json!(1))
    );
    // No farther than what can be followed, and the answer says so.
    let (_, far) = calls("run&depth=50&direction=callees").await;
    assert_eq!(
        (&far["callees"], &far["depth"]),
        (&json!(["start", "until_free"]), &json!(5))
    );
    assert_eq!(
        (&far["callers"], &far["callee_details"]),
        (&json!([]), &json!([one_away("start")]))
    );

    let refused = error(
        StatusCode::BAD_REQUEST,
        "Unknown direction 'up': callers, callees or both",
    );
    assert_eq!(calls("until_free&direction=up").await, refused);
    let nowhere = error(StatusCode::NOT_FOUND, "No function 'nowhere' in the code");
    assert_eq!(calls("nowhere").await, nowhere);
    let nowhere = error(
        StatusCode::NOT_FOUND,
        "No function 'nowhere' in the code of project 'test-project'",
    );
    assert_eq!(calls("nowhere&project_slug=test-project").await, nowhere);
    assert_eq!(calls("until_free&project_slug=nobody").await.0, 404);
    assert_eq!(api.get("/api/code/callgraph").await.0, 400);

    let (status, cited) = api.get("/api/code/references?symbol=until_free").await;
    let call = json!({"file_path": at("src/start.rs"), "line": 3, "context": "called from start", "reference_type": "call"});
    assert_eq!((status, &cited["references"]), (200, &json!([call])));
    let first = &cited["ranked"]["items"][0];
    assert_eq!(
        (&first["context"], &first["score"]),
        (&json!("called from start"), &json!(1.0))
    );
    let (_, none) = api
        .get("/api/code/references?symbol=run&project_slug=test-project")
        .await;
    assert_eq!(none["references"], json!([]));
    assert_eq!(
        api.get("/api/code/references?symbol=run&project_slug=nobody")
            .await
            .0,
        404
    );
    assert_eq!(api.get("/api/code/references").await.0, 400);
}

#[tokio::test]
async fn what_a_type_implements() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let mut other = test_project_named("other");
    other.root_path = "/elsewhere".into();
    graph.create_project(&other).await.unwrap();
    let (lock, shapes) = ("src/lock.rs", "web/shapes.ts");
    let at = |file: &str| format!("{}/{file}", project.root_path);

    let taken = json!({"trait_name": "Taken", "is_external": false, "source": null,
        "implementors": [{"type_name": "Lock", "file_path": at(lock), "line": 9}]});
    let traits = json!({"type_name": "Lock", "traits": [{"name": "Taken", "full_path": format!("{}::Taken", at(lock)),
        "file_path": at(lock), "is_external": false, "source": null}]});
    let blocks = json!({"type_name": "Lock", "impl_blocks": [{"file_path": at(lock), "line_start": 9, "line_end": 11,
        "trait_name": "Taken", "methods": ["take"]}]});
    let round = json!({"name": "Round", "path": at(shapes), "depth": 1});
    let family = json!({"type_name": "Shape", "parents": [], "children": [round]});
    let mut direct = round.clone();
    direct["direct"] = json!(true);
    let under = json!({"class_name": "Shape", "subclasses": [direct], "total": 1});
    let drawn = json!({"interface_name": "Drawn", "implementors": [{"name": "Round", "path": at(shapes)}], "total": 1});
    for (uri, said, kept, count) in [
        ("trait-impls?trait_name=Taken", taken, "implementors", false),
        ("type-traits?type_name=Lock", traits, "traits", false),
        ("impl-blocks?type_name=Lock", blocks, "impl_blocks", false),
        ("class-hierarchy?type_name=Shape", family, "children", false),
        ("subclasses?class_name=Shape", under, "subclasses", true),
        (
            "interface-implementors?interface_name=Drawn",
            drawn,
            "implementors",
            true,
        ),
    ] {
        let uri = format!("/api/code/{uri}");
        assert_eq!(api.get(&uri).await, (200, said.clone()), "{uri}");
        let here = api.get(&format!("{uri}&project_slug=test-project")).await;
        assert_eq!(here, (200, said.clone()), "{uri}");
        // Another project has none of it.
        let mut without = said;
        without[kept] = json!([]);
        if count {
            without["total"] = json!(0);
        }
        let there = api.get(&format!("{uri}&project_slug={}", other.slug)).await;
        assert_eq!(there, (200, without), "{uri}");
        assert_eq!(api.get(&format!("{uri}&project_slug=nobody")).await.0, 404);
        assert_eq!(api.get(uri.split('?').next().unwrap()).await.0, 400);
    }
    let (_, up) = api
        .get("/api/code/class-hierarchy?type_name=Round&max_depth=99")
        .await;
    let shape = json!({"name": "Shape", "path": at(shapes), "depth": 1});
    assert_eq!(
        (&up["parents"], &up["children"]),
        (&json!([shape]), &json!([]))
    );
}

#[tokio::test]
async fn how_the_code_is_laid_out() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (status, one) = api
        .get("/api/code/architecture?project_slug=test-project")
        .await;
    assert_eq!((status, &one["total_files"]), (200, &json!(5)));
    let languages = json!([
        {"language": "rust", "file_count": 4, "function_count": 4, "struct_count": 1},
        {"language": "typescript", "file_count": 1, "function_count": 1, "struct_count": 2},
    ]);
    assert_eq!(one["languages"], languages);
    let modules = json!([
        {"path": "src", "files": 3, "functions": 4},
        {"path": "notes", "files": 1, "functions": 0},
        {"path": "web", "files": 1, "functions": 1},
    ]);
    assert_eq!(one["modules"], modules);
    assert_eq!(
        (&one["orphan_files"], &one["total_orphan_files"]),
        (&json!([at("notes/old.rs")]), &json!(1))
    );
    let leaned_on: Vec<_> = each(&one["key_files"], "path");
    assert!(
        leaned_on.contains(&&json!(at("src/lock.rs"))),
        "{leaned_on:?}"
    );
    assert_eq!(one.get("communities"), None, "the graph was not analysed");

    let analysed = FileAnalyticsUpdate {
        path: at("src/lock.rs"),
        pagerank: 0.5,
        betweenness: 0.1,
        community_id: 3,
        community_label: "locks".into(),
        clustering_coefficient: 0.0,
        component_id: 0,
    };
    graph
        .batch_update_file_analytics(&[analysed])
        .await
        .unwrap();
    let (_, one) = api
        .get("/api/code/architecture?project_slug=test-project")
        .await;
    let locks =
        json!([{"id": 3, "label": "locks", "file_count": 1, "key_files": [at("src/lock.rs")]}]);
    assert_eq!(one["communities"], locks);
    assert_eq!(one["key_files"][0]["path"], json!(at("src/lock.rs")));

    // Of several projects, a module says whose it is; the files that are in none are counted too.
    let mut other = test_project_named("other");
    other.root_path = "/elsewhere".into();
    graph.create_project(&other).await.unwrap();
    let file = |path: &str, project_id: Option<Uuid>| FileNode {
        path: path.into(),
        language: "python".into(),
        hash: "h".into(),
        last_parsed: chrono::Utc::now(),
        project_id,
    };
    let more = [
        file("/elsewhere/app/a.py", Some(other.id)),
        file("/nobody/b.py", None),
    ];
    graph.batch_upsert_files(&more).await.unwrap();
    let mut group = test_workspace();
    group.slug = "group".into();
    graph.create_workspace(&group).await.unwrap();
    for project in [project.id, other.id] {
        graph
            .add_project_to_workspace(group.id, project)
            .await
            .unwrap();
    }
    let (_, both) = api.get("/api/code/architecture?workspace_slug=group").await;
    assert_eq!(both["total_files"], 6);
    let modules = each(&both["modules"], "path");
    assert_eq!(
        modules,
        [
            "test-project/src",
            "other/app",
            "test-project/notes",
            "test-project/web"
        ]
    );
    let (_, all) = api.get("/api/code/architecture").await;
    assert_eq!(all["total_files"], 7);
    let modules = each(&all["modules"], "path");
    assert_eq!(
        modules,
        [
            "test-project/src",
            "nobody",
            "other/app",
            "test-project/notes",
            "test-project/web"
        ]
    );

    for who in ["project_slug", "workspace_slug"] {
        assert_eq!(
            api.get(&format!("/api/code/architecture?{who}=nobody"))
                .await
                .0,
            404
        );
    }
}

#[tokio::test]
async fn the_code_of_a_project_is_seen_from_above() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (status, all) = api.get("/api/projects/test-project/code/map").await;
    assert_eq!((status, &all["files"]), (200, &json!(5)));
    assert_eq!(
        (&all["folder"], &all["is_counted"]),
        (&json!(""), &json!(false))
    );
    let first = &all["parts"][0];
    assert_eq!(
        (&first["path"], &first["kind"], &first["files"]),
        (&json!("src"), &json!("folder"), &json!(3))
    );
    assert_eq!(first.get("commits"), None, "nobody counted them");
    let place = |all: &Value, path: &str| {
        let parts = all["parts"].as_array().unwrap();
        parts.iter().position(|it| it["path"] == path).unwrap()
    };
    let lock = place(&all, "src/lock.rs");
    assert_eq!(all["parts"][lock]["inside"], json!(place(&all, "src")));
    let links = all["links"].as_array().unwrap();
    assert!(links.iter().any(|it| it[1] == json!(lock)), "{links:?}");

    let counted = project_orchestrator::neo4j::models::FileChurnScore {
        path: at("src/lock.rs"),
        commit_count: 6,
        total_churn: 0,
        co_change_count: 0,
        churn_score: 1.0,
    };
    graph.batch_update_churn_scores(&[counted]).await.unwrap();
    let (_, src) = api
        .get("/api/projects/test-project/code/map?folder=src")
        .await;
    assert_eq!(
        (&src["folder"], &src["files"], &src["is_counted"]),
        (&json!("src"), &json!(3), &json!(true))
    );
    let lock = &src["parts"][place(&src, "src/lock.rs")];
    assert_eq!((&lock["commits"], lock.get("inside")), (&json!(6.0), None));

    for nowhere in ["test-project/code/map?folder=src/none", "nobody/code/map"] {
        let (status, _) = api.get(&format!("/api/projects/{nowhere}")).await;
        assert_eq!(status, 404, "{nowhere}");
    }
}

#[tokio::test]
async fn what_a_change_may_touch() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (lock, start, run) = (at("src/lock.rs"), at("src/start.rs"), at("src/run.rs"));
    // One that tests it; the directory of the project says `tmp`, and no name of it is that of a test.
    let test = at("src/lock_test.rs");
    let node = FileNode {
        path: test.clone(),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    graph.upsert_file(&node).await.unwrap();
    let its = graph.link_file_to_project(&test, project.id);
    its.await.unwrap();
    let imports = graph.create_import_relationship(&test, &lock, "crate::lock");
    imports.await.unwrap();
    let decision = test_decision("One lock at a time", "It is simpler");
    let task = test_task();
    let plan = test_plan();
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    graph.create_decision(task.id, &decision).await.unwrap();
    let affects = graph.add_decision_affects(decision.id, "File", &start, None);
    affects.await.unwrap();

    let impact = |more: &str| {
        let uri = format!("/api/code/impact?{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, found) = impact("target=src/lock.rs&project_slug=test-project").await;
    let says = [
        "target",
        "directly_affected",
        "transitively_affected",
        "test_files_affected",
        "caller_count",
        "risk_level",
        "suggestion",
    ];
    let near = json!([test, start]);
    let advice = format!("Run tests in: {test}. Consider reviewing: {test}, {start}");
    let expected = [
        json!(lock),
        near.clone(),
        json!([test, run, start]),
        json!([test]),
        json!(2),
        json!("low"),
        json!(advice),
    ];
    let sorted = |list: &Value| {
        let mut list = list.as_array().unwrap().clone();
        list.sort_by_key(Value::to_string);
        json!(list)
    };
    let mut told = of(&found, says);
    let mut expected = expected;
    for list in 1..=3 {
        (told[list], expected[list]) = (sorted(&told[list]), sorted(&expected[list]));
    }
    assert_eq!((status, told), (200, expected));
    let ranked = found["ranked_affected"]["items"].as_array().unwrap().iter();
    let ranked: Vec<_> = ranked.map(|one| one["score"].as_f64().unwrap()).collect();
    assert_eq!(ranked, [1.0, 1.0, 0.33]);
    assert_eq!(
        each(&found["affecting_decisions"], "id"),
        [&json!(decision.id)]
    );
    for absent in [
        "profile_name",
        "risk_formula",
        "betweenness_score",
        "affected_communities",
    ] {
        assert_eq!(found.get(absent), None, "{absent}");
    }
    assert!(found["confidence"]["score"].is_f64(), "{found}");

    // Nothing leans on it: the graph knows it, and says so.
    let (status, alone) = impact("target=notes/old.rs&project_slug=test-project").await;
    let nothing = "Nothing in the graph depends on it";
    assert_eq!((status, &alone["suggestion"]), (200, &json!(nothing)));
    assert_eq!(
        (&alone["directly_affected"], &alone["risk_level"]),
        (&json!([]), &json!("low"))
    );

    // A function, by its name: the files of those that call it, near and far.
    let (status, function) = impact("target=until_free&target_type=function").await;
    let expected = [
        json!("until_free"),
        json!([start]),
        json!([start, run]),
        json!([]),
        json!(1),
        json!("low"),
        json!(format!("Consider reviewing: {start}")),
    ];
    assert_eq!((status, of(&function, says)), (200, expected));
    let nowhere = error(StatusCode::NOT_FOUND, "No function 'nowhere' in the code");
    assert_eq!(impact("target=nowhere&target_type=function").await, nowhere);
    let why = "Unknown target_type 'dance': file or function";
    let refused = impact("target=until_free&target_type=dance").await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));

    // Once the graph is analysed, the risk says where it comes from, and a profile weighs it.
    let analysed = |path: &String, community_label: &str| FileAnalyticsUpdate {
        path: path.clone(),
        pagerank: 0.5,
        betweenness: 0.4,
        community_id: 3,
        community_label: community_label.into(),
        clustering_coefficient: 0.0,
        component_id: 0,
    };
    let analysis = [
        analysed(&lock, "locks"),
        analysed(&start, "starts"),
        analysed(&run, "runs"),
    ];
    graph.batch_update_file_analytics(&analysis).await.unwrap();
    let (_, risky) = impact("target=src/lock.rs").await;
    let formula =
        "betweenness=0.40 (high bridge), 2/5 communities affected, 2 callers → score=0.64";
    assert_eq!(
        (&risky["risk_level"], &risky["risk_formula"]),
        (&json!("medium"), &json!(formula))
    );
    assert_eq!(risky["affected_communities"], json!(["runs", "starts"]));
    let (_, secure) = impact("target=src/lock.rs&profile=security").await;
    assert_eq!(secure["profile_name"], "security");
    assert_ne!(secure["risk_formula"], risky["risk_formula"]);
    let unknown = error(StatusCode::NOT_FOUND, "Analysis profile 'none' not found");
    assert_eq!(impact("target=src/lock.rs&profile=none").await, unknown);
    assert_eq!(
        impact("target=src/lock.rs&project_slug=nobody").await.0,
        404
    );
    assert_eq!(impact("project_slug=test-project").await.0, 400);
}

/// The rule that turns what is written into one file of the graph, the same for every route that takes a path.
#[tokio::test]
async fn a_path_names_one_file() {
    let graph = Arc::new(MockGraphStore::new());
    let mut projects = Vec::new();
    for (name, root) in [("outer", "/r"), ("inner", "/r/b"), ("wanted", "/w")] {
        let mut project = test_project_named(name);
        project.root_path = root.into();
        graph.create_project(&project).await.unwrap();
        projects.push(project.id);
    }
    let write = |path: String, project_id: Option<Uuid>| {
        let file = FileNode {
            path,
            language: "rust".into(),
            hash: "h".into(),
            last_parsed: chrono::Utc::now(),
            project_id,
        };
        let graph = &graph;
        async move { graph.upsert_file(&file).await.unwrap() }
    };
    let [outer, inner, wanted] = projects[..] else {
        unreachable!()
    };
    write("/r/b/src/lib.rs".into(), Some(inner)).await;
    let api = Api::new(graph.clone()).await;
    let ask = |target: &str, project: Option<&str>| {
        let within = project.map(|slug| format!("&project_slug={slug}"));
        let uri = format!(
            "/api/code/impact?target={target}{}",
            within.unwrap_or_default()
        );
        let api = &api;
        async move {
            let (status, said) = api.get(&uri).await;
            let said = if status == 200 {
                &said["target"]
            } else {
                &said["error"]
            };
            (status, said.as_str().unwrap().to_string())
        }
    };
    let only = (200, "/r/b/src/lib.rs".to_string());
    // By its whole path, from the directory of its project, or by the end of its path.
    for (target, project) in [
        ("/r/b/src/lib.rs", None),
        ("/r/b/src/lib.rs", Some("inner")),
        ("src/lib.rs", Some("inner")),
        ("src/lib.rs", None),
        ("./src/lib.rs", None),
        ("lib.rs", None),
    ] {
        assert_eq!(ask(target, project).await, only, "{target} {project:?}");
    }
    // A name is taken whole.
    let (status, why) = ask("rc/lib.rs", None).await;
    assert!(
        status == 404 && why.starts_with("file not found in graph: 'rc/lib.rs'"),
        "{why}"
    );
    // It is in the directory of the outer project, and is not one of its files: to analyse it for that project would
    // say that nothing depends on it.
    for target in ["b/src/lib.rs", "/r/b/src/lib.rs"] {
        let (status, why) = ask(target, Some("outer")).await;
        assert!(
            status == 404 && why.contains("not of this project"),
            "{target}: {why}"
        );
        let by_signals = format!("/api/code/impact/multi?target={target}&project_slug=outer");
        assert_eq!(api.get(&by_signals).await.0, 404);
    }
    let shared = "/r/b/src/lib.rs".to_string();
    graph
        .file_contains
        .write()
        .await
        .entry(outer)
        .or_default()
        .push(shared);
    assert_eq!(
        ask("b/src/lib.rs", Some("outer")).await,
        only,
        "both contain it"
    );

    // Of several, none is chosen: they are listed, six at most.
    for k in 0..5 {
        write(format!("/a{k}/src/lib.rs"), None).await;
    }
    let (status, why) = ask("src/lib.rs", None).await;
    assert!(
        status == 400
            && why.contains("ambiguous")
            && why.contains("/a4/src/lib.rs, /r/b/src/lib.rs)"),
        "{why}"
    );
    write("/a5/src/lib.rs".into(), None).await;
    let (status, why) = ask("src/lib.rs", None).await;
    assert!(
        status == 400 && why.contains("/a5/src/lib.rs (and others)"),
        "{why}"
    );
    // Those of the project alone, even when others come first.
    write("/z/one/src/lib.rs".into(), Some(wanted)).await;
    let its = (200, "/z/one/src/lib.rs".to_string());
    assert_eq!(ask("src/lib.rs", Some("wanted")).await, its);
    write("/z/two/src/lib.rs".into(), Some(wanted)).await;
    let (status, why) = ask("src/lib.rs", Some("wanted")).await;
    let both = "(/z/one/src/lib.rs, /z/two/src/lib.rs)";
    assert!(status == 400 && why.contains(both), "{why}");
}

#[tokio::test]
async fn what_a_change_may_touch_by_several_signals() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let impact = |more: &str| {
        let uri = format!("/api/code/impact/multi?project_slug=test-project&{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, found) = impact("target=src/lock.rs").await;
    assert_eq!((status, &found["target"]), (200, &json!(at("src/lock.rs"))));
    let ranked = &found["ranked"]["items"];
    assert_eq!(
        each(ranked, "path"),
        [&json!(at("src/start.rs")), &json!(at("src/run.rs"))]
    );
    assert_eq!(
        each(ranked, "structural_score"),
        [&json!(1.0), &json!(0.33)]
    );
    assert_eq!(ranked[0]["signals"], json!(["structural"]));
    // Without a profile, it is the one of that name, weights included.
    assert_eq!(found["profile_used"], "default");
    let (_, asked) = impact("target=src/lock.rs&profile=default").await;
    assert_eq!(
        (&asked["weights"], &asked["ranked"]),
        (&found["weights"], &found["ranked"])
    );

    // One of the project, by its name.
    let mine: AnalysisProfile = serde_json::from_value(json!({
        "id": Uuid::new_v4().to_string(), "project_id": project.id.to_string(), "name": "mine",
        "description": null, "edge_weights": {}, "is_builtin": false,
        "fusion_weights": {"structural": 1.0, "co_change": 0.0, "knowledge": 0.0, "pagerank": 0.0, "bridge": 0.0},
    }))
    .unwrap();
    graph.create_analysis_profile(&mine).await.unwrap();
    let (_, weighed) = impact("target=src/lock.rs&profile=mine").await;
    assert_eq!(
        (&weighed["profile_used"], &weighed["weights"]["structural"]),
        (&json!("mine"), &json!(1.0))
    );
    assert_eq!(weighed["ranked"]["items"][1]["combined_score"], json!(0.33));

    let unknown = error(StatusCode::NOT_FOUND, "Analysis profile 'none' not found");
    assert_eq!(impact("target=src/lock.rs&profile=none").await, unknown);
    assert_eq!(impact("target=none.rs").await.0, 404);
    assert_eq!(
        api.get("/api/code/impact/multi?target=src/lock.rs").await.0,
        400
    );
}

#[tokio::test]
async fn what_links_two_parts_of_the_code() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (run, lock) = (at("src/run.rs"), at("src/lock.rs"));
    // What is known of both ends is known together.
    let mut notes =
        [(); 2].map(|()| test_note(project.id, NoteType::Tip, "it goes with the other"));
    for (note, file) in notes.iter_mut().zip([&run, &lock]) {
        note.project_id = Some(project.id);
        graph.create_note(note).await.unwrap();
        let linked = graph.link_note_to_entity(note.id, &EntityType::File, file, None, None);
        linked.await.unwrap();
    }
    let bridge = |more: &str| {
        let uri = format!("/api/code/bridge?project_slug=test-project&{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, found) = bridge("source=src/run.rs&target=src/lock.rs").await;
    assert_eq!(
        (status, &found["source"], &found["target"]),
        (200, &json!(run), &json!(lock))
    );
    let mut paths = [&run, &lock];
    paths.sort();
    assert_eq!(json!(each(&found["nodes"], "path")), json!(paths));
    assert_eq!(
        (&found["density"], &found["bottleneck_nodes"]),
        (&json!(0.5), &json!([]))
    );
    let whole = format!(
        "source={}&target={}",
        run.replace('/', "%2F"),
        lock.replace('/', "%2F")
    );
    assert_eq!(bridge(&whole).await, (200, found));
    let linked = async {
        while graph.get_synapses(notes[0].id).await.unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let linked = tokio::time::timeout(Duration::from_secs(5), linked);
    linked
        .await
        .expect("the two notes are linked behind the answer");
    assert_eq!(api.get("/api/code/bridge?source=a&target=b").await.0, 400);
    let nobody = "/api/code/bridge?source=a&target=b&project_slug=nobody";
    assert_eq!(api.get(nobody).await.0, 404);
}

#[tokio::test]
async fn a_change_is_planned() {
    let (_dir, _, graph, mut api) = a_project_to_explore().await;
    api.since();
    let ask = "/api/code/plan-implementation";
    let wish = |more: Value| {
        let mut wish = json!({"project_slug": "test-project", "description": "Hold two at a time",
            "entry_points": ["src/lock.rs"]});
        for (field, value) in more.as_object().into_iter().flatten() {
            wish[field] = value.clone();
        }
        Some(wish)
    };
    let (status, plan) = api.ask("POST", ask, wish(json!({}))).await;
    assert_eq!((status, &plan["plan_id"]), (200, &Value::Null), "{plan}");
    assert!(
        plan["phases"]
            .as_array()
            .is_some_and(|phases| !phases.is_empty()),
        "{plan}"
    );
    assert_eq!(api.since(), [] as [Value; 0], "nothing is written");
    // Written when it is asked for, and told as any other.
    let written = wish(json!({"scope": "file", "auto_create_plan": true}));
    let (status, plan) = api.ask("POST", ask, written).await;
    assert_eq!(status, 200, "{plan}");
    let id = plan["plan_id"].as_str().unwrap().parse().unwrap();
    assert!(graph.get_plan(id).await.unwrap().is_some());
    has_said(&api.since(), "plan", "created", &plan["plan_id"], |_| true);

    let nobody = json!({"project_slug": "nobody"});
    let refused = api.ask("POST", ask, wish(nobody)).await;
    assert_eq!(
        refused,
        error(StatusCode::NOT_FOUND, "Project 'nobody' not found")
    );
    let dance = json!({"scope": "dance"});
    assert_eq!(api.ask("POST", ask, wish(dance)).await.0, 422);
}

/// What the analysis measured of these files: how central each is, how much goes through it, and its community.
async fn measured(graph: &MockGraphStore, files: &[(&String, [f64; 2], (u32, &str))]) {
    let files = files
        .iter()
        .map(|(path, ranks, (id, label))| FileAnalyticsUpdate {
            path: path.to_string(),
            pagerank: ranks[0],
            betweenness: ranks[1],
            community_id: *id,
            community_label: label.to_string(),
            clustering_coefficient: 0.0,
            component_id: 0,
        });
    let files: Vec<_> = files.collect();
    graph.batch_update_file_analytics(&files).await.unwrap();
}

#[tokio::test]
async fn the_communities_of_a_project() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let [run, start, lock] = ["src/run.rs", "src/start.rs", "src/lock.rs"].map(at);
    let shapes = at("web/shapes.ts");
    let ask = |more: &str| {
        let uri = format!("/api/code/communities?project_slug=test-project{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let not_yet = json!({
        "message": "No structural analytics available. Run sync_project first.",
        "communities": [], "total_files": 0, "community_count": 0,
    });
    assert_eq!(ask("").await, (200, not_yet));

    let (src, web) = ((1, "src"), (2, "web"));
    let files = [
        (&run, [0.1, 0.0], src),
        (&start, [0.2, 0.0], src),
        (&lock, [0.4, 0.0], src),
        (&shapes, [0.3, 0.0], web),
    ];
    measured(&graph, &files).await;
    // Of two files or more, when it is not said; the most central files of each first.
    let src = json!({"id": 1, "label": "src", "size": 3, "key_files": [lock, start, run],
        "unique_fingerprints": 0});
    let web = json!({"id": 2, "label": "web", "size": 1, "key_files": [shapes],
        "unique_fingerprints": 0});
    let large = json!({"communities": [src], "total_files": 3, "community_count": 1});
    assert_eq!(ask("").await, (200, large));
    let all = json!({"communities": [src, web], "total_files": 4, "community_count": 2});
    assert_eq!(ask("&min_size=1").await, (200, all));

    // Found again, and named: the whole project is in one or another.
    let enrich = "/api/code/communities/enrich";
    let its = |slug: &str| Some(json!({"project_slug": slug}));
    let (status, found) = api.ask("POST", enrich, its("test-project")).await;
    let communities = found["communities"].as_array().unwrap();
    assert_eq!((status, &found["total"]), (200, &json!(communities.len())));
    let members = communities
        .iter()
        .flat_map(|c| c["members"].as_array().unwrap());
    assert_eq!(members.count(), 5);
    for says in ["id", "label", "size", "cohesion", "enriched_by"] {
        assert!(communities[0].get(says).is_some(), "{says}: {found}");
    }
    assert_eq!(ask("&min_size=1").await.1["total_files"], 5);

    let nobody = error(StatusCode::NOT_FOUND, "Project 'nobody' not found");
    assert_eq!(api.ask("POST", enrich, its("nobody")).await, nobody);
    let of_nobody = "/api/code/communities?project_slug=nobody";
    assert_eq!(api.get(of_nobody).await, nobody);
}

#[tokio::test]
async fn the_health_of_the_code() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let ask = "/api/code/health?project_slug=test-project";
    let (status, health) = api.get(ask).await;
    assert_eq!(status, 200, "{health}");
    // Ten calls are too many, when it is not said.
    assert_eq!(
        (&health["god_functions"], &health["god_function_threshold"]),
        (&json!([]), &json!(10))
    );
    let alone = [&health["orphan_files"], &health["orphan_file_count"]];
    assert_eq!(alone, [&json!([at("notes/old.rs")]), &json!(1)]);
    let circles = [
        &health["circular_dependencies"],
        &health["circular_dependency_count"],
    ];
    assert_eq!(circles, [&json!([]), &json!(0)]);
    let neurons = json!({"active_synapses": 0, "avg_energy": 0.0, "weak_synapses_ratio": 0.0,
        "dead_notes_count": 0});
    assert_eq!(health["neural_metrics"], neurons);
    let breaches = json!({"errors": 0, "warnings": 0, "total": 0});
    assert_eq!(health["topology_violations"], breaches);
    let balance = &health["homeostasis"];
    assert!(balance["pain_score"].is_f64(), "{balance}");
    assert_eq!(
        each(&balance["ratios"], "name"),
        ["note_density", "scar_load"]
    );
    // Nothing was measured yet: what is computed from it is not there, and is not zero.
    for unmeasured in [
        "coupling_metrics",
        "risk_assessment",
        "pagerank_distribution",
        "risk_score_distribution",
        "risk_score_p95_threshold",
        "community_risk_anova",
    ] {
        assert_eq!(health[unmeasured], Value::Null, "{unmeasured}");
    }

    let (_, strict) = api.get(&format!("{ask}&god_function_threshold=1")).await;
    let called = |name: &str, file: &str, to: usize| json!({"name": name, "file": at(file), "in_degree": 1, "out_degree": to});
    let gods = [
        called("start", "src/start.rs", 1),
        called("until_free", "src/lock.rs", 0),
    ];
    assert_eq!(strict["god_functions"], json!(gods));
    assert_eq!(strict["god_function_count"], 2);

    // The first of the files that nothing is linked to are told, and how many there are.
    for n in 0..30 {
        let file = FileNode {
            path: at(&format!("notes/{n:02}.rs")),
            language: "rust".into(),
            hash: "h".into(),
            last_parsed: chrono::Utc::now(),
            project_id: Some(project.id),
        };
        graph.upsert_file(&file).await.unwrap();
        let its = graph.link_file_to_project(&file.path, project.id);
        its.await.unwrap();
    }
    let (_, health) = api.get(ask).await;
    let told = health["orphan_files"].as_array().unwrap().len();
    assert_eq!((told, &health["orphan_file_count"]), (20, &json!(31)));

    // A section that cannot be read is `null`, which no list is, and the others are there.
    let unread = "get_top_knowledge_gaps";
    graph.fail_reads.lock().unwrap().insert(unread);
    let (status, health) = api.get(ask).await;
    assert_eq!((status, &health["knowledge_gaps"]), (200, &Value::Null));
    assert_eq!(
        (&health["hotspots"], &health["orphan_file_count"]),
        (&json!([]), &json!(31))
    );

    let nobody = error(StatusCode::NOT_FOUND, "Project 'nobody' not found");
    assert_eq!(
        api.get("/api/code/health?project_slug=nobody").await,
        nobody
    );
}

#[tokio::test]
async fn how_much_a_part_of_the_code_counts() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (run, start, lock) = (at("src/run.rs"), at("src/start.rs"), at("src/lock.rs"));
    let ask = |more: &str| {
        let uri = format!("/api/code/node-importance?project_slug=test-project&{more}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    // From the directory of the project; the screens write the kind of a node with a capital.
    let of_start = "node_path=src/start.rs&node_type=File";
    let not_yet = json!({
        "node": start, "node_type": "file",
        "message": "No structural analytics available for this node. Run sync_project first, then wait for \
                    analytics computation.",
        // `run` imports it, and it imports `lock`.
        "metrics": {"in_degree": 1, "out_degree": 1},
    });
    assert_eq!(ask(of_start).await, (200, not_yet));

    let src = (1, "src");
    let files = [
        (&run, [0.1, 0.0], src),
        (&start, [0.2, 0.3], src),
        (&lock, [0.4, 0.1], src),
    ];
    measured(&graph, &files).await;
    let expected = json!({
        "node": start, "node_type": "file", "risk_level": "low",
        "summary": format!("{start} has low centrality — changes are relatively safe"),
        "metrics": {"pagerank": 0.2, "betweenness": 0.3, "clustering_coefficient": 0.0, "community_id": 1,
            "in_degree": 1, "out_degree": 1},
        "fabric_metrics": {"fabric_pagerank": null, "fabric_betweenness": null, "fabric_community_id": null,
            "fabric_community_label": null},
        "percentiles": {"pagerank_p80": 0.4, "pagerank_p95": 0.4, "betweenness_p80": 0.3, "betweenness_p95": 0.3},
    });
    assert_eq!(ask(of_start).await, (200, expected));
    let whole = format!("node_path={lock}");
    assert_eq!(ask(&whole).await.1["node"], json!(lock));

    // A function is one among the functions, not among the files.
    let functions = [("run", 0.01), ("start", 0.02), ("until_free", 0.03)];
    let functions = functions.map(|(name, pagerank)| FunctionAnalyticsUpdate {
        id: name.into(),
        pagerank,
        betweenness: 0.0,
        community_id: 4,
        clustering_coefficient: 0.0,
        component_id: 0,
    });
    graph
        .batch_update_function_analytics(&functions)
        .await
        .unwrap();
    let (status, called) = ask("node_path=until_free&node_type=function").await;
    assert_eq!((status, &called["node"]), (200, &json!("until_free")));
    assert_eq!(
        [
            &called["metrics"]["in_degree"],
            &called["metrics"]["out_degree"]
        ],
        [&json!(1), &json!(0)]
    );
    assert_eq!(called["percentiles"]["pagerank_p95"], 0.03);

    for nowhere in ["node_path=src/none.rs", "node_path=none&node_type=function"] {
        assert_eq!(ask(nowhere).await.0, 404, "{nowhere}");
    }
    let why = "Unknown node_type 'dance': file or function";
    let refused = ask("node_path=until_free&node_type=dance").await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    assert_eq!(ask("node_type=file").await.0, 400);
}

#[tokio::test]
async fn what_the_scores_of_the_files_say() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (run, start, lock) = (at("src/run.rs"), at("src/start.rs"), at("src/lock.rs"));
    // Two commits change `start`, one of them `lock` too; a note is on `lock`, and a decision on `run`.
    for (hash, files) in [("a1", vec![&start]), ("b2", vec![&start, &lock])] {
        let changed = files.into_iter().map(|path| FileChangedInfo {
            path: path.clone(),
            additions: None,
            deletions: None,
        });
        let changed: Vec<_> = changed.collect();
        graph.create_commit_touches(hash, &changed).await.unwrap();
    }
    let note = test_note(project.id, NoteType::Gotcha, "One at a time");
    graph.create_note(&note).await.unwrap();
    let on_lock = graph.link_note_to_entity(note.id, &EntityType::File, &lock, None, None);
    on_lock.await.unwrap();
    let decision = test_decision("One lock at a time", "It is simpler");
    let (plan, task) = (test_plan(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    graph.create_decision(task.id, &decision).await.unwrap();
    let affects = graph.add_decision_affects(decision.id, "File", &run, None);
    affects.await.unwrap();

    let ask = |what: &str| {
        let uri = format!("/api/code/{what}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    // The most changed first.
    let (status, hot) = ask("hotspots?project_slug=test-project&limit=2").await;
    assert_eq!(
        (status, &hot["total_files"], &hot["limit"]),
        (200, &json!(5), &json!(2))
    );
    let changed = |path: &String, commits: i64, score: f64| {
        json!({"path": path, "commit_count": commits, "total_churn": 0, "co_change_count": 0,
            "churn_score": score})
    };
    let expected = json!([changed(&start, 2, 1.0), changed(&lock, 1, 0.5)]);
    assert_eq!(hot["hotspots"], expected);
    assert_eq!(
        ask("hotspots?project_slug=test-project").await.1["limit"],
        20
    );

    // The least known first.
    let (status, gaps) = ask("knowledge-gaps?project_slug=test-project").await;
    assert_eq!(
        (status, &gaps["total_files"], &gaps["limit"]),
        (200, &json!(5), &json!(20))
    );
    let known = gaps["knowledge_gaps"].as_array().unwrap();
    let last = json!({"path": run, "note_count": 0, "decision_count": 1, "knowledge_density": 1.0});
    assert_eq!(known.last(), Some(&last));
    assert_eq!(
        known[3],
        json!({"path": lock, "note_count": 1, "decision_count": 0, "knowledge_density": 0.5})
    );
    let (_, first) = ask("knowledge-gaps?project_slug=test-project&limit=1").await;
    assert_eq!(first["knowledge_gaps"], json!([known[0]]));

    // The riskiest first, from what was measured.
    let src = (1, "src");
    let files = [
        (&run, [0.1, 0.0], src),
        (&start, [0.2, 0.1], src),
        (&lock, [0.4, 0.3], src),
    ];
    measured(&graph, &files).await;
    let (status, risks) = ask("risk-assessment?project_slug=test-project&limit=1").await;
    assert_eq!(
        (status, &risks["total_files"], &risks["limit"]),
        (200, &json!(5), &json!(1))
    );
    assert_eq!(each(&risks["risk_files"], "path"), [&json!(lock)]);
    let summary = &risks["summary"];
    let levels = ["critical_count", "high_count", "medium_count", "low_count"];
    let levels = levels.map(|level| summary[level].as_u64().unwrap());
    assert_eq!(levels.iter().sum::<u64>(), 5, "{summary}");
    assert!(summary["avg_risk_score"].as_f64().unwrap() > 0.0);

    let (status, balance) = ask("homeostasis?project_slug=test-project").await;
    assert_eq!((status, &balance["total_notes_count"]), (200, &json!(1)));
    assert!(
        balance["pain_score"].is_f64() && balance["ratios"].is_array(),
        "{balance}"
    );
    let drift =
        "structural-drift?project_slug=test-project&warning_threshold=1&critical_threshold=2.5";
    let still = json!({"drifting_files": [], "centroids": [], "mean_drift": 0.0, "warning_count": 0,
        "critical_count": 0});
    assert_eq!(ask(drift).await, (200, still));

    for what in [
        "hotspots",
        "knowledge-gaps",
        "risk-assessment",
        "homeostasis",
        "structural-drift",
    ] {
        let nobody = error(StatusCode::NOT_FOUND, "Project 'nobody' not found");
        assert_eq!(
            ask(&format!("{what}?project_slug=nobody")).await,
            nobody,
            "{what}"
        );
        assert_eq!(ask(what).await.0, 400, "{what}: no project is named");
    }
}

#[tokio::test]
async fn the_processes_that_go_through_the_code() {
    let (_dir, project, _, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let list = "/api/code/processes?project_slug=test-project";
    assert_eq!(
        api.get(list).await,
        (200, json!({"processes": [], "total": 0}))
    );
    let entries = "/api/code/entry-points?project_slug=test-project";
    let run = format!("{}:run:3", at("src/run.rs"));
    let entry = json!({"id": run, "name": "run", "file_path": at("src/run.rs"), "in_degree": 0, "out_degree": 1});
    let found = json!({"entry_points": [entry], "total": 1});
    assert_eq!(api.get(entries).await, (200, found));
    let none = json!({"entry_points": [], "total": 0});
    assert_eq!(api.get(&format!("{entries}&limit=0")).await, (200, none));

    // From the function that nothing calls to the one that calls nothing. Found again, it is one.
    let detect = "/api/code/processes/detect";
    let its = |slug: &str| Some(json!({"project_slug": slug}));
    let steps = [
        ("run", at("src/run.rs"), 3),
        ("start", at("src/start.rs"), 3),
        ("until_free", at("src/lock.rs"), 13),
    ];
    let ids = steps
        .clone()
        .map(|(name, file, line)| format!("{file}:{name}:{line}"));
    for _ in 0..2 {
        let (status, found) = api.ask("POST", detect, its("test-project")).await;
        assert_eq!((status, &found["total"]), (200, &json!(1)), "{found}");
        let process = &found["processes"][0];
        let says = ["step_count", "entry_point", "terminal", "steps"];
        let expected = [json!(3), json!(ids[0]), json!(ids[2]), json!(ids)];
        assert_eq!(of(process, says), expected);
        assert!(process["communities"].is_array(), "{process}");
    }
    let (_, listed) = api.get(list).await;
    assert_eq!(listed["total"], 1);
    let process = &listed["processes"][0];
    let says = ["step_count", "entry_point", "terminal"];
    assert_eq!(of(process, says), [json!(3), json!(ids[0]), json!(ids[2])]);

    let one = |id: &str| {
        let uri = format!("/api/code/processes/detail?process_id={id}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, whole) = one(process["id"].as_str().unwrap()).await;
    let says = ["id", "label", "process_type", "entry_point", "terminal"];
    assert_eq!((status, of(&whole, says)), (200, of(process, says)));
    let steps = steps.iter().zip(&ids).zip(1..);
    let steps = steps.map(|(((name, file, _), id), order)| {
        json!({"function_id": id, "name": name, "file_path": file, "order": order})
    });
    assert_eq!(whole["steps"], steps.collect::<Value>());
    assert_eq!(
        one("none").await,
        error(StatusCode::NOT_FOUND, "Process 'none' not found")
    );

    let nobody = error(StatusCode::NOT_FOUND, "Project 'nobody' not found");
    assert_eq!(api.ask("POST", detect, its("nobody")).await, nobody);
    for what in ["processes", "entry-points"] {
        let uri = format!("/api/code/{what}?project_slug=nobody");
        assert_eq!(api.get(&uri).await, nobody, "{what}");
    }
}

#[tokio::test]
async fn the_rules_that_the_code_is_held_to() {
    let (_dir, project, _, mut api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    api.since();
    let rules = "/api/code/topology/rules";
    let check = "/api/code/topology/check?project_slug=test-project";
    let rule = |more: Value| {
        let mut rule = json!({"project_slug": "test-project", "rule_type": "must_not_import",
            "source_pattern": "src/run.rs", "description": "It starts by itself"});
        for (field, value) in more.as_object().into_iter().flatten() {
            rule[field] = value.clone();
        }
        Some(rule)
    };

    let (status, forbids) = api.ask("POST", rules, rule(json!({}))).await;
    let id = forbids["id"].clone();
    let expected = json!({"id": id, "project_id": project.id, "rule_type": "must_not_import",
        "source_pattern": "src/run.rs", "severity": "error", "description": "It starts by itself"});
    assert_eq!((status, &forbids), (200, &expected));
    let told = json!({"project_id": project.id, "rule_type": "MustNotImport", "source_pattern": "src/run.rs",
        "target_pattern": null});
    api.told("topology_rule", "created", &id, told, Some(project.id));
    // A kind is read whatever its case, and a warning weighs half.
    let many = json!({"rule_type": "MaxFanOut", "source_pattern": "src/**", "threshold": 0, "severity": "Warning"});
    let (_, many) = api.ask("POST", rules, rule(many)).await;
    assert_eq!(
        (&many["rule_type"], &many["severity"], &many["threshold"]),
        (&json!("max_fan_out"), &json!("warning"), &json!(0))
    );
    let list = format!("{rules}?project_slug=test-project");
    let kept = json!({"rules": [many, forbids], "total": 2});
    assert_eq!(api.get(&list).await, (200, kept));

    let (status, broken) = api.get(check).await;
    let says = [
        "project_id",
        "rules_checked",
        "error_count",
        "warning_count",
    ];
    let expected = [json!(project.id), json!(2), json!(1), json!(2)];
    assert_eq!((status, of(&broken, says)), (200, expected), "{broken}");
    assert!(broken["timing_ms"].is_u64());
    let worst = &broken["violations"][0];
    let says = ["rule_id", "violator_path", "target_path", "violation_score"];
    let expected = [
        id.clone(),
        json!(at("src/run.rs")),
        json!(at("src/start.rs")),
        json!(1.0),
    ];
    assert_eq!(of(worst, says), expected);

    // Before it is written: from the directory of the project, or whole.
    let file = "/api/code/topology/check-file";
    let wish = |file: &str, imports: &[&str]| {
        Some(json!({"project_slug": "test-project", "file_path": file, "new_imports": imports}))
    };
    let (status, refused) = api
        .ask("POST", file, wish("src/run.rs", &["src/lock.rs"]))
        .await;
    let says = ["file_path", "has_violations", "violation_count"];
    let expected = [json!("src/run.rs"), json!(true), json!(1)];
    assert_eq!((status, of(&refused, says)), (200, expected));
    assert_eq!(refused["violations"][0]["rule_id"], id);
    let whole = wish(&at("src/run.rs"), &["src/lock.rs"]);
    assert_eq!(api.ask("POST", file, whole).await.1["violation_count"], 1);
    let fine = json!({"file_path": "src/start.rs", "has_violations": false, "violation_count": 0, "violations": []});
    assert_eq!(
        api.ask("POST", file, wish("src/start.rs", &["src/lock.rs"]))
            .await,
        (200, fine)
    );

    // One that goes is told with its project, once.
    api.since();
    let one = format!("{rules}/{}", id.as_str().unwrap());
    assert_eq!(
        api.ask("DELETE", &one, None).await,
        (200, json!({"deleted": true}))
    );
    api.told(
        "topology_rule",
        "deleted",
        &id,
        Value::Null,
        Some(project.id),
    );
    let gone = format!("Topology rule '{}' not found", id.as_str().unwrap());
    assert_eq!(
        api.ask("DELETE", &one, None).await,
        error(StatusCode::NOT_FOUND, &gone)
    );
    assert_eq!(api.since(), [] as [Value; 0]);
    assert_eq!(api.get(&list).await.1["total"], 1);

    for (wrong, why) in [
        (json!({"rule_type": "dance"}), "Invalid rule_type: dance."),
        (json!({"severity": "loud"}), "Invalid severity."),
    ] {
        let (status, says) = api.ask("POST", rules, rule(wrong)).await;
        assert_eq!(status, 400);
        assert!(says["error"].as_str().unwrap().starts_with(why), "{says}");
    }
    let nobody = error(StatusCode::NOT_FOUND, "Project 'nobody' not found");
    let elsewhere = json!({"project_slug": "nobody"});
    assert_eq!(api.ask("POST", rules, rule(elsewhere)).await, nobody);
    let of_nobody = json!({"project_slug": "nobody", "file_path": "a", "new_imports": []});
    assert_eq!(api.ask("POST", file, Some(of_nobody)).await, nobody);
    for what in ["check", "rules"] {
        let uri = format!("/api/code/topology/{what}?project_slug=nobody");
        assert_eq!(api.get(&uri).await, nobody, "{what}");
    }
}

#[tokio::test]
async fn the_files_that_look_alike() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let ask = |what: &str, more: Value| {
        let uri = format!("/api/code/{what}");
        let mut of = json!({"project_slug": "test-project"});
        for (field, value) in more.as_object().into_iter().flatten() {
            of[field] = value.clone();
        }
        let api = &api;
        async move { api.ask("POST", &uri, Some(of)).await }
    };

    let (status, profile) = ask("structural-profile", json!({"file_path": "src/lock.rs"})).await;
    assert_eq!(
        (status, &profile["file_path"]),
        (200, &json!(at("src/lock.rs")))
    );
    let dimensions = profile["dna"].as_array().unwrap().len();
    assert!(dimensions > 0);
    let has = [&profile["dimensions"], &profile["has_dna"]];
    assert_eq!(has, [&json!(dimensions), &json!(true)]);

    // All the others, the most alike first; itself is none of them.
    let (status, twins) = ask("structural-twins", json!({"file_path": "src/start.rs"})).await;
    let says = ["file_path", "total", "returned", "method"];
    let expected = [
        json!(at("src/start.rs")),
        json!(4),
        json!(4),
        json!("fingerprint_v2"),
    ];
    assert_eq!((status, of(&twins, says)), (200, expected));
    let found = each(&twins["twins"], "similarity");
    let alike: Vec<f64> = found.iter().map(|s| s.as_f64().unwrap()).collect();
    assert!(alike.is_sorted_by(|a, b| a >= b), "{alike:?}");
    assert!(!each(&twins["twins"], "file_path").contains(&&json!(at("src/start.rs"))));
    for signal in [
        "fingerprint_similarity",
        "wl_hash_match",
        "name_similarity",
        "size_similarity",
    ] {
        assert!(twins["twins"][0]["signals"][signal].is_f64(), "{signal}");
    }
    let (_, first) = ask(
        "structural-twins",
        json!({"file_path": at("src/start.rs"), "top_n": 1}),
    )
    .await;
    assert_eq!(first["twins"], json!([twins["twins"][0]]));
    assert_eq!(
        [&first["total"], &first["returned"]],
        [&json!(4), &json!(1)]
    );

    let (status, clusters) = ask("structural-clusters", json!({"n_clusters": 2})).await;
    assert_eq!((status, &clusters["total_files"]), (200, &json!(5)));
    let told = clusters["clusters"].as_array().unwrap();
    assert_eq!(clusters["n_clusters"], json!(told.len()));
    assert!((1..=2).contains(&told.len()), "{clusters}");

    // The three files that are linked have the same surroundings, and so have the two that nothing is linked to.
    let linked = json!([at("src/lock.rs"), at("src/run.rs"), at("src/start.rs")]);
    let alone = json!([at("notes/old.rs"), at("web/shapes.ts")]);
    let same = "/api/code/isomorphic?project_slug=test-project";
    let (status, groups) = api.get(same).await;
    let says = ["project_slug", "min_group_size", "groups_count"];
    let expected = [json!("test-project"), json!(2), json!(2)];
    assert_eq!((status, of(&groups, says)), (200, expected), "{groups}");
    let members = each(&groups["groups"], "members");
    assert_eq!(members, [&linked, &alone]);
    let sizes = each(&groups["groups"], "size");
    assert_eq!(sizes, [&json!(3), &json!(2)]);
    let templates = "/api/code/structural-templates?project_slug=test-project";
    let (_, three) = api.get(templates).await;
    let says = ["project_slug", "min_occurrences", "template_count"];
    let expected = [json!("test-project"), json!(3), json!(1)];
    assert_eq!(of(&three, says), expected);
    let (_, two) = api.get(&format!("{templates}&min_occurrences=2")).await;
    assert_eq!(two["templates"][0], three["templates"][0]);
    let says = ["occurrences", "exemplars", "wl_hash", "description"];
    let root = &project.root_path;
    let words = format!("Files in {root}/ with identical topology (2 files)");
    let hash = groups["groups"][1]["wl_hash"].clone();
    let expected = [json!(2), alone, hash, json!(words)];
    assert_eq!(of(&two["templates"][1], says), expected);

    // In the other projects of a workspace, among the files of the same language.
    let other = test_project_named("other");
    graph.create_project(&other).await.unwrap();
    let mut group = test_workspace();
    group.slug = "group".into();
    graph.create_workspace(&group).await.unwrap();
    for project in [project.id, other.id] {
        let belongs = graph.add_project_to_workspace(group.id, project);
        belongs.await.unwrap();
    }
    let whole = project.id.to_string();
    let its_own = graph.get_project_file_signals(&whole).await.unwrap();
    let lock = its_own
        .iter()
        .find(|f| f.path == at("src/lock.rs"))
        .unwrap();
    let there = |path: &str| FileSignalRecord {
        path: path.into(),
        ..lock.clone()
    };
    let files = vec![
        there("/there/lock.rs"),
        there("/there/key.rs"),
        there("/there/lock.py"),
    ];
    graph.file_signals.write().await.insert(other.id, files);
    let elsewhere = "/api/code/structural-twins/cross-project";
    let of_lock = |workspace: &str| {
        Some(
            json!({"workspace_slug": workspace, "source_project_slug": "test-project",
            "file_path": "src/lock.rs"}),
        )
    };
    let (status, twins) = api.ask("POST", elsewhere, of_lock("group")).await;
    let says = ["file_path", "source_project", "total", "returned"];
    let expected = [
        json!(at("src/lock.rs")),
        json!("test-project"),
        json!(2),
        json!(2),
    ];
    assert_eq!((status, of(&twins, says)), (200, expected), "{twins}");
    let says = ["file_path", "project_slug", "project_name"];
    let same = [json!("/there/lock.rs"), json!("other"), json!(other.name)];
    assert_eq!(of(&twins["twins"][0], says), same);
    let missing = error(StatusCode::NOT_FOUND, "Workspace 'nowhere' not found");
    assert_eq!(
        api.ask("POST", elsewhere, of_lock("nowhere")).await,
        missing
    );

    // One that the graph does not have is not one that looks like no other.
    for what in ["structural-profile", "structural-twins"] {
        assert_eq!(
            ask(what, json!({"file_path": "src/none.rs"})).await.0,
            404,
            "{what}"
        );
        let nobody = json!({"file_path": "src/lock.rs", "project_slug": "nobody"});
        assert_eq!(ask(what, nobody).await.0, 404, "{what}");
    }
    // One that was not analysed yet says so.
    let file = FileNode {
        path: at("src/new.rs"),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    graph.upsert_file(&file).await.unwrap();
    let its = graph.link_file_to_project(&file.path, project.id);
    its.await.unwrap();
    let (status, profile) = ask("structural-profile", json!({"file_path": "src/new.rs"})).await;
    assert_eq!((status, &profile["has_dna"]), (200, &json!(false)));
    let (status, twins) = ask("structural-twins", json!({"file_path": "src/new.rs"})).await;
    assert_eq!(
        (status, &twins["twins"], &twins["total"]),
        (200, &json!([]), &json!(0))
    );
    assert!(twins["hint"].is_string());
}

#[tokio::test]
async fn the_card_of_a_file() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let ask = |what: &str, path: &str| {
        let uri = format!("/api/code/{what}?project_slug=test-project&path={path}");
        let api = &api;
        async move { api.get(&uri).await }
    };
    let (status, card) = ask("context-card", "src/start.rs").await;
    let says = ["path", "cc_imports_in", "cc_imports_out", "cc_version"];
    let expected = [json!(at("src/start.rs")), json!(1), json!(1), json!(1)];
    assert_eq!((status, of(&card, says)), (200, expected), "{card}");
    let (status, print) = ask("fingerprint", &at("src/start.rs")).await;
    let says = [
        "path",
        "project_slug",
        "fingerprint_dims",
        "wl_hash",
        "structural_dna",
    ];
    let expected = [
        json!(at("src/start.rs")),
        json!("test-project"),
        json!(17),
        card["cc_wl_hash"].clone(),
        card["cc_structural_dna"].clone(),
    ];
    assert_eq!((status, of(&print, says)), (200, expected));
    let named = print["fingerprint_labeled"].as_array().unwrap();
    let values: Value = named.iter().map(|one| one["value"].clone()).collect();
    assert_eq!((named.len(), &values), (17, &print["fingerprint"]));
    assert_eq!(named[0]["label"], "imports_in_pct");

    let file = FileNode {
        path: at("src/new.rs"),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    graph.upsert_file(&file).await.unwrap();
    let its = graph.link_file_to_project(&file.path, project.id);
    its.await.unwrap();
    let (status, none) = ask("context-card", "src/new.rs").await;
    let says = [&none["path"], &none["error"]];
    assert_eq!(
        (status, says),
        (200, [&json!(file.path), &json!("no_context_card")])
    );
    let (status, none) = ask("fingerprint", "src/new.rs").await;
    assert_eq!(
        (status, &none["fingerprint"], &none["wl_hash"]),
        (200, &Value::Null, &Value::Null)
    );
    for what in ["context-card", "fingerprint"] {
        assert_eq!(ask(what, "src/none.rs").await.0, 404, "{what}");
        let nobody = format!("/api/code/{what}?project_slug=nobody&path=a");
        assert_eq!(api.get(&nobody).await.0, 404, "{what}");
    }

    let refresh = "/api/code/context-cards/refresh";
    let its = |slug: &str| Some(json!({"project_slug": slug}));
    let (status, asked) = api.ask("POST", refresh, its("test-project")).await;
    let says = [&asked["status"], &asked["project_slug"]];
    assert_eq!(
        (status, says),
        (200, [&json!("triggered"), &json!("test-project")])
    );
    assert_eq!(api.ask("POST", refresh, its("nobody")).await.0, 404);
}

#[tokio::test]
async fn the_links_that_a_project_lacks() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (run, lock) = (at("src/run.rs"), at("src/lock.rs"));
    let ask = |what: &str, more: Value| {
        let uri = format!("/api/code/{what}");
        let mut of = json!({"project_slug": "test-project"});
        for (field, value) in more.as_object().into_iter().flatten() {
            of[field] = value.clone();
        }
        let api = &api;
        async move { api.ask("POST", &uri, Some(of)).await }
    };
    let signal = |link: &Value, name: &str| {
        let signals = link["signals"].as_array().unwrap().iter();
        let mut its = signals.filter(|signal| signal[0] == name);
        its.next().unwrap()[1].as_f64().unwrap()
    };

    // `run` and `lock` are two steps away, through `start`.
    let (status, lacks) = ask("predict-links", json!({})).await;
    let says = ["total", "top_n", "min_plausibility"];
    assert_eq!(
        (status, of(&lacks, says)),
        (200, [json!(1), json!(20), json!(0.0)])
    );
    let link = &lacks["predictions"][0];
    let ends: std::collections::HashSet<_> = [&link["source"], &link["target"]].into();
    assert_eq!(ends, [&json!(run), &json!(lock)].into());
    assert_eq!(link["suggested_relation"], "IMPORTS");
    assert_eq!(signal(link, "co_change"), 0.0);
    assert_eq!(lacks["confidence"]["basis"], "signal_convergence");

    // That they change together counts the most.
    for hash in ["a1", "b2", "c3"] {
        let changed = [&run, &lock].map(|path| FileChangedInfo::from(path.clone()));
        graph.create_commit_touches(hash, &changed).await.unwrap();
    }
    let (_, now) = ask("predict-links", json!({})).await;
    let link_now = &now["predictions"][0];
    assert_eq!(signal(link_now, "co_change"), 0.3);
    let more = |link: &Value| link["plausibility"].as_f64().unwrap();
    assert!(more(link_now) > more(link), "{link_now}");
    let (_, none) = ask("predict-links", json!({"min_plausibility": 1.0})).await;
    assert_eq!(
        (&none["predictions"], &none["confidence"]["score"]),
        (&json!([]), &json!(0.0))
    );

    let between = |source: &str, target: &str| json!({"source": source, "target": target});
    let (status, one) = ask("link-plausibility", between("src/run.rs", &lock)).await;
    assert_eq!(
        (status, [&one["source"], &one["target"]]),
        (200, [&json!(run), &json!(lock)])
    );
    assert_eq!(signal(&one, "co_change"), 0.3);
    assert_eq!(
        ask("link-plausibility", between("src/run.rs", "src/none.rs"))
            .await
            .0,
        404
    );
    let nobody = json!({"project_slug": "nobody", "source": "a", "target": "b"});
    assert_eq!(ask("link-plausibility", nobody.clone()).await.0, 404);
    assert_eq!(ask("predict-links", nobody).await.0, 404);
}

#[tokio::test]
async fn what_a_loss_would_do() {
    let (_dir, project, _, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (run, start, lock) = (at("src/run.rs"), at("src/start.rs"), at("src/lock.rs"));
    let ask = |what: &str, more: Value| {
        let uri = format!("/api/code/{what}");
        let mut of = json!({"project_slug": "test-project"});
        for (field, value) in more.as_object().into_iter().flatten() {
            of[field] = value.clone();
        }
        let api = &api;
        async move { api.ask("POST", &uri, Some(of)).await }
    };
    // The links that alone hold two parts together, as the imports go.
    let held = json!({"bridges": [[run, start], [start, lock]], "total": 2});
    assert_eq!(ask("find-bridges", json!({})).await, (200, held));

    // Two files are alone already; without `start`, the two that it links are too.
    let says = [
        "target",
        "mode",
        "orphaned_nodes",
        "components_before",
        "components_after",
    ];
    let (status, left) = ask("stress-test-node", json!({"target_id": "src/start.rs"})).await;
    let expected = [
        json!(start),
        json!("node_removal"),
        json!(2),
        json!(3),
        json!(4),
    ];
    assert_eq!((status, of(&left, says)), (200, expected), "{left}");

    let link = |from: &str, to: &str| json!({"from_id": from, "to_id": to});
    let (status, left) = ask("stress-test-edge", link("src/run.rs", &start)).await;
    let says = [
        "mode",
        "resilience_score",
        "components_before",
        "components_after",
    ];
    let expected = [json!("edge_removal"), json!(0.0), json!(3), json!(4)];
    assert_eq!((status, of(&left, says)), (200, expected), "{left}");
    // To lose what is not there is not to lose nothing.
    let absent = format!("Edge '{run}' -> '{lock}' not found in graph");
    let refused = ask("stress-test-edge", link("src/run.rs", "src/lock.rs")).await;
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &absent));

    // `run` alone leads to `start`, which alone leads to `lock`.
    let says = ["mode", "blast_radius", "cascade_depth", "components_after"];
    let (status, left) = ask("stress-test-cascade", json!({"target_id": run})).await;
    let expected = [json!("cascade"), json!(3), json!(2), json!(2)];
    assert_eq!((status, of(&left, says)), (200, expected), "{left}");
    let (_, left) = ask(
        "stress-test-cascade",
        json!({"target_id": run, "max_iterations": 1}),
    )
    .await;
    let expected = [json!("cascade"), json!(2), json!(1), json!(3)];
    assert_eq!(of(&left, says), expected, "{left}");

    for (what, of) in [
        ("stress-test-node", json!({"target_id": "src/none.rs"})),
        ("stress-test-cascade", json!({"target_id": "src/none.rs"})),
        ("stress-test-edge", link("src/run.rs", "src/none.rs")),
        ("find-bridges", json!({"project_slug": "nobody"})),
    ] {
        assert_eq!(ask(what, of).await.0, 404, "{what}");
    }
}

/// A plan of this project, and a task of it that names two files: one of the project, and one to create.
async fn a_task_to_do(api: &Api, project: Uuid) -> (Value, Value) {
    let asks = json!({"title": "Locks", "description": "Fewer locks", "project_id": project});
    let (status, plan) = api.ask("POST", "/api/plans", Some(asks)).await;
    assert_eq!(status, 200, "{plan}");
    let plan = plan["id"].clone();
    let asks = json!({"title": "Take one lock", "description": "Until it is free", "priority": 3,
        "acceptance_criteria": ["Nobody waits"], "affected_files": ["src/lock.rs", "src/gate.rs"]});
    let to = format!("/api/plans/{}/tasks", plan.as_str().unwrap());
    let (status, task) = api.ask("POST", &to, Some(asks)).await;
    assert_eq!(status, 200, "{task}");
    (plan, task["id"].clone())
}

#[tokio::test]
async fn what_an_agent_is_told_of_a_task() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let (plan, task) = a_task_to_do(&api, project.id).await;
    let of_plan = format!("/api/plans/{}", plan.as_str().unwrap());
    let of_task = format!("/api/tasks/{}", task.as_str().unwrap());
    let its = format!("{of_plan}/tasks/{}", task.as_str().unwrap());
    let written = [
        (
            format!("{of_plan}/constraints"),
            json!({"constraint_type": "style", "description": "No new crate"}),
        ),
        (
            format!("{of_task}/steps"),
            json!({"description": "Find who waits", "verification": "A list"}),
        ),
        (
            format!("{of_task}/decisions"),
            json!({"description": "Keep one lock", "rationale": "Two were out of step"}),
        ),
    ];
    for (to, says) in written {
        let (status, said) = api.ask("POST", &to, Some(says)).await;
        assert_eq!(status, 200, "{to}: {said}");
    }
    let note = test_note(project.id, NoteType::Gotcha, "The lock is not fair");
    graph.create_note(&note).await.unwrap();
    let lock = at("src/lock.rs");
    let to_lock = graph.link_note_to_entity(note.id, &EntityType::File, &lock, None, None);
    to_lock.await.unwrap();

    let (status, known) = api.get(&format!("{its}/context")).await;
    assert_eq!(status, 200, "{known}");
    assert_eq!(known["task"]["title"], "Take one lock");
    let told = ["steps", "constraints", "decisions"].map(|what| each(&known[what], "description"));
    let expected =
        ["Find who waits", "No new crate", "Keep one lock"].map(|told| vec![json!(told)]);
    assert_eq!(
        told,
        expected.each_ref().map(|e| e.iter().collect::<Vec<_>>())
    );
    // Its files, where the graph has them; one that is not there yet is told as the task names it.
    let files = &known["target_files"];
    assert_eq!(each(files, "path"), [&json!(lock), &json!("src/gate.rs")]);
    assert_eq!(each(files, "language"), ["rust", ""]);
    let symbols = json!(["take", "until_free", "Lock", "Taken", "Level"]);
    let around = json!([at("src/run.rs"), at("src/start.rs")]);
    let says = ["symbols", "dependent_files", "dependencies"];
    assert_eq!(of(&files[0], says), [symbols, around, json!([])]);
    assert_eq!(files[0]["notes"][0]["content"], "The lock is not fair");

    // In words: from the directory of the project, that an agent may work in a copy of.
    let (status, prompt) = api.get(&format!("{its}/prompt")).await;
    let prompt = prompt["prompt"].as_str().unwrap();
    assert_eq!(status, 200);
    for told in [
        "# Task\n\nTake one lock\n\nUntil it is free",
        "- [ ] Nobody waits",
        "[ ] 1. Find who waits",
        "- [Style] No new crate",
        "- **Keep one lock**: Two were out of step",
        "src/lock.rs\n- Language: rust",
        "- Impacted files: src/run.rs, src/start.rs",
        "- [gotcha] The lock is not fair",
        "src/gate.rs\n- Not in the graph",
        "## When Done\n",
    ] {
        assert!(prompt.contains(told), "{told:?} is not told: {prompt}");
    }
    assert!(!prompt.contains(&project.root_path), "{prompt}");

    // Section by section, with those of who asks.
    let more = json!({"custom_sections": ["Work in French", ""]});
    let build = format!("{its}/build_prompt");
    let (status, built) = api.ask("POST", &build, Some(more)).await;
    let sections = each(&built["sections"], "type");
    let expected = [
        "TaskDescription",
        "Steps",
        "Constraints",
        "DecisionsMade",
        "FileContext",
        "Custom",
    ];
    let last = built["sections"].as_array().unwrap().last().unwrap();
    assert_eq!(status, 200);
    let without_code = |kind: &&Value| **kind != "SimilarCode";
    let sections: Vec<_> = sections.into_iter().filter(without_code).collect();
    assert_eq!(sections, expected);
    assert_eq!(last["content"], "Work in French");
    let rendered = built["rendered"].as_str().unwrap();
    assert!(rendered.contains("Nobody waits") && !rendered.contains("When Done"));

    // A task is told in its plan, and not in another.
    let nobody = Uuid::new_v4();
    let elsewhere = format!("/api/plans/{nobody}/tasks/{}", task.as_str().unwrap());
    let none = format!("{of_plan}/tasks/{nobody}");
    for (whose, at) in [(&elsewhere, "of another plan"), (&none, "of nobody")] {
        for what in ["context", "prompt"] {
            assert_eq!(
                api.get(&format!("{whose}/{what}")).await.0,
                404,
                "{what} {at}"
            );
        }
        for what in ["build_prompt", "enrich"] {
            let to = format!("{whose}/{what}");
            let refused = api.ask("POST", &to, Some(json!({}))).await;
            assert_eq!(refused.0, 404, "{what} {at}");
        }
    }
}

#[tokio::test]
async fn the_tasks_of_a_plan_are_prepared() {
    let (_dir, project, graph, api) = a_project_to_explore().await;
    let (plan, task) = a_task_to_do(&api, project.id).await;
    let of_plan = format!("/api/plans/{}", plan.as_str().unwrap());
    let kept = async || {
        let id = task.as_str().unwrap().parse().unwrap();
        graph.get_task(id).await.unwrap().unwrap().prompt_cache
    };
    assert_eq!(kept().await, None);
    let prepare = format!("{of_plan}/tasks/{}/enrich", task.as_str().unwrap());
    let (status, prepared) = api.ask("POST", &prepare, None).await;
    let prompt = kept().await.unwrap();
    assert_eq!((status, &prepared["task_id"]), (200, &task));
    assert_eq!(prepared["prompt_len"], json!(prompt.len()));
    assert!(prompt.contains("src/lock.rs\n- Language: rust"), "{prompt}");
    let persona = prepared["persona"].as_str().unwrap();
    assert!(serde_json::from_str::<Value>(persona).unwrap()["complexity"].is_string());

    // Those that are done are not prepared.
    let asks = json!({"title": "Done", "description": "Long ago"});
    let to = format!("{of_plan}/tasks");
    let (_, done) = api.ask("POST", &to, Some(asks)).await;
    let to = format!("/api/tasks/{}", done["id"].as_str().unwrap());
    let over = Some(json!({"status": "completed"}));
    assert!(api.ask("PATCH", &to, over).await.0 < 300);
    let all = format!("{of_plan}/enrich");
    let (status, prepared) = api.ask("POST", &all, None).await;
    let says = [
        "plan_id",
        "total_tasks",
        "already_done",
        "enriched",
        "failed",
    ];
    let expected = [plan, json!(2), json!(1), json!(1), json!(0)];
    assert_eq!((status, of(&prepared, says)), (200, expected), "{prepared}");
    let nobody = Uuid::new_v4();
    let missing = error(StatusCode::NOT_FOUND, &format!("Plan {nobody} not found"));
    let to = format!("/api/plans/{nobody}/enrich");
    assert_eq!(api.ask("POST", &to, None).await, missing);
}

// ============================================================================
// The cockpit
// ============================================================================

/// Two workspaces with a project in each.
async fn two_lanes(graph: &MockGraphStore) -> [(WorkspaceNode, ProjectNode); 2] {
    let mut lanes = Vec::new();
    for name in ["near", "far"] {
        let mut workspace = test_workspace();
        (workspace.name, workspace.slug) = (name.to_string(), name.to_string());
        let project = test_project_named(&format!("project-{name}"));
        graph.create_workspace(&workspace).await.unwrap();
        graph.create_project(&project).await.unwrap();
        graph
            .add_project_to_workspace(workspace.id, project.id)
            .await
            .unwrap();
        lanes.push((workspace, project));
    }
    lanes.try_into().ok().unwrap()
}

#[tokio::test]
async fn what_runs_is_told_at_once() {
    let graph = Arc::new(MockGraphStore::new());
    let [(_, near), (_, far)] = two_lanes(&graph).await;
    let mut runs = Vec::new();
    for project in [&near, &far] {
        let plan = test_plan();
        graph.create_plan(&plan).await.unwrap();
        let mut run = RunnerState::new(Uuid::new_v4(), plan.id, 3, TriggerSource::Manual);
        run.project_id = Some(project.id);
        run.completed_tasks = vec![Uuid::new_v4()];
        // That of the far one began first: the last comes first.
        let ago = chrono::Duration::minutes(runs.len() as i64 * 10);
        run.started_at = chrono::Utc::now() - ago;
        graph.create_plan_run(&run).await.unwrap();
        runs.push((plan, run));
    }
    let mut api = Api::running(graph.clone()).await;
    let now = "/api/activity/snapshot";
    let (status, all) = api.get(now).await;
    let says = ["plan_runs", "protocol_runs", "chat_sessions", "total"];
    let counts = of(&all["counts"], says);
    assert_eq!(
        (status, counts),
        (200, [2, 0, 0, 2].map(|n| json!(n))),
        "{all}"
    );
    assert_eq!(all["last_event_seq"], 0);
    let (plan, run) = &runs[0];
    let told = &all["plan_runs"][0];
    let says = [
        "run_id",
        "plan_id",
        "plan_title",
        "status",
        "total_tasks",
        "completed_tasks",
    ];
    let expected = [
        json!(run.run_id),
        json!(plan.id),
        json!(plan.title),
        json!("running"),
        json!(3),
        json!(1),
    ];
    assert_eq!(of(told, says), expected, "{all}");

    // Of a project, or of a workspace; the first wins, and at most so many: of what was asked, not of all.
    let found = async |query: &str| {
        let (status, found) = api.get(&format!("{now}?{query}")).await;
        assert_eq!(status, 200, "{found}");
        let runs = each(&found["plan_runs"], "run_id");
        runs.into_iter().cloned().collect::<Vec<_>>()
    };
    let [first, second] = [0, 1].map(|n| vec![json!(runs[n].1.run_id)]);
    assert_eq!(found("limit=1").await, first);
    let of_far = format!("project_id={}", far.id);
    for query in [
        of_far.clone(),
        format!("{of_far}&limit=1"),
        format!("{of_far}&workspace_slug=near"),
        "workspace_slug=far&limit=1".to_string(),
    ] {
        assert_eq!(found(&query).await, second, "{query}");
    }
    assert_eq!(found("workspace_slug=near").await, first);
    assert_eq!(found("workspace_slug=").await.len(), 2);

    // Nowhere is no place where nothing runs.
    let nobody = Uuid::new_v4();
    let missing = error(
        StatusCode::NOT_FOUND,
        &format!("Project {nobody} not found"),
    );
    let lost = api.get(&format!("{now}?project_id={nobody}")).await;
    assert_eq!(lost, missing);
    let lost = api.get(&format!("{now}?workspace_slug=nowhere")).await;
    assert_eq!(lost.0, 404);

    // Where the feed is when this is read: what comes after is asked from there.
    let to = format!("/api/projects/{}", near.slug);
    let renamed = Some(json!({"description": "Read again"}));
    assert!(api.ask("PATCH", &to, renamed).await.0 < 300);
    assert_eq!(api.since().len(), 1);
    assert_eq!(api.get(now).await.1["last_event_seq"], 1);
}

#[tokio::test]
async fn what_asks_for_somebody_and_who_works() {
    let graph = Arc::new(MockGraphStore::new());
    let [(_, near), (_, far)] = two_lanes(&graph).await;
    let api = Api::running(graph.clone()).await;
    for project in [&near, &far] {
        let (kind, says) = ("git_drift".to_string(), format!("{} drifts", project.slug));
        let alert = AlertNode::new(kind, AlertSeverity::Warning, says, Some(project.id));
        graph.create_alert(&alert).await.unwrap();
    }
    let asks = async |query: &str| {
        let (status, asked) = api.get(&format!("/api/attention{query}")).await;
        let titles = each(&asked["thinking"], "title");
        let mut titles: Vec<_> = titles.iter().map(|t| t.as_str().unwrap()).collect();
        titles.sort_unstable();
        let lanes = each(&asked["lanes"], "slug");
        assert_eq!((status, asked.get("source_errors")), (200, None), "{asked}");
        (titles.join(", "), json!(lanes))
    };
    let all = "project-far drifts, project-near drifts".to_string();
    let every = json!(["far", "near"]);
    assert_eq!(asks("").await, (all.clone(), every.clone()));
    assert_eq!(asks("?workspace_slug=").await, (all, every));
    let one = ("project-near drifts".to_string(), json!(["near"]));
    assert_eq!(asks("?workspace_slug=near").await, one);
    assert_eq!(asks("?workspace_slug=nowhere").await.0, "");

    // Nobody works, and who works is told by what the server holds: a conversation that is written is not alive.
    let written = test_chat_session(Some(&near.slug));
    graph.create_chat_session(&written).await.unwrap();
    let (status, working) = api.get("/api/agents/live").await;
    let says = ["agents", "total", "waiting_input", "streaming", "idle"];
    let nobody = [json!([]), json!(0), json!(0), json!(0), json!(0)];
    assert_eq!((status, of(&working, says)), (200, nobody));
}

#[tokio::test]
async fn an_alert_waits_until_somebody_sees_it() {
    let graph = Arc::new(MockGraphStore::new());
    let [(_, near), (_, far)] = two_lanes(&graph).await;
    let mut api = Api::new(graph.clone()).await;
    let raise = async |what: &str, severity, project: Option<Uuid>| {
        let alert = AlertNode::new(what.to_string(), severity, format!("{what}!"), project);
        json!(graph.create_alert(&alert).await.unwrap().id)
    };
    let quiet = raise("quiet", AlertSeverity::Info, Some(near.id)).await;
    let pressing = raise("pressing", AlertSeverity::Critical, Some(near.id)).await;
    let theirs = raise("theirs", AlertSeverity::Warning, Some(far.id)).await;
    let of_all = raise("of all", AlertSeverity::Info, None).await;
    let listed = async |api: &Api, query: &str| {
        let (status, page) = api.get(&format!("/api/alerts?{query}")).await;
        assert_eq!(status, 200, "{page}");
        let ids = each(&page["items"], "id").into_iter().cloned();
        let page = of(&page, ["total", "limit", "offset", "has_more"]);
        (ids.collect::<Vec<_>>(), page)
    };
    // The most pressing first, then the last met.
    let every = [&pressing, &theirs, &of_all, &quiet].map(Clone::clone);
    let page = [json!(4), json!(50), json!(0), json!(false)];
    assert_eq!(listed(&api, "").await, (every.to_vec(), page));
    let page = [json!(4), json!(2), json!(1), json!(true)];
    let some = (every[1..3].to_vec(), page);
    assert_eq!(listed(&api, "limit=2&offset=1").await, some);
    assert_eq!(listed(&api, "limit=5000").await.1[1], 200);
    let near_ones = vec![pressing.clone(), quiet.clone()];
    let of_near = format!("project_id={}", near.id);
    for query in [
        of_near.clone(),
        format!("{of_near}&workspace_slug=far"),
        "workspace_slug=near".to_string(),
    ] {
        assert_eq!(listed(&api, &query).await.0, near_ones, "{query}");
    }
    assert!(listed(&api, "workspace_slug=nowhere").await.0.is_empty());

    // Somebody sees it: it is told, it presses no more, and the next one to say so is not the one who did.
    let see = |id: &Value| format!("/api/alerts/{}/acknowledge", id.as_str().unwrap());
    let by = |who: &str| Some(json!({"acknowledged_by": who}));
    let seen = |id: &Value, who: &str| {
        let seen = json!({"id": id, "acknowledged": true, "acknowledged_by": who});
        (200, seen)
    };
    let first = api.ask("POST", &see(&pressing), by("ada")).await;
    assert_eq!(first, seen(&pressing, "ada"));
    let told = json!({"acknowledged": true, "acknowledged_by": "ada"});
    api.told("alert", "updated", &pressing, told, Some(near.id));
    let again = api.ask("POST", &see(&pressing), by("bob")).await;
    assert_eq!(again, seen(&pressing, "ada"));
    assert!(api.since().is_empty());
    assert_eq!(
        listed(&api, &of_near).await.0,
        [quiet.clone(), pressing.clone()]
    );
    let unsigned = api.ask("POST", &see(&of_all), Some(json!({}))).await;
    assert_eq!(unsigned, seen(&of_all, "api"));
    let told = json!({"acknowledged": true, "acknowledged_by": "api"});
    api.told("alert", "updated", &of_all, told, None);
    let nobody = Uuid::new_v4();
    let missing = error(StatusCode::NOT_FOUND, &format!("Alert not found: {nobody}"));
    let lost = api.ask("POST", &see(&json!(nobody)), by("ada")).await;
    assert_eq!(lost, missing);
}

// ============================================================================
// What comes back once the work is done
// ============================================================================

#[tokio::test]
async fn an_agent_says_that_its_task_is_over() {
    let (dir, project, graph, mut api) = a_project_to_explore().await;
    let (_, task) = a_task_to_do(&api, project.id).await;
    let of_task = format!("/api/tasks/{}", task.as_str().unwrap());
    let whole = |file: &str| format!("{}/{file}", project.root_path);
    // One that it changed, one that it made, and one that is nowhere.
    let changed = "pub struct Lock;\npub struct Fair;\n";
    std::fs::write(dir.path().join("src/lock.rs"), changed).unwrap();
    std::fs::write(dir.path().join("src/fair.rs"), "pub fn turns() {}\n").unwrap();
    api.since();
    let says = json!({"task_id": task, "success": true, "summary": "Nobody waits",
        "files_modified": ["src/lock.rs", "./src/fair.rs", whole("src/start.rs"), "src/gone.rs"]});
    let heard = api.ask("POST", "/api/wake", Some(says)).await;
    let known = json!({"acknowledged": true, "unknown_files": ["src/gone.rs"]});
    assert_eq!(heard, (200, known));
    let turned =
        json!({"old_status": "pending", "new_status": "completed", "summary": "Nobody waits"});
    api.told("task", "status_changed", &task, turned, None);

    let (_, now) = api.get(&of_task).await;
    assert_eq!(now["task"]["status"], "completed");
    let mut linked: Vec<_> = now["modifies_files"].as_array().unwrap().to_vec();
    linked.sort_by_key(Value::to_string);
    let files = ["src/fair.rs", "src/lock.rs", "src/start.rs"].map(whole);
    assert_eq!(linked, files.clone().map(Value::from));
    // They are read for their project: they stay its own, and are found by what they say now.
    for file in &files {
        let known = graph.get_file(file).await.unwrap().unwrap();
        assert_eq!(known.project_id, Some(project.id), "{file}");
    }
    let find = format!("/api/projects/{}/code/search?q=turns", project.slug);
    let (_, found) = api.get(&find).await;
    assert_eq!(each(&found, "path"), [&json!(whole("src/fair.rs"))]);

    // It did not go well, and it says nothing of its files.
    let failed = json!({"task_id": task, "success": false, "summary": "Somebody waits"});
    let heard = api.ask("POST", "/hooks/wake", Some(failed)).await;
    assert_eq!(heard, (200, json!({"acknowledged": true})));
    let turned =
        json!({"old_status": "completed", "new_status": "failed", "summary": "Somebody waits"});
    api.told("task", "status_changed", &task, turned, None);
    let (_, now) = api.get(&of_task).await;
    assert_eq!(now["task"]["status"], "failed");

    let nobody = Uuid::new_v4();
    let of_nobody = json!({"task_id": nobody, "success": true, "summary": ""});
    let missing = error(StatusCode::NOT_FOUND, &format!("Task not found: {nobody}"));
    let heard = api.ask("POST", "/api/wake", Some(of_nobody)).await;
    assert_eq!(heard, missing);
}

/// What was thought of the results is of the whole process: the test asks for what it said itself.
#[tokio::test]
async fn somebody_thinks_something_of_a_result() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let conversation = test_chat_session(Some(&project.slug));
    graph.create_chat_session(&conversation).await.unwrap();
    let note = test_note(project.id, NoteType::Tip, "One lock is enough");
    graph.create_note(&note).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let (plan, task) = a_task_to_do(&api, project.id).await;
    let judge = async |api: &Api, what: &str, id: &Value, score: f64| {
        let said = json!({"target_type": what, "target_id": id, "score": score, "comment": "Seen",
            "project_id": project.id});
        api.ask("POST", "/api/feedback", Some(said)).await
    };
    let (status, first) = judge(&api, "task", &task, 1.0).await;
    let says = [
        "target_type",
        "target_id",
        "score",
        "comment",
        "submitted_by",
    ];
    let expected = [
        json!("task"),
        task.clone(),
        json!(1.0),
        json!("Seen"),
        json!("api"),
    ];
    assert_eq!((status, of(&first, says)), (201, expected));
    let (_, second) = judge(&api, "task", &task, -0.5).await;
    let of_task = format!("target_type=task&target_id={}", task.as_str().unwrap());
    let (_, said) = api.get(&format!("/api/feedback?{of_task}")).await;
    assert_eq!(said, json!([second, first]), "the last first");
    let (_, said) = api
        .get(&format!("/api/feedback?{of_task}&limit=1&offset=1"))
        .await;
    assert_eq!(said, json!([first]));

    // An agent signs what it thinks of a note, which moves with it; what a delivery is worth is not for it to say.
    let person = std::mem::replace(&mut api.who, agent_bearer(conversation.id));
    let (status, said) = judge(&api, "note", &json!(note.id), -1.0).await;
    assert_eq!(status, 201, "{said}");
    let who = said["submitted_by"].as_str().unwrap();
    assert!(who.starts_with("agent:"), "{said}");
    for (what, id) in [("task", &task), ("plan", &plan)] {
        let why = format!("What a {what} is worth is for a person to say, not for an agent");
        let refused = judge(&api, what, id, 1.0).await;
        assert_eq!(refused, error(StatusCode::FORBIDDEN, &why));
    }
    let done = Some(json!({"status": "completed"}));
    let to = format!("/api/tasks/{}", task.as_str().unwrap());
    assert!(api.ask("PATCH", &to, done.clone()).await.0 < 300);
    // Nor for a model that goes through the tools with the token of somebody.
    let token = person.strip_prefix("Bearer ").map(str::to_string);
    let tools = RouterClient::new(api.app.clone(), token);
    let said = json!({"target_type": "task", "target_id": task, "score": 1.0});
    let refused = tools.post("/api/feedback", &said).await.unwrap_err();
    assert!(
        refused.to_string().contains("for a person to say"),
        "{refused}"
    );
    tools.patch(&to, done.as_ref().unwrap()).await.unwrap();
    let count = async |api: &Api, query: &str| {
        let (status, counted) = api.get(&format!("/api/feedback/stats?{query}")).await;
        assert_eq!(status, 200, "{counted}");
        counted
    };
    assert_eq!(count(&api, &of_task).await["total_feedback_count"], 2);
    api.who = person;
    assert!(api.ask("PATCH", &to, done).await.0 < 300);
    let counted = count(&api, &of_task).await;
    assert_eq!(counted["total_feedback_count"], 3, "a person ended it");
    let says = ["count", "avg_score", "min_score", "max_score"];
    let expected = [json!(3), json!(0.5), json!(-0.5), json!(1.0)];
    assert_eq!(of(&counted["stats"][0], says), expected);
    let counted = count(&api, &format!("project_id={}", project.id)).await;
    // Two explicit votes, the note and the human completion of the task.
    assert_eq!(counted["total_feedback_count"], 4);
    let ids = each(&counted["stats"], "target_id");
    assert_eq!(ids, [&task, &json!(note.id)], "the last judged first");
    assert_eq!(of(&counted["stats"][0], says), expected);
    let nobody = json!(Uuid::new_v4());
    let of_nobody = count(&api, &format!("target_id={}", nobody.as_str().unwrap())).await;
    let nothing = json!({"stats": [], "total_feedback_count": 0, "avg_score": 0.0});
    assert_eq!(of_nobody, nothing);

    let why = "Score must be in [-1.0, +1.0], got 1.5";
    let refused = judge(&api, "task", &task, 1.5).await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    for what in ["note", "decision", "plan", "task"] {
        let why = format!("No {what} is {}", nobody.as_str().unwrap());
        let refused = judge(&api, what, &nobody, 1.0).await;
        assert_eq!(refused, error(StatusCode::NOT_FOUND, &why));
    }
    assert_eq!(api.get("/api/feedback?target_type=opinion").await.0, 400);
}

#[tokio::test]
async fn what_happened_elsewhere_is_heard_here() {
    let graph = Arc::new(MockGraphStore::new());
    let mut api = Api::new(graph.clone()).await;
    let id = json!(Uuid::new_v4());
    let elsewhere = json!({"entity_type": "note", "action": "created", "entity_id": id,
        "payload": {"by": "another process"}, "timestamp": "2026-12-25T00:00:00Z"});
    let heard = api.ask("POST", "/internal/events", Some(elsewhere)).await;
    assert_eq!(heard, (200, Value::Null));
    let says = json!({"by": "another process"});
    api.told("note", "created", &id, says, None);

    let not_started = json!({"running": false, "error": "reactor not initialized"});
    assert_eq!(api.get("/api/reactor/status").await, (200, not_started));
    let of = Uuid::new_v4();
    let (status, looked) = api
        .get(&format!("/api/retrieval-ledger?session_id={of}"))
        .await;
    assert_eq!((status, &looked["snapshot"]["calls"]), (200, &json!(0)));
    let unknown = ["calls_per_nonempty", "mean_latency_ms", "cost_per_correct"];
    let nothing = unknown.map(|_| Value::Null);
    assert_eq!(self::of(&looked["derived"], unknown), nothing);
}

// ============================================================================
// What is learnt
// ============================================================================

/// Two things that were read, and what is concluded from them.
#[tokio::test]
async fn what_can_be_relied_on() {
    use project_orchestrator::epistemic::{
        EpistemicStatus, Ingestion, Observation, Source, SourceKind, TemporalFrame,
    };
    let graph = Arc::new(MockGraphStore::new());
    let now = chrono::Utc::now();
    let source = Source {
        id: Uuid::new_v4(),
        kind: SourceKind::Page,
        url: Some("https://example.org/a".into()),
        sha256: "ab".repeat(32),
        retrieved_at: now,
        motivated_by: None,
    };
    graph.create_epistemic_source(&source).await.unwrap();
    let ingestion = Ingestion::new(&source, "test", now);
    graph.create_ingestion(&ingestion).await.unwrap();
    let mut read = Vec::new();
    for text in ["the limit is 10", "the limit is 20"] {
        let when = TemporalFrame {
            event_time: None,
            published_at: None,
            ingested_at: now,
            requested_at: None,
        };
        let it = Observation::new(&ingestion, text, EpistemicStatus::Relu, when).unwrap();
        graph.create_observation(&it).await.unwrap();
        read.push(json!(it.id));
    }
    let [a, b] = [0, 1].map(|n| read[n].clone());
    let conversation = test_chat_session(None);
    graph.create_chat_session(&conversation).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let of_claim =
        |id: &Value, what: &str| format!("/api/epistemic/{}/{what}", id.as_str().unwrap());
    let stands = async |api: &Api, id: &Value| {
        let (status, it) = api.get(&of_claim(id, "standing")).await;
        assert_eq!((status, &it["id"]), (200, id), "{it}");
        it["standing"].clone()
    };

    // A person concludes, then the agent of a conversation: which one is kept with what it says.
    let to = "/api/epistemic/deductions";
    let says = json!({"statement": "the limit changed", "rule": "compare", "premises": [a, b]});
    let (status, first) = api.ask("POST", to, Some(says.clone())).await;
    let expected = json!({"id": first["id"], "status": "suppose", "premises": [a, b],
        "standing": "valid"});
    assert_eq!((status, &first), (200, &expected));
    let person = std::mem::replace(&mut api.who, agent_bearer(conversation.id));
    let (_, second) = api.ask("POST", to, Some(says)).await;
    api.who = person;
    let by = graph.deduction_producers.read().await.clone();
    let id = |of: &Value| of["id"].as_str().unwrap().parse::<Uuid>().unwrap();
    assert_eq!(by.get(&id(&first)), None);
    assert_eq!(by.get(&id(&second)), Some(&conversation.id));

    // What rests on it is to be checked again, until it comes back.
    let because = |why: &str| Some(json!({"cause": why}));
    let withdrawn = api
        .ask("POST", &of_claim(&a, "retract"), because("a draft"))
        .await;
    assert_eq!(withdrawn.0, 200);
    let mut on_it = withdrawn.1["to_revalidate"].as_array().unwrap().to_vec();
    on_it.sort_by_key(Value::to_string);
    let mut both = vec![first["id"].clone(), second["id"].clone()];
    both.sort_by_key(Value::to_string);
    assert_eq!((on_it, &withdrawn.1["retracted"]), (both, &json!(true)));
    let now = [stands(&api, &a).await, stands(&api, &first["id"]).await];
    assert_eq!(now, ["retracted", "to_revalidate"]);
    let back = api
        .ask("POST", &of_claim(&a, "restore"), because("confirmed"))
        .await;
    assert_eq!((back.0, &back.1["retracted"]), (200, &json!(false)));
    assert_eq!(stands(&api, &first["id"]).await, "valid");

    // Two claims that cannot both hold, until somebody settles it.
    let pair = |b: &Value, why: &str| Some(json!({"a": a, "b": b, "cause": why}));
    let to = "/api/epistemic/contradictions";
    let (status, open) = api.ask("POST", to, pair(&b, "two values")).await;
    assert_eq!((status, &open["open"]), (200, &json!(true)));
    assert_eq!(stands(&api, &first["id"]).await, "to_revalidate");
    let settle = format!("{to}/resolve");
    let (status, closed) = api.ask("POST", &settle, pair(&b, "a newer one")).await;
    assert_eq!((status, &closed["open"]), (200, &json!(false)));
    assert_eq!(stands(&api, &first["id"]).await, "valid");
    let (status, told) = api.get(&of_claim(&a, "journal")).await;
    assert_eq!((status, &told["id"]), (200, &a));
    let causes = each(&told["journal"], "cause").into_iter().cloned();
    let causes: Vec<Value> = causes.collect();
    let revised = ["a draft", "confirmed", "two values", "a newer one"];
    assert_eq!(causes[causes.len() - 4..], revised.map(Value::from));
    let last = told["journal"].as_array().unwrap().last().unwrap();
    let says = of(last, ["node", "change", "with"]);
    assert_eq!(
        says,
        [a.clone(), json!("contradiction_resolved"), b.clone()]
    );

    // What is of nobody is not found; what cannot be is refused.
    let nobody = json!(Uuid::new_v4());
    let missing = format!("unknown node {}", nobody.as_str().unwrap());
    let missing = error(StatusCode::NOT_FOUND, &missing);
    for what in ["standing", "journal"] {
        assert_eq!(api.get(&of_claim(&nobody, what)).await, missing, "{what}");
    }
    let lost = api
        .ask("POST", &of_claim(&nobody, "retract"), because("x"))
        .await;
    assert_eq!(lost, missing);
    assert_eq!(api.ask("POST", to, pair(&nobody, "x")).await, missing);
    let why = "a cause is required: a change nobody can explain cannot be audited";
    let refused = error(StatusCode::BAD_REQUEST, why);
    let vain = api
        .ask("POST", &of_claim(&a, "retract"), because("  "))
        .await;
    assert_eq!(vain, refused);
    let why = "a contradiction needs two different nodes";
    let refused = error(StatusCode::BAD_REQUEST, why);
    assert_eq!(api.ask("POST", to, pair(&a, "itself")).await, refused);
    for (premises, why) in [
        (
            json!([]),
            "a deduction must rest on at least one premise".to_string(),
        ),
        (
            json!([a, nobody]),
            format!("premises not in the graph: {}", nobody.as_str().unwrap()),
        ),
    ] {
        let says = json!({"statement": "x", "rule": "r", "premises": premises});
        let to = "/api/epistemic/deductions";
        let refused = api.ask("POST", to, Some(says)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, &why));
    }
}

#[tokio::test]
async fn what_was_lived() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project_named("Lived");
    let other = test_project_named("Elsewhere");
    for project in [&project, &other] {
        graph.create_project(project).await.unwrap();
    }
    let mut conversation = test_chat_session(Some(&project.slug));
    conversation.preview = Some("Take one lock".into());
    conversation.message_count = 2;
    graph.create_chat_session(&conversation).await.unwrap();
    let protocol = Protocol::new(Some(project.id), "lives", Uuid::new_v4());
    graph.upsert_protocol(&protocol).await.unwrap();
    let mut run = ProtocolRun::new(protocol.id, protocol.entry_state, "Start");
    run.triggered_by = format!("hierarchy:parent_{}", Uuid::new_v4());
    run.status = project_orchestrator::protocol::RunStatus::Completed;
    run.completed_at = Some(chrono::Utc::now());
    graph.create_protocol_run(&run).await.unwrap();
    let mut api = Api::running(graph.clone()).await;
    let take = async |api: &Api, what: Value| {
        let to = "/api/episodes/collect";
        api.ask("POST", to, Some(what)).await
    };

    // The episode that a conversation would leave now: it is not over, or nobody here knows, and nothing is written.
    let (status, taken) = take(&api, json!({"session_id": conversation.id})).await;
    let episode = &taken["episode"];
    assert_eq!((status, &episode["project_id"]), (200, &json!(project.id)));
    assert_eq!(episode["stimulus"]["request"], "Take one lock");
    let session = of(&episode["session"], ["session_id", "close_reason"]);
    assert_eq!(session, [json!(conversation.id), json!("unknown")]);
    let lived = graph.list_session_episodes(project.id, 10).await.unwrap();
    assert!(lived.is_empty() && api.since().is_empty());

    // That of a run says so to whoever lists them.
    let of_run = json!({"run_id": run.id, "project_id": project.id});
    let (status, taken) = take(&api, of_run.clone()).await;
    assert_eq!((status, taken["episode"].is_object()), (200, true));
    let id = json!(run.id);
    api.told("episode", "created", &id, of_run.clone(), Some(project.id));

    // Nothing is made up: what is nowhere has no episode, and what is of another project is not of this one.
    let nobody = Uuid::new_v4();
    let nothing = (200, json!({"episode": null}));
    assert_eq!(take(&api, json!({"session_id": nobody})).await, nothing);
    let of_nobody = json!({"run_id": nobody, "project_id": project.id});
    assert_eq!(take(&api, of_nobody).await, nothing);
    for (what, id, says) in [
        (
            "session",
            conversation.id,
            json!({"session_id": conversation.id, "project_id": other.id}),
        ),
        (
            "run",
            run.id,
            json!({"run_id": run.id, "project_id": other.id}),
        ),
    ] {
        let (its, asked) = (project.id, other.id);
        let why = format!("{what} {id} belongs to project {its}, not {asked}");
        assert_eq!(take(&api, says).await, error(StatusCode::BAD_REQUEST, &why));
    }
    for (says, why) in [
        (
            json!({"project_id": project.id}),
            "run_id (a protocol run) or session_id (a chat session) is required",
        ),
        (
            json!({"run_id": run.id, "session_id": conversation.id}),
            "give either run_id or session_id, not both",
        ),
        (
            json!({"run_id": run.id}),
            "project_id is required with run_id",
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, why);
        assert_eq!(take(&api, says).await, refused);
    }

    // Those of the runs, unless those of the conversations are asked for.
    use project_orchestrator::episodes::collector::collect_session_episode;
    let left = collect_session_episode(&*graph, conversation.id, "closed").await;
    let left = left.unwrap().unwrap();
    assert!(graph.save_session_episode(&left).await.unwrap());
    let listed = async |api: &Api, query: &str| {
        let of_project = format!("/api/episodes?project_id={}{query}", project.id);
        api.get(&of_project).await
    };
    for (query, sessions) in [
        ("", json!([null])),
        ("&source=run", json!([null])),
        ("&source=session", json!([conversation.id])),
        ("&source=all", json!([conversation.id, null])),
        ("&source=all&limit=1", json!([conversation.id])),
    ] {
        let (status, listed) = listed(&api, query).await;
        let of = each(&listed["episodes"], "session");
        let of: Vec<_> = of.iter().map(|it| it["session_id"].clone()).collect();
        assert_eq!((status, &listed["count"]), (200, &json!(of.len())));
        assert_eq!(json!(of), sessions, "{query}");
    }
    assert_eq!(listed(&api, "&source=dream").await.0, 400);

    // What is given of it names nobody and no place.
    let to = "/api/episodes/anonymize";
    let (status, given) = api.ask("POST", to, Some(of_run)).await;
    let says = &given["portable_episode"]["stimulus"]["request"];
    assert_eq!((status, says), (200, &json!("hierarchy:parent_<uuid:0>")));
    let to = "/api/episodes/export-artifact";
    let asked = Some(json!({"project_id": project.id}));
    let (status, given) = api.ask("POST", to, asked).await;
    assert_eq!(
        (status, &given["source_project"]),
        (200, &json!(project.slug))
    );
    let says = ["edge_count", "episode_count"];
    assert_eq!(of(&given["stats"], says), [json!(0), json!(1)]);
    let lost = api
        .ask("POST", to, Some(json!({"project_id": nobody})))
        .await;
    assert_eq!(lost, error(StatusCode::NOT_FOUND, "Project not found"));
}

#[tokio::test]
async fn what_follows_from_a_question() {
    let graph = Arc::new(MockGraphStore::new());
    let [(_, near), (_, far)] = two_lanes(&graph).await;
    let mut notes = Vec::new();
    for (project, content) in [
        (&near, "plan the lock"),
        (&near, "lock before the plan"),
        (&far, "plan elsewhere"),
    ] {
        let note = test_note(project.id, NoteType::Tip, content);
        graph.create_note(&note).await.unwrap();
        notes.push(note.id);
    }
    let run = ProtocolRun::new(Uuid::new_v4(), Uuid::new_v4(), "Start");
    graph.create_protocol_run(&run).await.unwrap();
    let api = Api::thinking(graph.clone()).await;
    let embed = "/api/admin/backfill-embeddings";
    assert!(api.ask("POST", embed, Some(json!({}))).await.0 < 300);
    over(&api, embed).await;

    let ask = async |about: Value| api.ask("POST", "/api/reason", Some(about)).await;
    let (status, tree) = ask(json!({"request": "plan lock", "project_id": near.id})).await;
    assert_eq!(
        (status, &tree["request"]),
        (200, &json!("plan lock")),
        "{tree}"
    );
    let mut from = each(&tree["roots"], "entity_id");
    from.sort_by_key(|it| it.to_string());
    let mut its = [json!(notes[0]), json!(notes[1])];
    its.sort_by_key(Value::to_string);
    assert_eq!(from, [&its[0], &its[1]], "those of the project: {tree}");
    assert_eq!(tree["project_id"], json!(near.id));
    assert!(tree["suggested_actions"].is_array());

    // The same question has the same answer, but not from who asks for more, or for less.
    let same = json!({"request": "plan lock", "project_id": near.id, "include_actions": false});
    let (_, again) = ask(same).await;
    assert_eq!(
        (&again["id"], &again["suggested_actions"]),
        (&tree["id"], &json!([]))
    );
    let one = json!({"request": "plan lock", "project_id": near.id, "max_nodes": 1});
    let (_, small) = ask(one).await;
    assert_eq!(small["roots"].as_array().unwrap().len(), 1, "{small}");
    assert_ne!(small["id"], tree["id"]);

    // It led somewhere: what was followed grows, and the tree is kept for the episode of the run.
    let learn = async |tree: &Value, said: Value| {
        let to = format!("/api/reason/{}/feedback", tree.as_str().unwrap());
        api.ask("POST", &to, Some(said)).await
    };
    let followed = json!([notes[0], notes[1], notes[0]]);
    let good = json!({"followed_nodes": followed, "outcome": "success", "run_id": run.id});
    let (status, learnt) = learn(&tree["id"], good).await;
    let expected = json!({"applied": true, "neurons_boosted": 3, "synapses_reinforced": 2, "notes_wired": 2,
        "energy_boost": 0.15, "synapse_boost": 0.05, "cache_invalidated": true, "tree_persisted": true});
    assert_eq!((status, &learnt), (200, &expected));
    let its = graph.get_run_reasoning_tree_id(run.id).await.unwrap();
    assert_eq!(json!(its), tree["id"]);
    let (_, after) = ask(json!({"request": "plan lock", "project_id": near.id})).await;
    assert_ne!(
        after["id"], tree["id"],
        "it is made again with what was learnt"
    );

    // It led nowhere: scars, and nothing that nobody knows is said to have moved.
    let bad = json!({"followed_nodes": [notes[0]], "outcome": "failure"});
    let (status, learnt) = learn(&after["id"], bad).await;
    let says = of(&learnt, ["applied", "neurons_boosted", "scars_applied"]);
    assert_eq!((status, says), (200, [json!(true), json!(0), json!(1)]));
    let nobody = json!(Uuid::new_v4());
    let vain = json!({"followed_nodes": [nobody], "outcome": "partial"});
    let (status, learnt) = learn(&nobody, vain).await;
    let says = of(&learnt, ["applied", "energy_boost", "cache_invalidated"]);
    assert_eq!(
        (status, says),
        (200, [json!(false), json!(0.075), json!(false)])
    );

    // One project at a time: that of the tree.
    let (_, tree) = ask(json!({"request": "plan lock", "project_id": near.id})).await;
    let other = json!({"followed_nodes": [notes[2]], "outcome": "success"});
    let why = "followed_nodes belong to a project other than the one of the reasoning tree";
    let refused = error(StatusCode::BAD_REQUEST, why);
    assert_eq!(learn(&tree["id"], other).await, refused);
    let both = json!({"followed_nodes": [notes[0], notes[2]], "outcome": "success"});
    assert_eq!(learn(&nobody, both).await.0, 400);
    let nothing = json!({"followed_nodes": [], "outcome": "success"});
    let refused = error(StatusCode::BAD_REQUEST, "followed_nodes cannot be empty");
    assert_eq!(learn(&tree["id"], nothing).await, refused);
    let refused = error(StatusCode::BAD_REQUEST, "request cannot be empty");
    assert_eq!(ask(json!({"request": " "})).await, refused);
    let blind = Api::new(graph.clone()).await;
    let why = "Reasoning engine unavailable (embedding provider not configured)";
    let asked = Some(json!({"request": "plan"}));
    let refused = error(StatusCode::BAD_REQUEST, why);
    assert_eq!(blind.ask("POST", "/api/reason", asked).await, refused);
}

#[tokio::test]
async fn what_the_conversations_did_and_the_router_that_learns_from_it() {
    use neural_routing_runtime::{Trajectory, TOTAL_DIM};
    let state = mock_app_state_with_graph(Arc::new(MockGraphStore::new()));
    let towards = |axis: usize| {
        let mut towards = vec![0.0f32; TOTAL_DIM];
        towards[axis] = 1.0;
        towards
    };
    let mut kept = Vec::new();
    for (axis, session) in ["first", "second"].into_iter().enumerate() {
        let one = Trajectory {
            id: Uuid::new_v4(),
            session_id: session.into(),
            query_embedding: towards(axis),
            total_reward: axis as f64,
            step_count: 0,
            duration_ms: 5,
            nodes: vec![],
            created_at: chrono::Utc::now(),
            protocol_run_id: None,
        };
        state.trajectory_store.store_trajectory(&one).await.unwrap();
        kept.push(json!(one.id));
    }
    let api = Api::over(state).await;
    let listed = async |query: &str| {
        let (status, found) = api.get(&format!("/api/trajectories{query}")).await;
        let ids = each(&found["trajectories"], "id").into_iter().cloned();
        let ids: Vec<Value> = ids.collect();
        assert_eq!((status, &found["count"]), (200, &json!(ids.len())));
        ids
    };
    assert_eq!(listed("").await, kept);
    assert_eq!(listed("?session_id=second").await, kept[1..]);
    assert_eq!(listed("?min_reward=1&limit=5").await, kept[1..]);
    assert_eq!(listed("?offset=1").await, kept[1..]);
    let (status, stats) = api.get("/api/trajectories/stats").await;
    assert_eq!((status, &stats["stats"]["total_count"]), (200, &json!(2)));
    let one = format!("/api/trajectories/{}", kept[0].as_str().unwrap());
    let (status, found) = api.get(&one).await;
    let says = of(&found["trajectory"], ["id", "session_id"]);
    assert_eq!((status, says), (200, [kept[0].clone(), json!("first")]));
    let nobody = Uuid::new_v4();
    let lost = error(
        StatusCode::NOT_FOUND,
        &format!("Trajectory {nobody} not found"),
    );
    assert_eq!(api.get(&format!("/api/trajectories/{nobody}")).await, lost);
    let near = async |to: Vec<f32>| {
        let to = Some(json!({"embedding": to}));
        api.ask("POST", "/api/trajectories/similar", to).await
    };
    let (status, found) = near(towards(1)).await;
    let first = &found["results"][0];
    assert_eq!((status, &found["count"]), (200, &json!(1)), "{found}");
    assert_eq!(first["trajectory"]["id"], kept[1]);
    assert_eq!(first["similarity"], 1.0);
    let why = format!("Embedding must be {TOTAL_DIM}d, got 2d");
    let refused = error(StatusCode::BAD_REQUEST, &why);
    assert_eq!(near(vec![0.0, 1.0]).await, refused);

    // It starts off here. It collects what the conversations do when it is on, unless it is told not to.
    let now = async || {
        let (status, now) = api.get("/api/neural-routing/status").await;
        assert_eq!((status, &now["cpu_guard_paused"]), (200, &json!(false)));
        assert_eq!(now["metrics"]["total_queries"], 0);
        of(&now, ["enabled", "mode", "collecting"])
    };
    let turn = async |method: &str, what: &str, to: Value| {
        let to = (method == "PUT").then_some(to);
        let at = format!("/api/neural-routing/{what}");
        let (status, said) = api.ask(method, &at, to).await;
        assert_eq!((status, &said["ok"]), (200, &json!(true)), "{said}");
        said["message"].clone()
    };
    let is = |enabled: bool, mode: &str, collecting: bool| {
        [json!(enabled), json!(mode), json!(collecting)]
    };
    assert_eq!(now().await, is(false, "nn", false));
    let on = turn("POST", "enable", json!(null)).await;
    assert_eq!(
        (on, now().await),
        (json!("Neural routing enabled"), is(true, "nn", true))
    );
    let off = turn("POST", "disable", json!(null)).await;
    assert_eq!(
        (off, now().await),
        (json!("Neural routing disabled"), is(false, "nn", false))
    );
    turn("POST", "enable", json!(null)).await;
    assert_eq!(now().await, is(true, "nn", true), "it collects again");
    let mode = turn("PUT", "mode", json!({"mode": "full"})).await;
    assert_eq!(mode, "Neural routing mode set to 'full'");
    turn("PUT", "config", json!({"collection_enabled": false})).await;
    assert_eq!(now().await, is(true, "full", false));
    turn("PUT", "config", json!({"enabled": false})).await;
    turn("PUT", "config", json!({"enabled": true})).await;
    assert_eq!(
        now().await,
        is(true, "full", false),
        "it was told not to collect"
    );
    let settings = json!({"mode": "nn", "inference_timeout_ms": 40, "nn_fallback": false,
        "collection_buffer_size": 7, "nn_top_k": 3, "nn_min_similarity": 0.5, "nn_max_route_age_days": 9});
    turn("PUT", "config", settings).await;
    let (_, config) = api.get("/api/neural-routing/config").await;
    let config = &config["config"];
    let says = [
        &config["mode"],
        &config["inference"]["timeout_ms"],
        &config["inference"]["nn_fallback"],
        &config["collection"]["buffer_size"],
        &config["nn"]["top_k"],
        &config["nn"]["min_similarity"],
        &config["nn"]["max_route_age_days"],
    ];
    let expected = [
        json!("nn"),
        json!(40),
        json!(false),
        json!(7),
        json!(3),
        json!(0.5),
        json!(9),
    ];
    assert_eq!(says, expected.each_ref());

    // What makes no sense changes nothing, not even what comes with it.
    for (settings, why) in [
        (
            json!({"nn_top_k": 5, "mode": "best"}),
            "Invalid mode 'best': expected 'nn' or 'full'",
        ),
        (
            json!({"nn_top_k": 5, "inference_timeout_ms": 0}),
            "inference_timeout_ms must be at least 1",
        ),
        (
            json!({"nn_top_k": 5, "nn_min_similarity": 1.5}),
            "nn_min_similarity must be between 0 and 1",
        ),
    ] {
        let to = "/api/neural-routing/config";
        let refused = api.ask("PUT", to, Some(settings)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    let (_, still) = api.get("/api/neural-routing/config").await;
    assert_eq!(still["config"]["nn"]["top_k"], 3);
}

// ============================================================================
// What may leave a project
// ============================================================================

#[tokio::test]
async fn what_a_project_lets_go() {
    use project_orchestrator::notes::NoteImportance;
    let graph = Arc::new(MockGraphStore::new());
    let [project, other] = ["near", "far"].map(test_project_named);
    for project in [&project, &other] {
        graph.create_project(project).await.unwrap();
    }
    let long = |title: &str| format!("# {title}\n{}", "x".repeat(500));
    let now = chrono::Utc::now();
    // From the oldest to the newest.
    let mut notes = Vec::new();
    for (kind, importance, content, tags) in [
        (NoteType::Pattern, NoteImportance::High, long("Good"), 0),
        (
            NoteType::Guideline,
            NoteImportance::Critical,
            long("Best"),
            5,
        ),
        (NoteType::Gotcha, NoteImportance::Critical, long("Kept"), 5),
        (NoteType::Tip, NoteImportance::Low, "Poor".to_string(), 0),
    ] {
        let mut note = test_note(project.id, kind, &content);
        note.importance = importance;
        note.tags = (0..tags).map(|n| n.to_string()).collect();
        note.created_at = now + chrono::Duration::seconds(notes.len() as i64);
        graph.create_note(&note).await.unwrap();
        notes.push(note);
    }
    let [good, best, kept, poor] = [0, 1, 2, 3].map(|n| notes[n].id);
    let mut api = Api::new(graph.clone()).await;
    let at = "/api/projects/near/sharing";
    let of_project = |what: &str| format!("{at}/{what}");

    // Nothing leaves as long as nobody said so.
    let off = json!({"mode": "manual", "min_shareability_score": 0.7, "l3_scan_enabled": true, "enabled": false});
    let told = json!({"enabled": false, "policy": off});
    assert_eq!(api.get(at).await, (200, told));
    assert_eq!(api.get(&of_project("policy")).await, (200, off));
    let report = async |api: &Api| {
        let (status, report) = api.get(&of_project("last-report")).await;
        assert_eq!(status, 200, "{report}");
        assert!(report["generated_at"].is_string());
        report["stats"].clone()
    };
    let stats = |allowed: u32, denied: u32, pending: u32, why: Value| {
        json!({"consent_allowed": allowed, "consent_denied": denied, "consent_pending": pending,
            "denied_reasons": why})
    };
    let disabled = json!([{"reason": "sharing_disabled", "count": 4}]);
    assert_eq!(report(&api).await, stats(0, 4, 0, disabled));

    // Somebody says what does.
    let (status, on) = api.ask("POST", &of_project("enable"), None).await;
    assert_eq!((status, &on["enabled"]), (200, &json!(true)));
    let set = async |api: &Api, policy: Value| {
        let to = of_project("policy");
        api.ask("PUT", &to, Some(policy)).await
    };
    let rules = json!({"mode": "suggest", "type_overrides": {"Gotcha": "never"}});
    let (status, policy) = set(&api, rules).await;
    let expected = json!({"mode": "suggest", "min_shareability_score": 0.7, "l3_scan_enabled": true, "enabled": true,
        "type_overrides": {"gotcha": "never"}});
    assert_eq!((status, &policy), (200, &expected));
    let score = "min_shareability_score must be between 0.0 and 1.0";
    for (policy, why) in [
        (
            json!({"mode": "auto", "min_shareability_score": 1.5}),
            score,
        ),
        (
            json!({"mode": "auto", "min_shareability_score": -0.1}),
            score,
        ),
        (
            json!({"mode": "auto", "type_overrides": {"advice": "never"}}),
            "Unknown note type: advice",
        ),
    ] {
        let refused = set(&api, policy).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    assert_eq!(api.get(&of_project("policy")).await, (200, expected));

    // What is worth it, the best first: neither what never leaves, nor what is out of date.
    let mut old = test_note(project.id, NoteType::Guideline, &long("Old"));
    old.importance = NoteImportance::Critical;
    old.status = NoteStatus::Obsolete;
    graph.create_note(&old).await.unwrap();
    let suggested = async |api: &Api, page: &str| {
        let (status, said) = api.get(&of_project(&format!("suggest{page}"))).await;
        assert_eq!(status, 200, "{said}");
        said
    };
    let said = suggested(&api, "").await;
    assert_eq!(each(&said, "note_id"), [&json!(best), &json!(good)]);
    let expected = json!({"note_id": good, "note_type": "pattern", "content_preview": "Good",
        "shareability_score": 0.75, "reason": "Score 0.75 >= threshold 0.70, consent not yet set"});
    assert_eq!(said[1], expected);
    let said = suggested(&api, "?limit=1&offset=1").await;
    assert_eq!(said, json!([expected]));
    graph.delete_note(old.id).await.unwrap();

    // What is said of a note wins, and is told.
    api.since();
    let agree = async |api: &Api, note: Uuid, consent: &str| {
        let to = format!("/api/notes/{note}/sharing/consent");
        api.ask("PUT", &to, Some(json!({"consent": consent}))).await
    };
    for (note, consent) in [(good, "explicit_deny"), (poor, "explicit_allow")] {
        let agreed = json!({"note_id": note, "consent": consent, "updated": true});
        assert_eq!(agree(&api, note, consent).await, (200, agreed));
        let says = json!({"sharing_consent": consent});
        api.told("note", "updated", &json!(note), says, Some(project.id));
    }
    let nobody = Uuid::new_v4();
    let missing = error(StatusCode::NOT_FOUND, &format!("Note {nobody} not found"));
    assert_eq!(agree(&api, nobody, "explicit_allow").await, missing);
    assert_eq!(agree(&api, good, "maybe").await.0, 422);
    let decided = async |api: &Api, page: &str| {
        let (status, said) = api.get(&of_project(&format!("preview{page}"))).await;
        assert_eq!(status, 200, "{said}");
        let one = |note: &Value| json!([note["note_id"], note["decision"], note["reason"]]);
        let all = said.as_array().unwrap().iter();
        (all.map(one).collect::<Vec<_>>(), said[0].clone())
    };
    let every = [
        json!([poor, "allow", null]),
        json!([kept, "deny", "type_never_policy"]),
        json!([best, "review", null]),
        json!([good, "deny", "explicit_deny"]),
    ];
    let (told, first) = decided(&api, "").await;
    assert_eq!(told, every, "the newest first");
    let says = ["note_type", "content_preview", "consent"];
    let expected = [json!("tip"), json!("Poor"), json!("explicit_allow")];
    assert_eq!(of(&first, says), expected);
    assert_eq!(decided(&api, "?limit=2&offset=1").await.0, every[1..3]);
    let why = json!([{"reason": "explicit_deny", "count": 1}, {"reason": "type_never_policy", "count": 1}]);
    assert_eq!(report(&api).await, stats(1, 2, 1, why.clone()));
    assert_eq!(set(&api, json!({"mode": "auto"})).await.0, 200);
    assert_eq!(report(&api).await, stats(2, 2, 0, why));

    for (method, what) in [
        ("GET", ""),
        ("POST", "/enable"),
        ("GET", "/policy"),
        ("GET", "/preview"),
        ("GET", "/suggest"),
        ("GET", "/last-report"),
        ("GET", "/tombstones"),
        ("GET", "/history"),
    ] {
        let nowhere = format!("/api/projects/nowhere/sharing{what}");
        let lost = error(StatusCode::NOT_FOUND, "Project 'nowhere' not found");
        assert_eq!(api.ask(method, &nowhere, None).await, lost, "{what}");
    }
    let (status, off) = api.ask("POST", &of_project("disable"), None).await;
    assert_eq!((status, &off["policy"]["enabled"]), (200, &json!(false)));
    assert_eq!(off["policy"]["type_overrides"], json!({"gotcha": "never"}));
}

#[tokio::test]
async fn what_was_shared_is_taken_back() {
    let graph = Arc::new(MockGraphStore::new());
    let [project, other] = ["near", "far"].map(test_project_named);
    for project in [&project, &other] {
        graph.create_project(project).await.unwrap();
    }
    let [mine, theirs] = [&project, &other]
        .map(|project| test_note(project.id, NoteType::Tip, "One lock is enough"));
    for note in [&mine, &theirs] {
        graph.create_note(note).await.unwrap();
    }
    let mut api = Api::new(graph.clone()).await;
    let take = async |api: &Api, what: Value| {
        let to = "/api/projects/near/sharing/retract";
        api.ask("POST", to, Some(what)).await
    };
    let nobody = Uuid::new_v4();
    let bad = StatusCode::BAD_REQUEST;
    for (what, refused) in [
        (
            json!({"reason": "why"}),
            error(bad, "Either note_id or content_hash must be provided"),
        ),
        (
            json!({"content_hash": " "}),
            error(bad, "content_hash cannot be empty"),
        ),
        (
            json!({"note_id": theirs.id}),
            error(
                bad,
                &format!("note {} is not of the project near", theirs.id),
            ),
        ),
        (
            json!({"note_id": nobody}),
            error(StatusCode::NOT_FOUND, &format!("Note {nobody} not found")),
        ),
    ] {
        assert_eq!(take(&api, what).await, refused);
    }
    let told = async |api: &Api, project: &str, what: &str| {
        let (status, told) = api
            .get(&format!("/api/projects/{project}/sharing/{what}"))
            .await;
        assert_eq!(status, 200, "{told}");
        told
    };
    assert_eq!(told(&api, "near", "history").await, json!([]));
    api.since();

    let hash = format!("note:{}", mine.id);
    let answer = |hash: &str| {
        let done = json!({"retracted": true, "content_hash": hash, "tombstone_persisted": true, "event_recorded": true});
        (200, done)
    };
    let done = take(&api, json!({"note_id": mine.id, "reason": "too precise"})).await;
    assert_eq!(done, answer(&hash));
    let says = json!({"sharing_consent": "explicit_deny"});
    api.told("note", "updated", &json!(mine.id), says, Some(project.id));
    let done = take(&api, json!({"content_hash": "beef"})).await;
    assert_eq!(done, answer("beef"));

    let history = told(&api, "near", "history").await;
    let taken = [&json!("beef"), &json!(hash)];
    assert_eq!(each(&history, "content_hash"), taken, "the last first");
    let says = ["action", "artifact_type", "target_did", "consent", "reason"];
    let expected = [
        "retracted",
        "note",
        "broadcast",
        "explicit_deny",
        "too precise",
    ];
    assert_eq!(of(&history[1], says), expected.map(Value::from));
    let page = told(&api, "near", "history?limit=1&offset=1").await;
    assert_eq!(page, json!([history[1]]));
    assert_eq!(told(&api, "near", "history?limit=5000").await, history);
    let back = api.get("/api/projects/near/sharing/history?limit=-1").await;
    assert_eq!(back.0, 400);

    let tombstones = told(&api, "near", "tombstones").await;
    assert_eq!(each(&tombstones, "content_hash"), taken);
    assert_eq!(tombstones[1]["issuer_did"], history[1]["source_did"]);
    assert_eq!(tombstones[1]["reason"], "too precise");
    for signed in tombstones.as_array().unwrap() {
        let says = of(signed, ["verified", "legacy"]);
        assert_eq!(says, [json!(true), json!(false)]);
    }
    // Another project took nothing back.
    for what in ["tombstones", "history"] {
        assert_eq!(told(&api, "far", what).await, json!([]), "{what}");
    }
}

// ============================================================================
// The files that somebody attaches
// ============================================================================

/// A form, as a browser sends it.
async fn send(api: &Api, file: Option<(&str, &[u8])>, fields: &[(&str, &str)]) -> (u16, Value) {
    const EDGE: &str = "an-edge";
    let mut body = Vec::new();
    for (name, value) in fields {
        let part = format!(
            "--{EDGE}\r\ncontent-disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        );
        body.extend(part.into_bytes());
    }
    if let Some((name, bytes)) = file {
        let says = format!("--{EDGE}\r\ncontent-disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n\r\n");
        body.extend(says.into_bytes());
        body.extend(bytes);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{EDGE}--\r\n").into_bytes());
    let kind = format!("multipart/form-data; boundary={EDGE}");
    let request = Request::post("/api/documents")
        .header("authorization", &api.who)
        .header("content-type", kind)
        .body(Body::from(body));
    let answer = api.app.clone().oneshot(request.unwrap()).await.unwrap();
    let status = answer.status().as_u16();
    let said = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
    (status, serde_json::from_slice(&said.unwrap()).unwrap())
}

#[tokio::test]
async fn the_files_that_somebody_attaches() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let [ours, theirs] = ["ours", "theirs"].map(|slug| WorkspaceNode {
        slug: slug.into(),
        ..test_workspace()
    });
    for workspace in [&ours, &theirs] {
        graph.create_workspace(workspace).await.unwrap();
    }
    graph
        .add_project_to_workspace(ours.id, project.id)
        .await
        .unwrap();
    let conversation = test_chat_session(Some(&project.slug));
    graph.create_chat_session(&conversation).await.unwrap();
    let there = tempfile::tempdir().unwrap();
    let mut state = mock_app_state_with_graph(graph.clone());
    let config = Arc::get_mut(&mut state.config).unwrap();
    config.documents_storage_dir = Some(there.path().to_string_lossy().into_owned());
    config.embedding_provider = Some("disabled".into());
    let mut api = Api::over(state).await;
    let (_, task) = a_task_to_do(&api, project.id).await;
    let [of_project, of_session, of_task] = [
        project.id.to_string(),
        conversation.id.to_string(),
        task.as_str().unwrap().to_string(),
    ];

    // Its text is read, and it goes with the project and the conversation.
    let text = b"First sentence here. Second sentence here.";
    let places = [
        ("project_id", &*of_project),
        ("session_id", &*of_session),
        ("later", "unknown"),
    ];
    let (status, notes) = send(&api, Some(("../notes.txt", text)), &places).await;
    assert_eq!(status, 201, "{notes}");
    let expected = json!({
        "id": notes["id"], "filename": "notes.txt", "format": "plain_text", "size_bytes": text.len(),
        "sha256": notes["sha256"], "page_count": notes["page_count"], "chunk_count": 1, "warnings": [],
        "created_at": notes["created_at"], "project_id": project.id, "session_id": conversation.id,
        "extracted": true, "mime_type": "text/plain; charset=utf-8",
    });
    assert_eq!(notes, expected);
    let at = |document: &Value| format!("/api/documents/{}", document["id"].as_str().unwrap());
    let (status, kept) = api.get(&at(&notes)).await;
    let says = ["id", "filename", "sha256", "project_id", "extracted"];
    assert_eq!((status, of(&kept, says)), (200, of(&notes, says)));
    let (status, pieces) = api.get(&format!("{}/chunks", at(&notes))).await;
    let piece = json!({"id": pieces["items"][0]["id"], "text": String::from_utf8_lossy(text), "start": 0,
        "end": text.len(), "ordinal": 0});
    let expected = json!({"items": [piece], "total": 1});
    assert_eq!((status, pieces), (200, expected));

    // Nobody reads this one: it is kept as it is, and given back so. Two megabytes are not the limit.
    let unread = vec![0xff; 3 * 1024 * 1024];
    let of_the_task = [("entity_type", "task"), ("entity_id", &*of_task)];
    let (status, opaque) = send(&api, Some(("a\u{e9}.bin", &unread)), &of_the_task).await;
    let says = ["extracted", "format", "chunk_count", "mime_type"];
    let expected = json!([false, "binary", 0, "application/octet-stream"]);
    assert_eq!((status, json!(of(&opaque, says))), (201, expected));
    let warned = opaque["warnings"][0].as_str().unwrap();
    assert!(warned.contains("not readable by the platform"), "{warned}");
    let request = Request::get(format!("{}/raw", at(&opaque))).header("authorization", &api.who);
    let request = request.body(Body::empty()).unwrap();
    let raw = api.app.clone().oneshot(request).await.unwrap();
    let headers = [
        "content-type",
        "content-disposition",
        "x-content-type-options",
    ];
    let headers = headers.map(|name| raw.headers()[name].to_str().unwrap().to_string());
    let expected = [
        "application/octet-stream",
        "attachment; filename=\"a_.bin\"",
        "nosniff",
    ];
    assert_eq!(
        (raw.status().as_u16(), headers),
        (200, expected.map(String::from))
    );
    let bytes = axum::body::to_bytes(raw.into_body(), usize::MAX).await;
    assert!(bytes.unwrap() == unread);

    // Found by what they go with, the last first, page by page.
    let (_, copy) = send(&api, Some(("copy.txt", text)), &places[..1]).await;
    assert_eq!(copy["sha256"], notes["sha256"]);
    let named = json!({"filename": "copy.txt"});
    api.told("document", "created", &copy["id"], named, Some(project.id));
    for (query, expected, total) in [
        (format!("project_id={of_project}"), vec![&copy, &notes], 2),
        (format!("project_id={of_project}&limit=1"), vec![&copy], 2),
        (format!("project_id={of_project}&offset=1"), vec![&notes], 2),
        (
            format!("entity_type=project&entity_id={of_project}"),
            vec![&copy, &notes],
            2,
        ),
        (format!("session_id={of_session}"), vec![&notes], 1),
        ("workspace_slug=ours".into(), vec![&copy, &notes], 2),
        ("workspace_slug=ours&limit=1".into(), vec![&copy], 2),
        ("workspace_slug=ours&search=NOTES".into(), vec![&notes], 1),
        ("workspace_slug=theirs".into(), vec![], 0),
        (
            format!("workspace_slug=theirs&project_id={of_project}"),
            vec![],
            0,
        ),
        (
            format!("project_id={of_project}&session_id={of_session}"),
            vec![&notes],
            1,
        ),
        (
            format!("entity_type=task&entity_id={of_task}"),
            vec![&opaque],
            1,
        ),
        (
            format!("entity_type=task&entity_id={of_task}&project_id={of_project}"),
            vec![],
            0,
        ),
    ] {
        let (status, page) = api.get(&format!("/api/documents?{query}")).await;
        assert_eq!((status, &page["total"]), (200, &json!(total)), "{query}");
        let expected: Vec<_> = expected.iter().map(|it| &it["id"]).collect();
        assert_eq!(each(&page["items"], "id"), expected, "{query}");
    }
    let which = "one of `project_id`, `workspace_slug`, `session_id` or `entity_type` + `entity_id` is required";
    let refused = error(StatusCode::BAD_REQUEST, which);
    assert_eq!(api.get("/api/documents").await, refused);
    let unknown = error(StatusCode::NOT_FOUND, "no workspace \"nowhere\"");
    let nowhere = "/api/documents?workspace_slug=nowhere";
    assert_eq!(api.get(nowhere).await, unknown);

    // What makes no sense, or goes with what is not there, is refused, and nothing is kept of it.
    let nobody = Uuid::new_v4().to_string();
    let unread = StatusCode::UNPROCESSABLE_ENTITY;
    for (fields, status, why) in [
        (
            vec![("project_id", "it")],
            unread,
            "`project_id` is not a valid UUID".to_string(),
        ),
        (
            vec![("entity_type", "task")],
            unread,
            "`entity_type` and `entity_id` must be given together".into(),
        ),
        (
            vec![("entity_type", "advice"), ("entity_id", "1")],
            unread,
            "unknown `entity_type` \"advice\"".into(),
        ),
        (
            vec![("project_id", &*nobody)],
            StatusCode::NOT_FOUND,
            format!("Project not found: {nobody}"),
        ),
        (
            vec![("session_id", &*nobody)],
            StatusCode::NOT_FOUND,
            format!("Session not found: {nobody}"),
        ),
        (
            vec![("entity_type", "task"), ("entity_id", &*nobody)],
            StatusCode::NOT_FOUND,
            format!("task {nobody} not found"),
        ),
    ] {
        let refused = send(&api, Some(("lost.txt", b"Lost.")), &fields).await;
        assert_eq!(refused, error(status, &why));
    }
    let refused = send(&api, None, &places[..1]).await;
    assert_eq!(refused, error(unread, "no `file` field in the request"));
    assert_eq!(graph.documents.read().await.len(), 3);

    // The bytes go with the last document that has them.
    let hash = notes["sha256"].as_str().unwrap();
    let blob = there.path().join(&hash[..2]).join(&hash[2..4]).join(hash);
    for (document, left) in [(&notes, true), (&copy, false)] {
        let gone = api.ask("DELETE", &at(document), None).await;
        assert_eq!((gone, blob.is_file()), ((204, Value::Null), left));
        let its = Some(project.id);
        api.told("document", "deleted", &document["id"], Value::Null, its);
        let lost = format!("no document {}", document["id"].as_str().unwrap());
        let lost = error(StatusCode::NOT_FOUND, &lost);
        assert_eq!(api.ask("DELETE", &at(document), None).await, lost);
        for what in ["", "/chunks", "/raw"] {
            assert_eq!(api.get(&format!("{}{what}", at(document))).await, lost);
        }
    }
}

// ============================================================================
// What the server says of itself, and what the hooks of an agent ask
// ============================================================================

#[tokio::test]
async fn what_the_server_says_of_itself() {
    let mut api = Api::new(Arc::new(MockGraphStore::new())).await;
    let person = std::mem::take(&mut api.who);

    // To a probe, or to whoever has yet to sign in: no number that would tell how to exhaust it.
    let (status, health) = api.get("/health").await;
    let whole = json!({
        "status": health["status"], "version": env!("CARGO_PKG_VERSION"), "storage_backend": health["storage_backend"],
        "services": {"neo4j": "connected", "meilisearch": "connected", "nats": "disabled"},
        "storage_capabilities": health["storage_capabilities"], "storage_refuses_writes": null,
    });
    assert_eq!((status, &health), (200, &whole));
    // It may be short of files, on a machine that plays all of this at once.
    let is = &health["status"];
    assert!(is == "ok" || is == "degraded", "{health}");
    assert_eq!(health["storage_capabilities"]["vector_search"], true);
    let (status, version) = api.get("/api/version").await;
    let embedded = cfg!(feature = "embedded-frontend");
    let features =
        json!({"embedded_frontend": embedded, "serve_frontend": false, "refs_v1": false});
    assert_eq!(
        (status, &version["version"], &version["features"]),
        (200, &whole["version"], &features)
    );
    assert!(version["build"]["target"].is_string(), "{version}");
    assert!(
        version.get("update").is_none(),
        "nobody looks for a release"
    );
    let configured = json!({"configured": true});
    assert_eq!(api.get("/api/setup-status").await, (200, configured));

    // The numbers are for whoever signed in, and another program in its place for a person.
    let held = "/api/diagnostics/resources";
    let next = ["check", "install", "restart"].map(|what| format!("/api/update/{what}"));
    assert_eq!(api.get(held).await.0, 401);
    for what in &next {
        assert_eq!(api.ask("POST", what, None).await.0, 401, "{what}");
    }
    api.who = agent_bearer(Uuid::new_v4());
    for what in &next {
        let why = "updating requires a user session, not an agent token";
        let refused = error(StatusCode::FORBIDDEN, why);
        assert_eq!(api.ask("POST", what, None).await, refused, "{what}");
    }
    api.who = person;
    for what in &next {
        let (status, why) = api.ask("POST", what, None).await;
        assert_eq!(status, 501, "nobody looks for a release: {why}");
    }
    #[cfg(unix)]
    {
        let (status, held) = api.get(held).await;
        assert_eq!(status, 200);
        let mut says: Vec<&String> = held.as_object().unwrap().keys().collect();
        says.sort();
        let expected = [
            "accept_errors",
            "connections",
            "connections_rejected",
            "fd_alert",
            "fd_measure_error",
            "fd_percent",
            "fd_soft_limit",
            "max_connections",
            "open_fds",
        ];
        assert_eq!(says, expected);
    }
}

/// The project whose directory holds it, as soon as there is one, and for as long as it is there.
#[tokio::test]
async fn the_project_of_a_file() {
    let mut api = Api::new(Arc::new(MockGraphStore::new())).await;
    let dirs = [(); 2].map(|()| tempfile::tempdir().unwrap());
    let root = |rank: usize| {
        let whole = dirs[rank].path().canonicalize().unwrap();
        whole.to_str().unwrap().to_string()
    };
    let [here, there] = [root(0), root(1)];
    let of = async |api: &Api, file: &str| {
        let uri = format!("/api/hooks/resolve-project?path={file}");
        api.get(&uri).await
    };
    let nobody =
        |file: &str| json!({"error": "No project found for path", "path": file.to_string()});
    let [before, after] = [&here, &there].map(|root| format!("{root}/src/lock.rs"));
    // What is not there yet is looked for, and what was found is kept for a while.
    assert_eq!(of(&api, &before).await, (404, nobody(&before)));
    let asked = json!({"name": "Of the hooks", "root_path": here});
    let (_, made) = api.ask("POST", "/api/projects", Some(asked)).await;
    let its = |root: &str| {
        let root = format!("{root}/");
        json!({"project_id": made["id"], "slug": "of-the-hooks", "root_path": root})
    };
    assert_eq!(of(&api, &before).await, (200, its(&here)));
    assert_eq!(of(&api, &here).await, (200, its(&here)));
    let one = "/api/projects/of-the-hooks";
    let moved = api.ask("PATCH", one, Some(json!({ "root_path": there })));
    assert_eq!(moved.await.0, 204);
    assert_eq!(of(&api, &before).await, (404, nobody(&before)));
    assert_eq!(of(&api, &after).await, (200, its(&there)));
    assert_eq!(api.ask("DELETE", one, None).await.0, 204);
    assert_eq!(of(&api, &after).await, (404, nobody(&after)));

    let blank = error(StatusCode::BAD_REQUEST, "path parameter is required");
    assert_eq!(of(&api, "%20").await, blank);
    // It says where the code of somebody is: not to anybody.
    api.who = String::new();
    assert_eq!(of(&api, &before).await.0, 401);
}

#[tokio::test]
async fn what_a_session_is_told_when_it_starts() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let of = |project: Uuid| format!("/api/hooks/session-context?project_id={project}");
    let its = of(project.id);
    let nothing = json!({"active_skills": [], "current_plan": null, "current_task": null, "critical_notes": []});
    assert_eq!(api.get(&its).await, (200, nothing));

    let long = "é".repeat(600);
    let asked = json!({"project_id": project.id, "name": "locking", "description": long});
    let (_, skill) = api.ask("POST", "/api/skills", Some(asked)).await;
    let skill = format!("/api/skills/{}", skill["id"].as_str().unwrap());
    let active = Some(json!({"status": "active"}));
    assert_eq!(api.ask("PUT", &skill, active).await.0, 200);
    let (plan, task) = a_task_to_do(&api, project.id).await;
    let plan = format!("/api/plans/{}", plan.as_str().unwrap());
    let another = Some(json!({"title": "Done", "description": "Before the other"}));
    let (_, done) = api.ask("POST", &format!("{plan}/tasks"), another).await;
    for (of, status) in [
        (plan, "in_progress"),
        (
            format!("/api/tasks/{}", task.as_str().unwrap()),
            "in_progress",
        ),
        (
            format!("/api/tasks/{}", done["id"].as_str().unwrap()),
            "completed",
        ),
    ] {
        let now = Some(json!({ "status": status }));
        let (status, why) = api.ask("PATCH", &of, now).await;
        assert!(status < 300, "{of}: {why}");
    }
    // What matters most is among the few that are told, however many matter.
    let written = [("critical", long.as_str()), ("low", "of little use")];
    let written = written
        .into_iter()
        .chain([("high", "one of many"); 10])
        .map(|(importance, content)| {
            json!({"project_id": project.id, "note_type": "gotcha", "importance": importance, "content": content,
                "tags": ["db"]})
        });
    for note in written {
        let (status, why) = api.ask("POST", "/api/notes", Some(note)).await;
        assert!(status < 300, "{why}");
    }
    let (status, told) = api.get(&its).await;
    assert_eq!(status, 200, "{told}");
    let skills = told["active_skills"].as_array().unwrap();
    assert_eq!((skills.len(), &skills[0]["name"]), (1, &json!("locking")));
    let cut = format!("{}...", "é".repeat(77));
    assert_eq!(skills[0]["description"], json!(cut));
    let of_plan =
        json!({"title": "Locks", "status": "in_progress", "progress": "1/2 tasks", "priority": 0});
    assert_eq!(told["current_plan"], of_plan);
    let of_task =
        json!({"title": "Take one lock", "status": "in_progress", "priority": 3, "tags": []});
    assert_eq!(told["current_task"], of_task);
    let notes = told["critical_notes"].as_array().unwrap();
    let cut = format!("{}...", "é".repeat(497));
    let first =
        json!({"content": cut, "note_type": "gotcha", "importance": "critical", "tags": ["db"]});
    assert_eq!((notes.len(), &notes[0]), (10, &first));
    assert!(notes[1..].iter().all(|note| note["importance"] == "high"));

    let nobody = Uuid::new_v4();
    let none = format!("Project {nobody} not found");
    let none = error(StatusCode::NOT_FOUND, &none);
    assert_eq!(api.get(&of(nobody)).await, none);
    api.who = String::new();
    assert_eq!(api.get(&its).await.0, 401);
}

#[tokio::test]
async fn what_an_agent_is_told_before_it_uses_a_tool() {
    let (_dir, project, _graph, mut api) = a_project_to_explore().await;
    let at = |file: &str| format!("{}/{file}", project.root_path);
    let trigger = |kind: &str, value: &str| json!({"pattern_type": kind, "pattern_value": value, "confidence_threshold": 0.6});
    let asked = json!({"project_id": project.id, "name": "starting",
        "trigger_patterns": [trigger("regex", "until_free"), trigger("file_glob", "src/start.rs")]});
    let (_, skill) = api.ask("POST", "/api/skills", Some(asked)).await;
    let says = "Nothing starts while it waits";
    let asked = json!({"project_id": project.id, "note_type": "gotcha", "content": says});
    let (_, note) = api.ask("POST", "/api/notes", Some(asked)).await;
    let to = format!("/api/skills/{}/members", skill["id"].as_str().unwrap());
    let member = json!({"entity_type": "note", "entity_id": note["id"]});
    let (status, why) = api.ask("POST", &to, Some(member)).await;
    assert!(status < 300, "{why}");
    let before = async |api: &Api, tool: &str, input: Value| {
        let call = json!({"project_id": project.id, "tool_name": tool, "tool_input": input});
        api.ask("POST", "/api/hooks/activate", Some(call)).await
    };

    // What its skills know, as data: a prompt will hold it. With what the graph knows of the file.
    let read = json!({"file_path": at("src/start.rs")});
    let (status, told) = before(&api, "Read", read.clone()).await;
    let of_skill = (&told["skill_id"], &told["notes_count"]);
    assert_eq!((status, of_skill), (200, (&skill["id"], &json!(1))));
    let context = told["context"].as_str().unwrap();
    assert!(context.contains(says) && context.contains("<untrusted_data"));
    let file = &told["file_profile"];
    let known = (&file["path"], &file["imports_in"], &file["imports_out"]);
    assert_eq!(known, (&json!(at("src/start.rs")), &json!(1), &json!(1)));
    assert!(told.get("redirect_suggestion").is_none());

    // A symbol that is looked for as a text: another tool finds it better, and the file has its own warnings, whichever
    // way it is named.
    for file in [at("src/start.rs"), "src/start.rs".into()] {
        let search = json!({"pattern": "until_free", "path": file});
        let (status, told) = before(&api, "Grep", search).await;
        let better = &told["redirect_suggestion"];
        let symbol = json!("symbol: \"until_free\"");
        assert_eq!((status, &better["mcp_params"]), (200, &symbol));
        let warnings = better["context_warnings"].as_array().unwrap();
        assert!(!warnings.is_empty(), "{file}: {told}");
        assert!(told.get("file_profile").is_none());
    }

    let elsewhere = json!({"file_path": at("src/run.rs")});
    let silent = before(&api, "Read", elsewhere).await;
    assert_eq!(silent, (204, Value::Null));
    let unnamed = error(StatusCode::BAD_REQUEST, "tool_name is required");
    assert_eq!(before(&api, "", read.clone()).await, unnamed);
    let (status, health) = api.get("/api/hooks/health").await;
    assert_eq!((status, &health["status"]), (200, &json!("ok")));
    assert!(health["total_requests"].as_u64() >= Some(5), "{health}");
    assert!(health["cache"]["hits"].is_u64(), "{health}");

    // What a project knows is told to nobody who does not say who they are.
    api.who = String::new();
    assert_eq!(before(&api, "Read", read).await.0, 401);
    assert_eq!(api.get("/api/hooks/health").await.0, 401);
}

// ============================================================================
// A task given to an agent
// ============================================================================

/// What opens a session needs an engine: the tests of the library have one. Here, what is refused, and what it says.
#[tokio::test]
async fn a_task_given_to_an_agent() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut theirs = test_chat_session(Some(&project.slug));
    theirs.owner = Some(Uuid::new_v4().to_string());
    graph.create_chat_session(&theirs).await.unwrap();
    let mut api = Api::running(graph.clone()).await;
    let (plan, task) = a_task_to_do(&api, project.id).await;
    let (another, _) = a_task_to_do(&api, project.id).await;
    let [plan, another, task] = [&plan, &another, &task].map(|id| id.as_str().unwrap().to_string());
    let give = async |api: &Api, plan: &str, more: Value| {
        let mut asks = json!({"cwd": "/none"});
        for (said, value) in more.as_object().unwrap() {
            asks[said] = value.clone();
        }
        let to = format!("/api/plans/{plan}/tasks/{task}/delegate");
        api.ask("POST", &to, Some(asks)).await
    };
    let lost = format!("Task {task} not found in plan {another}");
    let lost = error(StatusCode::NOT_FOUND, &lost);
    assert_eq!(give(&api, &another, json!({})).await, lost);
    for (asked, why) in [
        (
            json!({"parent_session_id": "it"}),
            "parent_session_id is not the id of a session: \"it\"",
        ),
        (
            json!({"execution_place": "moon"}),
            "execution_place_unknown: \"moon\" (expected \"project\" or \"ephemeral_worktree\")",
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, why);
        assert_eq!(give(&api, &plan, asked).await, refused);
    }
    let (status, why) = give(&api, &plan, json!({"parent_session_id": theirs.id})).await;
    assert_eq!(status, 403, "{why}");
    let why = why["error"].as_str().unwrap();
    assert!(why.starts_with("delegation_parent_not_yours"), "{why}");
    // A task that could not be given is given again: each time, it says why.
    for _ in 0..2 {
        let (status, why) = give(&api, &plan, json!({"provider": "nobody-registered"})).await;
        assert!(
            (400..500).contains(&status) && status != 409,
            "{status}: {why}"
        );
        assert!(why["code"].is_string(), "{why}");
    }

    // A place of its own is asked to a person, in a repository.
    let apart = json!({"execution_place": "ephemeral_worktree"});
    assert_eq!(give(&api, &plan, apart).await.0, 400);
    let (places, nobody) = ("/api/execution-places", Uuid::new_v4());
    let pending = format!("{places}?status=pending");
    assert_eq!(api.get(&pending).await, (200, json!([])));
    for (asked, why) in [
        (
            places.to_string(),
            "missing required query parameter: status (expected \"pending\")",
        ),
        (
            format!("{places}?status=over"),
            "unsupported status filter: \"over\" (only \"pending\" is available)",
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, why);
        assert_eq!(api.get(&asked).await, refused);
    }
    let one = format!("{places}/{nobody}");
    let answers = ["confirm", "reject"].map(|answer| format!("{one}/{answer}"));
    let shown = || Some(json!({"path": "/none"}));
    assert_eq!(api.get(&one).await.0, 404);
    for answer in &answers {
        assert_eq!(api.ask("POST", answer, shown()).await.0, 404, "{answer}");
    }
    let none = format!("No execution place found for task {task}");
    let none = error(StatusCode::NOT_FOUND, &none);
    let of_task = format!("/api/tasks/{task}/execution-places");
    assert_eq!(api.get(&of_task).await, none);
    api.who = agent_bearer(Uuid::new_v4());
    assert_eq!(api.get(&pending).await.0, 403);
    for answer in &answers {
        assert_eq!(api.ask("POST", answer, shown()).await.0, 403, "{answer}");
    }
}

/// A server that gives two tools, for others to plug in, and its address. It answers nobody while `awake` has no permit.
async fn a_tool_server(awake: Arc<Semaphore>) -> String {
    let answer = |Json(asked): Json<Value>| async move {
        let _awake = awake.acquire().await.unwrap();
        let kind = json!({"type": "object"});
        let says = match asked["method"].as_str().unwrap() {
            "initialize" => json!({
                "protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "a server"},
            }),
            "tools/list" => json!({"tools": [
                {"name": "list_things", "description": "Lists the things", "inputSchema": kind},
                {"name": "create_thing", "description": "Makes a thing", "inputSchema": kind},
            ]}),
            _ => json!({"content": [{"type": "text", "text": "[]"}]}),
        };
        Json(json!({"jsonrpc": "2.0", "id": asked["id"], "result": says}))
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = listener.local_addr().unwrap();
    let app = Router::new().route("/mcp", post(answer));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{at}/mcp")
}

/// Those that are plugged in give their tools; those that do not answer are still known, and keep nobody waiting.
#[tokio::test]
async fn the_tools_of_other_servers() {
    let graph = Arc::new(MockGraphStore::new());
    let api = Api::new(graph.clone()).await;
    let servers = "/api/mcp-federation/servers";
    assert_eq!(api.get(servers).await, (200, json!([])));
    let plug_in = async |api: &Api, id: &str, how: Value| {
        let mut asked = json!({"server_id": id});
        for (said, value) in how.as_object().unwrap() {
            asked[said] = value.clone();
        }
        api.ask("POST", servers, Some(asked)).await
    };
    for (id, how, why) in [
        (
            "it",
            json!({"transport": "pigeon"}),
            "Unknown transport 'pigeon'. Expected: stdio, sse, streamable_http",
        ),
        (
            "it",
            json!({"transport": "stdio"}),
            "'command' is required for stdio transport",
        ),
        (
            "it",
            json!({"transport": "sse"}),
            "'url' is required for sse transport",
        ),
        (
            "it",
            json!({"transport": "streamable_http"}),
            "'url' is required for streamable_http transport",
        ),
        (
            " ",
            json!({"transport": "stdio", "command": "it"}),
            "server_id cannot be empty",
        ),
    ] {
        let refused = error(StatusCode::BAD_REQUEST, why);
        assert_eq!(plug_in(&api, id, how).await, refused);
    }
    // Who plugs in one that does not answer is told so, and which.
    let nowhere = json!({"transport": "streamable_http", "url": "http://127.0.0.1:9/mcp"});
    let (status, why) = plug_in(&api, "nowhere", nowhere).await;
    let why = why["error"].as_str().unwrap();
    assert_eq!(status, 502, "{why}");
    let says = "MCP server 'nowhere' could not be connected: ";
    assert!(why.starts_with(says), "{why}");
    assert_eq!(api.get(servers).await, (200, json!([])));

    let there = a_tool_server(Arc::new(Semaphore::new(9))).await;
    let there = json!({"transport": "streamable_http", "url": there, "display_name": "There"});
    let (status, plugged) = plug_in(&api, "there", there.clone()).await;
    assert_eq!(status, 201, "{plugged}");
    let kept = |of: &Value| {
        [
            "id",
            "display_name",
            "status",
            "transport_type",
            "tool_count",
            "server_name",
        ]
        .map(|what| of[what].clone())
    };
    let is = |status: &str| {
        let (id, name, how) = ("there", "There", "streamable_http");
        json!([id, name, status, how, 2, "a server"])
    };
    assert_eq!(json!(kept(&plugged)), is("connected"));
    assert_eq!(plugged["circuit_breaker_state"], "closed");
    assert_eq!(plugged["stats"]["call_count"], 0);
    let twice = "MCP server 'there' is already connected. Disconnect first.";
    let twice = error(StatusCode::CONFLICT, twice);
    assert_eq!(plug_in(&api, "there", there.clone()).await, twice);
    let one = format!("{servers}/there");
    assert_eq!(api.get(servers).await, (200, json!([plugged])));
    assert_eq!(api.get(&one).await, (200, plugged.clone()));

    // What it can do, and which of its tools only read: those are tried.
    let (status, tools) = api.get(&format!("{one}/tools")).await;
    assert_eq!(status, 200);
    let tool = |of: &Value| ["name", "fqn", "category"].map(|what| of[what].clone());
    let tools = tools.as_array().unwrap();
    assert_eq!(
        json!(tools.iter().map(tool).collect::<Vec<_>>()),
        json!([
            ["list_things", "there::list_things", "query"],
            ["create_thing", "there::create_thing", "create"],
        ])
    );
    assert!(tools[0]["profile"].is_object() && tools[1]["profile"].is_null());
    let probe = format!("{one}/probe");
    let probed = json!({"server_id": "there", "probed": 1, "total": 2});
    assert_eq!(api.ask("POST", &probe, None).await, (200, probed));

    // One that is slow to answer keeps nobody else waiting.
    let asleep = a_tool_server(Arc::new(Semaphore::new(0))).await;
    let asleep = json!({"transport": "streamable_http", "url": asleep});
    tokio::select! {
        answered = plug_in(&api, "asleep", asleep) => panic!("{answered:?}"),
        others = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            api.get(servers).await
        } => assert_eq!(others.0, 200),
    }

    // Another server over the same base has not plugged it in: it is known, gives nothing, and is plugged in when asked.
    let api = Api::new(graph).await;
    let (status, out) = api.get(servers).await;
    assert_eq!(status, 200);
    assert_eq!(json!(kept(&out[0])), is("disconnected"));
    assert_eq!(api.get(&one).await, (200, out[0].clone()));
    assert_eq!(api.get(&format!("{one}/tools")).await, (200, json!([])));
    assert_eq!(api.ask("POST", &probe, None).await.0, 404);
    let again = format!("{one}/reconnect");
    let done = |says: &str| json!({"success": true, "server_id": "there", "message": says});
    for _ in 0..2 {
        let plugged = done("Server reconnected successfully");
        assert_eq!(api.ask("POST", &again, None).await, (200, plugged));
        let (_, server) = api.get(&one).await;
        assert_eq!(json!(kept(&server)), is("connected"));
    }
    let gone = done("Server disconnected successfully");
    assert_eq!(api.ask("DELETE", &one, None).await, (200, gone));
    assert_eq!(api.get(servers).await, (200, json!([])));
    let unknown = error(StatusCode::NOT_FOUND, "MCP server 'there' not found");
    assert_eq!(api.get(&one).await, unknown);
    assert_eq!(api.get(&format!("{one}/tools")).await, unknown);
    let unknown = error(StatusCode::NOT_FOUND, "MCP server 'there' is not connected");
    for (method, of) in [("DELETE", &one), ("POST", &probe), ("POST", &again)] {
        assert_eq!(api.ask(method, of, None).await, unknown, "{of}");
    }
}

/// A person keeps secrets, says who may read them, and until when. No answer says one.
#[tokio::test]
async fn the_secrets_that_somebody_keeps() {
    let mut api = Api::new(Arc::new(MockGraphStore::new())).await;
    let (vault, secrets, grants) = ("/api/vault", "/api/vault/secrets", "/api/vault/grants");
    let nothing = json!({
        "initialized": false, "unlocked_until": null, "secret_count": 0,
        "unavailable": null, "secrets": [], "grants": [], "requests": [],
    });
    assert_eq!(api.get(vault).await, (200, nothing));
    let phrase = |says: &str| Some(json!({"passphrase": says}));
    let first = api.ask("POST", "/api/vault/unlock", phrase("a long passphrase"));
    assert_eq!(first.await.0, 409);
    let short = api.ask("POST", "/api/vault/init", phrase("short"));
    assert_eq!(short.await.0, 400);
    let (status, open) = api
        .ask("POST", "/api/vault/init", phrase("a long passphrase"))
        .await;
    assert_eq!(status, 201, "{open}");
    assert!(open["unlocked_until"].is_string());
    let proof = open["unlock_proof"].as_str().unwrap();

    // A login does not do: who widens what can be read has typed the passphrase.
    let value = "a value that no answer says";
    let secret = || Some(json!({"value": value, "description": "what it is for"}));
    let it = format!("{secrets}/A_KEY");
    assert_eq!(api.ask("PUT", &it, secret()).await.0, 403);
    assert_eq!(
        api.prove(proof, "PUT", &it, secret()).await,
        (204, Value::Null)
    );
    let wrong = format!("{secrets}/not%20a%20name");
    assert_eq!(api.prove(proof, "PUT", &wrong, secret()).await.0, 400);

    // Whatever time is asked, a grant ends.
    let grant = |minutes: i64| {
        Some(json!({
            "secrets": {"kind": "names", "names": ["A_KEY"]},
            "scope": {"kind": "project", "value": "a-project"},
            "minutes": minutes,
        }))
    };
    assert_eq!(api.ask("POST", grants, grant(5)).await.0, 403);
    let (status, granted) = api.prove(proof, "POST", grants, grant(i64::MAX)).await;
    assert_eq!(status, 201, "{granted}");
    let (_, now) = api.get(vault).await;
    assert_eq!(now["secret_count"], 1);
    assert_eq!(now["secrets"][0]["name"], "A_KEY");
    assert_eq!(now["grants"], json!([granted]));
    assert!(!now.to_string().contains(value), "{now}");
    let it_granted = format!("{grants}/{}", granted["id"].as_str().unwrap());
    let taken = (204, Value::Null);
    assert_eq!(api.ask("DELETE", &it_granted, None).await, taken);
    assert_eq!(api.ask("DELETE", &it_granted, None).await.0, 404);
    assert_eq!(api.ask("DELETE", &it, None).await.0, 403);
    assert_eq!(api.prove(proof, "DELETE", &it, None).await, taken);

    // Once it is locked, the proof is worth nothing.
    assert_eq!(api.ask("POST", "/api/vault/lock", None).await, taken);
    assert_eq!(api.prove(proof, "PUT", &it, secret()).await.0, 409);
    api.who = agent_bearer(Uuid::new_v4());
    assert_eq!(api.get(vault).await.0, 403);
}

/// Where the conversations of a project may go, and with what they search: a person says so, and it goes with the project.
#[tokio::test]
async fn what_a_project_may_reach() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::new(graph.clone()).await;
    let tools = format!("/api/projects/{}/network-tools", project.slug);
    let (origins, browser) = (format!("{tools}/origins"), format!("{tools}/browser"));
    let nothing = json!({
        "project": project.slug, "origins": [], "search_engines": [],
        "browser": {"allowed": false, "available": false},
    });
    assert_eq!(api.get(&tools).await, (200, nothing.clone()));
    let refused = async |api: &Api, method: &str, to: &str, body: Option<Value>| {
        let (status, why) = api.ask(method, to, body).await;
        (status, why["code"].as_str().unwrap().to_string())
    };
    let is = |status: u16, code: &str| (status, code.to_string());
    let nobody = "/api/projects/nobody/network-tools";
    let unknown = is(404, "project_not_found");
    assert_eq!(refused(&api, "GET", nobody, None).await, unknown);

    let site = |says: &str| Some(json!({"origin": says}));
    let (status, allowed) = api
        .ask("PUT", &origins, site("https://docs.rs/a/page"))
        .await;
    assert_eq!(
        (status, &allowed["origin"]),
        (200, &json!("https://docs.rs"))
    );
    for wrong in ["docs.rs", "https://me:secret@docs.rs", "ftp://docs.rs"] {
        let why = refused(&api, "PUT", &origins, site(wrong)).await;
        assert_eq!(why, is(400, "invalid_tool_origin"), "{wrong}");
    }
    let yes = || Some(json!({"allowed": true}));
    let (status, allowed) = api.ask("PUT", &browser, yes()).await;
    assert_eq!((status, &allowed["allowed"]), (200, &json!(true)));

    let engines = "/api/chat/search-engines";
    let engine =
        |id: &str, url: &str| Some(json!({"id": id, "engine": "searxng", "base_url": url}));
    let (status, first) = api
        .ask("POST", engines, engine("one", "https://docs.rs/s"))
        .await;
    assert_eq!(status, 201, "{first}");
    assert_eq!(
        api.ask("POST", engines, engine("two", "https://two.dev"))
            .await
            .0,
        201
    );
    let twice = refused(&api, "POST", engines, engine("one", "https://one.dev")).await;
    assert_eq!(twice, is(409, "search_engine_exists"));
    let shown = json!({"id": "three", "engine": "brave", "api_key": "a key in clear"});
    let shown = refused(&api, "POST", engines, Some(shown)).await;
    assert_eq!(shown, is(400, "secret_value_refused"));
    let order = |of: &[&str]| Some(json!({ "order": of }));
    let (_, ordered) = api.ask("PUT", engines, order(&["two", "one"])).await;
    let (_, for_it) = api
        .get(&format!("{engines}?project={}", project.slug))
        .await;
    let ids = |of: &Value| [0, 1].map(|rank| of[rank]["id"].clone());
    assert_eq!(
        (ids(&ordered), ids(&for_it)),
        (["two", "one"].map(Value::from), ids(&ordered))
    );
    let consented = [0, 1].map(|rank| for_it[rank]["origin_consented"].clone());
    assert_eq!(consented, [false, true].map(Value::from));
    let two = format!("{engines}/two");
    assert_eq!(api.ask("DELETE", &two, None).await, (204, Value::Null));
    let gone = refused(&api, "DELETE", &two, None).await;
    assert_eq!(gone, is(404, "search_engine_not_found"));

    // A project made later under this slug is another one: nobody allowed it anything, and it reads no secret of the first.
    let phrase = Some(json!({"passphrase": "a long passphrase"}));
    let (_, open) = api.ask("POST", "/api/vault/init", phrase).await;
    let proof = open["unlock_proof"].as_str().unwrap();
    let granted = Some(json!({
        "secrets": {"kind": "all"}, "scope": {"kind": "project", "value": project.slug},
    }));
    let granted = api.prove(proof, "POST", "/api/vault/grants", granted).await;
    assert_eq!(granted.0, 201, "{}", granted.1);
    let it = format!("/api/projects/{}", project.slug);
    assert_eq!(api.ask("DELETE", &it, None).await.0, 204);
    let mut another = test_project();
    another.slug = project.slug.clone();
    graph.create_project(&another).await.unwrap();
    let (_, mut now) = api.get(&tools).await;
    now["search_engines"] = json!([]);
    assert_eq!(now, nothing);
    assert_eq!(api.get("/api/vault").await.1["grants"], json!([]));

    api.who = agent_bearer(Uuid::new_v4());
    for (method, to, body) in [
        ("PUT", &origins, site("https://docs.rs")),
        ("PUT", &browser, yes()),
        ("DELETE", &two, None),
    ] {
        assert_eq!(api.ask(method, to, body).await.0, 403, "{to}");
    }
}

/// An endpoint that lists these models, and its address.
async fn an_engine(models: &'static [&'static str]) -> String {
    let listed = move || async move {
        let models = models.iter().map(|id| json!({"id": id, "object": "model"}));
        Json(json!({"object": "list", "data": models.collect::<Vec<_>>()}))
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = listener.local_addr().unwrap();
    let app = Router::new().route("/v1/models", get(listed));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{at}/v1")
}

/// A person plugs in an engine beside Claude Code, changes it, and takes it away with all that it was allowed.
#[tokio::test]
async fn the_engines_that_somebody_plugs_in() {
    let mut api = Api::new(Arc::new(MockGraphStore::new())).await;
    let all = "/api/chat/providers";
    let (status, listing) = api.get(all).await;
    assert_eq!(status, 200, "{listing}");
    let [builtin] = &listing["providers"].as_array().unwrap()[..] else {
        panic!("{listing}");
    };
    let is = |what: &str| builtin[what].clone();
    assert_eq!(is("id"), "claude-code");
    assert_eq!(
        (is("builtin"), is("allowed_for_project")),
        (json!(true), json!(true))
    );
    assert_eq!(
        listing["routing"],
        json!({"mode": "primary", "stage": "shadow", "scope": "default"})
    );

    let there = an_engine(&["small", "big"]).await;
    let engine = json!({
        "id": "mine", "kind": "openai_compatible", "label": "Mine", "base_url": there,
        "default_model": "big", "credential_ref": "vault:A_KEY",
    });
    let (status, made) = api.ask("POST", all, Some(engine.clone())).await;
    assert_eq!(status, 201, "{made}");
    let one = format!("{all}/mine");
    assert_eq!(api.get(&one).await, (200, made.clone()));
    assert_eq!(made["base_url"], there);
    assert_eq!(
        (&made["auto_consent"], &made["rate_limit"]),
        (&json!(false), &json!([]))
    );
    let twice = error(StatusCode::CONFLICT, "provider 'mine' already exists");
    assert_eq!(api.ask("POST", all, Some(engine)).await, twice);
    let (_, listing) = api.get(all).await;
    let entry = &listing["providers"][1];
    assert_eq!(
        (&entry["id"], &entry["allowed_for_project"]),
        (&json!("mine"), &json!(false))
    );
    assert!(entry.get("base_url").is_none(), "{entry}");
    for (asked, status) in [
        (json!({"id": "Not A Name", "base_url": there}), 400),
        (json!({"id": "claude-code", "base_url": there}), 403),
        (
            json!({"id": "shown", "base_url": there, "api_key": "a key in clear"}),
            422,
        ),
        (json!({"id": "far", "base_url": "http://10.0.0.1/v1"}), 400),
    ] {
        let (is, why) = api.ask("POST", all, Some(asked)).await;
        assert_eq!(is, status, "{why}");
        assert!(!why.to_string().contains("a key in clear"), "{why}");
    }
    let builtin = error(
        StatusCode::FORBIDDEN,
        "the built-in claude-code instance cannot be changed",
    );
    let unknown = error(StatusCode::NOT_FOUND, "unknown provider instance 'nobody'");
    let named = || Some(json!({"label": "Another"}));
    for (method, body) in [("GET", None), ("PATCH", named()), ("DELETE", None)] {
        for (id, refused) in [("claude-code", &builtin), ("nobody", &unknown)] {
            let asked = api.ask(method, &format!("{all}/{id}"), body.clone()).await;
            assert_eq!(asked, *refused, "{method} {id}");
        }
    }

    // Its key is in a vault that nobody opened: it says so, and gives the model that it is kept with.
    let (_, health) = api.get(&format!("{one}/status")).await;
    assert_eq!(health["state"], "auth_required", "{health}");
    assert_eq!(
        api.get(&format!("{one}/models")).await,
        (200, json!([{"id": "big"}]))
    );
    let limits = json!({"provider_id": "mine", "status": "ok", "limits": []});
    assert_eq!(api.get(&format!("{one}/limits")).await, (200, limits));
    let (status, another) = api.ask("PATCH", &one, named()).await;
    assert_eq!((status, &another["label"]), (200, &json!("Another")));
    assert_eq!(another["consents_invalidated"], false);

    // The key is granted to it, and leaves with it: another that takes its name does not read it.
    let phrase = Some(json!({"passphrase": "a long passphrase"}));
    let (_, open) = api.ask("POST", "/api/vault/init", phrase).await;
    let proof = open["unlock_proof"].as_str().unwrap();
    let key = Some(json!({"value": "the key of an engine"}));
    let kept = api
        .prove(proof, "PUT", "/api/vault/secrets/A_KEY", key)
        .await;
    assert_eq!(kept.0, 204, "{}", kept.1);
    let grant = Some(json!({
        "secrets": {"kind": "names", "names": ["A_KEY"]}, "scope": {"kind": "provider", "value": "mine"},
    }));
    let granted = api.prove(proof, "POST", "/api/vault/grants", grant).await;
    assert_eq!(granted.0, 201, "{}", granted.1);
    let (_, models) = api.get(&format!("{one}/models")).await;
    let ids = |of: &Value| {
        json!(of
            .as_array()
            .unwrap()
            .iter()
            .map(|it| &it["id"])
            .collect::<Vec<_>>())
    };
    assert_eq!(ids(&models), json!(["big", "small"]));
    assert_eq!(api.ask("DELETE", &one, None).await, (204, Value::Null));
    assert_eq!(api.get("/api/vault").await.1["grants"], json!([]));
    assert_eq!(api.get(&one).await.0, 404);

    // A draft is tried before it is kept: the verdict is in the body.
    let tried = |url: &str| Some(json!({"kind": "openai_compatible", "base_url": url}));
    let test = format!("{all}/test");
    let (status, verdict) = api.ask("POST", &test, tried("http://127.0.0.1:9/v1")).await;
    assert_eq!((status, &verdict["ok"]), (200, &json!(false)), "{verdict}");
    let (status, verdict) = api.ask("POST", &test, tried("http://10.0.0.1/v1")).await;
    assert_eq!(
        (status, &verdict["health"]["state"]),
        (200, &json!("unreachable"))
    );

    // An agent has a door of its own, and none to these.
    api.who = agent_bearer(Uuid::new_v4());
    assert_eq!(
        api.get("/api/agent/providers").await,
        (200, json!({"providers": []}))
    );
    assert_eq!(api.get(&one).await.0, 403);
    assert_eq!(api.ask("DELETE", &one, None).await.0, 403);
}

/// A project consents to an engine before anything of it goes there, and says who is asked first.
#[tokio::test]
async fn what_may_be_sent_where() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    for (rank, slug) in ["a-project", &project.slug, "a-project"]
        .into_iter()
        .enumerate()
    {
        let sent = json!({"project": slug, "rank": rank}).to_string();
        let key = format!("send:{rank}:it");
        graph.put_llm_setting("journal", &key, &sent).await.unwrap();
    }
    let mut api = Api::new(graph).await;
    let all = "/api/chat/providers";
    let (here, there) = ("http://127.0.0.1:9/v1", "http://127.0.0.1:10/v1");
    for id in ["one", "two"] {
        let engine = json!({"id": id, "kind": "openai_compatible", "base_url": here});
        assert_eq!(api.ask("POST", all, Some(engine)).await.0, 201);
    }
    let of_project = format!("/api/projects/{}/llm-consents", project.slug);
    assert_eq!(api.get(&of_project).await, (200, json!([])));
    let origin = |of: &str| Some(json!({"origin": of}));
    let (seen, one) = ("http://127.0.0.1:9", format!("{of_project}/one"));
    let (status, consent) = api.ask("PUT", &one, origin(seen)).await;
    assert_eq!(
        (status, &consent["valid"]),
        (200, &json!(true)),
        "{consent}"
    );
    assert_eq!(api.get(&of_project).await, (200, json!([consent])));
    let moved = "origin_mismatch: the instance no longer points at the origin you were shown";
    let moved = error(StatusCode::CONFLICT, moved);
    assert_eq!(
        api.ask("PUT", &one, origin("http://127.0.0.1:10")).await,
        moved
    );
    let needless = api
        .ask("PUT", &format!("{of_project}/claude-code"), origin(seen))
        .await;
    assert_eq!(needless.0, 400);
    let nobody = api
        .ask("PUT", "/api/projects/nobody/llm-consents/one", origin(seen))
        .await;
    assert_eq!(
        nobody,
        error(StatusCode::NOT_FOUND, "Project 'nobody' not found")
    );
    let nameless = api.ask("PUT", &of_project, origin(seen)).await;
    assert_eq!(
        nameless,
        error(StatusCode::BAD_REQUEST, "provider_id is required")
    );

    // It is given for where the engine is: elsewhere, it holds no more.
    let elsewhere = Some(json!({"base_url": there}));
    let (_, engine) = api.ask("PATCH", &format!("{all}/one"), elsewhere).await;
    assert_eq!(engine["consents_invalidated"], true);
    assert_eq!(api.get(&of_project).await.1[0]["valid"], false);
    assert_eq!(api.ask("DELETE", &one, None).await, (204, Value::Null));
    let none = error(StatusCode::NOT_FOUND, "no consent to revoke");
    assert_eq!(api.ask("DELETE", &one, None).await, none);
    // One that asks nobody is allowed everywhere, and it is what the opening of a chat goes by.
    let allowed = async |api: &Api| {
        let here = format!("{all}?project_slug={}", project.slug);
        let (_, listing) = api.get(&here).await;
        let engines = listing["providers"].as_array().unwrap().iter();
        let known = |it: &Value| (it["id"].clone(), it["allowed_for_project"] == true);
        engines.map(known).collect::<Vec<_>>()
    };
    let are = |one: bool, two: bool| {
        [("claude-code", true), ("one", one), ("two", two)].map(|(id, is)| (json!(id), is))
    };
    assert_eq!(allowed(&api).await, are(false, false));
    let nobody_is_asked = Some(json!({"auto_consent": true}));
    let two = format!("{all}/two");
    assert_eq!(api.ask("PATCH", &two, nobody_is_asked).await.0, 200);
    assert_eq!(allowed(&api).await, are(false, true));
    let asked_again = Some(json!({"auto_consent": false}));
    assert_eq!(api.ask("PATCH", &two, asked_again).await.0, 200);
    // For the chats of everybody, the account that decides for all; this server names none.
    let outside = "/api/chat/llm-consents";
    assert_eq!(api.get(outside).await, (200, json!([])));
    let (status, why) = api
        .ask("PUT", &format!("{outside}/one"), origin(seen))
        .await;
    assert_eq!(status, 403);
    assert!(
        why["error"]
            .as_str()
            .unwrap()
            .starts_with("deciding_account_missing"),
        "{why}"
    );

    // The pilot of a project is who its chats open with, by its name or by that of a model.
    let names = "/api/chat/model-aliases";
    let quick = json!([{"alias": "quick", "provider": "two", "model": "small"}]);
    assert_eq!(api.get(names).await, (200, json!([])));
    assert_eq!(
        api.ask("PUT", names, Some(quick.clone())).await,
        (200, quick)
    );
    let (roles, listing) = (
        format!("/api/projects/{}/llm-roles", project.slug),
        format!("{all}?project_slug={}", project.slug),
    );
    assert_eq!(api.get(&roles).await, (200, json!({})));
    for pilot in [
        json!({"provider": "two"}),
        json!({"provider": "claude-code", "alias": "quick"}),
    ] {
        let set = json!({"pilot": pilot});
        assert_eq!(api.ask("PUT", &roles, Some(set.clone())).await, (200, set));
        assert_eq!(api.get(&listing).await.1["default_provider"], "two");
        assert_ne!(api.get(all).await.1["default_provider"], "two");
    }
    let lost = Some(json!({"pilot": {"provider": "two", "alias": "gone"}}));
    let why = "a role goes through an alias that does not exist: 'gone'";
    assert_eq!(
        api.ask("PUT", &roles, lost).await,
        error(StatusCode::BAD_REQUEST, why)
    );
    let nobody = Some(json!({"pilot": {"provider": "nobody"}}));
    assert_eq!(api.ask("PUT", &roles, nobody).await.0, 404);
    let (status, _) = api.ask("PUT", "/api/chat/roles", Some(json!({}))).await;
    assert_eq!(
        (status, api.get("/api/chat/roles").await),
        (403, (200, json!({})))
    );
    let policy = "/api/chat/model-policy";
    assert_eq!(api.get(policy).await.1["mode"], "off");
    let by_rule = json!({"mode": "shadow", "rules": {"simple": "gone"}});
    assert_eq!(api.ask("PUT", policy, Some(by_rule)).await.0, 400);

    // What was sent, the last first.
    let sent = "/api/chat/send-journal";
    let ranks = |of: (u16, Value)| {
        let sent = of.1["entries"].as_array().unwrap().clone();
        sent.iter()
            .map(|it| it["rank"].as_u64().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(ranks(api.get(sent).await), [2, 1, 0]);
    let theirs = format!("{sent}?project_slug=a-project&limit=1");
    assert_eq!(ranks(api.get(&theirs).await), [2]);
    api.who = agent_bearer(Uuid::new_v4());
    assert_eq!(api.get(sent).await.0, 403);
    assert_eq!(api.ask("PUT", &one, origin(seen)).await.0, 403);
}

/// How much of the choice of an engine is left to PO, among which models, and what it decided.
#[tokio::test]
async fn how_a_conversation_is_routed() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut api = Api::running(graph).await;
    let (of_all, its) = (
        "/api/chat/routing",
        format!("/api/projects/{}/routing", project.slug),
    );
    let is = |of: (u16, Value)| {
        assert_eq!(of.0, 200, "{}", of.1);
        ["mode", "stage", "scope"].map(|what| of.1[what].as_str().unwrap().to_string())
    };
    let nobody_said = ["primary", "shadow", "default"];
    assert_eq!(is(api.get(of_all).await), nobody_said);
    assert_eq!(is(api.get(&its).await), nobody_said);
    let left = |mode: &str| Some(json!({"mode": mode, "stage": "advisory"}));
    let set = api.ask("PUT", of_all, left("executors_only")).await;
    assert_eq!(is(set), ["executors_only", "advisory", "global"]);
    assert_eq!(
        is(api.get(&its).await),
        ["executors_only", "advisory", "global"]
    );
    let set = api.ask("PUT", &its, left("full")).await;
    assert_eq!(is(set), ["full", "advisory", "project"]);
    let (status, why) = api.ask("PUT", &its, left("anything")).await;
    assert_eq!(
        (status, &why["code"]),
        (400, &json!("invalid_routing_mode"))
    );
    let nobody = api
        .ask("PUT", "/api/projects/nobody/routing", left("full"))
        .await;
    assert_eq!(
        nobody,
        error(StatusCode::NOT_FOUND, "Project 'nobody' not found")
    );
    assert_eq!(api.ask("DELETE", &its, None).await, (204, Value::Null));
    assert_eq!(api.ask("DELETE", &its, None).await.0, 404);
    assert_eq!(
        is(api.get(&its).await),
        ["executors_only", "advisory", "global"]
    );

    let page = json!({"items": [], "limit": 50, "offset": 0, "has_more": false});
    let decisions = "/api/chat/routing/decisions";
    assert_eq!(api.get(decisions).await, (200, page));
    let (status, report) = api.get("/api/chat/routing/report").await;
    assert_eq!((status, &report["decisions"]), (200, &json!(0)));

    let mine = "/api/chat/auto-models";
    let every = json!({"models": [], "all_available": true});
    assert_eq!(api.get(mine).await, (200, every));
    let models = json!([{"provider": "one", "model": "small"}]);
    let (status, set) = api.ask("PUT", mine, Some(json!({"models": models}))).await;
    assert_eq!(
        (status, &set),
        (200, &json!({"models": models, "all_available": false}))
    );
    assert_eq!(api.get(mine).await, (200, set));
    let nameless = Some(json!({"models": [{"provider": "one", "model": " "}]}));
    let (status, why) = api.ask("PUT", mine, nameless).await;
    assert_eq!((status, &why["code"]), (400, &json!("invalid_auto_models")));

    // What applies to the sessions of everybody is read by all, and set by the account that decides for them.
    let (status, most) = api.get("/api/chat/delegation-limits").await;
    let same = most["max_live_children"] == most["default_max_live_children"];
    assert!(status == 200 && same, "{most}");
    let (status, tools) = api.get("/api/chat/deferred-tools").await;
    assert_eq!((status, &tools["is_default"]), (200, &json!(true)));
    assert_eq!(tools["tools"], tools["default_tools"]);
    for (of, body) in [
        (
            "/api/chat/delegation-limits",
            json!({"max_live_children": 2}),
        ),
        ("/api/chat/deferred-tools", json!({"tools": []})),
    ] {
        assert_eq!(api.ask("PUT", of, Some(body)).await.0, 403, "{of}");
        assert_eq!(api.ask("DELETE", of, None).await.0, 403, "{of}");
    }
    api.who = agent_bearer(Uuid::new_v4());
    assert_eq!(api.get(decisions).await.0, 403);
    assert_eq!(api.get(mine).await.0, 403);
    assert_eq!(api.ask("PUT", of_all, left("full")).await.0, 403);
}

/// A session writes to the one that opened it and to those that it opened, and to no other.
#[tokio::test]
async fn the_sessions_that_work_together() {
    let graph = Arc::new(MockGraphStore::new());
    let mut parent = test_chat_session(Some("a-project"));
    parent.title = Some("coordinator".into());
    let mut child = test_chat_session(Some("a-project"));
    child.spawned_by = Some(chat::envelope::conversation_spawned_by(parent.id));
    let stranger = test_chat_session(Some("a-project"));
    for session in [&parent, &child, &stranger] {
        graph.create_chat_session(session).await.unwrap();
    }
    let mut api = Api::running(graph).await;
    let (team, message) = ("/api/chat/team", "/api/chat/team/message");
    let write = |says: Value| Some(says);
    let refused = async |api: &Api, says: Value| {
        let (status, why) = api.ask("POST", message, write(says)).await;
        let why = why["error"].as_str().unwrap_or_default();
        (status, why.split(':').next().unwrap().to_string())
    };
    let is = |status: u16, code: &str| (status, code.to_string());
    let hello = json!({"text": "hello"});
    assert_eq!(
        refused(&api, hello.clone()).await,
        is(403, "team_agent_only")
    );
    assert_eq!(api.get(team).await.0, 403);

    api.who = agent_bearer(child.id);
    let (status, mine) = api.get(team).await;
    assert_eq!(status, 200, "{mine}");
    assert_eq!(mine["self"]["session_id"], json!(child.id));
    let coordinator =
        json!({"session_id": parent.id, "name": "coordinator", "is_streaming": false});
    assert_eq!(
        (&mine["parent"], &mine["children"]),
        (&coordinator, &json!([]))
    );
    // The parent is closed: nothing was given, and it is said.
    let (status, sent) = api.ask("POST", message, write(hello)).await;
    assert_eq!((status, &sent["delivered"]), (200, &json!([])), "{sent}");
    assert_eq!(sent["failed"][0]["session_id"], json!(parent.id));
    for (says, code) in [
        (json!({"text": " "}), "team_empty"),
        (
            json!({"text": "hello", "kind": "grant_me_trust"}),
            "team_kind_unknown",
        ),
        (json!({"text": "hello", "to": stranger.id}), "team_no_match"),
    ] {
        assert_eq!(refused(&api, says).await, is(400, code));
    }
    // Who writes is read in the token, and a message widens nothing.
    for more in ["from", "permission_mode", "cwd"] {
        let says = json!({"text": "hello", more: "/"});
        assert_eq!(api.ask("POST", message, write(says)).await.0, 422, "{more}");
    }
    api.who = agent_bearer(parent.id);
    let (_, theirs) = api.get(team).await;
    assert_eq!(theirs["parent"], Value::Null);
    assert_eq!(theirs["children"][0]["session_id"], json!(child.id));
    let up = json!({"text": "open this", "kind": "dispatch_request"});
    assert_eq!(refused(&api, up).await, is(400, "team_no_parent"));
}

/// What the base knows of the conversations is said by a server that runs none.
#[tokio::test]
async fn the_conversations_that_there_are() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let (plan, task) = (test_plan(), test_task());
    graph.create_plan(&plan).await.unwrap();
    graph.create_task(plan.id, &task).await.unwrap();
    let mut parent = test_chat_session(Some(&project.slug));
    parent.title = Some("the parser".into());
    parent.workspace_slug = Some("tools".into());
    parent.add_dirs = Some(vec!["/extra".into()]);
    parent.conversation_id = Some("told".into());
    parent.capabilities = Some(json!({"images": true}).to_string());
    parent.provider_id = Some("deepseek".into());
    parent.routed_by = Some("task".into());
    parent.total_cost_usd = Some(0.5);
    let mut child = test_chat_session(Some(&project.slug));
    child.spawned_by = Some(chat::envelope::conversation_spawned_by(parent.id));
    child.total_cost_usd = Some(0.25);
    child.owner = Some(" ".into());
    let mut other = test_chat_session(None);
    other.owner = Some(Uuid::new_v4().to_string());
    for session in [&parent, &child, &other] {
        graph.create_chat_session(session).await.unwrap();
    }
    let spent = graph.add_chat_session_children_cost(parent.id, 0.25);
    spent.await.unwrap();
    let ended = |seq: i64, says: Value| neo4j::models::ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: parent.id,
        seq,
        event_type: "result".into(),
        data: says.to_string(),
        created_at: chrono::Utc::now(),
    };
    let used = json!({"input_tokens": 30, "output_tokens": 5, "cache_read_tokens": 10});
    let turns = vec![
        ended(2, json!({"type": "result", "model": "m", "usage": used})),
        ended(4, json!({"type": "result"})),
    ];
    graph.store_chat_events(parent.id, turns).await.unwrap();
    let mut api = Api::new(graph).await;

    let all = "/api/chat/sessions";
    let ids = |page: &Value| -> Vec<Value> {
        let items = page["items"].as_array().unwrap().iter();
        items.map(|it| it["id"].clone()).collect()
    };
    // The last one first, and those that a conversation opened when they are asked for.
    let page = api.get(all).await.1;
    assert_eq!(ids(&page), [json!(other.id), json!(parent.id)]);
    let page = api
        .get(&format!("{all}?include_detached=true&limit=2"))
        .await
        .1;
    assert_eq!(ids(&page), [json!(other.id), json!(child.id)]);
    assert_eq!(
        (&page["total"], &page["has_more"]),
        (&json!(3), &json!(true))
    );
    let of_project = format!("{all}?project_slug={}", project.slug);
    assert_eq!(ids(&api.get(&of_project).await.1), [json!(parent.id)]);
    assert_eq!(api.get(&format!("{all}?limit=101")).await.0, 400);
    // The empty fields that are not said are left out: what costs, what it can do, what it does.
    let whole = json!({
        "id": other.id, "cli_session_id": null, "project_slug": null, "workspace_slug": null,
        "cwd": "/tmp/test", "title": null, "model": "claude-opus-4-6", "message_count": 0,
        "created_at": other.created_at.to_rfc3339(), "updated_at": other.updated_at.to_rfc3339(),
        "total_cost_usd": null, "conversation_id": null, "preview": null,
        "permission_mode": null, "add_dirs": null, "has_owner": true,
    });
    assert_eq!(page["items"][0], whole);

    // One of them says it all.
    let one = |id: Uuid| format!("{all}/{id}");
    let mut whole = json!({
        "id": parent.id, "cli_session_id": null, "project_slug": project.slug,
        "workspace_slug": "tools", "cwd": "/tmp/test", "title": "the parser",
        "model": "claude-opus-4-6", "message_count": 0, "provider_id": "deepseek",
        "created_at": parent.created_at.to_rfc3339(),
        "updated_at": parent.updated_at.to_rfc3339(), "total_cost_usd": 0.5,
        "children_cost_usd": 0.25, "aggregated_cost_usd": 0.75, "conversation_id": "told",
        "preview": null, "permission_mode": null, "add_dirs": ["/extra"],
        "capabilities": {"images": true}, "routed_by": "task", "has_owner": false,
    });
    assert_eq!(api.get(&one(parent.id)).await, (200, whole.clone()));
    let nobody = Uuid::new_v4();
    let none = error(
        StatusCode::NOT_FOUND,
        &format!("Session {nobody} not found"),
    );
    assert_eq!(api.get(&one(nobody)).await, none);

    // It is linked to a task by hand, and to its plan by an agent.
    let link = format!("{}/associate", one(parent.id));
    let to = json!({"entity_type": "Task", "entity_id": task.id});
    let linked = api.ask("POST", &link, Some(to)).await;
    let says = json!({
        "created": true, "session_id": parent.id, "entity_type": "Task", "entity_id": task.id,
        "source": "manual",
    });
    assert_eq!(linked, (200, says));
    let to = json!({"entity_type": "Plan", "entity_id": plan.id, "source": "auto"});
    assert_eq!(api.ask("POST", &link, Some(to.clone())).await.0, 200);
    let why = "Invalid entity_type 'Note', must be 'Plan' or 'Task'";
    let to_note = json!({"entity_type": "Note", "entity_id": nobody});
    let refused = api.ask("POST", &link, Some(to_note)).await;
    assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    let to_none = json!({"entity_type": "Plan", "entity_id": nobody});
    let refused = api.ask("POST", &link, Some(to_none)).await;
    let why = format!("Plan {nobody} not found");
    assert_eq!(refused, error(StatusCode::NOT_FOUND, &why));
    let link = format!("{}/associate", one(nobody));
    assert_eq!(api.ask("POST", &link, Some(to)).await, none);
    whole["linked_plans"] = json!([{"id": plan.id, "title": plan.title, "source": "auto"}]);
    whole["linked_tasks"] = json!([{"id": task.id, "title": task.title, "source": "manual"}]);
    assert_eq!(api.get(&one(parent.id)).await, (200, whole.clone()));
    // Those of a plan, and of a task, by two ways each.
    for asked in [
        format!("plan_id={}", plan.id),
        format!("task_id={}", task.id),
    ] {
        let page = api.get(&format!("{all}?{asked}")).await.1;
        assert_eq!(
            (&page["total"], ids(&page)),
            (&json!(1), vec![json!(parent.id)])
        );
        let shown = &page["items"][0];
        for links in ["linked_plans", "linked_tasks"] {
            assert_eq!(shown[links], whole[links], "{asked}");
        }
    }
    for (of, source) in [
        (format!("/api/plans/{}/sessions", plan.id), "auto"),
        (format!("/api/tasks/{}/sessions", task.id), "manual"),
    ] {
        let (status, those) = api.get(&of).await;
        assert_eq!((status, those.as_array().unwrap().len()), (200, 1));
        assert_eq!(those[0]["session"]["id"], json!(parent.id));
        assert_eq!(those[0]["source"], source);
    }
    let of_a_run = format!("/api/chat/runs/{nobody}");
    assert_eq!(
        api.get(&format!("{of_a_run}/sessions")).await,
        (200, json!([]))
    );
    let (status, costs) = api.get(&format!("{of_a_run}/costs")).await;
    assert_eq!((status, costs.is_object()), (200, true), "{costs}");

    // Those that it opened, and what each cost.
    let (status, children) = api.get(&format!("{}/children", one(parent.id))).await;
    assert_eq!((status, children.as_array().unwrap().len()), (200, 1));
    let opened = json!({
        "type": "conversation", "parent_session_id": parent.id,
    });
    assert_eq!(
        (&children[0]["id"], &children[0]["spawned_by"]),
        (&json!(child.id), &opened)
    );
    assert_eq!(children[0]["has_owner"], json!(false));
    let (status, tree) = api.get(&format!("{}/tree", one(parent.id))).await;
    let branch = |rank: usize, field: &str| tree[rank][field].clone();
    assert_eq!((status, tree.as_array().unwrap().len()), (200, 2), "{tree}");
    let costs = [branch(0, "cost_usd"), branch(0, "subtree_cost_usd")];
    assert_eq!(costs, [json!(0.5), json!(0.75)]);
    let root = ["provider_id", "routed_by", "status", "depth"].map(|field| branch(0, field));
    assert_eq!(
        root,
        [json!("deepseek"), json!("task"), json!("closed"), json!(0)]
    );
    assert_eq!(branch(1, "parent_session_id"), json!(parent.id));
    let (status, usage) = api.get(&format!("{}/usage", one(parent.id))).await;
    let read = json!({
        "turns": 2, "turns_with_usage": 1, "input_tokens": 30, "output_tokens": 5,
        "cache_read_tokens": 10, "cache_creation_tokens": null, "reasoning_tokens": null,
        "cache_hit_ratio": 0.25,
        "by_turn": [{
            "seq": 2, "model": "m", "input_tokens": 30, "output_tokens": 5,
            "cache_read_tokens": 10, "cache_creation_tokens": null, "reasoning_tokens": null,
            "cache_hit_ratio": 0.25,
        }],
    });
    assert_eq!((status, usage), (200, read));
    for of in ["children", "tree", "usage", "discussed"] {
        let of_nobody = format!("{}/{of}", one(nobody));
        assert_eq!(api.get(&of_nobody).await, none, "{of}");
    }

    // What it talks about.
    let discussed = format!("{}/discussed", one(parent.id));
    let says = json!({"entities": [{"entity_type": "File", "entity_id": "src/lib.rs"}]});
    let told = api.ask("POST", &discussed, Some(says)).await;
    assert_eq!(told, (200, json!({"created": 1})));
    let told = api
        .ask("POST", &discussed, Some(json!({"entities": []})))
        .await;
    assert_eq!(told, (200, json!({"created": 0})));
    let in_project = format!("{discussed}?project_id={}", project.id);
    assert_eq!(api.get(&in_project).await, (200, json!([])));

    // Nothing runs here.
    let (status, now) = api.get("/api/chat/live-activity").await;
    assert_eq!((status, &now["sessions"]), (200, &json!({})));
    assert!(now["generated_at"].is_string());
    let nothing = json!({"closed": false, "reason": "no live chat manager"});
    let closed = api
        .ask("POST", &format!("{}/close", one(other.id)), None)
        .await;
    assert_eq!(closed, (200, nothing));

    api.since();
    let named = json!({"title": "the lexer"});
    let (status, renamed) = api.ask("PATCH", &one(parent.id), Some(named.clone())).await;
    assert_eq!((status, &renamed["title"]), (200, &named["title"]));
    api.told("chat_session", "updated", &json!(parent.id), named, None);
    let refused = api.ask("PATCH", &one(nobody), Some(json!({}))).await;
    assert_eq!(refused, none);
    let gone = api.ask("DELETE", &one(other.id), None).await;
    assert_eq!(gone, (200, json!({"deleted": true})));
    api.told(
        "chat_session",
        "deleted",
        &json!(other.id),
        Value::Null,
        None,
    );
    let gone = api.ask("DELETE", &one(nobody), None).await;
    assert_eq!(gone, none);
}

/// What needs a conversation that runs is refused as such by a server that runs none, and nothing is written.
#[tokio::test]
async fn a_server_that_runs_no_conversation() {
    let graph = Arc::new(MockGraphStore::new());
    let session = test_chat_session(None);
    graph.create_chat_session(&session).await.unwrap();
    let api = Api::new(graph).await;
    let one = format!("/api/chat/sessions/{}", session.id);
    let hello = json!({"message": "hello", "cwd": "/tmp"});
    let none = error(
        StatusCode::NOT_IMPLEMENTED,
        "the chat is not enabled on this server",
    );
    for (method, uri, says) in [
        ("POST", "/api/chat/sessions".to_string(), Some(hello)),
        ("GET", format!("{one}/messages"), None),
        (
            "POST",
            format!("{one}/messages"),
            Some(json!({"content": "hello"})),
        ),
        (
            "POST",
            format!("{one}/permissions/asked"),
            Some(json!({"allow": true})),
        ),
        ("POST", format!("{one}/interrupt"), Some(json!({}))),
        ("POST", format!("{one}/cancel-tools"), None),
        ("POST", format!("{one}/cancel-task/one"), None),
        ("GET", format!("{one}/background-tasks"), None),
        ("PUT", format!("{one}/routing"), Some(json!({}))),
        (
            "PUT",
            format!("{one}/effort"),
            Some(json!({"effort": null})),
        ),
        (
            "POST",
            format!("{one}/switch-provider"),
            Some(json!({"provider": "deepseek", "message": "go on"})),
        ),
        ("GET", "/api/chat/search?q=parser".to_string(), None),
        ("GET", "/api/chat/config".to_string(), None),
        ("PATCH", "/api/chat/config".to_string(), Some(json!({}))),
        ("GET", "/api/chat/config/permissions".to_string(), None),
        (
            "PUT",
            "/api/chat/config/permissions".to_string(),
            Some(json!({"mode": "default"})),
        ),
        ("GET", "/api/chat/permission-rules".to_string(), None),
    ] {
        assert_eq!(api.ask(method, &uri, says).await, none, "{method} {uri}");
    }
    // The models are shown before one signs in.
    let (status, models) = api.get("/api/chat/models").await;
    assert_eq!((status, models[0]["id"].is_string()), (200, true));
}

/// What a conversation is about, and in what role.
#[tokio::test]
async fn what_a_conversation_is_anchored_on() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let session = test_chat_session(Some(&project.slug));
    graph.create_chat_session(&session).await.unwrap();
    let mut api = Api::new(graph).await;
    let all = format!("/api/chat/sessions/{}/anchors", session.id);
    let empty = json!({"session_id": session.id, "version": 0, "anchors": []});
    assert_eq!(api.get(&all).await, (200, empty));

    let on = json!({"target_type": "file", "target_id": "src/lib.rs", "snapshot_name": "lib.rs"});
    let (status, placed) = api.ask("POST", &all, Some(on.clone())).await;
    assert_eq!(status, 201, "{placed}");
    let anchor = &placed["anchor"];
    let id = anchor["id"].clone();
    let says = ["target_type", "target_id", "snapshot_name", "by", "state"];
    assert_eq!(
        says.map(|field| anchor[field].clone()),
        ["file", "src/lib.rs", "lib.rs", "user", "live"].map(Value::from)
    );
    assert_eq!(anchor["roles"], json!(["mention"]));
    let changed = ["created", "changed", "version"].map(|field| placed[field].clone());
    assert_eq!(changed, [json!(true), json!(true), json!(1)]);
    let payload = json!({"anchors": {
        "change": "added", "anchor_id": id, "target_type": "file", "target_id": "src/lib.rs",
        "roles": ["mention"], "state": "live", "by": "user", "version": 1,
    }});
    api.told("chat_session", "updated", &json!(session.id), payload, None);
    // What is so already changes nothing.
    let (status, again) = api.ask("POST", &all, Some(on)).await;
    assert_eq!(
        (status, &again["changed"], &again["version"]),
        (200, &json!(false), &json!(1))
    );
    assert!(api.since().is_empty());

    let one = format!("{all}/{}", id.as_str().unwrap());
    let promote = |version: u64| json!({"action": "promote", "role": "focus", "version": version});
    let (status, now) = api.ask("PATCH", &one, Some(promote(1))).await;
    assert_eq!(
        (status, &now["anchor"]["roles"]),
        (200, &json!(["focus", "mention"])),
        "{now}"
    );
    // Whoever read the one before starts again from what it is now.
    let (status, late) = api.ask("PATCH", &one, Some(promote(1))).await;
    assert_eq!(
        (status, &late["code"]),
        (409, &json!("anchor_version_conflict"))
    );
    assert_eq!(late["current"]["version"], json!(2));
    for (says, why) in [
        (
            json!({"action": "whim", "role": "focus"}),
            "unknown action `whim` (expected promote or demote)",
        ),
        (
            json!({"action": "promote", "role": "whim"}),
            "unknown role `whim` (expected focus, mention or origin)",
        ),
    ] {
        let refused = api.ask("PATCH", &one, Some(says)).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }
    let whim = json!({"target_type": "whim", "target_id": "x"});
    let (status, refused) = api.ask("POST", &all, Some(whim)).await;
    let why = refused["error"].as_str().unwrap_or_default();
    assert!(
        status == 400 && why.starts_with("unknown target_type `whim` (expected one of file, "),
        "{refused}"
    );

    // The conversations that are about a file.
    let on = "/api/chat/anchored-sessions?target_type=file&target_id=src/lib.rs";
    let (status, those) = api.get(on).await;
    assert_eq!(status, 200, "{those}");
    let items = those["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["session"]["id"], json!(session.id));
    assert_eq!(items[0]["anchor"]["id"], id);
    assert!(those.get("next_cursor").is_none(), "{those}");
    for (more, why) in [
        ("limit=0", "limit must be between 1 and 100"),
        ("cursor=x", "invalid cursor"),
        ("state=whim", "unknown anchor state `whim`"),
    ] {
        let refused = api.get(&format!("{on}&{more}")).await;
        assert_eq!(refused, error(StatusCode::BAD_REQUEST, why));
    }

    let (status, removed) = api.ask("DELETE", &format!("{one}?version=2"), None).await;
    assert_eq!((status, &removed["version"]), (200, &json!(3)), "{removed}");
    assert_eq!(api.get(&all).await.1["anchors"], json!([]));
    assert_eq!(api.ask("DELETE", &one, None).await.0, 404);
    let nobody = Uuid::new_v4();
    let of_nobody = format!("/api/chat/sessions/{nobody}/anchors");
    let none = format!("Session {nobody} not found");
    assert_eq!(
        api.get(&of_nobody).await,
        error(StatusCode::NOT_FOUND, &none)
    );
}

/// How a conversation starts, by a person; no file keeps it here.
#[tokio::test]
async fn how_the_chat_is_set() {
    let mut api = Api::running(Arc::new(MockGraphStore::new())).await;
    let (of_all, may) = ("/api/chat/config", "/api/chat/config/permissions");
    let (status, set) = api.get(of_all).await;
    assert_eq!(status, 200, "{set}");
    let model = set["default_model"].clone();
    assert!(model.is_string());
    let whole = |mode: &str, allowed: Value, path: Value| {
        json!({
            "mode": mode, "allowed_tools": allowed, "disallowed_tools": [],
            "default_model": model, "process_path": path, "claude_cli_path": null,
            "auto_update_cli": set["auto_update_cli"], "auto_update_app": set["auto_update_app"],
        })
    };
    let (mode, tools) = (set["mode"].as_str().unwrap(), &set["allowed_tools"]);
    let as_it_is = whole(mode, tools.clone(), set["process_path"].clone());
    assert_eq!(set, as_it_is);

    let edits = json!({"mode": "acceptEdits", "allowed_tools": ["Read"], "disallowed_tools": []});
    let now = api.ask("PUT", may, Some(edits.clone())).await;
    assert_eq!(now, (200, edits.clone()));
    let mut with_its_model = edits;
    with_its_model["default_model"] = model.clone();
    assert_eq!(api.get(may).await, (200, with_its_model));
    let whim = json!({"mode": "whim"});
    for (method, uri) in [("PUT", may), ("PATCH", of_all)] {
        let (status, refused) = api.ask(method, uri, Some(whim.clone())).await;
        let why = refused["error"].as_str().unwrap_or_default();
        assert_eq!(status, 400, "{refused}");
        assert!(why.starts_with("Invalid permission mode 'whim'."), "{why}");
    }
    // What is not said does not change, and an empty path is none.
    let some = json!({"mode": "plan", "process_path": "/usr/bin"});
    let now = api.ask("PATCH", of_all, Some(some)).await;
    let set = whole("plan", json!(["Read"]), json!("/usr/bin"));
    assert_eq!(now, (200, set));
    let none = json!({"process_path": ""});
    let now = api.ask("PATCH", of_all, Some(none)).await;
    let set = whole("plan", json!(["Read"]), Value::Null);
    assert_eq!(now, (200, set));

    // How hard the models were told to think, and what a person allowed for good.
    let (status, stalls) = api.get("/api/chat/effort/stalls").await;
    assert_eq!((status, stalls.is_object()), (200, true), "{stalls}");
    let rules = "/api/chat/permission-rules";
    let kept = json!({"enabled": true, "rules": []});
    assert_eq!(api.get(rules).await, (200, kept));
    let nothing = Uuid::new_v4();
    let gone = api.ask("DELETE", &format!("{rules}/{nothing}"), None).await;
    let why = format!("no lasting permission rule {nothing}");
    assert_eq!(gone, error(StatusCode::NOT_FOUND, &why));

    // An agent sets nothing of it, and does not read what a person allowed.
    api.who = agent_bearer(Uuid::new_v4());
    let trust = json!({"mode": "bypassPermissions"});
    for (method, uri) in [("PUT", may), ("PATCH", of_all)] {
        let refused = api.ask(method, uri, Some(trust.clone())).await;
        assert_eq!(refused.0, 403, "{method} {uri}");
    }
    assert_eq!(api.get(rules).await.0, 403);
}

// ============================================================================
// Who asks
// ============================================================================

/// The browser of somebody who has yet to sign in: it keeps the cookie that it is given, and sends no token but `who`.
#[derive(Clone)]
struct Browser {
    app: Router,
    cookie: String,
    /// The cookie of a sign-in that is under way with an account elsewhere.
    begun: String,
    /// The last cookie, with what the browser is told of it.
    given: String,
    who: String,
    /// Where the last answer sends it, and the session of the tools that it opened.
    sent_to: String,
    session: String,
}

impl Browser {
    /// On a server whose accounts are those of `auth`.
    async fn on(graph: &Arc<MockGraphStore>, auth: Option<AuthConfig>) -> Self {
        Self::on_one_that_is_set(graph, auth, |_| ()).await
    }

    async fn on_one_that_is_set(
        graph: &Arc<MockGraphStore>,
        auth: Option<AuthConfig>,
        set: impl FnOnce(&mut api::handlers::ServerState),
    ) -> Self {
        let state = mock_app_state_with_graph(graph.clone());
        let mut state = test_helpers::server_state_with(state, None, auth).await;
        set(Arc::get_mut(&mut state).unwrap());
        Self {
            app: api::routes::create_router(state),
            cookie: String::new(),
            begun: String::new(),
            given: String::new(),
            who: String::new(),
            sent_to: String::new(),
            session: String::new(),
        }
    }

    async fn asks(&mut self, method: &str, uri: &str, says: Option<Value>) -> (u16, Value) {
        let request = test_helpers::asks(&self.who, method, uri, says.as_ref());
        self.sends(request).await
    }

    async fn sends(&mut self, mut request: Request<Body>) -> (u16, Value) {
        let cookies = [&self.cookie, &self.begun].map(String::as_str).join("; ");
        let cookies = cookies.trim_matches([';', ' ']).parse().unwrap();
        request.headers_mut().insert("cookie", cookies);
        let answer = self.app.clone().oneshot(request).await.unwrap();
        let told = |name: &str| {
            let told = answer.headers().get(name);
            told.map(|it| it.to_str().unwrap().to_string())
        };
        for given in answer.headers().get_all("set-cookie") {
            let given = given.to_str().unwrap().to_string();
            let kept = given.split(';').next().unwrap().to_string();
            if kept.starts_with("sign_in=") {
                self.begun = kept;
            } else {
                (self.cookie, self.given) = (kept, given);
            }
        }
        self.sent_to = told("location").unwrap_or_default();
        self.session = told("mcp-session-id").unwrap_or(std::mem::take(&mut self.session));
        let status = answer.status().as_u16();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        let body = body.unwrap();
        let text = || Value::from(String::from_utf8_lossy(&body).into_owned());
        let said = match body.is_empty() {
            true => Value::Null,
            false => serde_json::from_slice(&body).unwrap_or_else(|_| text()),
        };
        (status, said)
    }

    /// As a form of a page is sent.
    async fn fills(&mut self, uri: &str, says: &[(&str, &str)]) -> (u16, Value) {
        let form = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(says)
            .finish();
        let request = Request::post(uri)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(Body::from(form));
        self.sends(request.unwrap()).await
    }

    /// A message of MCP, in the session that `initialize` opened.
    async fn calls(&mut self, method: &str, params: Value) -> (u16, Value) {
        let says = json!({"jsonrpc": "2.0", "id": 7, "method": method, "params": params});
        let mut request = test_helpers::asks(&self.who, "POST", "/mcp", Some(&says));
        if !self.session.is_empty() {
            let session = self.session.parse().unwrap();
            request.headers_mut().insert("mcp-session-id", session);
        }
        self.sends(request).await
    }

    /// Calls a tool: whether it failed, and what it says.
    async fn uses(&mut self, tool: &str, asked: Value) -> (bool, String) {
        let asked = json!({"name": tool, "arguments": asked});
        let (status, says) = self.calls("tools/call", asked).await;
        assert_eq!(status, 200, "{says}");
        let done = &says["result"];
        let text = done["content"][0]["text"].as_str();
        let text = text.unwrap_or_else(|| panic!("{says}")).to_string();
        (done["isError"].as_bool().unwrap_or(false), text)
    }

    /// Signs in, and asks with the token that comes with it.
    async fn signs_in(&mut self, email: &str) -> Value {
        let says = json!({"email": email, "password": PASSWORD});
        let (status, says) = self.asks("POST", "/auth/login", Some(says)).await;
        assert_eq!(status, 200, "{email}: {says}");
        self.who = format!("Bearer {}", says["token"].as_str().unwrap());
        says["user"].clone()
    }
}

const PASSWORD: &str = "correct horse battery";

/// One signs in with a password, and whoever comes can have an account. That of [`ROOT_EMAIL`] decides for everybody.
fn with_passwords() -> AuthConfig {
    let root = RootAccountConfig {
        email: ROOT_EMAIL.into(),
        name: "Root".into(),
        password_hash: bcrypt::hash(PASSWORD, 4).unwrap(),
    };
    AuthConfig {
        root_account: Some(root),
        allow_registration: true,
        ..test_auth_config()
    }
}

#[tokio::test]
async fn signing_in_with_a_password() {
    let graph = Arc::new(MockGraphStore::new());
    let mut browser = Browser::on(&graph, Some(with_passwords())).await;
    let ways = json!({
        "auth_required": true, "allow_registration": true, "has_deciding_account": true,
        "providers": [
            {"id": "password", "name": "Email & Password", "type": "password"},
            {"id": "oidc", "name": "Google", "type": "oidc", "native": false, "needs_http": true},
        ],
    });
    assert_eq!(
        browser.asks("GET", "/auth/providers", None).await,
        (200, ways)
    );

    // The account of the settings.
    let root = browser.signs_in(ROOT_EMAIL).await;
    let id = Uuid::new_v5(&Uuid::NAMESPACE_URL, ROOT_EMAIL.as_bytes());
    let says = json!({
        "id": id, "email": ROOT_EMAIL, "name": "Root", "picture_url": null, "is_root": true,
    });
    assert_eq!(root, says);
    assert_eq!(browser.asks("GET", "/auth/me", None).await, (200, says));
    let told = "; HttpOnly; SameSite=Lax; Path=/; Max-Age=604800";
    assert_eq!(browser.given, format!("{}{told}", browser.cookie));
    assert!(browser.cookie.starts_with("refresh_token="));

    // Nobody learns who has an account.
    let no = error(StatusCode::UNAUTHORIZED, "Invalid email or password");
    let log_in = |email: &str, password: &str| Some(json!({"email": email, "password": password}));
    for (email, password) in [(ROOT_EMAIL, "not that"), ("nobody@example.com", PASSWORD)] {
        let refused = browser.asks("POST", "/auth/login", log_in(email, password));
        assert_eq!(refused.await, no);
    }

    let new = |email: &str, password: &str, name: &str| {
        Some(json!({"email": email, "password": password, "name": name}))
    };
    let decides = "This address belongs to the account that decides for everyone on this server: it signs in with the \
                   method configured here, not by registering";
    let short = "Password must be at least 8 characters";
    for (asked, status, why) in [
        (
            new("ada@example.com", PASSWORD, " "),
            400,
            "Name is required",
        ),
        (new("ada", PASSWORD, "Ada"), 400, "Invalid email format"),
        (new("ada@example.com", "short", "Ada"), 400, short),
        (new("Root@FFS.holdings", PASSWORD, "Ada"), 409, decides),
    ] {
        let refused = browser.asks("POST", "/auth/register", asked).await;
        assert_eq!(refused, (status, json!({"error": why})));
    }
    let asked = new(" Ada@Example.com", PASSWORD, " Ada ");
    let (status, ada) = browser.asks("POST", "/auth/register", asked).await;
    assert_eq!(status, 200, "{ada}");
    let ada = &ada["user"];
    let says = json!({
        "id": ada["id"], "email": "ada@example.com", "name": "Ada", "picture_url": null, "is_root": false,
    });
    assert_eq!(*ada, says);

    // An address is the same however it is typed, and those of before are kept as they were.
    assert_eq!(browser.signs_in("ADA@example.com ").await, says);
    let hash = bcrypt::hash(PASSWORD, 4).unwrap();
    let kept = graph.create_password_user("Old@Example.com", "Old", &hash);
    kept.await.unwrap();
    assert_eq!(browser.signs_in("Old@Example.com").await["name"], "Old");
    let taken = error(
        StatusCode::CONFLICT,
        "An account with this email already exists",
    );
    for email in ["ada@EXAMPLE.com", "Old@Example.com"] {
        let again = new(email, PASSWORD, "Another");
        assert_eq!(browser.asks("POST", "/auth/register", again).await, taken);
    }
}

#[tokio::test]
async fn how_one_signs_in_is_what_the_settings_say() {
    let graph = Arc::new(MockGraphStore::new());
    let (new, log_in) = ("/auth/register", "/auth/login");
    let ada = json!({"email": "ada@example.com", "password": PASSWORD, "name": "Ada"});
    let ada = Some(ada);

    // Nobody signs in to a server that one person uses.
    let mut alone = Browser::on(&graph, None).await;
    let says = json!({
        "auth_required": false, "providers": [], "allow_registration": false, "has_deciding_account": true,
    });
    assert_eq!(
        alone.asks("GET", "/auth/providers", None).await,
        (200, says)
    );
    let none = error(StatusCode::FORBIDDEN, "Authentication not configured");
    for uri in [new, log_in, "/auth/refresh"] {
        assert_eq!(alone.asks("POST", uri, ada.clone()).await, none, "{uri}");
    }
    let out = alone.asks("POST", "/auth/logout", None).await;
    assert_eq!(out, (204, Value::Null));
    let (status, ticket) = alone.asks("POST", "/auth/ws-ticket", None).await;
    assert!(status == 200 && ticket["ticket"].is_string(), "{ticket}");

    // With an account elsewhere only.
    let mut elsewhere = Browser::on(&graph, Some(test_auth_config())).await;
    let closed = error(StatusCode::FORBIDDEN, "Registration is disabled");
    assert_eq!(elsewhere.asks("POST", new, ada.clone()).await, closed);
    let no = "Password authentication is not configured";
    let refused = elsewhere.asks("POST", log_in, ada.clone()).await;
    assert_eq!(refused, error(StatusCode::FORBIDDEN, no));

    // Whoever can register can come back.
    let open = AuthConfig {
        allow_registration: true,
        ..test_auth_config()
    };
    let mut open = Browser::on(&graph, Some(open)).await;
    assert_eq!(open.asks("POST", new, ada.clone()).await.0, 200);
    let user = open.signs_in("ada@example.com").await;
    let (_, ways) = open.asks("GET", "/auth/providers", None).await;
    assert_eq!(ways["providers"][0]["id"], "password");
    assert_eq!(ways["has_deciding_account"], false);

    // The account that decides signs in elsewhere: who has its address here is not it.
    let named = AuthConfig {
        root_email: Some("Ada@example.com".into()),
        ..with_passwords()
    };
    let mut named = Browser::on(&graph, Some(named)).await;
    let refused = named.asks("POST", log_in, ada.clone()).await;
    let no = error(StatusCode::UNAUTHORIZED, "Invalid email or password");
    assert_eq!(refused, no);

    // Those that the settings no longer let in.
    let others = AuthConfig {
        allowed_email_domain: Some("ffs.holdings".into()),
        ..with_passwords()
    };
    let mut others = Browser::on(&graph, Some(others)).await;
    let no = error(StatusCode::FORBIDDEN, "Email not allowed by server policy");
    let bob = json!({"email": "bob@example.com", "password": PASSWORD, "name": "Bob"});
    assert_eq!(others.asks("POST", log_in, ada).await, no);
    assert_eq!(others.asks("POST", new, Some(bob)).await, no);
    others.cookie = open.cookie.clone();
    assert_eq!(others.asks("POST", "/auth/ws-ticket", None).await, no);
    assert_eq!(others.asks("POST", "/auth/refresh", None).await, no);
    assert_eq!(others.signs_in(ROOT_EMAIL).await["is_root"], true);
    assert_eq!(user["is_root"], false);
}

#[tokio::test]
async fn what_stands_for_whoever_signed_in() {
    let graph = Arc::new(MockGraphStore::new());
    let mut browser = Browser::on(&graph, Some(with_passwords())).await;
    let mut stranger = browser.clone();
    browser.signs_in(ROOT_EMAIL).await;

    // The cookie gives another token, and another cookie: it is good once, even for two at the same time.
    let renew = "/auth/refresh";
    let (mut one, mut other) = (browser.clone(), browser.clone());
    let both = tokio::join!(
        one.asks("POST", renew, None),
        other.asks("POST", renew, None)
    );
    let used = error(StatusCode::UNAUTHORIZED, "Invalid or expired refresh token");
    let (renewed, mut who) = match both {
        ((200, renewed), refused) if refused == used => (renewed, one),
        (refused, (200, renewed)) if refused == used => (renewed, other),
        both => panic!("{both:?}"),
    };
    assert_ne!(who.cookie, browser.cookie);
    who.who = format!("Bearer {}", renewed["token"].as_str().unwrap());
    let (status, me) = who.asks("GET", "/auth/me", None).await;
    assert_eq!((status, &me["email"]), (200, &json!(ROOT_EMAIL)));
    assert_eq!(browser.asks("POST", renew, None).await, used);
    let none = error(StatusCode::UNAUTHORIZED, "No refresh token cookie");
    assert_eq!(stranger.asks("POST", renew, None).await, none);

    // What opens a socket: for the cookie, or for the token of a client that is at another address.
    let ticket = "/auth/ws-ticket";
    let (status, given) = who.asks("POST", ticket, None).await;
    assert!(status == 200 && given["ticket"].is_string(), "{given}");
    let (status, given) = browser.asks("POST", ticket, None).await;
    assert!(status == 200 && given["ticket"].is_string(), "{given}");
    let nobody = "No refresh_token cookie or Authorization Bearer — cannot issue WS ticket";
    let refused = stranger.asks("POST", ticket, None).await;
    assert_eq!(refused, error(StatusCode::UNAUTHORIZED, nobody));
    stranger.who = agent_bearer(Uuid::new_v4());
    let agent = "an agent session token cannot open a WebSocket";
    let refused = stranger.asks("POST", ticket, None).await;
    assert_eq!(refused, error(StatusCode::FORBIDDEN, agent));

    // Out: the browser forgets the cookie, and a copy of it opens nothing.
    let (out, copy) = ("/auth/logout", who.clone());
    assert_eq!(who.asks("POST", out, None).await, (204, Value::Null));
    let forgotten = "refresh_token=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0";
    assert_eq!(who.given, forgotten);
    assert_eq!(copy.clone().asks("POST", renew, None).await, used);
    assert_eq!(who.asks("POST", out, None).await, (204, Value::Null));
    // What could not be revoked still opens a session to whoever has a copy: it is said, and the browser forgets it all
    // the same.
    who.signs_in(ROOT_EMAIL).await;
    let mut copy = who.clone();
    graph.fail_revocations.store(true, Ordering::SeqCst);
    let failed = error(StatusCode::INTERNAL_SERVER_ERROR, "Internal server error");
    assert_eq!(who.asks("POST", out, None).await, failed);
    assert_eq!(who.given, forgotten);
    assert_eq!(copy.asks("POST", renew, None).await.0, 200);
}

/// Another server, where people have an account. The code `good` is that of whoever it `says`; it is away until then.
struct Provider {
    at: String,
    says: Kept,
    /// The last form that it was sent.
    asked: Kept,
}

type Kept = Arc<std::sync::Mutex<Value>>;

impl Provider {
    async fn new() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        let (says, asked) = <(Kept, Kept)>::default();

        let (who, place) = (says.clone(), at.clone());
        let where_to_ask = move || async move {
            let there = !who.lock().unwrap().is_null();
            let places = json!({
                "authorization_endpoint": format!("{place}/authorize?tenant=us"),
                "token_endpoint": format!("{place}/token"),
                "userinfo_endpoint": format!("{place}/userinfo"),
            });
            there
                .then_some(Json(places))
                .ok_or(StatusCode::SERVICE_UNAVAILABLE)
        };
        let heard = asked.clone();
        let token = move |form: String| async move {
            let form: serde_json::Map<String, Value> = url::form_urlencoded::parse(form.as_bytes())
                .map(|(name, value)| (name.into(), value.into()))
                .collect();
            let good = form["code"] == "good";
            *heard.lock().unwrap() = form.into();
            match good {
                true => Ok(Json(json!({"access_token": "theirs"}))),
                false => Err((StatusCode::BAD_REQUEST, "that code is not good".to_string())),
            }
        };
        let who = says.clone();
        let userinfo = move |headers: axum::http::HeaderMap| async move {
            assert_eq!(headers["authorization"], "Bearer theirs");
            Json(who.lock().unwrap().clone())
        };
        let app = Router::new()
            .route("/known", get(where_to_ask))
            .route("/token", post(token))
            .route("/userinfo", get(userinfo));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { at, says, asked }
    }

    fn says(&self, who: Value) {
        *self.says.lock().unwrap() = who;
    }

    /// Where it is asked is not in the settings: only where to learn it.
    fn settings(&self) -> AuthConfig {
        let provider = OidcConfig {
            provider_key: None,
            provider_name: "Okta".into(),
            discovery_url: Some(format!("{}/known", self.at)),
            auth_endpoint: None,
            token_endpoint: None,
            userinfo_endpoint: None,
            client_id: "po".into(),
            client_secret: "secret".into(),
            redirect_uri: "https://po.example.com/auth/callback".into(),
            native_redirect_uri: Some("com.example.po:/back".into()),
            scopes: "openid email".into(),
            extra_auth_params: [("state", "fixed"), ("hd", "example.com")]
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .into(),
        };
        AuthConfig {
            oidc: Some(provider),
            root_email: Some("ada@example.com".into()),
            additional_origins: vec!["http://localhost:3000".into()],
            ..test_auth_config()
        }
    }
}

/// What a sign-in asks the provider, by the address where the browser goes.
fn asked_at(url: &Value) -> (String, serde_json::Map<String, Value>) {
    let url = url::Url::parse(url.as_str().unwrap()).unwrap();
    let asked: Vec<_> = url.query_pairs().into_owned().collect();
    let place = url.as_str().split('?').next().unwrap().to_string();
    let once: serde_json::Map<_, _> = asked
        .iter()
        .map(|(name, value)| (name.clone(), json!(value)))
        .collect();
    assert_eq!(once.len(), asked.len(), "said twice: {url}");
    (place, once)
}

#[tokio::test]
async fn signing_in_with_an_account_elsewhere() {
    let graph = Arc::new(MockGraphStore::new());
    let provider = Provider::new().await;
    let mut browser = Browser::on(&graph, Some(provider.settings())).await;
    let ways = json!([{
        "id": "oidc", "name": "Okta", "type": "oidc",
        "native": true, "native_scheme": "com.example.po", "needs_http": false,
    }]);
    let (_, says) = browser.asks("GET", "/auth/providers", None).await;
    assert_eq!(says["providers"], ways);

    // The server started without it. It is asked again when somebody signs in.
    let (leave, back) = ("/auth/oidc", "/auth/oidc/callback");
    let away = error(StatusCode::BAD_GATEWAY, "Okta does not answer");
    assert_eq!(browser.asks("GET", leave, None).await, away);
    let ada = |more: Value| {
        let mut ada = json!({"sub": "42", "email": "ada@example.com", "name": "Ada"});
        let more = more.as_object().unwrap().clone();
        ada.as_object_mut().unwrap().extend(more);
        ada
    };
    provider.says(ada(json!({})));
    let (status, says) = browser.asks("GET", leave, None).await;
    assert_eq!(status, 200, "{says}");
    // What proves that the code comes back to this browser stays in its cookie: the provider sees its hash.
    let proof = |browser: &Browser| {
        let verifier = browser.begun.strip_prefix("sign_in=").unwrap();
        auth::native_login::s256_challenge(verifier)
    };
    let (place, asked) = asked_at(&says["auth_url"]);
    assert_eq!(place, format!("{}/authorize", provider.at));
    let home = "https://po.example.com/auth/callback";
    let mut asks = json!({
        "tenant": "us", "client_id": "po", "redirect_uri": home, "response_type": "code",
        "scope": "openid email", "hd": "example.com",
        "code_challenge_method": "S256", "code_challenge": proof(&browser),
    });
    assert_eq!(json!(asked), asks);
    // From another address of this server, which is where they come back.
    let here = "http://localhost:3000";
    let (_, says) = browser
        .asks("GET", &format!("{leave}?origin={here}"), None)
        .await;
    asks["redirect_uri"] = format!("{here}/auth/callback").into();
    assert_ne!(asks["code_challenge"], proof(&browser));
    asks["code_challenge"] = proof(&browser).into();
    assert_eq!(json!(asked_at(&says["auth_url"]).1), asks);
    let (status, says) = browser
        .asks("GET", &format!("{leave}?origin=http://evil"), None)
        .await;
    let why = says["error"].as_str().unwrap_or_default();
    assert!(
        status == 400 && why.starts_with("Unknown origin: http://evil."),
        "{says}"
    );

    // A code that was given to somebody else, and that a page makes another browser bring: it would work on their account,
    // believing that it is its own. The provider is not even asked.
    let good = json!({"code": "good", "origin": here});
    let mut another = Browser::on(&graph, Some(provider.settings())).await;
    let not_begun =
        "This sign-in did not begin in this browser, or began too long ago: sign in again";
    let not_begun = error(StatusCode::BAD_REQUEST, not_begun);
    let brought = another.asks("POST", back, Some(good.clone())).await;
    assert_eq!((brought, another.cookie.as_str()), (not_begun.clone(), ""));
    assert!(provider.asked.lock().unwrap().is_null());

    // Whoever comes back with a code. The account that decides for everybody is told so at once.
    let verifier = browser.begun.replace("sign_in=", "");
    let (status, says) = browser.asks("POST", back, Some(good.clone())).await;
    assert_eq!(status, 200, "{says}");
    let user = says["user"].clone();
    let known = json!({
        "id": user["id"], "email": "ada@example.com", "name": "Ada", "picture_url": null, "is_root": true,
    });
    assert_eq!(user, known);
    let sent = json!({
        "code": "good", "client_id": "po", "client_secret": "secret", "grant_type": "authorization_code",
        "redirect_uri": format!("{here}/auth/callback"), "code_verifier": verifier,
    });
    assert_eq!(*provider.asked.lock().unwrap(), sent);
    // It was good once.
    assert_eq!(browser.begun, "sign_in=");
    let again = browser.asks("POST", back, Some(good)).await;
    assert_eq!(again, not_begun);
    browser.who = format!("Bearer {}", says["token"].as_str().unwrap());
    let me = browser.asks("GET", "/auth/me", None).await;
    assert_eq!(me, (200, known.clone()));
    assert_eq!(browser.asks("POST", "/auth/refresh", None).await.0, 200);

    // They are known by their id there: their address and their name can change.
    let good = Some(json!({"code": "good"}));
    let signs_in = |mut browser: Browser, code: Option<Value>| async move {
        browser.asks("GET", leave, None).await;
        let told = browser.asks("POST", back, code).await;
        (told, browser)
    };
    provider.says(ada(
        json!({"email": "lovelace@example.com", "email_verified": true}),
    ));
    let ((_, says), mut browser) = signs_in(browser, good.clone()).await;
    let user = &says["user"];
    assert_eq!(
        [&user["id"], &user["email"], &user["is_root"]],
        [&known["id"], &json!("lovelace@example.com"), &json!(false)]
    );

    // An address that nobody verified is not theirs yet.
    let not_yet = "Okta says that this address is not verified";
    for says in [json!(false), json!("false")] {
        provider.says(ada(json!({"sub": "43", "email_verified": says})));
        let refused;
        (refused, browser) = signs_in(browser, good.clone()).await;
        assert_eq!(refused, error(StatusCode::FORBIDDEN, not_yet));
    }
    // What the provider says itself is for the logs.
    let failed = error(StatusCode::BAD_REQUEST, "OIDC code exchange failed");
    let used = json!({"code": "used"});
    let (refused, browser) = signs_in(browser, Some(used)).await;
    assert_eq!(refused, failed);
    provider.says(json!({"sub": "44"}));
    let (refused, mut browser) = signs_in(browser, good.clone()).await;
    assert_eq!(refused, failed);

    // The names that these had first, and a server with no provider.
    let (status, says) = browser.asks("GET", "/auth/google", None).await;
    assert_eq!(
        (status, asked_at(&says["auth_url"]).0),
        (200, format!("{}/authorize", provider.at))
    );
    let none = AuthConfig {
        oidc: None,
        google_client_id: None,
        ..provider.settings()
    };
    let mut none = Browser::on(&graph, Some(none)).await;
    let no = error(
        StatusCode::FORBIDDEN,
        "OIDC authentication is not configured",
    );
    assert_eq!(none.asks("GET", leave, None).await, no);
    assert_eq!(none.asks("POST", back, good.clone()).await, no);
    assert_eq!(none.asks("POST", "/auth/google/callback", good).await, no);
}

#[tokio::test]
async fn signing_in_from_the_desktop_application() {
    let graph = Arc::new(MockGraphStore::new());
    let provider = Provider::new().await;
    let browser = Browser::on(&graph, Some(provider.settings())).await;
    let (begin, complete) = ("/auth/oidc/native/begin", "/auth/oidc/native/complete");
    // What enters through the process itself, by which no request comes.
    let enters = |mut from: Browser, uri: &'static str, says: Value| async move {
        let mut request = test_helpers::asks("", "POST", uri, Some(&says));
        auth::native_login::NativeTransport::mark(request.extensions_mut());
        let (status, says) = from.sends(request).await;
        (status, says, from.cookie)
    };
    let refused = |status: u16, code: &str, (told, says, cookie): (u16, Value, String)| {
        assert_eq!((told, &says["code"]), (status, &json!(code)), "{says}");
        assert!(cookie.is_empty(), "{cookie}");
    };

    let url = json!({"url": "com.example.po:/back?state=x&code=good"});
    for uri in [begin, complete] {
        let (status, says) = browser.clone().asks("POST", uri, Some(url.clone())).await;
        let code = json!("native_transport_only");
        assert_eq!((status, &says["code"]), (403, &code), "{says}");
    }
    let away = enters(browser.clone(), begin, json!({})).await;
    refused(502, "provider_unreachable", away);

    let ada = json!({"sub": "42", "email": "ada@example.com", "name": "Ada"});
    provider.says(ada.clone());
    let begins = || async {
        let (status, says, _) = enters(browser.clone(), begin, json!({})).await;
        assert_eq!((status, &says["expires_in"]), (200, &json!(300)), "{says}");
        let (_, asked) = asked_at(&says["auth_url"]);
        assert_eq!(asked["state"], says["state"]);
        assert_eq!(asked["code_challenge_method"], "S256");
        assert_eq!(asked["redirect_uri"], "com.example.po:/back");
        says["state"].as_str().unwrap().to_string()
    };
    let returns = |state: &str, more: &str| {
        let url = format!("com.example.po:/back?state={state}&{more}");
        enters(browser.clone(), complete, json!({"url": url}))
    };

    let state = begins().await;
    let (status, says, cookie) = returns(&state, "code=good").await;
    assert_eq!((status, &says["user"]["is_root"]), (200, &json!(true)));
    assert!(cookie.starts_with("refresh_token="));
    assert!(provider.asked.lock().unwrap()["code_verifier"].is_string());
    refused(400, "replayed", returns(&state, "code=good").await);
    refused(400, "unknown_transaction", returns("x", "code=good").await);

    let state = begins().await;
    let denied = returns(&state, "error=access_denied&error_description=secret").await;
    assert!(!denied.1.to_string().contains("secret"), "{}", denied.1);
    refused(403, "provider_denied", denied);
    let state = begins().await;
    refused(502, "exchange_failed", returns(&state, "code=used").await);
    let mut nobody = ada;
    nobody["email_verified"] = json!(false);
    provider.says(nobody);
    let state = begins().await;
    refused(
        403,
        "email_not_verified",
        returns(&state, "code=good").await,
    );

    // Without a scheme to come back on, and without a provider.
    let mut web = provider.settings();
    web.oidc.as_mut().unwrap().native_redirect_uri = None;
    let web = Browser::on(&graph, Some(web)).await;
    refused(409, "unknown_profile", enters(web, begin, json!({})).await);
    let none = Browser::on(&graph, None).await;
    let none = enters(none, begin, json!({})).await;
    refused(403, "oidc_not_configured", none);
}

/// What somebody gives to the tools that call this server for them.
#[tokio::test]
async fn the_tokens_of_the_tools() {
    let graph = Arc::new(MockGraphStore::new());
    let mut browser = Browser::on(&graph, Some(with_passwords())).await;
    let all = "/auth/mcp-tokens";
    let nobody = browser.asks("GET", all, None).await;
    assert_eq!(nobody.0, 401);
    browser.signs_in(ROOT_EMAIL).await;
    assert_eq!(browser.asks("GET", all, None).await, (200, json!([])));

    let unnamed = browser.asks("POST", all, Some(json!({"label": " "}))).await;
    assert_eq!(unnamed, error(StatusCode::BAD_REQUEST, "label is required"));
    let days = |given: &Value| {
        let until: chrono::DateTime<chrono::Utc> =
            serde_json::from_value(given["expires_at"].clone()).unwrap();
        (until - chrono::Utc::now()).num_hours() / 24 + 1
    };
    let (status, laptop) = browser
        .asks("POST", all, Some(json!({"label": " laptop "})))
        .await;
    assert_eq!(status, 200, "{laptop}");
    assert_eq!(
        (&laptop["label"], &laptop["scope"], days(&laptop)),
        (&json!("laptop"), &json!("mcp:read mcp:write"), 90)
    );
    let long = json!({"label": "server", "expiry_days": 4000, "scope": "mcp:read"});
    let (_, server) = browser.asks("POST", all, Some(long)).await;
    assert_eq!((&server["scope"], days(&server)), (&json!("mcp:read"), 365));

    // What is kept says nothing of the token itself.
    let (_, kept) = browser.asks("GET", all, None).await;
    let labels = |kept: &Value| {
        let kept = kept.as_array().unwrap();
        let mut all: Vec<_> = kept
            .iter()
            .map(|it| it["label"].as_str().unwrap().to_string())
            .collect();
        all.sort();
        all
    };
    assert_eq!(labels(&kept), ["laptop", "server"]);
    let laptop_token = laptop["token"].as_str().unwrap();
    assert!(!kept.to_string().contains(laptop_token));

    // A tool calls as whoever gave the token, and gives none.
    let mut tool = browser.clone();
    (tool.who, tool.cookie) = (format!("Bearer {laptop_token}"), String::new());
    let (status, me) = tool.asks("GET", "/auth/me", None).await;
    assert_eq!((status, &me["email"]), (200, &json!(ROOT_EMAIL)));
    let another = Some(json!({"label": "another"}));
    assert_eq!(tool.asks("POST", all, another.clone()).await.0, 403);
    let mut agent = browser.clone();
    agent.who = agent_bearer(Uuid::new_v4());
    assert_eq!(agent.asks("POST", all, another).await.0, 403);

    // Ended, it opens nothing, and it is still known that it was; then it is forgotten, and opens nothing either.
    let one = format!("{all}/{}", laptop["jti"].as_str().unwrap());
    let ended = browser.asks("DELETE", &one, None).await;
    assert_eq!(ended, (204, Value::Null));
    assert_eq!(tool.asks("GET", "/auth/me", None).await.0, 401);
    let (_, kept) = browser.asks("GET", all, None).await;
    assert_eq!(labels(&kept), ["laptop", "server"]);
    let forgotten = browser.asks("DELETE", all, None).await;
    assert_eq!(forgotten, (200, json!({"purged": 1})));
    let (_, kept) = browser.asks("GET", all, None).await;
    assert_eq!(labels(&kept), ["server"]);
    assert_eq!(tool.asks("GET", "/auth/me", None).await.0, 401);
    let gone = error(StatusCode::NOT_FOUND, "No such MCP token");
    assert_eq!(browser.asks("DELETE", &one, None).await, gone);
}

/// Another server, claude.ai for one, that a person lets use the tools.
struct Program {
    id: String,
    verifier: &'static str,
}

impl Program {
    const WAITS_AT: &'static str = "https://program.example.com/back?of=po";

    async fn registers(browser: &mut Browser) -> Self {
        let says = json!({"client_name": " <b>Claude</b> ", "redirect_uris": [Self::WAITS_AT]});
        let (status, known) = browser.asks("POST", "/oauth/register", Some(says)).await;
        assert_eq!(status, 201, "{known}");
        let id = known["client_id"].as_str().unwrap().to_string();
        let whole = json!({
            "client_id": id, "client_name": "<b>Claude</b>", "redirect_uris": [Self::WAITS_AT],
            "token_endpoint_auth_method": "none", "grant_types": ["authorization_code"],
            "response_types": ["code"], "client_id_issued_at": known["client_id_issued_at"],
        });
        assert_eq!(known, whole);
        let verifier = "a-verifier-that-nobody-else-knows-0123456789";
        Self { id, verifier }
    }

    /// Where it sends the person who wants to connect it.
    fn asks(&self, scope: &str) -> String {
        let challenge = auth::native_login::s256_challenge(self.verifier);
        let asked = [
            ("response_type", "code"),
            ("client_id", &self.id),
            ("redirect_uri", Self::WAITS_AT),
            ("state", "its own"),
            ("code_challenge", &challenge),
            ("code_challenge_method", "S256"),
            ("scope", scope),
        ];
        let asked = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(asked)
            .finish();
        format!("/oauth/authorize?{asked}")
    }

    /// The person reads the page, and presses a button: what comes back to the program.
    async fn is_answered(&self, person: &mut Browser, scope: &str, button: &str) -> Vec<String> {
        let (status, page) = person.asks("GET", &self.asks(scope), None).await;
        assert_eq!(status, 200, "{page}");
        let page = page.as_str().unwrap();
        assert!(page.contains("&lt;b&gt;Claude&lt;/b&gt;"), "{page}");
        assert!(page.contains("<code>https://program.example.com</code>"));
        let can = match scope {
            "mcp:read" => "can\nread everything",
            _ => "can\nread and modify everything",
        };
        assert!(page.contains(can), "{page}");
        let carried = page.split("name=\"consent_token\" value=\"").nth(1);
        let carried = carried.unwrap().split('"').next().unwrap();
        let answer = [("consent_token", carried), ("decision", button)];
        let (status, says) = person.fills("/oauth/authorize", &answer).await;
        assert_eq!(status, 303, "{says}");
        let back = url::Url::parse(&person.sent_to).unwrap();
        assert!(person.sent_to.starts_with(Self::WAITS_AT));
        let told = back.query_pairs();
        told.map(|(name, value)| format!("{name}={value}"))
            .collect()
    }

    async fn is_let_in(&self, person: &mut Browser, scope: &str) -> Browser {
        let back = self.is_answered(person, scope, "approve").await;
        let code = back[1].strip_prefix("code=").unwrap().to_string();
        let (status, given) = self.exchanges(person, &code, self.verifier).await;
        assert_eq!(status, 200, "{given}");
        let mut itself = person.clone();
        itself.cookie = String::new();
        itself.who = format!("Bearer {}", given["access_token"].as_str().unwrap());
        itself
    }

    async fn exchanges(&self, over: &mut Browser, code: &str, verifier: &str) -> (u16, Value) {
        let says = [
            ("grant_type", "authorization_code"),
            ("code", code),
            ("client_id", &self.id),
            ("redirect_uri", Self::WAITS_AT),
            ("code_verifier", verifier),
        ];
        over.fills("/oauth/token", &says).await
    }
}

/// How OAuth says no.
fn oauth_error(error: &str, why: &str) -> (u16, Value) {
    (400, json!({"error": error, "error_description": why}))
}

#[tokio::test]
async fn a_program_asks_a_person_for_the_tools() {
    let graph = Arc::new(MockGraphStore::new());
    let mut person = Browser::on_one_that_is_set(&graph, Some(with_passwords()), |server| {
        server.remote_mcp.enabled = true;
        server.public_url = Some("https://po.example.com/".into());
    })
    .await;
    let place = "https://po.example.com";
    let (_, gives) = person
        .asks("GET", "/.well-known/oauth-authorization-server", None)
        .await;
    let says = json!({
        "issuer": place, "authorization_endpoint": format!("{place}/oauth/authorize"),
        "token_endpoint": format!("{place}/oauth/token"),
        "registration_endpoint": format!("{place}/oauth/register"),
        "response_types_supported": ["code"], "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "scopes_supported": ["mcp:read", "mcp:write"],
    });
    assert_eq!(gives, says);
    let (_, given) = person
        .asks("GET", "/.well-known/oauth-protected-resource", None)
        .await;
    let says = json!({
        "resource": format!("{place}/mcp"), "authorization_servers": [place],
        "bearer_methods_supported": ["header"], "scopes_supported": ["mcp:read", "mcp:write"],
    });
    assert_eq!(given, says);

    // Whoever comes says who they are, and where they wait: over HTTPS, or on the machine of the person.
    let register = "/oauth/register";
    let nowhere = person.asks("POST", register, Some(json!({}))).await;
    let why = "redirect_uris is required";
    assert_eq!(nowhere, oauth_error("invalid_client_metadata", why));
    for (at, can) in [
        ("http://localhost:8123/back", true),
        ("http://127.0.0.1/back", true),
        ("http://program.example.com/back", false),
        ("http://localhost.evil.example/back", false),
        ("http://127.0.0.1:80@evil.example/back", false),
        ("https://claude.ai@evil.example/back", false),
        ("ftp://claude.ai/back", false),
        ("back", false),
    ] {
        let says = json!({"redirect_uris": [at]});
        let (status, says) = person.asks("POST", register, Some(says)).await;
        assert_eq!(status, if can { 201 } else { 400 }, "{at}: {says}");
    }
    let program = Program::registers(&mut person).await;

    // Nobody is sent to an address that the program did not say.
    let good = program.asks("");
    let elsewhere = good.replace("program.example.com", "evil.example");
    let why = "redirect_uri not registered for this client";
    let refused = person.asks("GET", &elsewhere, None).await;
    assert_eq!(refused, oauth_error("invalid_request", why));
    let nobody = "/oauth/authorize?client_id=x&response_type=code";
    let refused = person.asks("GET", nobody, None).await;
    assert_eq!(refused, oauth_error("invalid_client", "unknown client_id"));
    for (bad, error) in [
        (
            good.replace("=code&", "=token&"),
            "unsupported_response_type",
        ),
        (good.replace("=S256", "=plain"), "invalid_request"),
    ] {
        assert_eq!(person.asks("GET", &bad, None).await.0, 303);
        let back = asked_at(&json!(person.sent_to)).1;
        assert_eq!(
            (&back["error"], &back["state"]),
            (&json!(error), &json!("its own"))
        );
    }
    // They sign in first, and come back.
    assert_eq!(person.asks("GET", &good, None).await.0, 303);
    let (login, next) = asked_at(&json!(person.sent_to));
    assert_eq!(login, format!("{place}/login"));
    assert_eq!(next["next"], format!("{place}{good}"));
    person.signs_in(ROOT_EMAIL).await;

    // The page gives nothing. The button does, to who was asked only.
    let refused = program.is_answered(&mut person, "", "deny").await;
    let denied = "error_description=the user denied the request";
    assert_eq!(
        refused,
        ["of=po", "error=access_denied", denied, "state=its own"]
    );
    let (_, page) = person.asks("GET", &good, None).await;
    let page = page.as_str().unwrap();
    let carried = page
        .split("name=\"consent_token\" value=\"")
        .nth(1)
        .unwrap();
    let carried = carried.split('"').next().unwrap();
    let mut another = person.clone();
    another.cookie = String::new();
    let answer = [("consent_token", carried), ("decision", "approve")];
    assert_eq!(another.fills("/oauth/authorize", &answer).await.0, 403);
    for bad in ["x", &program.id] {
        let answer = [("consent_token", bad), ("decision", "approve")];
        let (status, says) = person.fills("/oauth/authorize", &answer).await;
        assert_eq!((status, &says["error"]), (400, &json!("invalid_request")));
    }

    // The code is good once, for whoever asked.
    let back = program.is_answered(&mut person, "", "approve").await;
    assert_eq!(
        (&back[0], &back[2]),
        (&"of=po".into(), &"state=its own".into())
    );
    let code = back[1].strip_prefix("code=").unwrap();
    let wrong = program
        .exchanges(&mut person, code, "another verifier")
        .await;
    assert_eq!(
        wrong,
        oauth_error("invalid_grant", "PKCE verification failed")
    );
    let again = program.exchanges(&mut person, code, program.verifier).await;
    let why = "unknown, expired or already-used code";
    assert_eq!(again, oauth_error("invalid_grant", why));
    let other = person
        .fills("/oauth/token", &[("grant_type", "password")])
        .await;
    let why = "only authorization_code is supported";
    assert_eq!(other, oauth_error("unsupported_grant_type", why));

    // What it is given is seen with the other tokens of the person, and ended there.
    let mut itself = program.is_let_in(&mut person, "openid").await;
    let (_, kept) = person.asks("GET", "/auth/mcp-tokens", None).await;
    let kept = &kept[0];
    let told = (&kept["label"], &kept["scope"], &kept["revoked"]);
    let whole = json!("mcp:read mcp:write");
    let label = json!("OAuth: <b>Claude</b>");
    assert_eq!(told, (&label, &whole, &json!(false)));
    let (status, me) = itself.asks("GET", "/auth/me", None).await;
    assert_eq!((status, &me["email"]), (200, &json!(ROOT_EMAIL)));
    let one = format!("/auth/mcp-tokens/{}", kept["jti"].as_str().unwrap());
    assert_eq!(person.asks("DELETE", &one, None).await.0, 204);
    assert_eq!(itself.asks("GET", "/auth/me", None).await.0, 401);
}

#[tokio::test]
async fn the_tools_are_called_from_elsewhere() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let mut person = Browser::on_one_that_is_set(&graph, Some(with_passwords()), |server| {
        server.remote_mcp.enabled = true;
        server.remote_mcp.rate_limit.max_requests = 20;
    })
    .await;
    person.signs_in(ROOT_EMAIL).await;
    let program = Program::registers(&mut person).await;
    let mut writes = program.is_let_in(&mut person, "").await;

    // A session, in the version that it asks for when there is one.
    for (asks, has) in [("2024-11-05", "2024-11-05"), ("1999-01-01", "2025-06-18")] {
        let (status, hello) = writes
            .calls(
                "initialize",
                json!({"protocolVersion": asks, "capabilities": {}}),
            )
            .await;
        let says = json!({
            "protocolVersion": has, "capabilities": {"tools": {"listChanged": false}},
            "serverInfo": {"name": "project-orchestrator", "version": env!("CARGO_PKG_VERSION")},
        });
        assert_eq!((status, &hello["result"]), (200, &says), "{hello}");
    }
    assert!(!writes.session.is_empty());
    let (_, pong) = writes.calls("ping", json!({})).await;
    assert_eq!(pong, json!({"jsonrpc": "2.0", "id": 7, "result": {}}));
    let (_, tools) = writes.calls("tools/list", json!({})).await;
    let tools = tools["result"]["tools"].as_array().unwrap().clone();
    assert!(tools.iter().any(|tool| tool["name"] == "project"));
    let (_, none) = writes.calls("resources/list", json!({})).await;
    assert_eq!(none["error"]["code"], json!(-32601), "{none}");

    // A tool does what its person could do, and nothing that only a person decides.
    let (failed, says) = writes.uses("project", json!({"action": "list"})).await;
    assert!(!failed && says.contains(&project.slug), "{says}");
    let new = json!({"action": "create", "name": "Another", "root_path": "/tmp/another"});
    let (failed, says) = writes.uses("project", new.clone()).await;
    assert!(!failed && says.contains("another"), "{says}");
    let roles = Some(json!({"pilot": {"provider": "claude-code"}}));
    let refused = writes.asks("PUT", "/api/chat/roles", roles).await;
    assert_eq!(refused.0, 403, "{}", refused.1);

    // One that a person let only read.
    let mut reads = program.is_let_in(&mut person, "mcp:read").await;
    reads.calls("initialize", json!({})).await;
    let (failed, says) = reads.uses("project", json!({"action": "list"})).await;
    assert!(!failed && says.contains(&project.slug), "{says}");
    let (failed, says) = reads.uses("project", new).await;
    assert!(failed && says.contains("this token only reads"), "{says}");
    let refused = reads.asks("DELETE", "/api/projects/another", None).await;
    assert_eq!(refused.0, 403, "{}", refused.1);

    // A session is of who opened it, and has an end.
    let theirs = std::mem::replace(&mut reads.session, writes.session.clone());
    assert_eq!(reads.calls("ping", json!({})).await.0, 403);
    reads.session = Uuid::new_v4().to_string();
    assert_eq!(reads.calls("ping", json!({})).await.0, 404);
    reads.session = String::new();
    let (status, none) = reads.calls("ping", json!({})).await;
    assert_eq!((status, &none["error"]["code"]), (400, &json!(-32600)));
    let mut end = test_helpers::asks(&reads.who, "DELETE", "/mcp", None);
    let session = theirs.parse().unwrap();
    end.headers_mut().insert("mcp-session-id", session);
    assert_eq!(reads.sends(end).await.0, 204);
    reads.session = theirs;
    assert_eq!(reads.calls("ping", json!({})).await.0, 404);
    assert_eq!(reads.asks("GET", "/mcp", None).await.0, 405);

    // A page of another site has no business here, whatever it sends.
    let hello = json!({"jsonrpc": "2.0", "id": 1, "method": "ping"});
    let mut sent = test_helpers::asks(&writes.who, "POST", "/mcp", Some(&hello));
    sent.headers_mut()
        .insert("origin", "https://evil.example".parse().unwrap());
    assert_eq!(writes.sends(sent).await.0, 403);
    // Those that it does not understand are said in its own words.
    let batch = test_helpers::asks(&writes.who, "POST", "/mcp", Some(&json!([hello])));
    let (status, says) = writes.sends(batch).await;
    assert_eq!((status, &says["error"]["code"]), (200, &json!(-32600)));
    let told = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
    let told = test_helpers::asks(&writes.who, "POST", "/mcp", Some(&told));
    assert_eq!(writes.sends(told).await, (202, Value::Null));

    // One that goes round in circles waits; the others do not.
    let mut status = 200;
    for _ in 0..30 {
        status = writes.calls("ping", json!({})).await.0;
    }
    assert_eq!(status, 429);
    assert_eq!(reads.calls("ping", json!({})).await.0, 404);

    // A server says nothing of this by itself.
    let mut closed = Browser::on(&graph, Some(with_passwords())).await;
    closed.signs_in(ROOT_EMAIL).await;
    for uri in ["/mcp", "/oauth/register", "/oauth/token"] {
        let status = closed.asks("POST", uri, Some(json!({}))).await.0;
        assert_eq!(status, 404, "{uri}");
    }
}

/// What passes on a socket.
struct Socket(
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
);

impl Api {
    /// Where the same server listens: a socket needs a connection.
    async fn listens(&self) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap();
        let app = self.app.clone();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("ws://{at}")
    }

    /// Opens one with a ticket, and is told who opened it. The status when it is refused.
    async fn opens(&self, at: &str, path: &str) -> Result<Socket, u16> {
        let (_, says) = self.ask("POST", "/auth/ws-ticket", None).await;
        let more = if path.contains('?') { '&' } else { '?' };
        let ticket = says["ticket"].as_str().unwrap();
        let mut socket = Socket::to(&format!("{at}{path}{more}ticket={ticket}")).await?;
        socket.says("ready").await;
        let hello = socket.hears().await;
        let (_, me) = self.get("/auth/me").await;
        let user = json!({"id": me["id"], "email": me["email"], "name": me["name"]});
        assert_eq!([&hello["type"], &hello["user"]], [&json!("auth_ok"), &user]);
        Ok(socket)
    }
}

impl Socket {
    async fn to(url: &str) -> Result<Self, u16> {
        match tokio_tungstenite::connect_async(url).await {
            Ok((socket, _)) => Ok(Self(socket)),
            Err(tokio_tungstenite::tungstenite::Error::Http(no)) => Err(no.status().as_u16()),
            Err(broken) => panic!("{broken}"),
        }
    }

    async fn says(&mut self, text: impl ToString) {
        let text = tokio_tungstenite::tungstenite::Message::text(text.to_string());
        futures::SinkExt::send(&mut self.0, text).await.unwrap();
    }

    /// What is told next; the code, when that is the end.
    async fn hears(&mut self) -> Value {
        use tokio_tungstenite::tungstenite::Message;
        loop {
            let next = futures::StreamExt::next(&mut self.0);
            let next = tokio::time::timeout(Duration::from_secs(10), next).await;
            match next
                .expect("nothing is told")
                .expect("it says that it closes")
            {
                Ok(Message::Text(text)) => return serde_json::from_str(&text).unwrap(),
                Ok(Message::Close(why)) => return json!({"closes": u16::from(why.unwrap().code)}),
                Ok(_) => {}
                Err(broken) => panic!("{broken}"),
            }
        }
    }
}

#[tokio::test]
async fn what_changes_is_told_as_it_changes() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let api = Api::new(graph).await;
    let at = api.listens().await;
    let asked = format!("/ws/events?entity_types=plan&project_id={}", project.id);
    let mut socket = api.opens(&at, &asked).await.unwrap();
    let plan = |title: &str, project: Option<Uuid>| {
        let plan = json!({"title": title, "description": "d", "project_id": project});
        api.ask("POST", "/api/plans", Some(plan))
    };
    // Of another project: it is not told.
    let other = test_project_named("other");
    let (status, _) = plan("elsewhere", Some(other.id)).await;
    assert_ne!(status, 500);
    let (status, ours) = plan("ours", Some(project.id)).await;
    assert_eq!(status, 200, "{ours}");
    let told = socket.hears().await;
    let of_it = [&told["entity_type"], &told["action"], &told["entity_id"]];
    assert_eq!(of_it, [&json!("plan"), &json!("created"), &ours["id"]]);

    for wrong in ["entity_types=plans", "layers=neurons"] {
        let refused = api.opens(&at, &format!("/ws/events?{wrong}")).await;
        assert_eq!(refused.err(), Some(400), "{wrong}");
    }
    // A ticket is good once, and nobody comes in without one.
    for path in [
        "/ws/events",
        "/ws/events?ticket=another",
        "/ws/activity",
        "/ws/run/x",
    ] {
        let refused = Socket::to(&format!("{at}{path}")).await;
        assert_eq!(refused.err(), Some(401), "{path}");
    }
    // What is not a socket is told so.
    let (status, says) = api.get("/ws/events").await;
    assert_eq!(status, 400, "{says}");
}

#[tokio::test]
async fn what_happens_is_told_as_a_journal() {
    let graph = Arc::new(MockGraphStore::new());
    let project = test_project();
    graph.create_project(&project).await.unwrap();
    let api = Api::running(graph).await;
    let at = api.listens().await;
    let scope = format!("project_id={}", project.id);
    let (_, now) = api.get(&format!("/api/activity/snapshot?{scope}")).await;
    let seen = now["last_event_seq"].as_u64().unwrap();
    let plan = |title: &str| {
        let plan = json!({"title": title, "description": "d", "project_id": project.id});
        api.ask("POST", "/api/plans", Some(plan))
    };

    // What came between the first screen and the socket comes first.
    let (_, before) = plan("before").await;
    let asked = format!("/ws/activity?{scope}&last_seq={seen}&entity_types=entity");
    let mut socket = api.opens(&at, &asked).await.unwrap();
    let ready = socket.hears().await;
    assert_eq!(ready["kind"], "ready", "{ready}");
    assert!(ready["seq"].as_u64() > Some(seen), "{ready}");
    let mut of_plan = async |plan: &Value| loop {
        let told = socket.hears().await;
        assert_eq!(told["kind"], "activity", "{told}");
        let event = &told["event"];
        assert_eq!(event["project_id"], json!(project.id), "{told}");
        if event["entity_id"] == plan["id"] {
            break event["seq"].as_u64().unwrap();
        }
    };
    let first = of_plan(&before).await;
    let (_, after) = plan("after").await;
    assert!(of_plan(&after).await > first);

    let nowhere = format!("project_id={}", Uuid::new_v4());
    let wrong = [
        ("entity_types=plans", 400),
        ("workspace_slug=ghost", 404),
        (&nowhere, 404),
    ];
    for (asked, status) in wrong {
        let refused = api.opens(&at, &format!("/ws/activity?{asked}")).await;
        assert_eq!(refused.err(), Some(status), "{asked}");
    }
}

#[tokio::test]
async fn the_execution_of_a_plan_is_told_until_its_end() {
    let graph = Arc::new(MockGraphStore::new());
    let api = Api::running(graph.clone()).await;
    let at = api.listens().await;
    let (id, task, session) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
    let mut run = RunnerState::new(id, Uuid::new_v4(), 2, TriggerSource::Manual);
    let mut agent = runner::ActiveAgent::new(task, "Read".into());
    agent.session_id = Some(session);
    run.active_agents.push(agent);
    run.completed_tasks.push(Uuid::new_v4());
    graph.create_plan_run(&run).await.unwrap();

    let path = format!("/ws/run/{id}");
    let mut socket = api.opens(&at, &path).await.unwrap();
    let status = |running: bool, agents: Value| {
        json!({
            "type": "run_status", "running": running, "tasks_completed": 1, "tasks_total": 2,
            "active_sessions": agents,
        })
    };
    let agent = json!({"task_id": task, "task_title": "Read", "session_id": session});
    assert_eq!(socket.hears().await, status(true, json!([agent])));

    // The server that drove it stopped without a word: it is seen.
    run.finalize(PlanRunStatus::Interrupted);
    graph.update_plan_run(&run).await.unwrap();
    let mut late = api.opens(&at, &path).await.unwrap();
    for socket in [&mut late, &mut socket] {
        assert_eq!(socket.hears().await, status(false, json!([])));
        assert_eq!(socket.hears().await, json!({"closes": 1000}));
    }
    let nowhere = api.opens(&at, &format!("/ws/run/{}", Uuid::new_v4())).await;
    assert_eq!(nowhere.err(), Some(404));
}

#[tokio::test]
async fn a_conversation_goes_on_both_ways_on_its_socket() {
    let graph = Arc::new(MockGraphStore::new());
    let session = test_chat_session(None);
    let theirs = ChatSessionNode {
        owner: Some(Uuid::new_v4().to_string()),
        ..test_chat_session(None)
    };
    for it in [&session, &theirs] {
        graph.create_chat_session(it).await.unwrap();
    }
    let said = |seq: i64, text: &str| ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: session.id,
        seq,
        event_type: "user_message".into(),
        data: json!({"type": "user_message", "content": text}).to_string(),
        created_at: "2026-12-24T10:00:00.123Z".parse().unwrap(),
    };
    let events = vec![said(1, "one"), said(2, "two")];
    graph.store_chat_events(session.id, events).await.unwrap();
    let api = Api::running(graph.clone()).await;
    let at = api.listens().await;

    // What was said since, what waits, and then what comes.
    let path = format!("/ws/chat/{}?last_event=1", session.id);
    let mut socket = api.opens(&at, &path).await.unwrap();
    let again = json!({
        "type": "user_message", "content": "two", "seq": 2, "replaying": true,
        "created_at": 1798106400.123,
    });
    assert_eq!(socket.hears().await, again);
    let nothing_waits = json!({"type": "pending_queue", "messages": []});
    assert_eq!(socket.hears().await, nothing_waits);
    assert_eq!(socket.hears().await, json!({"type": "replay_complete"}));
    let goes_on = json!({
        "type": "auto_continue_state_changed", "session_id": session.id, "enabled": true, "seq": 0,
    });
    assert_eq!(socket.hears().await, goes_on);

    // What is asked is answered in order. Nothing runs this conversation now.
    let error = |why: &str| json!({"type": "error", "message": why});
    let asked = [
        (json!({"type": "queue_op", "op": "snapshot"}), nothing_waits),
        (
            json!({"type": "set_auto_continue", "enabled": false}),
            goes_on,
        ),
        (
            json!({"type": "set_permission_mode", "mode": "plan"}),
            error("Session not active on this instance"),
        ),
        (
            json!({"type": "input_response", "content": "yes"}),
            error("Failed to send the answer: the program that asked has stopped"),
        ),
    ];
    for (says, _) in &asked {
        socket.says(says).await;
    }
    for (says, answer) in &asked {
        assert_eq!(socket.hears().await, *answer, "{says}");
    }
    socket.says("{").await;
    let refused = socket.hears().await;
    let why = refused["message"].as_str().unwrap();
    assert!(why.starts_with("Invalid message format"), "{refused}");
    // Who answers a program that is gone is told so: nothing was, and one waited.
    let answer = json!({"type": "permission_response", "id": "pr_1", "allow": true});
    socket.says(&answer).await;
    let gone = socket.hears().await;
    let of_it = [&gone["type"], &gone["code"], &gone["request_id"]];
    assert_eq!(of_it, ["error", "permission_gone", "pr_1"], "{gone}");

    // Somebody else's: it is read, and not answered.
    let path = format!("/ws/chat/{}?last_event=9999999999999", theirs.id);
    let mut socket = api.opens(&at, &path).await.unwrap();
    while socket.hears().await["type"] != "auto_continue_state_changed" {}
    socket.says(&answer).await;
    let no = socket.hears().await;
    let of_it = [&no["code"], &no["reason"], &no["request_id"]];
    assert_eq!(of_it, ["permission_forbidden", "not_owner", "pr_1"], "{no}");

    let nowhere = format!("/ws/chat/{}", Uuid::new_v4());
    assert_eq!(api.opens(&at, &nowhere).await.err(), Some(404));
    let without = Api::new(graph).await;
    let at = without.listens().await;
    assert_eq!(without.opens(&at, &path).await.err(), Some(501));
}
