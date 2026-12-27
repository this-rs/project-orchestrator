//! What is linked by hand can be taken away, by the route that [`LINKS`] says: each of its routes is there, no other
//! one links two things, and a link goes through them and leaves nothing.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use crate::graph::links::{Door, LINKS};
use crate::neo4j::GraphStore;
use crate::test_helpers::{
    mock_app_state, server_state_from, test_chat_session, test_commit, test_milestone,
    test_plan_for_project, test_project_named, test_release, test_task_titled, test_workspace,
};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

#[test]
fn every_link_that_is_set_by_hand_can_be_taken_away() {
    let inventory = include_str!("../../docs/parity/inventory.tsv");
    let rows = inventory.lines().filter_map(|row| {
        let row: Vec<&str> = row.split('\t').collect();
        (row[0] == "R").then(|| ((row[2], row[1]), row[5]))
    });
    let rows: Vec<(Door, &str)> = rows.collect();
    let routes: HashSet<Door> = rows.iter().map(|(door, _)| *door).collect();
    let mut set = HashSet::new();
    for link in &LINKS {
        assert!(routes.contains(&link.set), "{link:?}: nothing sets it");
        assert!(routes.contains(&link.unset), "{link:?}: it cannot go");
        assert_eq!(link.unset.0, "DELETE", "{link:?}");
        assert!(set.insert(link.set), "{link:?} is there twice");
    }
    // The progress of a run is added to, and links nothing.
    let adds = rows.iter().filter(|(door, by)| {
        by.starts_with("h=add::<") && door.1 != "/api/protocols/runs/{run_id}/progress"
    });
    let unknown: Vec<&Door> = adds
        .map(|(door, _)| door)
        .filter(|door| !set.contains(*door))
        .collect();
    assert!(unknown.is_empty(), "not in LINKS: {unknown:?}");
}

struct Server(axum::Router);

impl Server {
    async fn ask(&self, (method, at): (&str, &str), body: Value) -> (StatusCode, Value) {
        let asked = Request::builder().method(method).uri(at);
        let asked = asked.header("content-type", "application/json");
        let body = match body {
            Value::Null => Body::empty(),
            body => Body::from(body.to_string()),
        };
        let answer = self.0.clone().oneshot(asked.body(body).unwrap());
        let answer = answer.await.unwrap();
        let status = answer.status();
        let said = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
        let said = serde_json::from_slice(&said.unwrap()).unwrap_or(Value::Null);
        (status, said)
    }

    async fn made(&self, at: &str, body: Value) -> Uuid {
        let (status, said) = self.ask(("POST", at), body).await;
        assert!(status.is_success(), "POST {at}: {status} {said}");
        said["id"].as_str().expect("an id").parse().unwrap()
    }

    async fn reads(&self, at: &str) -> Value {
        let (status, said) = self.ask(("GET", at), Value::Null).await;
        assert_eq!(status, StatusCode::OK, "GET {at}: {said}");
        said
    }
}

/// `of`, each `{word}` of it given its turn's name.
fn at(of: &str, names: &[String]) -> String {
    let mut names = names.iter();
    let parts = of.split('/').map(|part| match part.starts_with('{') {
        true => names.next().expect("a name for each").clone(),
        false => part.to_string(),
    });
    let path = parts.collect::<Vec<_>>().join("/");
    assert!(names.next().is_none(), "{of}: too many names");
    path
}

/// Each link: set, read, taken away, not read any more, and then said not to be there.
async fn a_link_goes_the_way_it_came(graph: Arc<dyn GraphStore>) {
    let mut state = mock_app_state();
    state.neo4j = graph.clone();
    let server = Server(crate::api::routes::create_router(
        server_state_from(state).await,
    ));
    let workspace = test_workspace();
    graph.create_workspace(&workspace).await.unwrap();
    let project = test_project_named("linked");
    graph.create_project(&project).await.unwrap();
    let plan = test_plan_for_project(project.id);
    graph.create_plan(&plan).await.unwrap();
    let task = test_task_titled("linked");
    graph.create_task(plan.id, &task).await.unwrap();
    let commit = test_commit("c0ffee", "linked");
    graph.create_commit(&commit).await.unwrap();
    let milestone = test_milestone(project.id, "linked");
    graph.create_milestone(&milestone).await.unwrap();
    let release = test_release(project.id, "1.0.0");
    graph.create_release(&release).await.unwrap();
    let session = test_chat_session(None);
    graph.create_chat_session(&session).await.unwrap();
    let file = crate::neo4j::models::FileNode {
        path: format!("{}/src/lib.rs", project.root_path),
        language: "rust".into(),
        hash: "h".into(),
        last_parsed: chrono::Utc::now(),
        project_id: Some(project.id),
    };
    graph.upsert_file(&file).await.unwrap();
    let skill = crate::skills::SkillNode::new(Some(project.id), "linked");
    graph.create_skill(&skill).await.unwrap();
    let protocol = crate::protocol::Protocol::new(Some(project.id), "linked", Uuid::new_v4());
    graph.upsert_protocol(&protocol).await.unwrap();

    let of = |what: &str| format!("/api/workspaces/{}/{what}", workspace.slug);
    let asked = json!({ "title": "shared" });
    let shared = server.made(&of("milestones"), asked).await;
    let asked = json!({ "name": "api", "resource_type": "api_contract", "file_path": "api.yaml" });
    let resource = server.made(&of("resources"), asked).await;
    let asked = json!({ "name": "api", "component_type": "service" });
    let component = server.made(&of("components"), asked).await;
    let asked = json!({ "name": "linked", "project_id": project.id });
    let feature = server.made("/api/feature-graphs", asked).await;

    // Resetting this property is idempotent. The plan's project remains
    // effective even after the explicit task override has disappeared.
    let target = LINKS
        .iter()
        .find(|link| link.set.1 == "/api/tasks/{task_id}/execution-project")
        .unwrap();
    let names = [task.id.to_string()];
    let path = at(target.set.1, &names);
    let reset = at(target.unset.1, &names);
    let inherited = server.reads(&path).await;
    assert_eq!(inherited.get("project_id"), Some(&Value::Null));
    assert_eq!(inherited["effective_project_id"], json!(project.id));
    for _ in 0..2 {
        let body = json!({ "project_id": project.id });
        let (status, said) = server.ask((target.set.0, &path), body).await;
        assert_eq!(status, StatusCode::NO_CONTENT, "{said}");
        let explicit = server.reads(&path).await;
        assert_eq!(explicit["project_id"], json!(project.id));
        assert_eq!(explicit["effective_project_id"], json!(project.id));
        assert_eq!(
            graph.get_task_execution_project(task.id).await.unwrap(),
            Some(project.id)
        );
        for _ in 0..2 {
            let (status, said) = server.ask((target.unset.0, &reset), Value::Null).await;
            assert_eq!(status, StatusCode::NO_CONTENT, "{said}");
            assert_eq!(server.reads(&path).await, inherited);
            assert_eq!(
                graph.get_task_execution_project(task.id).await.unwrap(),
                None
            );
        }
    }

    let id = |id: Uuid| id.to_string();
    let task_id = json!({ "task_id": task.id });
    let hash = json!({ "commit_hash": commit.hash });
    let its_project = json!({ "project_id": project.id });
    let talks_of = |kind: &str, of: Uuid| json!({ "entity_type": kind, "entity_id": of });
    let resource_of = |relation: &str| json!({ "project_id": project.id, "relation": relation });
    // The route that sets it, the names in the one that takes it away, what is asked, and where it is read.
    let links: Vec<(&str, Vec<String>, Value, String)> = vec![
        (
            "/api/milestones/{milestone_id}/tasks",
            vec![id(milestone.id), id(task.id)],
            task_id.clone(),
            format!("/api/milestones/{}/progress", milestone.id),
        ),
        (
            "/api/workspace-milestones/{id}/tasks",
            vec![id(shared), id(task.id)],
            task_id.clone(),
            format!("/api/workspace-milestones/{shared}/progress"),
        ),
        (
            "/api/releases/{release_id}/tasks",
            vec![id(release.id), id(task.id)],
            task_id,
            format!("/api/releases/{}", release.id),
        ),
        (
            "/api/tasks/{task_id}/commits",
            vec![id(task.id), commit.hash.clone()],
            hash.clone(),
            format!("/api/tasks/{}/commits", task.id),
        ),
        (
            "/api/plans/{plan_id}/commits",
            vec![id(plan.id), commit.hash.clone()],
            hash,
            format!("/api/plans/{}/commits", plan.id),
        ),
        (
            "/api/components/{id}/project",
            vec![id(component)],
            its_project,
            of("topology"),
        ),
        (
            "/api/resources/{id}/projects",
            vec![id(resource), "implements".into(), id(project.id)],
            resource_of("implements"),
            format!("/api/resources/{resource}/projects"),
        ),
        (
            "/api/resources/{id}/projects",
            vec![id(resource), "Uses".into(), id(project.id)],
            resource_of("Uses"),
            format!("/api/resources/{resource}/projects"),
        ),
        (
            "/api/feature-graphs/{id}/entities",
            vec![
                id(feature),
                "File".into(),
                urlencoding::encode(&file.path).into_owned(),
            ],
            json!({ "entity_type": "File", "entity_id": file.path }),
            format!("/api/feature-graphs/{feature}"),
        ),
        (
            // As it is read in the project, too.
            "/api/feature-graphs/{id}/entities",
            vec![id(feature), "file".into(), "src%2Flib.rs".into()],
            json!({ "entity_type": "file", "entity_id": "src/lib.rs" }),
            format!("/api/feature-graphs/{feature}"),
        ),
        (
            "/api/protocols/{protocol_id}/link-skill",
            vec![id(protocol.id)],
            json!({ "skill_id": skill.id }),
            format!("/api/protocols/{}", protocol.id),
        ),
        (
            "/api/chat/sessions/{id}/associate",
            vec![id(session.id), "Plan".into(), id(plan.id)],
            talks_of("Plan", plan.id),
            format!("/api/chat/sessions?plan_id={}", plan.id),
        ),
        (
            "/api/chat/sessions/{id}/associate",
            vec![id(session.id), "Task".into(), id(task.id)],
            talks_of("Task", task.id),
            format!("/api/chat/sessions?task_id={}", task.id),
        ),
    ];
    // When it was changed is not what is linked.
    let read = |mut said: Value| {
        let dated = said.as_object_mut();
        dated.map(|it| it.remove("updated_at"));
        said
    };
    for (path, names, asked, seen) in links {
        let link = LINKS.iter().find(|link| link.set.1 == path).expect(path);
        let set = (link.set.0, at(path, &names[..1]));
        let unset = (link.unset.0, at(link.unset.1, &names));
        let before = read(server.reads(&seen).await);
        for _ in 0..2 {
            let (status, said) = server.ask((set.0, &set.1), asked.clone()).await;
            assert!(status.is_success(), "{set:?}: {status} {said}");
            let there = read(server.reads(&seen).await);
            assert_ne!(there, before, "{set:?} is not read at {seen}");
            let (status, said) = server.ask((unset.0, &unset.1), Value::Null).await;
            assert_eq!(status, StatusCode::NO_CONTENT, "{unset:?}: {said}");
            assert_eq!(read(server.reads(&seen).await), before, "{unset:?}");
            let (status, said) = server.ask((unset.0, &unset.1), Value::Null).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{unset:?}: {said}");
            assert_eq!(read(server.reads(&seen).await), before, "{unset:?}");
        }
    }

    // Who has to do with a resource, by what it does with it; one that does both is there twice.
    for relation in ["uses", "implements"] {
        let to = format!("/api/resources/{resource}/projects");
        let (status, _) = server.ask(("POST", &to), resource_of(relation)).await;
        assert!(status.is_success());
    }
    let linked = |relation: &str| {
        let slug = &project.slug;
        json!({ "id": project.id, "name": project.name, "slug": slug, "relation": relation })
    };
    let of_resource = format!("/api/resources/{resource}/projects");
    let both = json!([linked("implements"), linked("uses")]);
    assert_eq!(server.reads(&of_resource).await, both);
    let one = format!("{of_resource}/uses/{}", project.id);
    let (status, _) = server.ask(("DELETE", &one), Value::Null).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let left = json!([linked("implements")]);
    assert_eq!(server.reads(&of_resource).await, left);

    // What cannot be is said, and is not the same as what is not there.
    for wrong in [
        format!("{of_resource}/owns/{}", project.id),
        format!("/api/feature-graphs/{feature}/entities/plan/{}", plan.id),
        format!(
            "/api/chat/sessions/{}/associate/Note/{}",
            session.id, plan.id
        ),
    ] {
        let (status, said) = server.ask(("DELETE", &wrong), Value::Null).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{wrong}: {said}");
    }
    let nobody = format!("/api/resources/{}/projects", Uuid::new_v4());
    let (status, _) = server.ask(("GET", &nobody), Value::Null).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_link_goes_the_way_it_came_on_the_mock() {
    a_link_goes_the_way_it_came(Arc::new(crate::neo4j::mock::MockGraphStore::new())).await;
}

#[cfg(feature = "obrain-backend")]
#[tokio::test]
async fn a_link_goes_the_way_it_came_on_obrain() {
    let graph = crate::obrain::ObrainGraphStore::open_temporary().unwrap();
    a_link_goes_the_way_it_came(Arc::new(graph)).await;
}
