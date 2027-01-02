//! What a conversation is anchored on: who may say it, and what two who say it at once are told.

use std::collections::BTreeSet;

use axum::http::header;
use tower::ServiceExt;

use super::*;
use crate::auth::jwt::{Claims, TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};
use crate::chat::anchor::{AnchorActor, AnchorRole, AnchorTargetType};
use crate::chat::anchor_resolver::resolve_session_scope;
use crate::events::{CrudAction, EntityType, HybridEmitter};
use crate::graph::neighborhood::RawNode;
use crate::modules::chats::anchors::placed_by;
use crate::test_helpers::{router_with_auth_and_events, test_project_named};

struct World {
    app: Router,
    bus: Arc<HybridEmitter>,
    graph: Arc<MockGraphStore>,
    /// Another project than that of the conversations.
    beta: Uuid,
}

struct Told {
    status: StatusCode,
    etag: Option<String>,
    body: Value,
}

impl World {
    async fn new() -> Self {
        let graph = Arc::new(MockGraphStore::new());
        let [alpha, beta] = ["alpha", "beta"].map(test_project_named);
        graph.create_project(&alpha).await.unwrap();
        graph.create_project(&beta).await.unwrap();
        let (app, bus) = router_with_auth_and_events(graph.clone()).await;
        let beta = beta.id;
        Self {
            app,
            bus,
            graph,
            beta,
        }
    }

    /// A conversation of alpha.
    async fn session(&self) -> Uuid {
        let it = test_chat_session(Some("alpha"));
        self.graph.create_chat_session(&it).await.unwrap();
        it.id
    }

    /// `read` is the version of the set that the caller read (`If-Match`).
    async fn ask(
        &self,
        who: &str,
        method: &str,
        uri: &str,
        read: Option<&str>,
        says: Option<Value>,
    ) -> Told {
        let mut asked = asks(who, method, uri, says.as_ref());
        if let Some(read) = read {
            let read = read.parse().unwrap();
            asked.headers_mut().insert(header::IF_MATCH, read);
        }
        let answer = self.app.clone().oneshot(asked).await.unwrap();
        let status = answer.status();
        let etag = answer.headers().get(header::ETAG);
        let etag = etag.map(|etag| etag.to_str().unwrap().to_string());
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX);
        let body = serde_json::from_slice(&body.await.unwrap()).unwrap_or(Value::Null);
        Told { status, etag, body }
    }

    async fn place(&self, who: &str, sid: Uuid, read: Option<&str>, says: Value) -> Told {
        self.ask(who, "POST", &anchors_uri(sid), read, Some(says))
            .await
    }
}

fn anchors_uri(sid: Uuid) -> String {
    format!("/api/chat/sessions/{sid}/anchors")
}

fn file(id: &str) -> Value {
    json!({"target_type": "file", "target_id": id})
}

fn file_as(id: &str, role: &str) -> Value {
    json!({"target_type": "file", "target_id": id, "roles": [role]})
}

const CONFLICT: StatusCode = StatusCode::CONFLICT;
const CREATED: StatusCode = StatusCode::CREATED;

// ============================================================================
// Who places it
// ============================================================================

/// What opens another project to a conversation is a person who anchors it there. An agent that says that a person did
/// (`by`, `placed_by`) places as an agent: who asks is read in the token.
#[tokio::test]
async fn an_agent_that_says_it_is_a_person_opens_no_project() {
    let w = World::new().await;
    for (person, by) in [(false, "agent"), (true, "user")] {
        let sid = w.session().await;
        let who = match person {
            true => test_bearer_token(),
            false => agent_bearer(sid),
        };
        // A note of beta and its neighbour, where the resolver walks.
        let [note, near] = [(); 2].map(|()| Uuid::new_v4().to_string());
        for id in [&note, &near] {
            let mut owners = w.graph.neighborhood_ownership.write().await;
            owners.project_of.insert(id.clone(), w.beta.to_string());
            w.graph.neighborhood_graph.write().await.add_node(RawNode {
                id: id.clone(),
                node_type: "note".into(),
                label: "a note of beta".into(),
                subtitle: None,
                weight: 1.0,
            });
        }
        let mut edges = w.graph.neighborhood_graph.write().await;
        edges.add_edge(&note, &near, "RELATES_TO", 1.0);
        drop(edges);
        for (kind, id) in [("note", note), ("project", w.beta.to_string())] {
            let says = json!({
                "target_type": kind, "target_id": id, "roles": ["mention"],
                "by": "user", "placed_by": "human", "inferred": false, "confidence": 1.0,
            });
            let placed = w.place(&who, sid, None, says).await;
            assert_eq!(placed.status, CREATED, "{}", placed.body);
            assert_eq!(placed.body["anchor"]["by"], by);
        }
        let scope = resolve_session_scope(w.graph.as_ref(), sid, b"secret").await;
        let of_beta = |anchor: AnchorTargetType| anchor == AnchorTargetType::Note;
        let reached = scope.unwrap().anchors;
        let reached = reached.iter().any(|it| of_beta(it.target_type));
        assert_eq!(reached, person);
    }
}

#[test]
fn who_places_it_is_read_in_the_token() {
    let person = Claims {
        sub: Uuid::new_v4().to_string(),
        email: "me@example.com".into(),
        ..Claims::anonymous()
    };
    let with_a = |kind: &str| Claims {
        token_type: Some(kind.into()),
        ..person.clone()
    };
    let (user, agent) = (AnchorActor::User, AnchorActor::Agent);
    let by = |claims: &Claims, session: Option<&str>, signed: bool| {
        placed_by(Some(claims), session, signed).by
    };
    // Somebody who signed in, whatever they say in a header.
    assert_eq!(by(&person, None, true), user);
    assert_eq!(by(&person, Some("s"), true), user);
    for claims in [
        with_a(TOKEN_TYPE_AGENT_SESSION),
        with_a(TOKEN_TYPE_MCP),
        with_a("vault"),
        Claims::anonymous(),
        Claims::service_account("runner-agent:x"),
    ] {
        assert_eq!(by(&claims, None, true), agent, "{claims:?}");
    }
    assert_eq!(placed_by(None, None, true).by, agent);
    // Without authentication, a conversation says that it is one by its header.
    assert_eq!(by(&Claims::anonymous(), None, false), user);
    assert_eq!(by(&Claims::anonymous(), Some("sid"), false), agent);
    assert_eq!(by(&with_a(TOKEN_TYPE_AGENT_SESSION), None, false), agent);
}

/// It mentions, in its own conversation: neither the focus nor the origin, and a focus that a person gave stays.
#[tokio::test]
async fn an_agent_mentions_in_its_own_conversation() {
    let w = World::new().await;
    let (own, other) = (w.session().await, w.session().await);
    let agent = agent_bearer(own);
    let mentioned = w.place(&agent, own, None, file("src/a.rs")).await;
    assert_eq!(mentioned.status, CREATED, "{}", mentioned.body);
    let refused = w.place(&agent, other, None, file("src/a.rs")).await;
    assert_eq!(refused.status, StatusCode::FORBIDDEN, "{}", refused.body);
    let there = w.graph.list_session_anchors(other).await.unwrap();
    assert!(there.is_empty());
    for role in ["focus", "origin"] {
        let refused = w.place(&agent, own, None, file_as("src/b.rs", role)).await;
        assert_eq!(refused.status, StatusCode::FORBIDDEN, "{role}");
    }
    let person = test_bearer_token();
    let focus = w
        .place(&person, own, None, file_as("src/c.rs", "focus"))
        .await;
    let id = focus.body["anchor"]["id"].as_str().unwrap();
    let one = format!("{}/{id}", anchors_uri(own));
    let refused = w.ask(&agent, "DELETE", &one, None, None).await;
    let says = (refused.status, &refused.body["code"]);
    assert_eq!(
        says,
        (StatusCode::FORBIDDEN, &json!("agent_role_forbidden"))
    );
}

// ============================================================================
// The version that was read
// ============================================================================

/// The same thing twice is one anchor, one version and one event.
#[tokio::test]
async fn what_is_so_already_changes_nothing() {
    let w = World::new().await;
    let (sid, me) = (w.session().await, test_bearer_token());
    let mut events = w.bus.subscribe();
    let says = file_as("src/lib.rs", "focus");
    let first = w.place(&me, sid, None, says.clone()).await;
    assert_eq!(
        (first.status, first.etag.as_deref()),
        (CREATED, Some("\"1\""))
    );
    let again = w.place(&me, sid, None, says).await;
    assert_eq!(
        (again.status, again.etag.as_deref()),
        (StatusCode::OK, Some("\"1\""))
    );
    assert_eq!(again.body["changed"], json!(false));
    assert_eq!(again.body["anchor"]["id"], first.body["anchor"]["id"]);
    let all = w.ask(&me, "GET", &anchors_uri(sid), None, None).await;
    assert_eq!(all.body["anchors"].as_array().unwrap().len(), 1);
    assert_eq!(all.body["version"], json!(1));
    let event = events.try_recv().unwrap();
    let of = (event.entity_type, event.action, event.entity_id);
    assert_eq!(
        of,
        (
            EntityType::ChatSession,
            CrudAction::Updated,
            sid.to_string()
        )
    );
    assert!(events.try_recv().is_err());
}

/// Who read a version that is not the last is refused, and told what the set is now.
#[tokio::test]
async fn a_change_of_what_is_no_longer_so_is_refused() {
    let w = World::new().await;
    let (sid, me) = (w.session().await, test_bearer_token());
    let all = anchors_uri(sid);
    let empty = w.ask(&me, "GET", &all, None, None).await;
    assert_eq!(empty.etag.as_deref(), Some("\"0\""));
    let first = w.place(&me, sid, Some("\"0\""), file("a.rs")).await;
    assert_eq!(first.status, CREATED);
    let late = w.place(&me, sid, Some("\"0\""), file("b.rs")).await;
    assert_eq!(
        (late.status, late.etag.as_deref()),
        (CONFLICT, Some("\"1\""))
    );
    assert_eq!(late.body["code"], json!("anchor_set_version_conflict"));
    let now = &late.body["current"];
    assert_eq!(
        (&now["version"], now["anchors"].as_array().unwrap().len()),
        (&json!(1), 1)
    );
    let whim = w.place(&me, sid, Some("abc"), file("b.rs")).await;
    assert_eq!(whim.status, StatusCode::BAD_REQUEST);
    // Whatever it is.
    let any = w.place(&me, sid, Some("*"), file("b.rs")).await;
    assert_eq!(any.status, CREATED);

    let id = first.body["anchor"]["id"].as_str().unwrap();
    let one = format!("{all}/{id}");
    let promote = json!({"action": "promote", "role": "focus"});
    let late = w
        .ask(&me, "PATCH", &one, Some("\"1\""), Some(promote.clone()))
        .await;
    assert_eq!(late.status, CONFLICT);
    let focus = w
        .ask(&me, "PATCH", &one, Some("W/\"2\""), Some(promote))
        .await;
    assert_eq!(focus.status, StatusCode::OK, "{}", focus.body);
    assert_eq!(focus.body["anchor"]["roles"], json!(["focus", "mention"]));
    let gone = w.ask(&me, "DELETE", &one, Some("\"3\""), None).await;
    assert_eq!(
        (gone.status, gone.etag.as_deref()),
        (StatusCode::OK, Some("\"4\""))
    );
    let gone = w.ask(&me, "DELETE", &one, None, None).await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);
    let nowhere = w.place(&me, Uuid::new_v4(), None, file("a.rs")).await;
    let says = (nowhere.status, &nowhere.body["code"]);
    assert_eq!(says, (StatusCode::NOT_FOUND, &json!("session_not_found")));
}

/// Of two who read the same, one passes. There are three focuses at most, whoever comes first.
#[tokio::test]
async fn two_changes_at_once() {
    let w = World::new().await;
    let (sid, me) = (w.session().await, test_bearer_token());
    let focus = |id: &str, read: Option<&'static str>| {
        let says = file_as(id, "focus");
        let (w, me) = (&w, &me);
        async move { w.place(me, sid, read, says).await }
    };
    for id in ["a.rs", "b.rs"] {
        assert_eq!(focus(id, None).await.status, CREATED);
    }
    let read = Some("\"2\"");
    let (one, other) = tokio::join!(focus("c.rs", read), focus("d.rs", read));
    let mut statuses = [one.status, other.status];
    statuses.sort();
    assert_eq!(statuses, [CREATED, CONFLICT]);
    let (one, other) = tokio::join!(focus("e.rs", None), focus("f.rs", None));
    for refused in [one, other] {
        let says = (refused.status, &refused.body["code"]);
        assert_eq!(says, (CONFLICT, &json!("focus_cap_reached")));
    }
    let set = w.graph.get_anchor_set(sid).await.unwrap().unwrap();
    let focuses = set
        .anchors
        .iter()
        .filter(|it| it.has_role(AnchorRole::Focus));
    assert_eq!(focuses.count(), 3);
}

// ============================================================================
// Which conversations are about a thing
// ============================================================================

#[tokio::test]
async fn those_that_are_about_a_plan_come_page_by_page() {
    let w = World::new().await;
    let (plan, me) = (Uuid::new_v4().to_string(), test_bearer_token());
    let mut about = BTreeSet::new();
    for _ in 0..5 {
        let sid = w.session().await;
        about.insert(sid.to_string());
        let on = json!({"target_type": "plan", "target_id": plan});
        assert_eq!(w.place(&me, sid, None, on).await.status, CREATED);
    }
    let on = |kind: &str, id: &str, more: &str| {
        format!("/api/chat/anchored-sessions?target_type={kind}&target_id={id}{more}")
    };
    // An identifier is the same in capitals.
    let written = plan.to_uppercase();
    let (mut seen, mut sizes, mut next) = (BTreeSet::new(), vec![], String::new());
    loop {
        let uri = on("plan", &written, &format!("&limit=2{next}"));
        let page = w.ask(&me, "GET", &uri, None, None).await;
        assert_eq!(page.status, StatusCode::OK, "{}", page.body);
        let items = page.body["items"].as_array().unwrap();
        sizes.push(items.len());
        for it in items {
            assert_eq!(it["anchor"]["target_id"], json!(plan));
            assert!(seen.insert(it["session"]["id"].as_str().unwrap().to_string()));
        }
        match page.body["next_cursor"].as_str() {
            Some(cursor) => next = format!("&cursor={cursor}"),
            None => break,
        }
    }
    assert_eq!((sizes, seen), (vec![2, 2, 1], about));
    for whim in [
        on("plan", &plan, "&limit=101"),
        on("plan", "nope", ""),
        on("reflection", &plan, ""),
    ] {
        let refused = w.ask(&me, "GET", &whim, None, None).await;
        assert_eq!(refused.status, StatusCode::BAD_REQUEST, "{whim}");
    }
}
