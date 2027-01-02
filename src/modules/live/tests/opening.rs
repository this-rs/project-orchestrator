//! Who opens a socket is known before anything is said, whichever socket it is.

use chrono::{Duration, Utc};
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{header, HeaderValue};
use tokio_tungstenite::tungstenite::{Error, Message};
use uuid::Uuid;

use super::{frame_where, rig, rig_that_asks, Client, Rig};
use crate::auth::jwt::Claims;
use crate::auth::refresh;
use crate::neo4j::traits::*;
use crate::test_helpers::{test_auth_config, test_chat_session};
use crate::AuthConfig;

/// Those whose session is open, by their cookie.
async fn signed_in(rig: &Rig, email: &str) -> String {
    let store = &rig.graph;
    let user = store.create_password_user(email, "Ada", "hash");
    let user = user.await.unwrap().id;
    let (raw, until) = (refresh::generate_token(), Utc::now() + Duration::hours(1));
    let hash = refresh::hash_token(&raw);
    let kept = store.create_refresh_token(user, &hash, until);
    kept.await.unwrap();
    raw
}

/// The address of who is told to be there, or the status that the socket is refused with.
async fn opens(rig: &Rig, path: &str, cookie: Option<&str>) -> Result<Value, u16> {
    let mut request = format!("ws://{}{path}", rig.addr)
        .into_client_request()
        .unwrap();
    if let Some(cookie) = cookie {
        let cookie = HeaderValue::try_from(format!("refresh_token={cookie}")).unwrap();
        request.headers_mut().insert(header::COOKIE, cookie);
    }
    let mut ws: Client = match tokio_tungstenite::connect_async(request).await {
        Ok((ws, _)) => ws,
        Err(Error::Http(refused)) => return Err(refused.status().as_u16()),
        Err(broken) => panic!("{broken}"),
    };
    ws.send(Message::text("ready")).await.unwrap();
    let hello = frame_where(&mut ws, |_| true).await;
    assert_eq!(hello["type"], "auth_ok", "it comes first: {hello}");
    Ok(hello["user"]["email"].clone())
}

#[tokio::test]
async fn who_opens_a_socket_is_known_first() {
    let rig = rig_that_asks(Some(test_auth_config())).await;
    let session = test_chat_session(None);
    rig.graph.create_chat_session(&session).await.unwrap();
    let run = rig.plan_run(None).await;
    let cookie = signed_in(&rig, "ada@ffs.holdings").await;
    let sockets = [
        "/ws/events".to_string(),
        "/ws/activity".to_string(),
        format!("/ws/run/{run}"),
        format!("/ws/chat/{}", session.id),
    ];
    for path in &sockets {
        let ada = Ok(Value::from("ada@ffs.holdings"));
        assert_eq!(opens(&rig, path, Some(&cookie)).await, ada, "{path}");
        assert_eq!(opens(&rig, path, None).await, Err(401), "{path}");
        assert_eq!(opens(&rig, path, Some("another")).await, Err(401));
        let ticket = format!("{path}?ticket=another");
        assert_eq!(opens(&rig, &ticket, None).await, Err(401));

        // A ticket says it where the cookie is not sent, or is good for nothing: once. The cookie of somebody comes first.
        let ticket = |who: &str| {
            let given = rig.state.tickets.give(Claims::person("it", who, "It"));
            format!("{path}?ticket={given}")
        };
        let (bob, late) = (ticket("bob@ffs.holdings"), ticket("bob@ffs.holdings"));
        let is_bob = Ok(Value::from("bob@ffs.holdings"));
        assert_eq!(opens(&rig, &bob, None).await, is_bob, "{path}");
        assert_eq!(opens(&rig, &bob, None).await, Err(401), "{path}");
        assert_eq!(opens(&rig, &late, Some("another")).await, is_bob);
        let bob = ticket("bob@ffs.holdings");
        let ada = Ok(Value::from("ada@ffs.holdings"));
        assert_eq!(opens(&rig, &bob, Some(&cookie)).await, ada, "{path}");
    }
    // Who is not known learns nothing: neither what exists here, nor whether what they ask makes sense.
    let nowhere = [
        format!("/ws/chat/{}", Uuid::new_v4()),
        format!("/ws/run/{}", Uuid::new_v4()),
        "/ws/activity?workspace_slug=ghost".to_string(),
        "/ws/events?layers=ghost".to_string(),
    ];
    for path in &nowhere {
        assert_eq!(opens(&rig, path, None).await, Err(401), "{path}");
        let refused = opens(&rig, path, Some(&cookie)).await.unwrap_err();
        assert!([400, 404].contains(&refused), "{path}: {refused}");
    }
}

#[tokio::test]
async fn an_address_that_the_server_does_not_let_in_opens_nothing() {
    let rig = rig_that_asks(Some(AuthConfig {
        allowed_email_domain: Some("other.example".into()),
        ..test_auth_config()
    }));
    let rig = rig.await;
    let cookie = signed_in(&rig, "ada@ffs.holdings").await;
    assert_eq!(opens(&rig, "/ws/events", Some(&cookie)).await, Err(403));
}

#[tokio::test]
async fn a_server_that_asks_nobody_lets_everybody_in() {
    let rig = rig().await;
    let anonymous = Ok(Value::from(Claims::anonymous().email));
    assert_eq!(opens(&rig, "/ws/events", None).await, anonymous);
    // What is not a WebSocket is told so.
    let asked = reqwest::get(format!("http://{}/ws/events", rig.addr));
    assert_eq!(asked.await.unwrap().status(), 400);
}

/// The desktop application hears nothing before it listens: what is said then would be lost.
#[tokio::test]
async fn nothing_is_said_before_the_other_side_is_ready() {
    let rig = rig().await;
    for ready in ["ready", "\"ready\"", "  ready ", r#"{"type":"ready"}"#] {
        let url = format!("ws://{}/ws/events", rig.addr);
        let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        ws.send(Message::text("hello")).await.unwrap();
        ws.send(Message::Binary(vec![1].into())).await.unwrap();
        let silence = std::time::Duration::from_millis(100);
        let early = tokio::time::timeout(silence, ws.next()).await;
        assert!(early.is_err(), "{early:?}");
        ws.send(Message::text(ready)).await.unwrap();
        let hello = frame_where(&mut ws, |_| true).await;
        assert_eq!(hello["type"], "auth_ok", "{ready}");
    }
}
