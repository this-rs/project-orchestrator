//! W089. Exercise the actual management routes on a private, disposable vault.
//! The Leptos test page has no unlock UI, values, evidence of unlock or access
//! to a server. It can ask for four fixed actions, once each, in order.
use project_orchestrator::*;
#[path = "../src/test_helpers.rs"]
mod test_helpers;

use axum::Router;
use chrono::{DateTime, Utc};
use project_orchestrator::api::routes::create_router;
use project_orchestrator::vault::{SharedMasker, VaultService};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use test_helpers::{
    answers, asks, mock_app_state, server_state_with, test_auth_config, test_bearer_token,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

const ROOT: &str = "/api/vault";
const ITEM: &str = "/api/vault/secrets/w089-item";
const GRANTS: &str = "/api/vault/grants";
const MARKER: &str = "w089-synthetic-ephemeral-value";
const PHRASE: &str = "w089-local-test-only-unlock";

struct Fixture {
    app: Router,
    vault: Arc<VaultService>,
    user: String,
}

impl Fixture {
    async fn open(file: &Path) -> Self {
        let vault = Arc::new(
            VaultService::open(file, Default::default(), SharedMasker::default()).unwrap(),
        );
        let mut state = server_state_with(mock_app_state(), None, Some(test_auth_config())).await;
        Arc::get_mut(&mut state).unwrap().vault = vault.clone();
        let app = create_router(state);
        Self {
            app,
            vault,
            user: test_bearer_token(),
        }
    }

    async fn request(
        &self,
        method: &str,
        path: &str,
        proof: Option<&str>,
        body: Option<Value>,
        expected: u16,
    ) -> Value {
        let mut req = asks(&self.user, method, path, body.as_ref());
        if let Some(key) = proof {
            req.headers_mut()
                .insert("x-vault-proof", key.parse().unwrap());
        }
        let (status, result) = answers(&self.app, req).await;
        assert_eq!(status.as_u16(), expected);
        assert!(!result.contains(MARKER) && !result.contains(PHRASE));
        if let Some(key) = proof {
            assert!(!result.contains(key));
        }
        if expected == 204 {
            assert!(result.is_empty());
            Value::Null
        } else {
            serde_json::from_str(&result).expect("management response was not JSON")
        }
    }

    async fn unlock(&self, first: bool) -> String {
        let (path, status) = if first {
            ("/api/vault/init", 201)
        } else {
            ("/api/vault/unlock", 200)
        };
        let body = self
            .request(
                "POST",
                path,
                None,
                Some(json!({"passphrase":PHRASE,"minutes":10})),
                status,
            )
            .await;
        let key = body["unlock_proof"].as_str().unwrap();
        assert!(!key.is_empty());
        key.to_owned()
    }
    async fn inspect(&self, items: usize, grants: usize, requests: usize, unlocked: bool) -> Value {
        let state = self.request("GET", ROOT, None, None, 200).await;
        assert_eq!(state["initialized"], true);
        assert!(state["unavailable"].is_null());
        assert_eq!(state["unlocked_until"].is_string(), unlocked);
        assert_eq!(state["secret_count"], items);
        for (field, size) in [
            ("secrets", items),
            ("grants", grants),
            ("requests", requests),
        ] {
            assert_eq!(state[field].as_array().unwrap().len(), size);
        }
        if items == 1 {
            let item = &state["secrets"][0];
            assert_eq!(item["name"], "w089-item");
            assert_eq!(item["description"], "Fixture metadata");
            assert!(item.get("value").is_none());
        }
        state
    }
}

struct Page {
    child: tokio::process::Child,
    actions: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    receipts: tokio::process::ChildStdin,
}

impl Page {
    fn launch() -> Self {
        let mut child = Command::new("node")
            .arg("e2e/vault-fixture.cjs")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let actions = BufReader::new(child.stdout.take().unwrap()).lines();
        let receipts = child.stdin.take().unwrap();
        Self {
            child,
            actions,
            receipts,
        }
    }
    async fn wait(&mut self, expected: &str) {
        let command = self.actions.next_line().await.unwrap();
        assert!(
            command.as_deref() == Some(expected),
            "unexpected fixture command"
        );
    }
    async fn confirm(&mut self, receipt: &str) {
        self.receipts.write_all(receipt.as_bytes()).await.unwrap();
        self.receipts.write_all(b"\n").await.unwrap();
        self.receipts.flush().await.unwrap();
    }
}

async fn exercise(mut page: Option<Page>) {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("vault.json");
    let app = Fixture::open(&file).await;
    let proof = app.unlock(true).await;
    app.inspect(0, 0, 0, true).await;

    if let Some(p) = &mut page {
        p.wait("putSecret").await;
    }
    app.request(
        "PUT",
        ITEM,
        Some(&proof),
        Some(json!({"value":MARKER,"description":"Fixture metadata"})),
        204,
    )
    .await;
    let item = app.inspect(1, 0, 0, true).await["secrets"][0].clone();
    if let Some(p) = &mut page {
        p.confirm("204 · 1 item").await;
        p.wait("createGrant").await;
    }

    // No provider and no agent. The grant targets a new, nonexistent session.
    let scope = json!({"kind":"session","value":Uuid::new_v4()});
    let names = json!({"kind":"names","names":["w089-item"]});
    let grant = app
        .request(
            "POST",
            GRANTS,
            Some(&proof),
            Some(json!({"secrets":names,"scope":scope,"minutes":10})),
            201,
        )
        .await;
    let grant_id: Uuid = serde_json::from_value(grant["id"].clone()).unwrap();
    assert!(!grant_id.is_nil());
    assert!(grant["scope"] == scope && grant["secrets"] == names);
    let at = |field: &str| serde_json::from_value::<DateTime<Utc>>(grant[field].clone()).unwrap();
    assert_eq!(
        at("expires_at") - at("created_at"),
        chrono::Duration::minutes(10)
    );
    assert!(app.inspect(1, 1, 0, true).await["grants"][0] == grant);
    drop(proof);
    drop(app);

    // Recreate the service and the router. No proof survives a reopen.
    let app = Fixture::open(&file).await;
    let restored = app.inspect(1, 1, 0, false).await;
    assert!(restored["secrets"][0] == item && restored["grants"][0] == grant);
    let session = Uuid::new_v4().to_string();
    let card = app
        .vault
        .open_request(
            "w089-item",
            "Disposable request",
            &session,
            None,
            Utc::now(),
        )
        .unwrap();
    let requests = app.inspect(1, 1, 1, false).await;
    assert!(requests["requests"][0]["id"] == json!(card.id));
    assert!(requests["requests"][0]["session_id"] == session);
    if let Some(p) = &mut page {
        p.confirm("201 · 1 grant").await;
        p.wait("answer").await;
    }

    // Declining this synthetic request must leave the vault locked and create no grant.
    let path = format!("{ROOT}/requests/{}/answer", card.id);
    let answer = app
        .request("POST", &path, None, Some(json!({"action":"decline"})), 200)
        .await;
    assert!(answer == json!({"outcome":"declined","grant":null,"unlock_proof":null}));
    let after = app.inspect(1, 1, 0, false).await;
    assert!(after["grants"][0] == grant && after["secrets"][0] == item);
    // The test fixture revokes its temporary grant before the deletion.
    app.request("DELETE", &format!("{GRANTS}/{grant_id}"), None, None, 204)
        .await;
    app.inspect(1, 0, 0, false).await;
    if let Some(p) = &mut page {
        p.confirm("200 · declined").await;
        p.wait("deleteSecret").await;
    }

    let proof = app.unlock(false).await;
    app.request("DELETE", ITEM, Some(&proof), None, 204).await;
    app.inspect(0, 0, 0, true).await;
    drop(proof);
    drop(app);
    Fixture::open(&file).await.inspect(0, 0, 0, false).await;
    if let Some(mut p) = page {
        p.confirm("204 · 0 items").await;
        drop(p.receipts);
        assert!(p.actions.next_line().await.unwrap().is_none());
        assert!(p.child.wait().await.unwrap().success());
    }
}

#[tokio::test]
async fn native_vault_four_writes_survive_two_reopens() {
    exercise(None).await;
}

#[tokio::test]
#[ignore = "the migration workflow supplies the separate Leptos test build and Chromium"]
async fn leptos_vault_fixture_drives_the_four_native_writes() {
    tokio::time::timeout(Duration::from_secs(120), exercise(Some(Page::launch())))
        .await
        .unwrap();
}
