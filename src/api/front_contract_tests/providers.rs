//! #64–69. Each phase opens a fresh router in a different process. Only
//! the previous phase's Obrain directory carries settings to its successor.
//! All HTTP traffic uses Router::oneshot. No provider, DNS or socket is needed.
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use axum::http::StatusCode;
use serde_json::{json, Value};
use uuid::Uuid;

use super::Screens;
use crate::api::routes::create_router;
use crate::chat::provider::catalog::{policy_pick, resolve_input, StoreCatalog};
use crate::chat::provider::resolver::{resolve, InstanceCatalog, Role, RoutedBy};
use crate::chat::provider::settings::{project_scope, ALIASES_KEY, GLOBAL, POLICY_KEY, ROLES_KEY};
use crate::chat::provider::store;
use crate::neo4j::traits::*;
use crate::obrain::{Creation, ObrainGraphStore};
use crate::test_helpers::{
    answers, asks, mock_app_state, server_state_with, test_auth_config_with_root,
    test_project_named, ROOT_EMAIL,
};

const ALL: &str = "/api/chat/providers";
const ONE: &str = "/api/chat/providers/form-64";
const ROLES: &str = "/api/chat/roles";
const PROJECT: &str = "/api/projects/this/llm-roles";
const OTHER: &str = "/api/projects/obrain/llm-roles";
const ALIASES: &str = "/api/chat/model-aliases";
const POLICY: &str = "/api/chat/model-policy";

// A literal address is checked locally by validate_endpoint_with. Never
// request the provider listing, model catalog, health check, probe or test.
fn instance() -> Value {
    json!({
        "id": "form-64", "kind": "openai_compatible", "label": "Initial",
        "base_url": "http://127.0.0.1:9/v1", "default_model": "local",
        "credential_ref": "none", "cost_source": "unknown", "vision": false,
        "context_window": 200000, "rate_limit": [{
            "kind": "requests", "window": "minute", "max": 7.0,
            "calendar": null, "scope": "instance"
        }]
    })
}

fn global() -> Value {
    json!({"executor": {"provider": "claude-code", "model": "server-default"}})
}

fn project() -> Value {
    json!({
        "executor": {"provider": "claude-code", "model": "project-choice"},
        "pilot": {"provider": "form-64", "alias": "short"}
    })
}

fn aliases() -> Value {
    json!([{"alias": "short", "provider": "form-64", "model": "local"}])
}

fn policy() -> Value {
    json!({
        "mode": "shadow", "rules": {"runner.simple": "short"}, "fallback": ["short"],
        "caps": {"per_task_usd": 1.5, "per_run_usd": 7.0, "per_task_tokens": 4000, "per_run_tokens": 9000}
    })
}

fn off() -> Value {
    json!({
        "mode": "off", "rules": {}, "fallback": [],
        "caps": {"per_task_usd": null, "per_run_usd": null, "per_task_tokens": null, "per_run_tokens": null}
    })
}

// #66 requires the deciding account. Keep the production auth middleware
// and use only the test server's ephemeral authentication configuration.
async fn set_global(screens: &Screens, roles: Value) {
    let root = Uuid::new_v5(&Uuid::NAMESPACE_URL, ROOT_EMAIL.as_bytes());
    let auth = test_auth_config_with_root();
    let jwt = crate::auth::jwt::encode_jwt(root, ROOT_EMAIL, "Root", &auth.jwt_secret, 60);
    let token = jwt.unwrap();
    let request = asks(&format!("Bearer {token}"), "PUT", ROLES, Some(&roles));
    let (status, body) = answers(&screens.0, request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap(), roles);
}

async fn put(screens: &Screens, route: &str, body: Value) -> Value {
    let (status, reply) = screens.ask("PUT", route, Some(body)).await;
    assert_eq!(status, StatusCode::OK, "PUT {route}");
    serde_json::from_slice(&reply).unwrap()
}

async fn document(db: &ObrainGraphStore, scope: &str, key: &str) -> Value {
    // An absent or unreadable document can look like a default in the
    // provider store. Insist that the raw record survived too.
    let raw = db.get_llm_setting(scope, key).await.unwrap().unwrap();
    serde_json::from_str(&raw).unwrap()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Created,
    Edited,
    Inherited,
    Reset,
}

async fn verify(db: &ObrainGraphStore, screens: &Screens, state: State) {
    let mut expected = instance();
    if state != State::Created {
        expected["label"] = json!("Edited");
    }
    if matches!(state, State::Inherited | State::Reset) {
        expected["context_window"] = Value::Null;
        expected["vision"] = Value::Null;
        expected["rate_limit"] = json!([]);
    }
    let raw = document(db, GLOBAL, "instance:form-64").await;
    let decoded = store::instance(db, "form-64").await.unwrap().unwrap();
    assert_eq!(serde_json::to_value(&decoded).unwrap(), raw);
    let public: Value = screens.reads(ONE).await;
    for (field, value) in expected.as_object().unwrap() {
        assert_eq!(raw.get(field), Some(value), "stored {field}");
        assert_eq!(public.get(field), Some(value), "GET {field}");
    }
    assert_eq!(public["origin"], "http://127.0.0.1:9");
    assert_eq!(public["vision_probe"], false);
    assert_eq!(public["auto_consent"], false);
    assert_eq!(public["builtin"], false);
    let reset = state == State::Reset;
    let overridden = matches!(state, State::Created | State::Edited);
    let scope = project_scope("this");
    let global_roles = if reset { json!({}) } else { global() };
    let local_roles = if overridden { project() } else { json!({}) };
    let models = if reset { json!([]) } else { aliases() };
    let rules = if reset { off() } else { policy() };
    for (route, owner, key, expected) in [
        (ROLES, GLOBAL, ROLES_KEY, global_roles),
        (PROJECT, scope.as_str(), ROLES_KEY, local_roles),
        (ALIASES, GLOBAL, ALIASES_KEY, models),
        (POLICY, GLOBAL, POLICY_KEY, rules),
    ] {
        assert_eq!(document(db, owner, key).await, expected, "{owner}/{key}");
        assert_eq!(screens.reads::<Value>(route).await, expected, "GET {route}");
    }
    // A project which never wrote an override has no document, even though
    // the same GET answers {} for that project and a cleared override.
    let other = db.get_llm_setting("project:obrain", ROLES_KEY).await;
    assert!(other.unwrap().is_none());
    assert_eq!(screens.reads::<Value>(OTHER).await, json!({}));
    let roles = store::roles(db, GLOBAL).await.unwrap();
    let names = store::aliases(db).await.unwrap();
    let policy = store::policy(db).await.unwrap();
    let pick = policy_pick(&policy, Role::Executor, Some("simple"), &names);
    if reset {
        assert!(pick.is_none());
    } else {
        let pick = pick.unwrap();
        assert!(!pick.enforced);
        assert_eq!(pick.candidate.provider_id, "form-64");
        assert_eq!(pick.candidate.model.as_deref(), Some("local"));
    }
    for slug in ["this", "obrain"] {
        let project = store::roles(db, &project_scope(slug)).await.unwrap();
        let consents = store::consents(db, slug).await.unwrap();
        let catalog = StoreCatalog::new(store::instances(db).await.unwrap(), &consents);
        assert!(!catalog.is_allowed_for_project("form-64"));
        let input = resolve_input(Role::Executor, None, None, None, &roles, &project, &names);
        let choice = resolve(&input, &catalog).unwrap();
        let (source, model) = if reset {
            (RoutedBy::BuiltinClaudeCode, None)
        } else if slug == "this" && overridden {
            (RoutedBy::ProjectRule, Some("project-choice"))
        } else {
            (RoutedBy::GlobalRule, Some("server-default"))
        };
        assert_eq!(choice.routed_by, source);
        assert_eq!(choice.model.as_deref(), model);
        assert_eq!(choice.provider_id, "claude-code");
    }
}

async fn refused(screens: &Screens) {
    // A signed-in person who is not the deciding account cannot change #66.
    let (status, _) = screens.ask("PUT", ROLES, Some(json!({}))).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = screens.ask("POST", ALL, Some(instance())).await;
    assert_eq!(status, StatusCode::CONFLICT);
    let mut duplicate = aliases();
    duplicate.as_array_mut().unwrap().push(aliases()[0].clone());
    let missing = json!({"pilot":{"provider":"form-64", "alias":"missing"}});
    let mixed = json!({"pilot":{"provider":"form-64", "alias":"short", "model":"local"}});
    let rule = json!({"mode":"enforce","rules":{"runner.simple":"missing"}});
    let caps = json!({"mode":"shadow","caps":{"per_task_usd":-1.0}});
    for (route, body, expected) in [
        (ONE, json!({"label":"invalid", "kind":"codex"}), 422),
        (ONE, json!({"label":"invalid", "context_window":0}), 400),
        (PROJECT, json!({"executor":{"provider":"missing"}}), 404),
        (PROJECT, missing, 400),
        (PROJECT, mixed, 400),
        (ALIASES, duplicate, 400),
        (POLICY, rule, 400),
        (POLICY, caps, 400),
    ] {
        let (status, _) = screens.ask("PUT", route, Some(body)).await;
        assert_eq!(status.as_u16(), expected, "PUT {route}");
    }
}

#[tokio::test]
async fn provider_forms_obrain_process_restart() {
    const PHASE: &str = "PO_PROVIDER_FORM_PHASE";
    const DIRECTORY: &str = "PO_PROVIDER_FORM_DIR";
    let Ok(phase) = std::env::var(PHASE) else {
        let dir = tempfile::tempdir().unwrap();
        let module = module_path!().split_once("::").unwrap().1;
        let name = format!("{module}::provider_forms_obrain_process_restart");
        for phase in ["create", "edit", "clear", "inherit", "defaults"] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &name, "--nocapture"])
                .env(PHASE, phase)
                .env(DIRECTORY, dir.path())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{phase}: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let proof = dir.path().join(phase);
            let marker = std::fs::read_to_string(proof).expect("child did not run");
            println!("provider forms: {phase}, child pid {marker}, closed Obrain");
        }
        return;
    };
    let dir = PathBuf::from(std::env::var_os(DIRECTORY).unwrap());
    let mode = if phase == "create" {
        Creation::Permise
    } else {
        Creation::Interdite
    };
    let db = Arc::new(ObrainGraphStore::open(dir.join("base"), mode).unwrap());
    assert!(db.rapport_d_ouverture().en_quarantaine.is_empty());
    let mut state = mock_app_state();
    state.neo4j = db.clone();
    let server = server_state_with(state, None, Some(test_auth_config_with_root())).await;
    let screens = Screens::new(create_router(server));
    match phase.as_str() {
        "create" => {
            for project in ["this", "obrain"].map(test_project_named) {
                db.create_project(&project).await.unwrap();
            }
            assert_eq!(screens.reads::<Value>(POLICY).await, off());
            let original = db.get_llm_setting(GLOBAL, POLICY_KEY).await.unwrap();
            assert!(original.is_none());
            let (status, _) = screens.ask("POST", ALL, Some(instance())).await;
            assert_eq!(status, StatusCode::CREATED);
            assert_eq!(put(&screens, ALIASES, aliases()).await, aliases());
            set_global(&screens, global()).await;
            assert_eq!(put(&screens, PROJECT, project()).await, project());
            assert_eq!(put(&screens, POLICY, policy()).await, policy());
            refused(&screens).await;
            verify(&db, &screens, State::Created).await;
        }
        "edit" => {
            verify(&db, &screens, State::Created).await;
            let changed = put(&screens, ONE, json!({"label":"Edited"})).await;
            assert_eq!(changed["consents_invalidated"], false);
            verify(&db, &screens, State::Edited).await;
        }
        "clear" => {
            verify(&db, &screens, State::Edited).await;
            let clear = json!({"context_window":null, "vision":null, "rate_limit":[]});
            put(&screens, ONE, clear).await;
            put(&screens, PROJECT, json!({})).await;
            verify(&db, &screens, State::Inherited).await;
        }
        "inherit" => {
            verify(&db, &screens, State::Inherited).await;
            set_global(&screens, json!({})).await;
            put(&screens, POLICY, json!({"mode":"off"})).await;
            put(&screens, ALIASES, json!([])).await;
            verify(&db, &screens, State::Reset).await;
        }
        "defaults" => verify(&db, &screens, State::Reset).await,
        _ => panic!("unexpected provider form phase"),
    }
    drop(screens);
    db.close().await.unwrap();
    drop(db);
    std::fs::write(dir.join(&phase), std::process::id().to_string()).unwrap();
}
