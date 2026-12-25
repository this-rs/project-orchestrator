//! The instances that a person makes, looks at and tries.

use super::*;

const ALL: &str = "/api/chat/providers";
const FAR: &str = "https://8.8.8.8/v1";

/// The entry of an instance in the list, for the chats of a project or of none.
async fn listed(app: &Router, project: Option<&str>, id: &str) -> (Value, Value) {
    let of = project.map_or(String::new(), |slug| format!("?project_slug={slug}"));
    let (status, listing) = reply(app, auth_get(&format!("{ALL}{of}"))).await;
    assert_eq!(status, StatusCode::OK, "{listing}");
    let mut all = listing["providers"].as_array().unwrap().iter();
    let entry = all.find(|it| it["id"] == id).cloned();
    (entry.unwrap_or(Value::Null), listing)
}

#[tokio::test]
async fn claude_code_is_there_and_needs_no_consent() {
    // The test says whether its CLI is there: what the list says does not depend on the machine.
    let app = create_router(server(Some(true), with_root()).await);
    for project in [None, Some("p")] {
        let (entry, listing) = listed(&app, project, "claude-code").await;
        assert_eq!(listing["default_provider"], "claude-code");
        assert_eq!(listing["providers"][0], entry);
        let says = ["kind", "builtin", "allowed_for_project", "credential"];
        let says = says.map(|field| entry[field].clone());
        assert_eq!(json!(says), json!(["claude_code", true, true, "none"]));
        assert!(entry["health"]["state"].is_string());
        // The engine says itself that it reads images: nothing is forced here.
        assert_eq!(entry["models"][0]["capabilities"]["images"], true);
    }
    let provider = ClaudeCodeProvider::new(ClaudeCodeConfig::default());
    assert!(provider.capabilities(None).images);
    for model in provider.catalog().await.unwrap_or_default() {
        assert!(
            provider.capabilities(Some(&model.id)).images,
            "{}",
            model.id
        );
    }
}

/// B2: without its CLI it is listed and is not the default, which is the only instance that the project allowed.
#[tokio::test]
async fn without_its_cli_the_default_is_the_only_one_that_is_allowed() {
    let app = create_router(server(Some(false), with_root()).await);
    let default = async |project: &str| {
        let (entry, listing) = listed(&app, Some(project), "claude-code").await;
        assert_eq!(entry["is_default"], false, "{entry}");
        listing["default_provider"].clone()
    };
    assert_eq!(default("p").await, Value::Null);
    reply(&app, auth_json("POST", ALL, deepseek(FAR))).await;
    assert_eq!(default("p").await, Value::Null);
    let origin = json!({"origin": "https://8.8.8.8"});
    let consent = "/api/projects/p/llm-consents/deepseek";
    let (status, _) = reply(&app, auth_json("PUT", consent, origin)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(default("p").await, "deepseek");
    assert_eq!(default("q").await, Value::Null);
}

/// The list says where it goes, never by which path; the form that changes it has it all.
#[tokio::test]
async fn an_instance_is_made_and_shown_without_a_secret() {
    let app = test_app().await;
    let (status, made) = reply(&app, auth_json("POST", ALL, deepseek(FAR))).await;
    assert_eq!(status, StatusCode::CREATED, "{made}");
    let fields = [
        "origin",
        "base_url",
        "default_model",
        "cost_source",
        "credential_ref",
        "builtin",
    ];
    let says = json!([
        "https://8.8.8.8",
        FAR,
        "deepseek-chat",
        "priced",
        "vault:deepseek",
        false
    ]);
    let (status, one) = reply(&app, auth_get(&format!("{ALL}/deepseek"))).await;
    assert_eq!(status, StatusCode::OK, "{one}");
    for shown in [&made, &one] {
        assert_eq!(json!(fields.map(|field| &shown[field])), says);
        assert!(shown.get("preset").is_some(), "{shown}");
    }
    let (status, _) = reply(&app, auth_json("POST", ALL, deepseek(FAR))).await;
    assert_eq!(status, StatusCode::CONFLICT);

    let (entry, listing) = listed(&app, Some("p"), "deepseek").await;
    let fields = [
        "endpoint_origin",
        "credential",
        "allowed_for_project",
        "builtin",
    ];
    let says = json!(["https://8.8.8.8", "vault:deepseek", false, false]);
    assert_eq!(json!(fields.map(|field| &entry[field])), says);
    let listing = listing.to_string();
    assert!(
        !listing.contains("base_url") && !listing.contains("/v1"),
        "{listing}"
    );
    for (id, status) in [
        ("nope", StatusCode::NOT_FOUND),
        ("claude-code", StatusCode::FORBIDDEN),
    ] {
        assert_eq!(
            reply(&app, auth_get(&format!("{ALL}/{id}"))).await.0,
            status
        );
    }
}

#[tokio::test]
async fn an_instance_holds_no_key_and_goes_to_no_private_address() {
    let app = test_app().await;
    let with = |field: &str, says: &str| {
        let mut draft = deepseek(FAR);
        draft[field] = json!(says);
        draft
    };
    let make = async |draft: Value| reply(&app, auth_json("POST", ALL, draft)).await;
    for (draft, status) in [
        (
            with("api_key", "sk-live-123"),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            with("credential_ref", "sk-live-123"),
            StatusCode::BAD_REQUEST,
        ),
        (with("id", "claude-code"), StatusCode::FORBIDDEN),
    ] {
        let (refused, why) = make(draft.clone()).await;
        assert_eq!(refused, status, "{draft}: {why}");
        assert!(!why.to_string().contains("sk-live"), "{why}");
    }
    for address in [
        "http://8.8.8.8/v1",
        "https://169.254.169.254/latest",
        "https://10.0.0.5/v1",
        "https://u:p@8.8.8.8/v1",
    ] {
        let (status, why) = make(deepseek(address)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{address}: {why}");
    }
    // A variable of the server is no credential unless it was declared as one.
    let (status, why) = make(with("credential_ref", "env:HOME")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        why.to_string().contains("CHAT_PROVIDER_ENV_CREDENTIALS"),
        "{why}"
    );
    let builtin = asks(&person(), "DELETE", &format!("{ALL}/claude-code"), None);
    assert_eq!(reply(&app, builtin).await.0, StatusCode::FORBIDDEN);
}

/// A32, in `provider-errors.md`: what one signs in to nowhere sends nothing to others.
#[tokio::test]
async fn without_authentication_nothing_goes_to_a_third_party() {
    let app = create_router(server(None, None).await);
    let (status, why) = reply(&app, auth_json("POST", ALL, deepseek(FAR))).await;
    assert_eq!(status, StatusCode::CONFLICT, "{why}");
}

// ============================================================================
// The models that it has
// ============================================================================

/// One that is written in the base: the routes refuse the address of this machine, where the test answers.
async fn models(kind: &str, base_url: &str, default_model: Option<&str>) -> Vec<String> {
    let state = server(None, with_root()).await;
    let record = InstanceRecord {
        id: "local".into(),
        kind: kind.into(),
        preset: (kind == "openai_compatible").then(|| "llama_server".to_string()),
        label: "Local".into(),
        base_url: base_url.into(),
        origin: "http://127.0.0.1".into(),
        default_model: default_model.map(str::to_string),
        cost_source: "free".into(),
        credential_ref: "none".into(),
        ..Default::default()
    };
    let (key, record) = (format!("{INSTANCE_PREFIX}local"), json!(record).to_string());
    let store = state.orchestrator.neo4j_arc();
    store.put_llm_setting(GLOBAL, &key, &record).await.unwrap();
    let app = create_router(state);
    let (status, models) = reply(&app, auth_get(&format!("{ALL}/local/models"))).await;
    assert_eq!(status, StatusCode::OK, "{models}");
    let nobody = auth_get(&format!("{ALL}/nope/models"));
    assert_eq!(reply(&app, nobody).await.0, StatusCode::NOT_FOUND);
    let models = models.as_array().unwrap().iter();
    models
        .map(|it| it["id"].as_str().unwrap().to_string())
        .collect()
}

/// An endpoint that lists these models, or answers `status`.
async fn endpoint(models: &[&str], status: u16) -> wiremock::MockServer {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};
    let models: Vec<_> = models.iter().map(|id| json!({ "id": id })).collect();
    let list = json!({"object": "list", "data": models});
    let there = MockServer::start().await;
    let asked = Mock::given(method("GET")).and(path("/v1/models"));
    let answer = ResponseTemplate::new(status).set_body_json(list);
    asked.respond_with(answer).mount(&there).await;
    there
}

/// Its default first, whether the endpoint lists it or not, then what this one says, each once. When it says nothing, the
/// choice is not left empty.
#[tokio::test]
async fn the_models_of_an_instance_are_those_of_its_endpoint() {
    for (there, status, default, all) in [
        (
            &["b", "a", "c", "b"][..],
            200,
            Some("a"),
            &["a", "b", "c"][..],
        ),
        (&["chat", "reasoner"], 200, None, &["chat", "reasoner"]),
        (&["a"], 200, Some("z"), &["z", "a"]),
        (&[], 200, Some("kept"), &["kept"]),
        (&["a"], 500, Some("kept"), &["kept"]),
    ] {
        let endpoint = endpoint(there, status).await;
        let at = format!("{}/v1", endpoint.uri());
        assert_eq!(models("openai_compatible", &at, default).await, all);
    }
    let nobody_listens = "http://127.0.0.1:9/v1";
    assert_eq!(
        models("openai_compatible", nobody_listens, Some("kept")).await,
        ["kept"]
    );
    // Codex chooses its own: no endpoint is asked.
    assert_eq!(models("codex", "", Some("gpt-x")).await, ["gpt-x"]);
}

#[tokio::test]
async fn the_models_say_the_efforts_that_their_engine_told() {
    let state = server(Some(true), with_root()).await;
    let app = create_router(state.clone());
    let mut engine = deepseek(FAR);
    engine["default_model"] = json!("m");
    reply(&app, auth_json("POST", ALL, engine)).await;
    let efforts = async || {
        let (entry, _) = listed(&app, None, "deepseek").await;
        entry["models"][0].get("supported_efforts").cloned()
    };
    assert_eq!(efforts().await, None);
    let mut told = ModelInfo::new("m");
    told.supported_efforts = Some(Vec::new());
    let manager = state.chat_manager.as_ref().unwrap();
    manager.effort_catalog.keep("deepseek", &[told]);
    assert_eq!(efforts().await, Some(json!([])));
}

// ============================================================================
// Those that are programs, and whether they answer
// ============================================================================

/// Codex runs here: what is consented to is the program, and there is no address nor command in its record.
#[tokio::test]
async fn an_instance_that_is_a_program() {
    let app = test_app().await;
    let make = async |draft: Value| reply(&app, auth_json("POST", ALL, draft)).await;
    let codex = json!({"id": "codex", "kind": "codex", "label": "Codex"});
    let (status, made) = make(codex.clone()).await;
    assert_eq!(
        (status, &made["origin"]),
        (StatusCode::CREATED, &json!("process:codex"))
    );
    let (entry, _) = listed(&app, Some("p"), "codex").await;
    let says = ["kind", "endpoint_origin", "origin"].map(|field| entry[field].clone());
    assert_eq!(json!(says), json!(["codex", null, "process:codex"]));
    let consent = json!({"provider_id": "codex", "origin": "process:codex"});
    let consent = auth_json("PUT", "/api/projects/p/llm-consent", consent);
    assert_eq!(reply(&app, consent).await.0, StatusCode::OK);
    let (tried, verdict) = reply(&app, auth_json("POST", &format!("{ALL}/test"), codex)).await;
    assert_eq!(
        (tried, verdict["ok"].is_boolean()),
        (StatusCode::OK, true),
        "{verdict}"
    );

    let with_an_address = json!({"id": "codex2", "kind": "codex", "base_url": FAR});
    assert_eq!(make(with_an_address).await.0, StatusCode::BAD_REQUEST);
    let with_a_command = json!({"id": "x", "kind": "acp", "command": ["sh", "-c", "evil"]});
    assert_eq!(
        make(with_a_command).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    // ACP names a command that the server declared: none is here.
    let undeclared = json!({"id": "oc", "kind": "acp", "preset": "opencode"});
    let (status, why) = make(undeclared).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        why.to_string().contains("CHAT_PROVIDER_ACP_COMMANDS"),
        "{why}"
    );
}

/// A try answers a verdict, whatever happened.
#[tokio::test]
async fn an_instance_is_tried() {
    let app = test_app().await;
    let trial = async |draft: Value| {
        let (status, says) = reply(&app, auth_json("POST", &format!("{ALL}/test"), draft)).await;
        assert_eq!(
            (status, &says["ok"]),
            (StatusCode::OK, &json!(false)),
            "{says}"
        );
        says["health"].clone()
    };
    let private = trial(deepseek("https://10.1.2.3/v1")).await;
    assert_eq!(private["code"], "endpoint_private_address");
    // A key does not go to an address that nobody has saved yet.
    let draft = trial(deepseek(FAR)).await;
    assert_eq!(draft["code"], "credential_test_requires_saved_instance");
    let (status, _) = reply(&app, auth_json("POST", ALL, deepseek(FAR))).await;
    assert_eq!(status, StatusCode::CREATED);
    // Then it is in a vault that nobody opened.
    let saved = trial(deepseek(FAR)).await;
    let says = (&saved["code"], &saved["state"]);
    assert_eq!(
        says,
        (&json!("credentials_locked"), &json!("auth_required"))
    );
    let mut without_a_key = deepseek("http://127.0.0.1:9/v1");
    without_a_key["credential_ref"] = json!("none");
    trial(without_a_key.clone()).await;

    // One that is saved says how it is now.
    without_a_key["id"] = json!("closed");
    let (status, _) = reply(&app, auth_json("POST", ALL, without_a_key)).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, health) = reply(&app, auth_get(&format!("{ALL}/closed/status"))).await;
    assert_eq!(status, StatusCode::OK);
    let state = health["state"].as_str().unwrap();
    assert!(!["ok", "unknown"].contains(&state), "{health}");
}
