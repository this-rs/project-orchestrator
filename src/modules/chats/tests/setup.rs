//! How the chat is set, and the models that are shown.

use super::*;

/// The tools of PO are allowed when nothing is said of the tools.
#[tokio::test]
async fn a_mode_alone_allows_the_tools_of_this_server() {
    let h = action_harness(None).await;
    let mode = json!({"mode": "acceptEdits"});
    let uri = "/api/chat/config/permissions";
    let (status, set) = call(&h.app, auth_json("PUT", uri, mode)).await;
    let all = json!({
        "mode": "acceptEdits", "allowed_tools": ["mcp__project-orchestrator__*"],
        "disallowed_tools": [],
    });
    assert_eq!((status, set), (StatusCode::OK, all));
}

/// The first steps of the interface (`/setup`) come before one signs in, and it keeps no list of its own. A colour would
/// be lost in production (the classes that Tailwind does not find in the interface are not kept): it chooses its own.
#[tokio::test]
async fn the_models_are_shown_to_anybody_and_say_no_colour() {
    let h = action_harness(None).await;
    let (status, models) = call(&h.app, asks("", "GET", "/api/chat/models", None)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!models.to_string().contains("bg-"), "{models}");
    let fields = ["id", "family", "version", "tier", "shortLabel", "fullLabel"];
    let first = fields.map(|field| models[0][field].clone());
    let opus = [
        "claude-opus-5-5",
        "opus",
        "5.5",
        "current",
        "Opus 5.5",
        "Claude Opus 5.5",
    ];
    assert_eq!(first, opus.map(Value::from));
}
