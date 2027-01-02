//! Those that there are, on a server that runs some of them.

use std::collections::HashMap;

use po_contract::conversations::{Branch, ConversationSeen};

use super::*;
use crate::auth::jwt::ANONYMOUS_USER_ID;
use crate::chat::segment_state::{Reason, Rule, SessionState};
use crate::chat::types::SessionActivity;
use crate::modules::chats::sessions::view;
use crate::neo4j::agent_execution::AgentExecutionNode;
use crate::notes::{Note, NoteStatus, NoteType};

/// Its program stops and its place is free, and it stays: a message takes it up again. One that is closed already can be
/// closed again, by two at once too.
#[tokio::test]
async fn one_that_is_closed_stays() {
    let h = action_harness(None).await;
    let sid = seed_session(&h).await;
    test_support::insert_live_session_without_cli(&h.manager, &sid.to_string()).await;
    assert_eq!(h.manager.active_session_count().await, 1);
    let close = |id: Uuid| auth_post(&format!("/api/chat/sessions/{id}/close"), "{}");
    let two = tokio::join!(call(&h.app, close(sid)), call(&h.app, close(sid)));
    let later = call(&h.app, close(sid)).await;
    for closed in [two.0, two.1, later] {
        assert_eq!(closed, (StatusCode::OK, json!({"closed": true})));
    }
    assert_eq!(h.manager.active_session_count().await, 0);
    assert!(h.graph.get_chat_session(sid).await.unwrap().is_some());
    let (status, _) = call(&h.app, close(Uuid::new_v4())).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

/// Each says what it does now, in a list as by itself, and in its tree.
#[tokio::test]
async fn one_that_runs_says_so() {
    let h = action_harness(None).await;
    let (runs, rests) = (seed_session(&h).await, seed_session(&h).await);
    test_support::insert_live_session_without_cli(&h.manager, &runs.to_string()).await;
    let read = async |uri: String| call(&h.app, auth_get(&uri)).await.1;
    let page = read("/api/chat/sessions".into()).await;
    for it in page["items"].as_array().unwrap() {
        let live = it["activity"]["live"] == true;
        assert_eq!(live, it["id"] == json!(runs), "{it}");
    }
    let now = read("/api/chat/live-activity".into()).await;
    let now = now["sessions"].as_object().unwrap().clone();
    let named: Vec<_> = now.keys().cloned().collect();
    assert_eq!(named, [runs.to_string()]);
    for (id, status) in [(runs, "active"), (rests, "closed")] {
        let it = read(format!("/api/chat/sessions/{id}")).await;
        assert_eq!(it.get("activity").is_some(), id == runs, "{it}");
        let tree = read(format!("/api/chat/sessions/{id}/tree")).await;
        assert_eq!(tree[0]["status"], status, "{tree}");
        // What a list says of it is there too, as the screens read it.
        let branches: Vec<Branch> = serde_json::from_value(tree).unwrap();
        let listed: ConversationSeen = serde_json::from_value(it).unwrap();
        let (branch, listed) = (&branches[0], &listed.session);
        assert_eq!(
            (&branch.title, branch.updated_at, &branch.activity),
            (&listed.title, Some(listed.updated_at), &listed.activity)
        );
        assert!(branch.message_count.is_some());
    }
}

/// A list says how many each opened, in one read: a screen no longer asks for those of each.
#[tokio::test]
async fn a_list_says_how_many_each_opened() {
    let h = action_harness(None).await;
    let parent = seed_session(&h).await;
    let mut child = test_chat_session(None);
    let says = json!({"type": "conversation", "parent_session_id": parent});
    child.spawned_by = Some(says.to_string());
    h.graph.create_chat_session(&child).await.unwrap();
    let all = auth_get("/api/chat/sessions?include_detached=true");
    let (_, page) = call(&h.app, all).await;
    let many = page["items"].as_array().unwrap().iter();
    let many = many.map(|it| (it["id"].clone(), it.get("children").cloned()));
    let many: HashMap<_, _> = many.map(|(id, many)| (id.to_string(), many)).collect();
    assert_eq!(many[&json!(parent).to_string()], Some(json!(1)));
    // One that opened none says nothing of it, as before.
    assert_eq!(many[&json!(child.id).to_string()], None);
}

/// An agent, and the cockpit, see that a conversation belongs to nobody before they are refused: 1 306 of 3 571 did on
/// the 2nd of December. A blank owner is nobody.
#[test]
fn whether_it_belongs_to_somebody() {
    let anonymous = ANONYMOUS_USER_ID.to_string();
    for (owner, somebody) in [
        (Some("11111111-1111-1111-1111-111111111111"), true),
        (Some("   "), false),
        (Some(""), false),
        (Some(anonymous.as_str()), false),
        (None, false),
    ] {
        let mut it = test_chat_session(None);
        it.owner = owner.map(str::to_string);
        assert_eq!(view(it).has_owner, somebody, "{owner:?}");
    }
}

#[tokio::test]
async fn what_a_run_cost() {
    let h = action_harness(None).await;
    let run = Uuid::new_v4();
    for (provider, model, class, usd, basis) in [
        ("claude-code", "opus", "complex", 2.0, "reported"),
        ("claude-code", "opus", "simple", 3.0, "subscription"),
        ("local", "llama", "simple", 0.0, "unknown"),
    ] {
        let mut it = AgentExecutionNode::new(run, Uuid::new_v4());
        it.provider_id = provider.into();
        it.model = Some(model.into());
        it.task_class = Some(class.into());
        it.cost_usd = usd;
        it.cost_basis = Some(basis.into());
        h.graph.create_agent_execution(&it).await.unwrap();
    }
    let costs = format!("/api/chat/runs/{run}/costs");
    let (status, costs) = call(&h.app, auth_get(&costs)).await;
    assert_eq!(status, StatusCode::OK, "{costs}");
    let total = &costs["total"];
    assert_eq!(
        (&total["marginal_usd"], &total["notional_usd"]),
        (&json!(2.0), &json!(3.0))
    );
    assert_eq!(total["unknown_cost_executions"], 1);
    assert_eq!(costs["by_provider"]["claude-code"]["executions"], 2);
    assert_eq!(costs["by_task_class"]["simple"]["executions"], 2);
    assert_eq!(costs["by_model"]["llama"]["unknown_cost_executions"], 1);
}

/// The interface reads these five by their names. What came later (SEG-1) is added when it is known, and one that was
/// written before is still read.
#[test]
fn what_is_said_of_one_that_works() {
    let mut now = SessionActivity {
        live: true,
        streaming: true,
        pending_permissions: 2,
        monitors: 1,
        bash_tasks: 3,
        ..Default::default()
    };
    let five = json!({
        "live": true, "streaming": true, "pending_permissions": 2, "monitors": 1, "bash_tasks": 3,
    });
    assert_eq!(json!(now), five);
    let before: SessionActivity = serde_json::from_value(five).unwrap();
    assert_eq!(before, now);
    now.state = Some(SessionState::Stalled);
    now.state_reason = Some(Reason {
        rule: Rule::NoEventFor,
        event: Some("tool_timing".into()),
        age_ms: 2_400_000,
    });
    let says = json!(now);
    assert_eq!(
        (&says["state"], &says["live"]),
        (&json!("stalled"), &json!(true))
    );
    let reason = json!({"rule": "no_event_for", "event": "tool_timing", "age_ms": 2_400_000});
    assert_eq!(says["state_reason"], reason);
    assert_eq!(
        serde_json::from_value::<SessionActivity>(says).unwrap(),
        now
    );
}

/// The agents that wrote get their node, and the answer says how many: without it, « nothing to do » and « done » look the
/// same.
#[tokio::test]
async fn the_old_ones_get_what_the_new_ones_have() {
    let h = action_harness(None).await;
    let by = format!("agent:{}", Uuid::new_v4());
    let mut note = Note::new(None, NoteType::Guideline, "a foundation".into(), by);
    note.status = NoteStatus::Active;
    h.graph.create_note(&note).await.unwrap();
    let uri = "/api/chat/sessions/backfill-previews";
    let (status, said) = call(&h.app, auth_post(uri, "{}")).await;
    assert_eq!(status, StatusCode::OK, "{said}");
    let agents = &said["agents"];
    assert_eq!(agents["from_notes"], 1, "{said}");
    assert!(agents["after"].as_u64() >= Some(1), "{said}");
    assert!(
        agents["authored"].is_number() && agents["lived"].is_number(),
        "{said}"
    );
}
