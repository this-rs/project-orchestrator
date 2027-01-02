//! `/ws/run/{run_id}`: where an execution is, what it tells, what its agents say, and its end.

use futures::StreamExt;
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use uuid::Uuid;

use super::{frame_where, rig, Client, Rig, WAIT};
use crate::chat::manager::test_support;
use crate::chat::types::ChatEvent;
use crate::events::EntityType;
use crate::neo4j::traits::*;
use crate::runner::{ActiveAgent, PlanRunStatus, RunnerEvent};
use crate::test_helpers::test_chat_session;

async fn told(ws: &mut Client, kind: &str) -> Value {
    frame_where(ws, |it| it["type"] == kind).await
}

/// How the server closes it, and what it said before.
async fn ends(ws: &mut Client) -> (Vec<Value>, CloseCode) {
    let mut said = Vec::new();
    loop {
        let next = tokio::time::timeout(WAIT, ws.next()).await;
        match next.expect("it ends").expect("it says why").unwrap() {
            WsMessage::Text(text) => said.push(serde_json::from_str(&text).unwrap()),
            WsMessage::Close(why) => return (said, why.unwrap().code),
            _ => {}
        }
    }
}

fn tells(rig: &Rig, event: &RunnerEvent) {
    let (run, says) = (event.run_id().to_string(), json!(event));
    rig.emit(EntityType::Runner, &run, says, None);
}

#[tokio::test]
async fn an_execution_is_told_until_its_end() {
    let rig = rig().await;
    let run = rig.plan_run(None).await;
    let mut ws = rig.connect(&format!("/ws/run/{run}")).await;
    let first = told(&mut ws, "run_status").await;
    let none = json!([]);
    let where_it_is = json!({
        "type": "run_status", "running": true, "tasks_completed": 0, "tasks_total": 1,
        "active_sessions": none,
    });
    assert_eq!(first, where_it_is);

    // Another one is not told here.
    let (task, title) = (Uuid::new_v4(), "Read the logs".to_string());
    let starts = |run: Uuid| RunnerEvent::TaskStarted {
        run_id: run,
        task_id: task,
        task_title: title.clone(),
        wave_number: 1,
    };
    tells(&rig, &starts(Uuid::new_v4()));

    // Its agent has a conversation, which runs a moment later: it was never followed when it did not run yet at the time
    // when it was found.
    let session = test_chat_session(None).id;
    let mut state = rig.graph.get_plan_run(run).await.unwrap().unwrap();
    let mut agent = ActiveAgent::new(task, title.clone());
    agent.session_id = Some(session);
    state.active_agents.push(agent);
    rig.graph.update_plan_run(&state).await.unwrap();
    tells(&rig, &starts(run));
    let started = told(&mut ws, "runner_event").await;
    assert_eq!(started["event"]["run_id"], json!(run));
    let named = session.to_string();
    test_support::insert_live_session_without_cli(&rig.manager, &named).await;
    let says = ChatEvent::UserMessage {
        content: "I read them".into(),
    };
    rig.manager.emit_on_session(&named, says).await;
    let heard = told(&mut ws, "chat_event").await;
    let event = json!({"type": "user_message", "content": "I read them"});
    let expected = json!({
        "type": "chat_event", "task_id": task, "session_id": session, "event": event,
    });
    assert_eq!(heard, expected);

    // Somebody who comes now is told who works.
    let mut late = rig.connect(&format!("/ws/run/{run}")).await;
    let first = told(&mut late, "run_status").await;
    let agent = json!({"task_id": task, "task_title": title, "session_id": session});
    assert_eq!(first["active_sessions"], json!([agent]));

    let over = RunnerEvent::PlanCompleted {
        run_id: run,
        plan_id: state.plan_id,
        status: PlanRunStatus::Completed,
        total_cost_usd: 0.0,
        total_duration_secs: 1.0,
        tasks_completed: 1,
        tasks_failed: 0,
        pr_url: None,
    };
    state.completed_tasks.push(task);
    rig.graph.update_plan_run(&state).await.unwrap();
    tells(&rig, &over);
    let last = json!({
        "type": "run_status", "running": false, "tasks_completed": 1, "tasks_total": 1,
        "active_sessions": none,
    });
    for ws in [&mut ws, &mut late] {
        let (said, code) = ends(ws).await;
        let end = said.iter().rev().take(2).collect::<Vec<_>>();
        assert_eq!(end[0], &last, "{said:?}");
        assert_eq!(end[1]["event"]["status"], "completed", "{said:?}");
        assert_eq!(code, CloseCode::Normal);
    }

    // One that is over says so, and ends: it stayed open, and said nothing.
    state.finalize(PlanRunStatus::Completed);
    rig.graph.update_plan_run(&state).await.unwrap();
    let mut after = rig.connect(&format!("/ws/run/{run}")).await;
    assert_eq!(ends(&mut after).await, (vec![last], CloseCode::Normal));
    let nowhere = format!("/ws/run/{}", Uuid::new_v4());
    assert_eq!(rig.refused(&nowhere).await, 404);
}

/// The server that drove it stopped: nobody tells its end.
#[tokio::test]
async fn one_that_ends_without_a_word_ends_the_socket_too() {
    let rig = rig().await;
    let run = rig.plan_run(None).await;
    let mut ws = rig.connect(&format!("/ws/run/{run}")).await;
    told(&mut ws, "run_status").await;
    let mut state = rig.graph.get_plan_run(run).await.unwrap().unwrap();
    state.finalize(PlanRunStatus::Interrupted);
    rig.graph.update_plan_run(&state).await.unwrap();
    let (said, code) = ends(&mut ws).await;
    assert_eq!(said.len(), 1, "{said:?}");
    assert_eq!(
        [&said[0]["type"], &said[0]["running"]],
        [&json!("run_status"), &json!(false)]
    );
    assert_eq!(code, CloseCode::Normal);
}
