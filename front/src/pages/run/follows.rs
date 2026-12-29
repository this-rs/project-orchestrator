//! What the assistants of a run do, as they do it: the last thing of each, under its task. The run tells it on a line of
//! its own, that ends with it.

use std::collections::{HashMap, HashSet};

use gloo_timers::callback::Interval;
use leptos::prelude::*;
use serde::Deserialize;
use serde_json::Value;
use uuid::Uuid;

use crate::api;
use crate::chat::does;
use crate::tr;
use crate::ui::words;
use crate::wire::{self, Hears};

/// What an assistant does, as far as it has told.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Doing {
    /// The last tool that it used, or the last line that it wrote.
    does: Option<String>,
    /// It is stopped until somebody answers.
    pub asks: bool,
}

impl Doing {
    pub fn says(&self) -> Option<String> {
        match self.asks {
            true => Some(tr!("front.run.asks")),
            false => self.does.clone(),
        }
    }

    /// What an event of its conversation changes of it.
    fn hears(&mut self, event: &Value) {
        // What a sub-agent does is in the conversation.
        let inside = event.get("parent_tool_use_id");
        if inside.is_some_and(|it| !it.is_null()) {
            return;
        }
        let said = |name: &str| event.get(name).and_then(Value::as_str);
        match said("type").unwrap_or_default() {
            "tool_use" => {
                let input = event.get("input").unwrap_or(&Value::Null);
                self.does = said("tool").map(|tool| does(tool, input));
                self.asks = false;
            }
            "assistant_text" => {
                let last = |text: &str| text.lines().rev().find_map(words::title);
                self.does = said("content").and_then(last).or(self.does.take());
            }
            "permission_request" | "ask_user_question" => self.asks = true,
            "permission_decision" | "tool_result" | "user_message" => self.asks = false,
            _ => {}
        }
    }
}

/// How often what nothing tells is looked at, in milliseconds.
const LOOKS_MS: u32 = 3_000;

/// By task.
pub type Doings = HashMap<Uuid, Doing>;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Frame {
    ChatEvent {
        task_id: Uuid,
        event: Value,
    },
    /// First, and at the end.
    RunStatus {
        running: bool,
    },
    #[serde(other)]
    Other,
}

/// The end of a conversation, as it is kept.
#[derive(Deserialize)]
struct Page {
    total_count: usize,
    messages: Vec<Value>,
}

/// How many of the last events are read to know what an assistant does.
const LAST: usize = 20;

/// What it did before one listened. How many events there are is asked first: they are counted from the oldest.
async fn before(session: Uuid) -> Option<Doing> {
    let read = |offset: usize, limit: usize| async move {
        let at = format!("/api/chat/sessions/{session}/messages?offset={offset}&limit={limit}");
        api::get::<Page>(&at).await.ok()
    };
    let total = read(0, 1).await?.total_count;
    let mut doing = Doing::default();
    let last = read(total.saturating_sub(LAST), LAST).await?;
    last.messages.iter().for_each(|it| doing.hears(it));
    Some(doing)
}

struct Ear {
    run: Uuid,
    now: RwSignal<Doings>,
    ended: Callback<()>,
}

impl Hears for Ear {
    fn at(&self) -> (String, Vec<(&'static str, String)>) {
        (format!("/ws/run/{}", self.run), Vec::new())
    }

    fn hears(&self, said: &str) -> bool {
        match serde_json::from_str(said) {
            Ok(Frame::ChatEvent { task_id, event }) => {
                self.now.maybe_update(|all| {
                    let was = all.get(&task_id).cloned();
                    let now = all.entry(task_id).or_default();
                    now.hears(&event);
                    was.as_ref() != Some(now)
                });
            }
            Ok(Frame::RunStatus { running: false }) => {
                self.ended.run(());
                return false;
            }
            _ => {}
        }
        true
    }
}

/// Follows a run for as long as it goes on and somebody looks.
#[component]
pub fn Follows(
    run: Uuid,
    now: RwSignal<Doings>,
    /// Each task that has an assistant now, and its conversation.
    #[prop(into)]
    at_work: Signal<Vec<(Uuid, Uuid)>>,
    ended: Callback<()>,
    /// What it spends, and the conversation that a task has got: nothing tells them. The server has them at hand.
    looks: Callback<()>,
) -> impl IntoView {
    now.set(Doings::new());
    wire::open(Ear { run, now, ended });
    let known = StoredValue::new(HashSet::new());
    Effect::new(move |_| {
        for (task, session) in at_work.get() {
            let is_new = known.try_update_value(|all| all.insert(session));
            if is_new != Some(true) {
                continue;
            }
            leptos::task::spawn_local(async move {
                let Some(doing) = before(session).await else {
                    return;
                };
                // What it told meanwhile is newer.
                now.try_update(|all| {
                    let now = all.entry(task).or_default();
                    if now.says().is_none() {
                        *now = doing;
                    }
                });
            });
        }
    });
    let looks = Interval::new(LOOKS_MS, move || {
        if !document().hidden() {
            looks.run(());
        }
    });
    let looks = StoredValue::new_local(Some(looks));
    on_cleanup(move || {
        looks.try_update_value(|it| it.take().map(Interval::cancel));
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_last_thing_that_an_assistant_does_is_said_in_a_few_words() {
        let mut doing = Doing::default();
        let mut after = |event: Value| {
            doing.hears(&event);
            (doing.says(), doing.asks)
        };
        let cargo = || Some("Bash · cargo test".to_string());
        assert_eq!(
            after(json!({"type": "stream_delta", "content": "a"})),
            (None, false)
        );
        let shell = json!({"type": "tool_use", "tool": "mcp__nexus__Bash", "input": {"command": "cargo test"}});
        assert_eq!(after(shell), (cargo(), false));
        let inside =
            json!({"type": "tool_use", "tool": "Read", "input": {}, "parent_tool_use_id": "t1"});
        assert_eq!(after(inside), (cargo(), false));
        // It is stopped: that is what counts, until somebody has answered.
        assert!(after(json!({"type": "permission_request"})).1);
        assert_eq!(
            after(json!({"type": "permission_decision"})),
            (cargo(), false)
        );
        let wrote = json!({"type": "assistant_text", "content": "First.\n\nThen **the copy**.\n"});
        assert_eq!(after(wrote).0.as_deref(), Some("Then the copy."));
        assert_eq!(
            after(json!({"type": "assistant_text", "content": " "}))
                .0
                .as_deref(),
            Some("Then the copy.")
        );
    }
}
