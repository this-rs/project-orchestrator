//! What the server says of what asks for somebody, cut in what each part of the page shows. Which band a work is in is the
//! server's to say; here a request is shown once, and where one can answer it.

use std::collections::{BTreeMap, HashMap, HashSet};

use po_contract::attention::{
    AttentionResponse, Band, OrphanRequest, SessionState, ThinkingItem, Thread, UnattachedSession,
    WaitingRequest,
};
use serde::Serialize;
use uuid::Uuid;

use crate::chat::called;

/// Where a request comes from.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct From {
    /// What the conversation is called.
    pub conversation: Option<String>,
    /// The plan that it works on.
    pub plan: Option<(Uuid, String)>,
}

/// An assistant that is stopped until somebody answers.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Asked {
    pub request: WaitingRequest,
    pub from: From,
}

/// A work that has stopped, and that one can take up again.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Stopped {
    Plan(Box<Thread>),
    /// Its conversation ended before the answer: a message starts it again.
    Request(Box<OrphanRequest>, From),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bands {
    pub asked: Vec<Asked>,
    pub stopped: Vec<Stopped>,
    pub to_read: Vec<ThinkingItem>,
}

impl Bands {
    pub fn of(said: &AttentionResponse) -> Self {
        let from = origins(said);
        let of = |session: Uuid| from.get(&session).cloned().unwrap_or_default();
        // Only a conversation that is known to be alive can be answered.
        let sessions = said.threads.iter().flat_map(|it| &it.sessions);
        let known = sessions.map(|it| (it.id, it.state));
        let alone = said.unattached.iter().map(|it| (it.id, it.state));
        let states: HashMap<Uuid, SessionState> = known.chain(alone).collect();
        let is_alive = |id: Uuid| states.get(&id) == Some(&SessionState::Live);

        let mut seen = HashSet::new();
        let mut asked = BTreeMap::new();
        let mut lost: Vec<OrphanRequest> = Vec::new();
        let pending = said.unattached.iter().flat_map(|it| &it.pending);
        for request in said.waiting.iter().chain(pending) {
            if !seen.insert(request.request_id.clone()) {
                continue;
            }
            match is_alive(request.session_id) {
                true => {
                    let from = of(request.session_id);
                    let place = (request.requested_at, request.request_id.clone());
                    let request = request.clone();
                    asked.insert(place, Asked { request, from });
                }
                false => lost.push(without_a_conversation(request)),
            }
        }
        // What the server says of one whose conversation ended is more than what is known of it here.
        let orphans = said.orphans.iter().cloned();
        let told: HashSet<&str> = said.orphans.iter().map(|it| &*it.request_id).collect();
        lost.retain(|it| !told.contains(&*it.request_id));

        let plans = said.threads.iter().filter(|it| it.band == Band::Stuck);
        let plans = plans.map(|it| {
            (
                it.since,
                it.id.to_string(),
                Stopped::Plan(Box::new(it.clone())),
            )
        });
        let requests = orphans.chain(lost).map(|it| {
            let from = of(it.session_id);
            (
                it.requested_at,
                it.request_id.clone(),
                Stopped::Request(Box::new(it), from),
            )
        });
        // The oldest first.
        let mut stopped: Vec<_> = plans.chain(requests).collect();
        stopped.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        Self {
            asked: asked.into_values().collect(),
            stopped: stopped.into_iter().map(|it| it.2).collect(),
            to_read: said.thinking.clone(),
        }
        .without_ages()
    }

    /// How long each has waited is counted from its date: what did not change is not drawn again, and what one types there
    /// stays.
    fn without_ages(mut self) -> Self {
        for it in &mut self.asked {
            it.request.age_secs = 0;
        }
        for it in &mut self.stopped {
            match it {
                Stopped::Plan(it) => it.age_secs = 0,
                Stopped::Request(it, _) => it.age_secs = 0,
            }
        }
        for it in &mut self.to_read {
            it.age_secs = 0;
        }
        self
    }
}

fn origins(said: &AttentionResponse) -> HashMap<Uuid, From> {
    let named = |title: &str| called(title);
    let mut all = HashMap::new();
    for thread in &said.threads {
        let plan = thread.plan.as_ref().map(|it| (it.id, it.title.clone()));
        for session in &thread.sessions {
            let from = From {
                conversation: named(&session.title),
                plan: plan.clone(),
            };
            all.insert(session.id, from);
        }
    }
    for UnattachedSession { id, title, .. } in &said.unattached {
        let from = From {
            conversation: named(title),
            plan: None,
        };
        all.insert(*id, from);
    }
    all
}

fn without_a_conversation(it: &WaitingRequest) -> OrphanRequest {
    OrphanRequest {
        request_id: it.request_id.clone(),
        kind: it.kind,
        session_id: it.session_id,
        thread_id: it.thread_id,
        workspace: it.workspace.clone(),
        tool_name: it.tool_name.clone(),
        text: it.text.clone(),
        options: it.options.clone(),
        seq: it.seq,
        requested_at: it.requested_at,
        age_secs: it.age_secs,
        cli_stopped_at: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn id(n: u8) -> String {
        format!("00000000-0000-4000-8000-0000000000{n:02}")
    }

    fn request(n: u8, session: u8, at: u32) -> Value {
        json!({"request_id": format!("r{n}"), "kind": "permission", "session_id": id(session), "thread_id": null,
            "workspace": "w", "tool_name": "Bash", "text": "ls", "options": [], "seq": 1,
            "requested_at": format!("2026-12-28T10:00:{at:02}Z"), "age_secs": 60 - at})
    }

    fn alone(session: u8, state: &str, pending: Vec<Value>) -> Value {
        json!({"id": id(session), "workspace_slug": "w", "title": "Alone", "state": state, "pending": pending,
            "since": "2026-12-28T10:00:00Z", "age_secs": 0})
    }

    fn thread(n: u8, band: &str, session: u8, state: &str) -> Value {
        let link =
            json!({"via": "plan_association", "run_id": null, "task_id": null, "plan_id": id(n)});
        json!({"id": id(n), "title": "A plan", "workspace": "w", "band": band,
            "stuck_reason": (band == "stuck").then_some("failed"), "plan": {"id": id(n), "title": "A plan"},
            "run": null, "session_ids": [id(session)],
            "sessions": [{"id": id(session), "title": "Works", "state": state, "links": [link]}],
            "since": "2026-12-28T10:00:30Z", "age_secs": 30, "waves": [], "blocked_tasks": [], "resume": null})
    }

    fn said(more: Value) -> AttentionResponse {
        let mut all = json!({"generated_at": "2026-12-28T10:01:00Z", "lanes": [], "threads": [], "waiting": [],
            "orphans": [], "runner": {"status": "free", "busy_with": null}, "thinking": [], "unattached": []});
        for (name, value) in more.as_object().unwrap() {
            all[name] = value.clone();
        }
        serde_json::from_value(all).unwrap()
    }

    #[test]
    fn who_waits_the_longest_is_first_and_is_said_once() {
        let of_a_plan = request(1, 11, 40);
        let bands = Bands::of(&said(json!({
            "threads": [thread(1, "waiting", 11, "live")],
            "waiting": [of_a_plan, request(2, 12, 20)],
            "unattached": [alone(12, "live", vec![request(2, 12, 20), request(3, 12, 10)])],
        })));
        let who = |it: &Asked| {
            (
                it.request.request_id.clone(),
                it.from.conversation.clone().unwrap(),
            )
        };
        let asked: Vec<_> = bands.asked.iter().map(who).collect();
        let is = |id: &str, from: &str| (id.to_string(), from.to_string());
        assert_eq!(
            asked,
            [is("r3", "Alone"), is("r2", "Alone"), is("r1", "Works")]
        );
        let plan = bands.asked[2].from.plan.as_ref().unwrap();
        assert_eq!(plan.1, "A plan");
        assert!(bands.stopped.is_empty());
    }

    #[test]
    fn one_whose_conversation_ended_is_taken_up_again_and_not_allowed() {
        let bands = Bands::of(&said(json!({
            "threads": [thread(1, "stuck", 11, "dead")],
            "waiting": [request(1, 11, 10), request(2, 13, 50)],
            "unattached": [alone(12, "dead", vec![request(3, 12, 20)])],
        })));
        assert!(bands.asked.is_empty());
        let stopped = |it: &Stopped| match it {
            Stopped::Plan(it) => it.title.clone(),
            Stopped::Request(it, _) => it.request_id.clone(),
        };
        let stopped: Vec<_> = bands.stopped.iter().map(stopped).collect();
        assert_eq!(stopped, ["r1", "r3", "A plan", "r2"]);
    }

    #[test]
    fn what_the_server_says_of_a_lost_request_is_kept() {
        let mut lost = request(1, 11, 10);
        lost["cli_stopped_at"] = json!("2026-12-28T10:00:20Z");
        let bands = Bands::of(&said(
            json!({"waiting": [request(1, 11, 10)], "orphans": [lost]}),
        ));
        let [Stopped::Request(it, _)] = &bands.stopped[..] else {
            panic!("{:?}", bands.stopped)
        };
        assert!(it.cli_stopped_at.is_some());
    }
}
