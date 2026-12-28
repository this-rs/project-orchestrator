//! What changes on the server while somebody looks.
//!
//! One socket (`/ws/events`) for the page. A screen says what it shows ([`Live::follow`]) and is read again when that
//! changes; everything is read again after a cut, because what changed meanwhile was told to nobody, and when the server
//! says that this page was too slow to hear it all.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use po_contract::events::{CrudAction, CrudEvent, EntityType};
use serde::Deserialize;
use this_app::convergence::{Continuity, Decision, Frame as Kind};
use wasm_bindgen::prelude::*;
use web_sys::{MessageEvent, WebSocket};

use crate::session;

/// Several changes that come together are read once.
const TOGETHER_MS: u32 = 250;
const FIRST_WAIT_MS: u32 = 1_000;
const LONGEST_WAIT_MS: u32 = 30_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Line {
    Opening,
    Open,
    Cut,
}

#[derive(Clone, Copy)]
pub struct Live {
    pub line: RwSignal<Line>,
    changed: StoredValue<HashMap<EntityType, ArcTrigger>>,
    all: Trigger,
    /// A task waits for somebody to say where it may write.
    places: Trigger,
    /// What a conversation is anchored on changed.
    anchors: Trigger,
    /// The last task that something was linked to: a commit, a note.
    pub brought: RwSignal<Option<String>>,
}

/// What a change of a task says when it waits for that.
const ASKS_A_PLACE: &str = "execution_place_confirmation_required";

struct Wire {
    socket: Option<WebSocket>,
    /// The socket keeps none of its listeners.
    listeners: Vec<Closure<dyn FnMut(MessageEvent)>>,
    wait_ms: u32,
    told: Vec<EntityType>,
    soon: Option<Timeout>,
    retry: Option<Timeout>,
    continuity: Continuity,
    ended: bool,
}

/// Opens the socket for as long as this part of the page is there.
pub fn provide() -> Live {
    let live = Live {
        line: RwSignal::new(Line::Opening),
        changed: StoredValue::new(HashMap::new()),
        all: Trigger::new(),
        places: Trigger::new(),
        anchors: Trigger::new(),
        brought: RwSignal::new(None),
    };
    let wire = Rc::new(RefCell::new(Wire {
        socket: None,
        listeners: Vec::new(),
        wait_ms: FIRST_WAIT_MS,
        told: Vec::new(),
        soon: None,
        retry: None,
        continuity: Continuity::default(),
        ended: false,
    }));
    open(live, wire.clone());
    let wire = StoredValue::new_local(wire);
    on_cleanup(move || {
        wire.with_value(|wire| {
            let mut wire = wire.borrow_mut();
            wire.ended = true;
            (wire.soon, wire.retry) = (None, None);
            if let Some(socket) = wire.socket.take() {
                socket.set_onclose(None);
                socket.set_onmessage(None);
                let _ = socket.close();
            }
        });
    });
    provide_context(live);
    live
}

pub fn using() -> Live {
    expect_context()
}

impl Live {
    /// To be called where something is read: it is read again when one of these changes.
    pub fn follow(&self, what: EntityType) {
        self.all.track();
        let trigger = self.changed.try_update_value(|known| {
            let known = known.entry(what).or_insert_with(ArcTrigger::new);
            known.clone()
        });
        if let Some(trigger) = trigger {
            trigger.track();
        }
    }

    /// The same, for the places that somebody has to allow: the other changes of a task say nothing of them.
    pub fn follow_places(&self) {
        self.all.track();
        self.places.track();
    }

    /// The same, for what conversations are about: they change at each word that is said, and their anchors seldom do.
    pub fn follow_anchors(&self) {
        self.all.track();
        self.anchors.track();
    }

    fn tell(&self, what: &EntityType) {
        let known = self.changed.with_value(|known| known.get(what).cloned());
        if let Some(trigger) = known {
            trigger.notify();
        }
    }
}

type Shared = Rc<RefCell<Wire>>;

fn open(live: Live, wire: Shared) {
    leptos::task::spawn_local(async move {
        let ticket = session::ticket().await;
        if wire.borrow().ended {
            return;
        }
        let socket = address(ticket.as_deref()).and_then(|at| WebSocket::new(&at).ok());
        let Some(socket) = socket else {
            return again(live, wire);
        };
        let mut listeners = Vec::new();

        // The server says nothing before `ready`, or for five seconds.
        let ready = Closure::new({
            let socket = socket.clone();
            move |_: MessageEvent| {
                let _ = socket.send_with_str("ready");
            }
        });
        socket.set_onopen(Some(ready.as_ref().unchecked_ref()));
        listeners.push(ready);

        let hears = Closure::new({
            let wire = wire.clone();
            move |said: MessageEvent| {
                if let Some(said) = said.data().as_string() {
                    heard(live, &wire, &said);
                }
            }
        });
        socket.set_onmessage(Some(hears.as_ref().unchecked_ref()));
        listeners.push(hears);

        let ends = Closure::new({
            let wire = wire.clone();
            move |_: MessageEvent| {
                live.line.set(Line::Cut);
                again(live, wire.clone());
            }
        });
        socket.set_onclose(Some(ends.as_ref().unchecked_ref()));
        listeners.push(ends);

        let mut wire = wire.borrow_mut();
        wire.socket = Some(socket);
        // Those of the socket before may be the ones that run: they go at the next one.
        wire.listeners = listeners;
    });
}

fn address(ticket: Option<&str>) -> Option<String> {
    let query = [("ticket", ticket), ("continuity", Some("1"))];
    socket_at("/ws/events", &query)
}

/// The address of a socket of the server that gave this page.
pub fn socket_at(path: &str, query: &[(&str, Option<&str>)]) -> Option<String> {
    let location = web_sys::window()?.location();
    let scheme = if location.protocol().ok()? == "https:" {
        "wss"
    } else {
        "ws"
    };
    let at = format!("{scheme}://{}{path}", location.host().ok()?);
    Some(crate::api::with_query(&at, query))
}

/// What is not a change: `{"type": "auth_ok"}`, `{"kind": "missed"}`.
#[derive(Deserialize)]
struct Frame {
    r#type: Option<String>,
    kind: Option<String>,
    stream_seq: Option<String>,
}

fn heard(live: Live, wire: &Shared, said: &str) {
    let mut held = wire.borrow_mut();
    let Ok(frame) = serde_json::from_str::<Frame>(said) else {
        return;
    };
    if frame.r#type.as_deref() == Some("auth_ok") {
        held.wait_ms = FIRST_WAIT_MS;
        held.continuity = Continuity::default();
        drop(held);
        live.line.set(Line::Open);
        // Even the first GET may have completed before subscription.
        live.all.notify();
        return;
    }
    let kind = match frame.kind.as_deref() {
        Some("missed") => Kind::Missed,
        Some("checkpoint") => Kind::Checkpoint,
        Some("graph_batch" | "chat") => return,
        _ => Kind::Change,
    };
    let event = serde_json::from_str::<CrudEvent>(said).ok();
    if kind == Kind::Change && event.is_none() && frame.stream_seq.is_none() {
        return;
    }
    match held.continuity.observe(kind, frame.stream_seq.as_deref()) {
        Decision::Ignore => return,
        Decision::Refresh => {
            held.soon = None;
            held.told.clear();
            drop(held);
            live.all.notify();
            return;
        }
        Decision::Apply => {}
    }
    if let Some(event) = event {
        if event.payload.get("event").and_then(|it| it.as_str()) == Some(ASKS_A_PLACE) {
            live.places.notify();
        }
        if event
            .payload
            .get("anchors")
            .is_some_and(|it| it.is_object())
        {
            live.anchors.notify();
        }
        if let Some(task) = brought_to(&event) {
            live.brought.set(Some(task));
        }
        held.told.push(event.entity_type);
        if held.soon.is_none() {
            let wire = wire.clone();
            held.soon = Some(Timeout::new(TOGETHER_MS, move || {
                let mut told = {
                    let mut held = wire.borrow_mut();
                    held.soon = None;
                    std::mem::take(&mut held.told)
                };
                let mut done = Vec::new();
                while let Some(what) = told.pop() {
                    if !done.contains(&what) {
                        live.tell(&what);
                        done.push(what);
                    }
                }
            }));
        }
    } else {
        // A numbered write unknown to this version must not silently disappear.
        drop(held);
        live.all.notify();
    }
}

/// The task that a commit or a note was linked to.
fn brought_to(event: &CrudEvent) -> Option<String> {
    if event.action != CrudAction::Linked {
        return None;
    }
    let said = |name: &str| event.payload.get(name)?.as_str();
    match event.entity_type {
        EntityType::Commit => {
            let to = event.related.as_ref();
            to.filter(|it| it.entity_type == EntityType::Task)
                .map(|it| it.entity_id.clone())
        }
        EntityType::Note if said("entity_type")?.eq_ignore_ascii_case("task") => {
            said("entity_id").map(str::to_string)
        }
        _ => None,
    }
}

/// Opens it again a little later, then later still.
fn again(live: Live, wire: Shared) {
    let mut held = wire.borrow_mut();
    if held.ended || held.retry.is_some() {
        return;
    }
    let wait = held.wait_ms;
    held.wait_ms = (wait * 2).min(LONGEST_WAIT_MS);
    held.retry = Some(Timeout::new(wait, {
        let wire = wire.clone();
        move || {
            wire.borrow_mut().retry = None;
            open(live, wire);
        }
    }));
}
