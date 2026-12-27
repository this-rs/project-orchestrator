//! The line of one conversation: `/ws/chat/{id}`. It says what comes after the last event that is known, then all that
//! happens. It opens itself again after a cut, and says then what was kept meanwhile.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use po_contract::conversations::{Ask, HistoryEvent, Statement};
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{MessageEvent, WebSocket};

use crate::live::{Line, socket_at};
use crate::session;

const FIRST_WAIT_MS: u32 = 1_000;
const LONGEST_WAIT_MS: u32 = 30_000;

/// What the page does with what the line says.
pub trait Listens: 'static {
    /// The rank of the last event that is kept, and known here.
    fn last(&self) -> i64;
    /// The line is open: what was told and is not known to be kept is told again.
    fn opens(&self);
    fn hears(&self, said: HistoryEvent);
}

struct Wire<L> {
    id: Uuid,
    page: L,
    state: RwSignal<Line>,
    socket: RefCell<Option<WebSocket>>,
    /// The socket keeps none of its listeners.
    listeners: RefCell<Vec<Closure<dyn FnMut(MessageEvent)>>>,
    retry: RefCell<Option<Timeout>>,
    wait_ms: Cell<u32>,
    ended: Cell<bool>,
}

/// The line, for as long as the page is there.
#[derive(Clone, Copy)]
pub struct Talk {
    pub state: RwSignal<Line>,
    socket: StoredValue<Box<dyn Fn() -> Option<WebSocket>>, LocalStorage>,
}

impl Talk {
    /// Says something. `false`: nobody hears it now.
    pub fn says(&self, ask: &Ask) -> bool {
        let socket = self.socket.try_with_value(|socket| socket()).flatten();
        let open = socket.filter(|it| {
            it.ready_state() == WebSocket::OPEN && self.state.get_untracked() == Line::Open
        });
        let said = serde_json::to_string(ask).ok();
        match (open, said) {
            (Some(socket), Some(said)) => socket.send_with_str(&said).is_ok(),
            _ => false,
        }
    }
}

pub fn open<L: Listens>(id: Uuid, page: L) -> Talk {
    let wire = Rc::new(Wire {
        id,
        page,
        state: RwSignal::new(Line::Opening),
        socket: RefCell::default(),
        listeners: RefCell::default(),
        retry: RefCell::default(),
        wait_ms: Cell::new(FIRST_WAIT_MS),
        ended: Cell::new(false),
    });
    connect(wire.clone());
    let talk = Talk {
        state: wire.state,
        socket: StoredValue::new_local(Box::new({
            let wire = wire.clone();
            move || wire.socket.borrow().clone()
        })),
    };
    let wire = StoredValue::new_local(wire);
    on_cleanup(move || {
        wire.with_value(|wire| {
            wire.ended.set(true);
            wire.retry.take();
            if let Some(socket) = wire.socket.take() {
                closes(&socket);
            }
        });
    });
    talk
}

fn closes(socket: &WebSocket) {
    socket.set_onopen(None);
    socket.set_onmessage(None);
    socket.set_onclose(None);
    let _ = socket.close();
}

fn connect<L: Listens>(wire: Rc<Wire<L>>) {
    leptos::task::spawn_local(async move {
        let ticket = session::ticket().await;
        if wire.ended.get() {
            return;
        }
        let last = wire.page.last().to_string();
        let path = format!("/ws/chat/{}", wire.id);
        let query = [("last_event", Some(&*last)), ("ticket", ticket.as_deref())];
        let Some(socket) = socket_at(&path, &query).and_then(|at| WebSocket::new(&at).ok()) else {
            return again(wire);
        };
        let ready: Closure<dyn FnMut(MessageEvent)> = Closure::new({
            let socket = socket.clone();
            // The server says nothing before.
            move |_| {
                let _ = socket.send_with_str("ready");
            }
        });
        socket.set_onopen(Some(ready.as_ref().unchecked_ref()));
        let hears: Closure<dyn FnMut(MessageEvent)> = Closure::new({
            let wire = wire.clone();
            move |said: MessageEvent| {
                if let Some(said) = said.data().as_string() {
                    heard(&wire, &said);
                }
            }
        });
        socket.set_onmessage(Some(hears.as_ref().unchecked_ref()));
        let ends: Closure<dyn FnMut(MessageEvent)> = Closure::new({
            let wire = wire.clone();
            move |_| again(wire.clone())
        });
        socket.set_onclose(Some(ends.as_ref().unchecked_ref()));
        // Those of the socket before may be the ones that run: they go at the next one.
        *wire.listeners.borrow_mut() = vec![ready, hears, ends];
        *wire.socket.borrow_mut() = Some(socket);
    });
}

fn heard<L: Listens>(wire: &Rc<Wire<L>>, said: &str) {
    // What this version cannot read hides nothing of the rest.
    let Ok(said) = serde_json::from_str::<HistoryEvent>(said) else {
        return;
    };
    match said.event {
        Statement::AuthOk => {
            wire.wait_ms.set(FIRST_WAIT_MS);
            wire.page.opens();
            wire.state.set(Line::Open);
        }
        // Something was not told: what is kept is read again from the last event that is known.
        Statement::EventsLagged => {
            if let Some(socket) = wire.socket.take() {
                closes(&socket);
            }
            again(wire.clone());
        }
        _ => wire.page.hears(said),
    }
}

/// Opens it again a little later, then later still.
fn again<L: Listens>(wire: Rc<Wire<L>>) {
    if wire.ended.get() || wire.retry.borrow().is_some() {
        return;
    }
    wire.state.set(Line::Cut);
    let wait = wire.wait_ms.get();
    wire.wait_ms.set((wait * 2).min(LONGEST_WAIT_MS));
    let retry = Timeout::new(wait, {
        let wire = wire.clone();
        move || {
            wire.retry.take();
            connect(wire);
        }
    });
    *wire.retry.borrow_mut() = Some(retry);
}
