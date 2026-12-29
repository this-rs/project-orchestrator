//! A socket that only tells, for as long as somebody looks: it opens itself again after a cut, a little later each time.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gloo_timers::callback::Timeout;
use leptos::prelude::*;
use serde::Deserialize;
use wasm_bindgen::prelude::*;
use web_sys::{MessageEvent, WebSocket};

use crate::live::{Line, socket_at};
use crate::session;

const FIRST_WAIT_MS: u32 = 1_000;
const LONGEST_WAIT_MS: u32 = 30_000;

/// What the page does with what is told.
pub trait Hears: 'static {
    /// Where it is, each time it opens: what was heard already may be told by its query.
    fn at(&self) -> (String, Vec<(&'static str, String)>);
    /// `false`: all was said, and it is not opened again.
    fn hears(&self, said: &str) -> bool;
}

struct Wire<H> {
    page: H,
    line: RwSignal<Line>,
    socket: RefCell<Option<WebSocket>>,
    /// The socket keeps none of its listeners.
    listeners: RefCell<Vec<Closure<dyn FnMut(MessageEvent)>>>,
    retry: RefCell<Option<Timeout>>,
    wait_ms: Cell<u32>,
    ended: Cell<bool>,
}

/// Whether it is open.
pub fn open<H: Hears>(page: H) -> RwSignal<Line> {
    let line = RwSignal::new(Line::Opening);
    let wire = Rc::new(Wire {
        page,
        line,
        socket: RefCell::default(),
        listeners: RefCell::default(),
        retry: RefCell::default(),
        wait_ms: Cell::new(FIRST_WAIT_MS),
        ended: Cell::new(false),
    });
    connect(wire.clone());
    let wire = StoredValue::new_local(wire);
    on_cleanup(move || wire.with_value(ends));
    line
}

fn ends<H>(wire: &Rc<Wire<H>>) {
    wire.ended.set(true);
    wire.retry.take();
    if let Some(socket) = wire.socket.take() {
        socket.set_onopen(None);
        socket.set_onmessage(None);
        socket.set_onclose(None);
        let _ = socket.close();
    }
}

fn connect<H: Hears>(wire: Rc<Wire<H>>) {
    leptos::task::spawn_local(async move {
        let ticket = session::ticket().await;
        if wire.ended.get() {
            return;
        }
        let (path, asked) = wire.page.at();
        let asked = asked.iter().map(|(name, value)| (*name, Some(&**value)));
        let query: Vec<_> = asked.chain([("ticket", ticket.as_deref())]).collect();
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

/// `{"type": "auth_ok"}`: the server knows who listens, and begins.
#[derive(Deserialize)]
struct Hello {
    r#type: Option<String>,
}

fn heard<H: Hears>(wire: &Rc<Wire<H>>, said: &str) {
    let hello = serde_json::from_str::<Hello>(said).ok();
    if hello.and_then(|it| it.r#type).as_deref() == Some("auth_ok") {
        wire.wait_ms.set(FIRST_WAIT_MS);
        wire.line.try_set(Line::Open);
    } else if !wire.page.hears(said) {
        ends(wire);
    }
}

/// Opens it again a little later, then later still.
fn again<H: Hears>(wire: Rc<Wire<H>>) {
    if wire.ended.get() || wire.retry.borrow().is_some() {
        return;
    }
    wire.line.try_set(Line::Cut);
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
