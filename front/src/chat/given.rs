//! What of the app goes in a message: a plan that one sees in a list, the task of the page, whatever leads to a thing. One
//! drags it to the chat, holds a finger on it, or takes it in its menu, and `Alt+Shift+A` does it from the keyboard. Its
//! name is then in what one writes, as if one had looked for it.
//!
//! No screen says anything of it: what leads to a thing is known by its address, wherever it is drawn.

use gloo_timers::callback::Timeout;
use icondata_lu as lu;
use leptos::ev;
use leptos::prelude::*;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{DragEvent, Element, HtmlAnchorElement, KeyboardEvent, PointerEvent};

use super::{Chat, View};
use crate::nav::entity_at;
use crate::reading::Answer;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Action, WithAnything};

/// What the drag of a thing carries, in the React screens too: one goes from the ones to the others.
const CARRIED: &str = "application/x-po-ref";
const ADDRESS: &str = "text/uri-list";
/// A finger that stays so long on a thing takes it.
const HELD_MS: u32 = 500;
/// One that goes further than this scrolls.
const STILL: f64 = 10.0;
/// What a finger that was held raises after that, and one did not ask for: a menu, a page.
const AFTER_MS: f64 = 1_500.0;
/// A row, a card: what it is about is what it leads to.
const ROWS: &str = ".po-row, .po-board-card, .po-chats-one";
const LEADS: &str = "a.po-row-link, a.po-chats-name";
/// These have a gesture of their own.
const PRESSED: &str =
    "button, input, textarea, select, summary, [role=button], [contenteditable=true]";
const WRITTEN: &str = "input, textarea, select, [contenteditable=true]";

/// Something of the app.
#[derive(Debug, Clone, PartialEq)]
pub struct Thing {
    pub kind: String,
    pub id: String,
    pub name: Option<String>,
}

impl Thing {
    fn is(&self, other: &Self) -> bool {
        self.kind == other.kind && self.id.eq_ignore_ascii_case(&other.id)
    }
}

/// In one line, and no longer than what names something.
fn one_line(text: &str) -> Option<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then(|| text.chars().take(120).collect())
}

/// What an address of the app shows. A project and a workspace are called there by their slug: which ones they are is in
/// what is known of the place.
fn at_path(here: Here, path: &str) -> Option<Thing> {
    let (kind, id) = entity_at(path)?;
    let (id, name) = match kind {
        "project" if Uuid::parse_str(&id).is_err() => here.projects.state.with_untracked(|it| {
            let Answer::Ready(all) = it else { return None };
            let it = all.iter().find(|it| it.slug == id)?;
            Some((it.id.to_string(), Some(it.name.clone())))
        })?,
        "workspace" => here.all.state.with_untracked(|it| {
            let Answer::Ready(all) = it else { return None };
            let it = all.iter().find(|it| it.slug == id)?;
            Some((it.id.to_string(), Some(it.name.clone())))
        })?,
        _ => (id, None),
    };
    Uuid::parse_str(&id).ok()?;
    Some(Thing {
        kind: kind.to_string(),
        id,
        name,
    })
}

/// What an address leads to, when it is one of this app.
fn at_address(here: Here, address: &str) -> Option<Thing> {
    let address = web_sys::Url::new(address).ok()?;
    let is_ours = window().location().origin().ok()? == address.origin();
    at_path(here, &address.pathname()).filter(|_| is_ours)
}

fn led_to(here: Here, link: Element) -> Option<Thing> {
    let link = link.dyn_into::<HtmlAnchorElement>().ok()?;
    let thing = at_address(here, &link.href())?;
    let named = link.query_selector("bdi").ok().flatten();
    let named = match named {
        Some(it) => it.text_content(),
        None => link.text_content(),
    };
    let named = named.as_deref().and_then(one_line);
    Some(Thing {
        name: thing.name.or(named),
        ..thing
    })
}

/// What an element is about: what it leads to, or what its row does.
fn thing_at(here: Here, at: &Element) -> Option<Thing> {
    let closest = |what: &str| at.closest(what).ok().flatten();
    if let Some(link) = closest("a[href]") {
        return led_to(here, link);
    }
    let row = closest(ROWS)?;
    led_to(here, row.query_selector(LEADS).ok().flatten()?)
}

/// What the page is about.
pub fn of_the_page(here: Here) -> Option<Thing> {
    let path = window().location().pathname().ok()?;
    let thing = at_path(here, &path)?;
    let named = here.thing.get_untracked();
    Some(Thing {
        name: thing.name.or(named),
        ..thing
    })
}

/// What a menu is about: its row, or the page when it is that of the page.
fn of_a_menu(here: Here, button: &Element) -> Option<Thing> {
    let is_in = |what: &str| button.closest(what).ok().flatten().is_some();
    match is_in(ROWS) || is_in("a[href]") {
        true => thing_at(here, button),
        false => of_the_page(here).filter(|_| is_in(".po-thing, .po-page")),
    }
}

fn holds(event: &DragEvent, what: &str) -> bool {
    event.data_transfer().is_some_and(|it| {
        let kinds = it.types();
        kinds
            .iter()
            .any(|kind| kind.as_string().as_deref() == Some(what))
    })
}

fn element(event: &web_sys::Event) -> Option<Element> {
    event.target()?.dyn_into().ok()
}

/// What is dropped, when it is a thing of the app: what left this page, another one of the app, or an address of it.
fn dropped(here: Here, chat: Chat, event: &DragEvent) -> Option<Thing> {
    #[derive(serde::Deserialize)]
    struct Said {
        kind: String,
        id: String,
    }
    let data = event.data_transfer()?;
    let said = |what: &str| data.get_data(what).ok().filter(|it| !it.is_empty());
    let left = chat.carried.get_untracked();
    if let Some(Said { kind, id }) = said(CARRIED).and_then(|it| serde_json::from_str(&it).ok()) {
        let thing = Thing {
            kind,
            id,
            name: None,
        };
        Uuid::parse_str(&thing.id).ok()?;
        return Some(match left {
            Some(left) if left.is(&thing) => left,
            _ => thing,
        });
    }
    // Some browsers keep only the text of what is carried.
    left.or_else(|| {
        let all = said(ADDRESS)?;
        let first = all.lines().map(str::trim);
        let mut first = first.filter(|it| !it.is_empty() && !it.starts_with('#'));
        at_address(here, first.next()?)
    })
}

/// Whether what is over the chat may be something for the message.
fn may_be_one(chat: Chat, event: &DragEvent) -> bool {
    // A file that comes from a page has its address with it.
    let is_an_address = holds(event, ADDRESS) && !holds(event, "Files");
    chat.carried.read_untracked().is_some() || holds(event, CARRIED) || is_an_address
}

/// One writes there: a text that is dropped goes where one drops it.
fn is_a_text(chat: Chat, event: &DragEvent) -> bool {
    let ours = chat.carried.read_untracked().is_some() || holds(event, CARRIED);
    let field = element(event).and_then(|it| it.closest(WRITTEN).ok().flatten());
    !ours && field.is_some()
}

impl Chat {
    /// It goes in what one writes, and one goes on writing.
    pub fn takes(&self, thing: Thing) {
        self.given.set(Some(thing));
        self.shows(self.id.get_untracked());
    }

    /// Something is held over the chat.
    pub fn hovers(&self, event: &DragEvent) {
        if may_be_one(*self, event) && !is_a_text(*self, event) {
            event.prevent_default();
            if let Some(data) = event.data_transfer() {
                data.set_drop_effect("copy");
            }
            if !self.over.get_untracked() {
                self.over.set(true);
            }
        }
    }

    pub fn is_given(&self, here: Here, event: &DragEvent) {
        self.over.set(false);
        if !may_be_one(*self, event) {
            return;
        }
        if let Some(thing) = dropped(here, *self, event) {
            event.prevent_default();
            self.takes(thing);
        } else if !is_a_text(*self, event) {
            // The page would leave for it.
            event.prevent_default();
        }
    }
}

/// Listens before the page does: what is stopped here goes nowhere.
fn first_of_all(name: &'static str, hears: impl Fn(web_sys::Event) + 'static) {
    let hears = Closure::<dyn Fn(web_sys::Event)>::new(hears);
    let _ = document().add_event_listener_with_callback_and_bool(
        name,
        hears.as_ref().unchecked_ref(),
        true,
    );
    let kept = StoredValue::new_local(hears);
    on_cleanup(move || {
        kept.with_value(|hears| {
            let _ = document().remove_event_listener_with_callback_and_bool(
                name,
                hears.as_ref().unchecked_ref(),
                true,
            );
        });
    });
}

/// Listens to the whole page for what one takes in it, for as long as the workspace is there.
pub fn listens(chat: Chat, here: Here) {
    let leaves = window_event_listener(ev::dragstart, move |event| {
        // A text that one selected has no element of its own.
        let Some(at) = element(&event) else { return };
        let (Some(thing), Some(data)) = (thing_at(here, &at), event.data_transfer()) else {
            return;
        };
        // Dropped elsewhere, it is its name and not the address of a page.
        for what in [ADDRESS, "text/html"] {
            let _ = data.clear_data_with_format(what);
        }
        let said = serde_json::json!({"kind": thing.kind, "id": thing.id});
        let _ = data.set_data(CARRIED, &said.to_string());
        let _ = data.set_data("text/plain", &format!("#{}:{}", thing.kind, thing.id));
        // A card goes to another column too.
        let is_a_card = at.closest(".po-board-card").ok().flatten().is_some();
        data.set_effect_allowed(if is_a_card { "copyMove" } else { "copy" });
        chat.carried.set(Some(thing));
    });
    let over = move || {
        if chat.carried.read_untracked().is_some() {
            chat.carried.set(None);
        }
        if chat.over.get_untracked() {
            chat.over.set(false);
        }
    };
    let ends = window_event_listener(ev::dragend, move |_| over());
    // What left may be gone from the page: nothing says then that its drag is over.
    let drops = window_event_listener(ev::drop, move |_| over());

    let keys = window_event_listener(ev::keydown, move |event: KeyboardEvent| {
        let asks = event.alt_key() && event.shift_key() && event.code() == "KeyA";
        if !asks || event.ctrl_key() || event.meta_key() || event.default_prevented() {
            return;
        }
        let Some(at) = element(&event) else { return };
        let is_in = |what: &str| at.closest(what).ok().flatten().is_some();
        if is_in(WRITTEN) {
            return;
        }
        let thing =
            thing_at(here, &at).or_else(|| of_the_page(here).filter(|_| !is_in(".po-chat")));
        if let Some(thing) = thing {
            event.prevent_default();
            chat.takes(thing);
        }
    });
    is_held(chat, here);
    on_cleanup(move || {
        for it in [leaves, ends, drops] {
            it.remove();
        }
        keys.remove();
    });
}

/// A finger has no drag that lets the page scroll: it stays where it is instead.
fn is_held(chat: Chat, here: Here) {
    struct Press {
        finger: i32,
        at: (f64, f64),
        _until: Timeout,
    }
    let press = StoredValue::new_local(None::<Press>);
    let taken_at = StoredValue::new(f64::MIN);
    let lets_go = move || {
        press.try_set_value(None);
    };
    let begins = window_event_listener(ev::pointerdown, move |event: PointerEvent| {
        // A second finger: one makes the page larger.
        if press.with_value(Option::is_some) {
            return lets_go();
        }
        let Some(at) = element(&event).filter(|_| event.pointer_type() == "touch") else {
            return;
        };
        let has_its_own = at.closest(PRESSED).ok().flatten().is_some();
        let Some(thing) = thing_at(here, &at).filter(|_| !has_its_own) else {
            return;
        };
        let until = Timeout::new(HELD_MS, move || {
            press.try_set_value(None);
            taken_at.try_set_value(js_sys::Date::now());
            let _ = window().navigator().vibrate_with_duration(15);
            chat.takes(thing);
        });
        press.set_value(Some(Press {
            finger: event.pointer_id(),
            at: (f64::from(event.client_x()), f64::from(event.client_y())),
            _until: until,
        }));
    });
    let moves = window_event_listener(ev::pointermove, move |event: PointerEvent| {
        let (x, y) = (f64::from(event.client_x()), f64::from(event.client_y()));
        let is_far = press.with_value(|it| {
            it.as_ref().is_some_and(|it| {
                it.finger == event.pointer_id() && (x - it.at.0).hypot(y - it.at.1) > STILL
            })
        });
        if is_far {
            lets_go();
        }
    });
    let ends = window_event_listener(ev::pointerup, move |_| lets_go());
    let stops = window_event_listener(ev::pointercancel, move |_| lets_go());
    first_of_all("scroll", move |_| lets_go());
    first_of_all("dragstart", move |_| lets_go());
    for what in ["contextmenu", "click"] {
        first_of_all(what, move |event| {
            if js_sys::Date::now() - taken_at.get_value() < AFTER_MS {
                event.prevent_default();
                event.stop_propagation();
            }
        });
    }
    on_cleanup(move || {
        for it in [begins, moves, ends, stops] {
            it.remove();
        }
        lets_go();
    });
}

/// What the menu of anything offers of the chat.
pub fn in_every_menu(chat: Chat, here: Here) {
    provide_context(WithAnything(Callback::new(move |button: Element| {
        let itself = chat.id.get_untracked().map(|it| it.to_string());
        let thing = of_a_menu(here, &button).filter(|it| Some(&it.id) != itself.as_ref());
        let Some(thing) = thing else {
            return Vec::new();
        };
        let asked = thing.clone();
        vec![
            Action::new(
                tr!("front.chat.askAbout"),
                lu::LuMessageCircleQuestion,
                move || chat.asks_about.set(Some(Some(asked.clone()))),
            ),
            Action::new(
                tr!("front.chat.given.add"),
                lu::LuMessageSquarePlus,
                move || chat.takes(thing.clone()),
            ),
        ]
    })));
}

/// The chat is closed, and one comes to its button with something: it opens.
pub fn opens_for_it(chat: Chat) {
    if chat.carried.read_untracked().is_some() && chat.view.get_untracked() == View::Closed {
        chat.view.set(View::Beside);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_one_line_and_not_a_text() {
        assert_eq!(one_line("  Le\n   plan ").as_deref(), Some("Le plan"));
        assert_eq!(one_line(" \n "), None);
        assert_eq!(one_line(&"é".repeat(300)).unwrap().chars().count(), 120);
    }
}
