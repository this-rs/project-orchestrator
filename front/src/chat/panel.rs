//! The place of the chat: beside the page, or over it. It is the same one in both: passing from the one to the other draws
//! nothing again, and one stays where one was reading.

use gloo_timers::callback::Interval;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_location, use_navigate};
use po_contract::conversations::AtWork;
use po_contract::events::EntityType;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{MediaQueryListEvent, PointerEvent};

use super::engine;
use super::list::List;
use super::said::{Conversation, New};
use super::{Chat, View, WIDTH_KEPT_AT, WIDTHS, asked, given, storage, with};
use crate::live;
use crate::nav::within;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::ui::icon;
use crate::{api, tr, trn};

/// How many conversations wait for an answer: a question, or a call that somebody has to allow. It is asked again when one
/// of them changes, and from time to time: the word of a change can be lost.
fn waiting() -> Memo<usize> {
    const EVERY_MS: u32 = 30_000;
    let live = live::using();
    let all = reading(move || {
        live.follow(EntityType::ChatSession);
        async { api::get::<AtWork>("/api/chat/live-activity").await }
    });
    let every = Interval::new(EVERY_MS, move || {
        // Nobody looks.
        if !document().hidden() {
            all.again();
        }
    });
    let every = StoredValue::new_local(Some(every));
    on_cleanup(move || drop(every.try_update_value(Option::take)));
    Memo::new(move |_| {
        all.state.with(|it| match it {
            Answer::Ready(all) => {
                let all = all.sessions.values();
                all.filter(|it| it.pending_permissions > 0 || it.awaits_an_answer())
                    .count()
            }
            _ => 0,
        })
    })
}

/// What opens the chat, and closes it. It says when something in it waits for whoever is here.
#[component]
pub fn Toggle() -> impl IntoView {
    let chat = Chat::using();
    let waits = waiting();
    let label = move || {
        let says = tr!("nav.aria.toggleChat");
        match waits.get() {
            0 => says,
            n => format!(
                "{says} — {}",
                trn!("front.chat.waiting.one", "front.chat.waiting.other", n)
            ),
        }
    };
    let is_open = move || chat.view.get() != View::Closed;
    let press = move |_| {
        chat.view.update(|view| {
            *view = match view {
                View::Closed => View::Beside,
                _ => View::Closed,
            }
        });
    };
    view! {
        <button type="button" class="po-icon-button po-chat-toggle" class:po-icon-button--on=is_open
            aria-pressed=move || is_open().to_string() aria-label=label title=label
            on:click=press on:dragenter=move |_| given::opens_for_it(chat)>
            {icon(lu::LuMessageCircle)}
            <Show when=move || { waits.get() > 0 }><i>{move || waits.get()}</i></Show>
        </button>
    }
}

/// A link to a conversation opens it here, beside what one reads. With a key that asks for another tab, it is a link.
pub fn opens_what_is_pressed(chat: Chat, event: &web_sys::MouseEvent) {
    let asks_for_a_tab =
        event.meta_key() || event.ctrl_key() || event.shift_key() || event.button() != 0;
    if asks_for_a_tab || event.default_prevented() {
        return;
    }
    let link = event
        .target()
        .and_then(|it| it.dyn_into::<web_sys::Element>().ok())
        .and_then(|it| it.closest("a[href]").ok().flatten());
    let Some(id) = link
        .and_then(|it| it.get_attribute("href"))
        .and_then(|it| conversation_at(&it))
    else {
        return;
    };
    event.prevent_default();
    chat.opens(id);
}

/// `/workspace/…/chat/<id>`, or its elder `/activity/<id>`.
fn conversation_at(href: &str) -> Option<Uuid> {
    let (_, rest) = href.split_once("/workspace/")?;
    let path = rest.split(['?', '#']).next()?;
    let mut parts = path.split('/').skip(1);
    let (list, id, more) = (parts.next()?, parts.next()?, parts.next());
    let is_one = matches!(list, "chat" | "activity") && more.is_none();
    id.parse().ok().filter(|_| is_one)
}

/// The address says what is there, whatever page one goes to. What is there is what holds: an address that one comes back to
/// does not change the conversation that one reads.
fn stays_in_the_address(chat: Chat) {
    let (go, here) = (use_navigate(), use_location());
    Effect::new(move |_| {
        let (path, search, hash) = (here.pathname.get(), here.search.get(), here.hash.get());
        let (id, view) = (chat.id.get(), chat.view.get());
        if asked(&search) == (id, view) {
            return;
        }
        let at = format!("{}{}{hash}", within(&path), with(&search, id, view));
        let options = NavigateOptions {
            replace: true,
            scroll: false,
            ..Default::default()
        };
        go(&at, options);
    });
}

/// Whether the screen is as `query` says, for as long as the page is there.
fn screen_is(query: &str) -> RwSignal<bool> {
    let is = RwSignal::new(false);
    if let Some(list) = window().match_media(query).ok().flatten() {
        is.set(list.matches());
        let changes = Closure::<dyn FnMut(_)>::new(move |event: MediaQueryListEvent| {
            is.try_set(event.matches());
        });
        let heard = changes.as_ref().unchecked_ref();
        let _ = list.add_event_listener_with_callback("change", heard);
        let kept = StoredValue::new_local((list, changes));
        on_cleanup(move || {
            kept.with_value(|(list, changes)| {
                let heard = changes.as_ref().unchecked_ref();
                let _ = list.remove_event_listener_with_callback("change", heard);
            });
        });
    }
    is
}

/// The keyboard of an iPhone comes over the page and says it to nobody: what is written would be under it. The height is
/// that of what is seen; the place does not move, and nothing is scrolled.
fn height_above_the_keyboard() -> RwSignal<Option<f64>> {
    /// Less than this is the bar of the browser, that comes and goes.
    const A_KEYBOARD: f64 = 80.0;
    let height = RwSignal::new(None);
    let Some(seen) = window().visual_viewport() else {
        return height;
    };
    let measures = {
        let seen = seen.clone();
        move || {
            let whole = window().inner_height().ok().and_then(|it| it.as_f64());
            let to = seen.offset_top() + seen.height();
            let is_over = whole.is_some_and(|whole| whole - to > A_KEYBOARD);
            let now = is_over.then_some(to);
            if height.try_get_untracked().is_some_and(|it| it != now) {
                height.set(now);
            }
        }
    };
    let changes = Closure::<dyn FnMut()>::new(measures);
    for what in ["resize", "scroll"] {
        let heard = changes.as_ref().unchecked_ref();
        let _ = seen.add_event_listener_with_callback(what, heard);
    }
    let kept = StoredValue::new_local((seen, changes));
    on_cleanup(move || {
        kept.with_value(|(seen, changes)| {
            for what in ["resize", "scroll"] {
                let heard = changes.as_ref().unchecked_ref();
                let _ = seen.remove_event_listener_with_callback(what, heard);
            }
        });
    });
    height
}

/// Its edge: one pulls it, or moves it with the arrows.
#[component]
fn Edge(pulled: RwSignal<bool>) -> impl IntoView {
    const STEP: f64 = 24.0;
    let chat = Chat::using();
    let edge = NodeRef::<html::Div>::new();
    let is_rtl = move || {
        document()
            .document_element()
            .is_some_and(|it| it.get_attribute("dir").as_deref() == Some("rtl"))
    };
    let set = move |width: f64| chat.width.set(width.clamp(WIDTHS.0, WIDTHS.1).round());
    let keeps = move || {
        if let Some(storage) = storage() {
            let _ = storage.set_item(WIDTH_KEPT_AT, &chat.width.get_untracked().to_string());
        }
    };
    let pulls = move |event: PointerEvent| {
        if event.button() != 0 {
            return;
        }
        event.prevent_default();
        if let Some(edge) = edge.get() {
            let _ = edge.set_pointer_capture(event.pointer_id());
        }
        pulled.set(true);
    };
    let moves = move |event: PointerEvent| {
        if !pulled.get_untracked() {
            return;
        }
        let at = f64::from(event.client_x());
        let whole = window().inner_width().ok().and_then(|it| it.as_f64());
        set(if is_rtl() {
            at
        } else {
            whole.unwrap_or(at) - at
        });
    };
    let leaves = move |_: PointerEvent| {
        if pulled.get_untracked() {
            pulled.set(false);
            keeps();
        }
    };
    let keys = move |event: web_sys::KeyboardEvent| {
        let wider = match &*event.key() {
            "ArrowLeft" => !is_rtl(),
            "ArrowRight" => is_rtl(),
            _ => return,
        };
        event.prevent_default();
        set(chat.width.get_untracked() + if wider { STEP } else { -STEP });
        keeps();
    };
    view! {
        <div node_ref=edge class="po-chat-edge" class:po-chat-edge--pulled=pulled role="separator" tabindex="0" aria-orientation="vertical"
            aria-label=tr!("front.chat.width") aria-valuemin=WIDTHS.0.to_string() aria-valuemax=WIDTHS.1.to_string()
            aria-valuenow=move || chat.width.get().to_string()
            on:pointerdown=pulls on:pointermove=moves on:pointerup=leaves on:pointercancel=leaves
            on:dblclick=move |_| { set(WIDTHS.2); keeps(); } on:keydown=keys></div>
    }
}

#[component]
pub fn Panel() -> impl IntoView {
    let chat = Chat::using();
    stays_in_the_address(chat);
    let (is_phone, height) = (screen_is("(max-width: 767px)"), height_above_the_keyboard());
    let pulled = RwSignal::new(false);
    let is_whole = Memo::new(move |_| chat.view.get() == View::Whole);
    let is_open = Memo::new(move |_| chat.view.get() != View::Closed);
    // What it reads costs: it is there from the first time that one opens it, and stays then as one left it.
    let was_open = Memo::new(move |before: Option<&bool>| {
        is_open.get() || before.copied().unwrap_or_default()
    });
    // Over the page, there is room for both. Beside it, and on a phone, one or the other.
    let has_room = Memo::new(move |_| is_whole.get() && !is_phone.get());
    let lists = Memo::new(move |_| has_room.get() || chat.lists.get());
    let class = move || {
        let mut class = "po-chat".to_string();
        for (is, name) in [
            (is_open.get(), " po-chat--open"),
            (is_whole.get(), " po-chat--whole"),
            (has_room.get(), " po-chat--both"),
            (chat.lists.get() && !has_room.get(), " po-chat--lists"),
            (pulled.get(), " po-chat--pulled"),
            (chat.over.get(), " po-chat--over"),
        ] {
            if is {
                class += name;
            }
        }
        class
    };
    let style = move || {
        let width = format!("--po-chat-width: {}px", chat.width.get());
        match height.get() {
            Some(height) => format!("{width}; height: {height}px; bottom: auto"),
            None => width,
        }
    };
    let escapes = move |event: web_sys::KeyboardEvent| {
        if event.key() == "Escape" && chat.lists.get_untracked() && !has_room.get_untracked() {
            event.prevent_default();
            chat.lists.set(false);
        }
    };
    // The one takes the place of the other: whoever is at the keyboard follows it.
    let panel = NodeRef::<html::Section>::new();
    Effect::new(move |before: Option<bool>| {
        let now = chat.lists.get() && !has_room.get();
        if before.is_some_and(|before| before != now) && is_open.get_untracked() {
            let to = match now {
                true => ".po-chat-list .po-chat-head > .po-icon-button:last-child",
                false => ".po-chat-one .po-chat-head > .po-chat-narrow",
            };
            request_animation_frame(move || {
                let panel = panel.try_get_untracked().flatten();
                // What was opened may have taken it already.
                let is_held = panel.as_ref().is_some_and(|panel| {
                    let held = document().active_element();
                    held.is_some_and(|it| {
                        panel.contains(Some(&it)) && it.get_client_rects().length() > 0
                    })
                });
                let panel = panel.filter(|_| !is_held);
                let to = panel.and_then(|it| it.query_selector(to).ok().flatten());
                if let Some(to) = to.and_then(|it| it.dyn_into::<web_sys::HtmlElement>().ok()) {
                    let _ = to.focus();
                }
            });
        }
        now
    });
    // The page leaves it its place.
    Effect::new(move |_| {
        let beside = chat.view.get() == View::Beside;
        let width = if beside { chat.width.get() } else { 0.0 };
        let body = document().body();
        if let Some(body) = body {
            let _ = body
                .style()
                .set_property("--po-chat-beside", &format!("{width}px"));
            let _ = body.toggle_attribute_with_force("data-chat-pulled", pulled.get());
        }
    });
    // What one drags from the page goes in what one writes, wherever it is dropped in the chat.
    let here = Here::using();
    let hovers = move |event: web_sys::DragEvent| chat.hovers(&event);
    let drops = move |event: web_sys::DragEvent| chat.is_given(here, &event);
    let leaves = move |event: web_sys::DragEvent| {
        let to = event.related_target();
        let to = to.and_then(|it| it.dyn_into::<web_sys::Node>().ok());
        let panel = panel.get_untracked();
        let stays = panel.is_some_and(|panel| to.is_some_and(|to| panel.contains(Some(&to))));
        if !stays && chat.over.get_untracked() {
            chat.over.set(false);
        }
    };
    let begins = move |_| chat.begins();
    let which = move |id: Option<Uuid>| match id {
        Some(id) => view! { <Conversation id=id /> }.into_any(),
        None => view! { <New /> }.into_any(),
    };
    view! {
        <section node_ref=panel class=class style=style aria-label=tr!("chatA-messages.panel.chatTitle") inert=move || !is_open.get()
            on:keydown=escapes on:dragenter=hovers on:dragover=hovers on:dragleave=leaves on:drop=drops>
            <Edge pulled=pulled />
            <Show when=move || was_open.get()>
                {engine::provide()}
                {crate::safe::provide()}
                <aside class="po-chat-list" aria-label=tr!("chatA-messages.panel.conversations")>
                    <header class="po-chat-head">
                        <h2>{tr!("chatA-messages.panel.conversations")}</h2>
                        <button type="button" class="po-icon-button" disabled=move || chat.is_new() aria-label=tr!("chatA-messages.panel.newConversation")
                            title=tr!("chatA-messages.panel.newConversation") on:click=begins>{icon(lu::LuPlus)}</button>
                        <Show when=move || !has_room.get()>
                            <button type="button" class="po-icon-button" aria-label=tr!("chatA-messages.panel.backToChat")
                                title=tr!("chatA-messages.panel.backToChat") on:click=move |_| chat.lists.set(false)>{icon(lu::LuX)}</button>
                        </Show>
                    </header>
                    <Show when=move || lists.get()><List /></Show>
                </aside>
                // Each has an owner of its own: what one says to what is in it, the next one would hear, once it is gone.
                <div class="po-chat-one"><For each=move || [chat.id.get()] key=|id| *id let(id)>{which(id)}</For></div>
            </Show>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_to_a_conversation_is_known_wherever_it_leads() {
        let id = Uuid::from_u128(7);
        for (href, is_one) in [
            (format!("/next/workspace/po/chat/{id}"), true),
            (format!("/workspace/po/chat/{id}?x=1"), true),
            (
                format!("https://po.example/workspace/po/activity/{id}#fin"),
                true,
            ),
            (format!("/workspace/po/chat/{id}/timeline"), false),
            (format!("/workspace/po/plans/{id}"), false),
            ("/workspace/po/chat".to_string(), false),
            ("/workspace/po/chat/tout".to_string(), false),
        ] {
            assert_eq!(conversation_at(&href), is_one.then_some(id), "{href}");
        }
    }
}
