//! What one writes: the first message, the next one, and those that wait for the end of the turn.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::{
    Ask, Interrupted, QueueChange, Reply as Next, StartConversation, StartedConversation, Waiting,
};
use uuid::Uuid;

use super::heard::Heard;
use super::{Chat, SESSIONS, at, scope};
use crate::api;
use crate::shell::Here;
use crate::talk::line::Talk;
use crate::talk::message::Message;
use crate::tr;
use crate::ui::{Action, RowMenu, icon, use_notices, words};

/// Whether a finger types here: `Enter` is then a new line, as on every keyboard of a phone.
fn is_touched() -> bool {
    let coarse = window().match_media("(pointer: coarse)").ok().flatten();
    coarse.is_some_and(|it| it.matches())
}

/// Where one writes. `Enter` sends, and `Shift` with it goes to the next line. One button: it sends, or stops what is under
/// way while nothing is written.
#[component]
pub fn Composer(
    text: RwSignal<String>,
    busy: RwSignal<bool>,
    error: RwSignal<Option<String>>,
    /// `new`, `reply`: what it is for, for whoever looks for it.
    purpose: &'static str,
    /// `true`: at once, whatever is under way.
    on_send: Callback<bool>,
    /// Something is under way: what is written waits for its end.
    #[prop(optional, into)]
    works: Signal<bool>,
    #[prop(optional)] on_stop: Option<Callback<()>>,
) -> impl IntoView {
    let chat = Chat::using();
    let field = NodeRef::<html::Textarea>::new();
    // Something was written for whoever writes: one goes on from there.
    Effect::new(move |before: Option<()>| {
        chat.writes.track();
        if before.is_none() {
            return;
        }
        request_animation_frame(move || {
            let Some(field) = field.try_get_untracked().flatten() else {
                return;
            };
            let _ = field.focus();
            let end = field.value().encode_utf16().count() as u32;
            let _ = field.set_selection_range(end, end);
        });
    });
    let is_empty = Memo::new(move |_| text.read().trim().is_empty());
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        on_send.run(false);
    };
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.key() != "Enter" || event.shift_key() || event.is_composing() {
            return;
        }
        let at_once = event.ctrl_key() || event.meta_key();
        if at_once || !is_touched() {
            event.prevent_default();
            on_send.run(at_once);
        }
    };
    let stops = move || on_stop.filter(|_| works.get() && is_empty.get());
    let button = move || {
        match stops() {
        Some(stop) => view! {
            <button type="button" class="po-send po-send--stop" aria-label=tr!("chatA-input.action.stop")
                title=tr!("chatA-input.action.stop") disabled=busy on:click=move |_| stop.run(())>{icon(lu::LuSquare)}</button>
        }
        .into_any(),
        None => view! {
            <button type="submit" class="po-send" aria-label=tr!("chatA-input.action.send")
                title=tr!("chatA-input.action.send") disabled=move || busy.get() || is_empty.get()>{icon(lu::LuArrowRight)}</button>
        }
        .into_any(),
    }
    };
    // What the keys do is said when it changes something: a text that is sent now waits.
    let waits = Memo::new(move |_| works.get() && !is_empty.get() && !is_touched());
    let key = match window().navigator().platform() {
        Ok(it) if it.starts_with("Mac") => "⌘",
        _ => "Ctrl",
    };
    view! {
        <form class="po-composer" data-chat-compose=purpose on:submit=submit
            on:click=move |event| {
                // All of the frame is where one writes.
                if event.target() == event.current_target() && let Some(field) = field.get_untracked() {
                    let _ = field.focus();
                }
            }>
            <textarea node_ref=field rows="1" dir=move || (!is_empty.get()).then_some("auto") aria-label=tr!("front.chat.message")
                placeholder=tr!("chatA-input.composer.placeholder") prop:value=text readonly=busy
                aria-invalid=move || error.read().is_some().then_some("true")
                on:keydown=keys on:input=move |event| { error.set(None); text.set(event_target_value(&event)); }></textarea>
            <Show when=move || waits.get()>
                <p class="po-composer-hint">{tr!("chatA-input.composer.sendNowHint", key = key)}</p>
            </Show>
            {move || error.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            <div class="po-composer-line">{button}</div>
        </form>
    }
}

/// The first message of a conversation: it opens it.
#[component]
pub fn First(text: RwSignal<String>, sent: RwSignal<Option<String>>) -> impl IntoView {
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let (chat, here) = (Chat::using(), Here::using());
    let send = Callback::new(move |_| {
        let said = text.get_untracked();
        if busy.get_untracked() || said.trim().is_empty() {
            return;
        }
        // Where it opens is not known yet: it would open elsewhere than where one asks.
        let Some(place) = scope::asked(chat, here) else {
            return;
        };
        busy.set(true);
        error.set(None);
        sent.set(Some(said.clone()));
        leptos::task::spawn_local(async move {
            let with = StartConversation {
                message: &said,
                cwd: &place.cwd,
                workspace_slug: place.workspace.as_deref(),
                project_slug: place.project.as_deref(),
            };
            let opened = api::write::<StartedConversation>(Method::POST, SESSIONS, &with).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match opened {
                Err(why) => {
                    sent.set(None);
                    error.set(Some(why.said()));
                }
                Ok(it) => {
                    text.set(String::new());
                    // One that went to another conversation meanwhile stays there: this one is in the list.
                    if chat.id.get_untracked().is_none() {
                        chat.id.set(Some(it.session_id));
                    }
                }
            }
        });
    });
    view! { <Composer text=text busy=busy error=error purpose="new" on_send=send /> }
}

/// The next message: at the end of the turn when there is one under way.
#[component]
pub fn Reply(id: Uuid, heard: Heard, talk: Talk) -> impl IntoView {
    let text = heard.draft;
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let notices = use_notices();
    let send = Callback::new(move |at_once: bool| {
        let said = text.get_untracked();
        if busy.get_untracked() || said.trim().is_empty() {
            return;
        }
        error.set(None);
        heard.follows.set(true);
        if heard.works.get_untracked() && !at_once {
            let ask = Ask::UserMessage {
                content: &said,
                queue: true,
            };
            match talk.says(&ask) {
                true => text.set(String::new()),
                false => error.set(Some(tr!("front.chat.notSent"))),
            }
            return;
        }
        // The answer of the server says that it was taken. Until then, the text stays where it is.
        busy.set(true);
        leptos::task::spawn_local(async move {
            let with = Next { content: &said };
            let path = format!("{}/messages", at(id));
            let sent = api::change(Method::POST, &path, Some(&with)).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match sent {
                Ok(()) => text.set(String::new()),
                Err(why) => error.set(Some(why.said())),
            }
        });
    });
    let stop = Callback::new(move |()| {
        leptos::task::spawn_local(async move {
            let path = format!("{}/interrupt", at(id));
            let with = serde_json::json!({});
            match api::write::<Interrupted>(Method::POST, &path, &with).await {
                Ok(it) if !it.delivered => notices.but(tr!("front.chat.nothingStopped")),
                Ok(_) => {}
                Err(why) => notices.failed(why.said()),
            }
        });
    });
    view! {
        <Composer text=text busy=busy error=error purpose="reply" on_send=send works=heard.works on_stop=stop />
    }
}

/// The messages that wait for the end of the turn.
#[component]
pub fn Queue(heard: Heard, talk: Talk) -> impl IntoView {
    let notices = use_notices();
    let does = move |change: QueueChange| {
        if !talk.says(&Ask::QueueOp { op: change }) {
            notices.failed(tr!("front.chat.notSent"));
        }
    };
    let row = move |it: Waiting| {
        let (id, text) = (it.id, words::gist(&Message::of(&it.content).text));
        // It is written again from where it was: it leaves the queue for the field.
        let takes_back = move || {
            does(QueueChange::Remove { id });
            heard.draft.update(|draft| {
                let before = std::mem::take(draft);
                *draft = [Message::of(&it.content).text, before].join("\n");
                draft.truncate(draft.trim_end().len());
            });
        };
        let actions = vec![
            Action::new(tr!("front.chat.sendNow"), lu::LuZap, move || {
                does(QueueChange::SendNow { id })
            }),
            Action::new(
                tr!("front.chat.sendFirst"),
                lu::LuArrowUpToLine,
                move || does(QueueChange::Prioritize { id }),
            ),
            Action::new(tr!("front.chat.takeBack"), lu::LuPencil, takes_back),
            Action::new(tr!("front.chat.sendNever"), lu::LuX, move || {
                does(QueueChange::Remove { id })
            }),
        ];
        view! { <li><bdi>{text.clone()}</bdi><RowMenu of=text actions=actions /></li> }
    };
    view! {
        <Show when=move || !heard.waiting.read().is_empty()>
            <div class="po-queue">
                <p class="po-hint">{tr!("front.chat.waits")}</p>
                <ul><For each=move || heard.waiting.get() key=|it| (it.id, it.content.clone()) let(it)>{row(it)}</For></ul>
            </div>
        </Show>
    }
}
