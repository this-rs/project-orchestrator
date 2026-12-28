//! What one writes: the first message, the next one, and those that wait for the end of the turn.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::{
    AnchorAsked, Ask, ConversationSeen, Interrupted, Point, QueueChange, Reply as Next,
    StartConversation, StartedConversation, Waiting,
};
use po_contract::engines::{Fault, Move};
use uuid::Uuid;

use super::engine::{EngineMenu, Lacks, ModeMenu, Open, Target};
use super::files::{Attach, Attachments, Comes, Files, Ready};
use super::from_here::Question;
use super::given::Thing;
use super::heard::Heard;
use super::namer::{self, Namer, Pointing, Proposed};
use super::trouble::{Trouble, Ways};
use super::{Chat, SESSIONS, at, scope};
use crate::api::{self, Failure};
use crate::reading::{Answer, Reading};
use crate::shell::Here;
use crate::talk::line::Talk;
use crate::talk::message::Message;
use crate::tr;
use crate::ui::{icon, use_notices, words};

/// Whether a finger types here: `Enter` is then a new line, as on every keyboard of a phone.
pub fn is_touched() -> bool {
    let coarse = window().match_media("(pointer: coarse)").ok().flatten();
    coarse.is_some_and(|it| it.matches())
}

/// What goes with what one writes: files, and the things that it names.
#[derive(Clone, Copy)]
struct With {
    text: RwSignal<String>,
    field: NodeRef<html::Textarea>,
    files: Files,
    comes: Comes,
    namer: Namer,
    target: Target,
}

impl With {
    fn new(
        text: RwSignal<String>,
        project: Signal<Option<Uuid>>,
        session: Option<Uuid>,
        target: Target,
    ) -> Self {
        let no_picture = Signal::derive(move || target.reads_no_picture());
        let (field, files) = (NodeRef::new(), Files::new(no_picture));
        Self {
            text,
            field,
            files,
            comes: Comes::new(files, project, session),
            namer: Namer::new(text, field, project),
            target,
        }
    }

    /// Whether it can leave now. One that waits for its files leaves by itself when they are there.
    fn can_leave(self, at_once: bool, error: RwSignal<Option<String>>) -> bool {
        if untrack(move || self.target.is_off()).is_some() {
            return false;
        }
        match untrack(move || self.files.ready()) {
            Ready::Yes => true,
            Ready::Soon => {
                self.files.held.set(Some(at_once));
                false
            }
            Ready::No => {
                error.set(Some(tr!("chatA-input.action.removeFailed")));
                false
            }
        }
    }

    /// It left.
    fn clears(self) {
        self.text.set(String::new());
        self.files.clears();
    }
}

/// What the one button does.
#[derive(Clone, Copy, PartialEq)]
pub enum Does {
    Sends,
    Stops,
    /// It was asked to stop, and did not yet.
    Ends,
    /// It sends once the files are there.
    Holds,
    /// A file did not go: one takes it away first.
    Refuses,
    /// Nobody is there to answer.
    Off,
}

/// The answer that is under way, when there is one.
#[derive(Clone, Copy)]
pub struct Turn {
    pub works: RwSignal<bool>,
    /// One asked for its end.
    pub ends: RwSignal<bool>,
    stop: Callback<()>,
}

impl Turn {
    pub fn of(heard: Heard) -> Self {
        let notices = use_notices();
        let (works, ends) = (heard.works, RwSignal::new(false));
        Effect::new(move |_| {
            if !works.get() {
                ends.set(false);
            }
        });
        let stop = Callback::new(move |()| {
            ends.set(true);
            leptos::task::spawn_local(async move {
                let path = format!("{}/interrupt", at(heard.id));
                let with = serde_json::json!({});
                match api::write::<Interrupted>(Method::POST, &path, &with).await {
                    Ok(it) if it.delivered => return,
                    Ok(_) => notices.but(tr!("front.chat.nothingStopped")),
                    Err(why) => notices.failed(why.said()),
                }
                ends.try_set(false);
            });
        });
        Self { works, ends, stop }
    }
}

/// The one button.
#[component]
pub fn Go(
    does: Memo<Does>,
    /// There is nothing to send.
    #[prop(into)]
    off: Signal<bool>,
    turn: Option<Turn>,
) -> impl IntoView {
    let one = move || {
        let does = does.get();
        let says = match does {
            Does::Sends => tr!("chatA-input.action.send"),
            Does::Stops => tr!("chatA-input.action.stop"),
            Does::Ends => tr!("chatA-input.action.stopping"),
            Does::Holds => tr!("chatA-input.action.waitingUpload"),
            Does::Refuses => tr!("chatA-input.action.removeFailed"),
            // It is said over it.
            Does::Off => tr!("chatA-input.action.send"),
        };
        match (does, turn) {
            (Does::Stops | Does::Ends, Some(turn)) => view! {
                <button type="button" class="po-send po-send--stop" class:po-send--waits=does == Does::Ends aria-label=says.clone() title=says
                    disabled=does == Does::Ends on:click=move |_| turn.stop.run(())>{icon(lu::LuSquare)}</button>
            }
            .into_any(),
            _ => {
                let drawing = match does {
                    Does::Holds => lu::LuLoaderCircle,
                    _ => lu::LuArrowRight,
                };
                view! {
                    <button type="submit" class="po-send" class:po-send--waits=does == Does::Holds aria-label=says.clone() title=says
                        disabled=move || off.get() || does != Does::Sends>{icon(drawing)}</button>
                }
                .into_any()
            }
        }
    };
    view! { {one} }
}

/// Where one writes. `Enter` sends, and `Shift` with it goes to the next line. One button: it sends, or stops what is under
/// way while nothing is written.
#[component]
fn Composer(
    with: With,
    busy: RwSignal<bool>,
    error: RwSignal<Option<String>>,
    /// `new`, `reply`: what it is for, for whoever looks for it.
    purpose: &'static str,
    /// `true`: at once, whatever is under way.
    on_send: Callback<bool>,
    turn: Option<Turn>,
) -> impl IntoView {
    let chat = Chat::using();
    let With {
        text,
        field,
        files,
        comes,
        namer,
        target,
    } = with;
    // The files are there, or one of them failed: what waited for them waits no more.
    Effect::new(move |_| {
        let ready = files.ready();
        if let Some(at_once) = files.held.get().filter(|_| ready != Ready::Soon) {
            files.held.set(None);
            on_send.run(at_once);
        }
    });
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
    // Something of the app was given: one can name it once one knows what the server knows.
    Effect::new(move |_| {
        if namer.is_ready()
            && let Some(it) = chat.given.get()
        {
            chat.given.set(None);
            namer.takes_in(it);
        }
    });
    let is_empty = Memo::new(move |_| text.read().trim().is_empty());
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        on_send.run(false);
    };
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.is_composing() || namer.takes(&event) {
            return;
        }
        if event.key() != "Enter" || event.shift_key() {
            return;
        }
        let at_once = event.ctrl_key() || event.meta_key();
        if at_once || !is_touched() {
            event.prevent_default();
            on_send.run(at_once);
        }
    };
    // Something is under way: what is written waits for its end.
    let works = move || turn.is_some_and(|it| it.works.get());
    let why_off = Memo::new(move |_| target.is_off());
    let does = Memo::new(move |_| {
        let ready = files.ready();
        if why_off.read().is_some() && !works() {
            Does::Off
        } else if ready == Ready::No {
            Does::Refuses
        } else if files.held.read().is_some() {
            Does::Holds
        } else if !is_empty.get() || !works() {
            Does::Sends
        } else if turn.is_some_and(|it| it.ends.get()) {
            Does::Ends
        } else {
            Does::Stops
        }
    });
    let off = Signal::derive(move || busy.get() || is_empty.get());
    // What the keys do is said when it changes something: a text that is sent now waits.
    let waits = Memo::new(move |_| works() && !is_empty.get() && !is_touched());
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
            <Proposed namer=namer />
            <Show when=move || comes.over.get()>
                <p class="po-composer-drop">{icon(lu::LuPaperclip)}{tr!("chatA-input.composer.drop")}</p>
            </Show>
            <Show when=move || chat.over.get()>
                <p class="po-composer-drop">{icon(lu::LuMessageSquarePlus)}<span>{move || {
                    let name = chat.carried.read().as_ref().and_then(|it| it.name.clone());
                    match name {
                        Some(name) => tr!("front.chat.given.dropOne", name = name),
                        None => tr!("front.chat.given.drop"),
                    }
                }}</span></p>
            </Show>
            {move || why_off.get().filter(|_| target.trouble().is_none()).map(|why| view! { <p class="po-composer-off" role="status">{icon(lu::LuTriangleAlert)}{why}</p> })}
            <Attachments files=files />
            <Pointing namer=namer />
            <textarea node_ref=field rows="1" dir=move || (!is_empty.get()).then_some("auto") aria-label=tr!("front.chat.message")
                placeholder=tr!("chatA-input.composer.placeholder") prop:value=text readonly=busy
                aria-invalid=move || error.read().is_some().then_some("true")
                enterkeyhint=if is_touched() { "enter" } else { "send" } autocomplete="off" data-1p-ignore="true" data-lpignore="true"
                role="combobox" aria-autocomplete="list" aria-haspopup="listbox" aria-expanded=move || namer.is_open().to_string()
                aria-controls=move || namer.is_open().then(namer::list_id) aria-activedescendant=move || namer.option()
                on:keydown=keys on:keyup=move |_| namer.moves() on:pointerup=move |_| namer.moves()
                on:focus=move |_| namer.comes_back() on:blur=move |_| namer.leaves()
                on:paste=move |event| { comes.is_pasted(&event); }
                on:input=move |event| { error.set(None); text.set(event_target_value(&event)); namer.moves(); }></textarea>
            <Show when=move || waits.get()>
                <p class="po-composer-hint">{tr!("chatA-input.composer.sendNowHint", key = key)}</p>
            </Show>
            {move || error.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            <div class="po-composer-line"><Attach comes=comes /><div class="po-composer-runs"><ModeMenu target=target /><EngineMenu target=target /><Lacks target=target /></div><Go does=does off=off turn=turn /></div>
        </form>
    }
}

/// After what is written already: neither is lost.
fn add(text: &mut String, said: &str) {
    if !text.trim().is_empty() {
        text.push_str("\n\n");
    }
    text.push_str(said);
}

/// What did not go: what there is to do about it when it is known, else why.
fn refused(why: &Failure, fault: RwSignal<Option<Fault>>, error: RwSignal<Option<String>>) {
    match why.fault() {
        Some(it) => fault.set(Some(it)),
        None => error.set(Some(why.said())),
    }
}

/// What stands in the way of what one writes, over it. The text and its files are still there: what one does about it
/// sends them again.
#[component]
fn Refused(
    fault: RwSignal<Option<Fault>>,
    target: Target,
    on_send: Callback<bool>,
) -> impl IntoView {
    let chat = Chat::using();
    let shown = Memo::new(move |_| match fault.get() {
        Some(it) => Some((it, true)),
        None => Some((target.trouble()?, false)),
    });
    let again = Callback::new(move |()| {
        fault.set(None);
        on_send.run(false);
    });
    let to = Callback::new(move |(engine, model): (String, Option<String>)| {
        target.takes(engine, model);
        again.run(());
    });
    let asks = Callback::new(move |()| {
        if target.asks_first() {
            again.run(());
        }
    });
    let begins = Callback::new(move |()| chat.begins());
    let leaves = Callback::new(move |()| fault.set(None));
    move || {
        let (fault, was_sent) = shown.get()?;
        // Nothing was sent yet: there is nothing to send again.
        let sent = |it| was_sent.then_some(it);
        let ways = Ways {
            again: sent(again),
            to: was_sent.then_some(to),
            asks: sent(asks),
            begins: Some(begins),
            leaves: sent(leaves),
        };
        Some(view! { <Trouble fault=fault ways=ways /> })
    }
}

/// The first message of a conversation: it opens it.
#[component]
pub fn First(text: RwSignal<String>, sent: RwSignal<Option<String>>) -> impl IntoView {
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let fault = RwSignal::new(None::<Fault>);
    let (chat, here) = (Chat::using(), Here::using());
    let project = Signal::derive(move || Uuid::parse_str(&chat.scope.read()).ok());
    let slug = Signal::derive(move || {
        let Some(id) = project.get() else {
            return Some(None);
        };
        let mut all = here.projects.ready()?.into_iter();
        Some(all.find(|it| it.id == id).map(|it| it.slug))
    });
    let target = Target::new(slug, None);
    let goes = With::new(text, project, None, target);
    // What one asked from a page is about it from its first word.
    let about = StoredValue::new(None::<AnchorAsked>);
    let notices = use_notices();
    // `own`: it is what one wrote here, and it is not to be written again once it is sent.
    let leaves = move |said: String,
                       files: Vec<Uuid>,
                       points: Vec<Point>,
                       project: Option<Uuid>,
                       own: bool| {
        // Where it opens is not known yet: it would open elsewhere than where one asks.
        let Some(place) = scope::asked(chat, here, project) else {
            return;
        };
        let runs = target.opens();
        busy.set(true);
        error.set(None);
        fault.set(None);
        sent.set(Some(said.clone()));
        leptos::task::spawn_local(async move {
            let with = StartConversation {
                message: &said,
                cwd: &place.cwd,
                workspace_slug: place.workspace.as_deref(),
                project_slug: place.project.as_deref(),
                attachments: &files,
                refs: &points,
                permission_mode: runs.permission_mode,
                provider: runs.provider.as_deref(),
                model: runs.model.as_deref(),
                routing_mode: runs.routing_mode,
                routing_pool: &runs.routing_pool,
                effort: runs.effort.as_deref(),
            };
            let opened = api::write::<StartedConversation>(Method::POST, SESSIONS, &with).await;
            if let (Ok(it), Some(anchor)) = (&opened, about.try_get_value().flatten()) {
                let is_named = points.iter().any(|it| it.id == anchor.target_id);
                if is_named {
                    let path = format!("{}/anchors", at(it.session_id));
                    leptos::task::spawn_local(async move {
                        let placed = api::change(Method::POST, &path, Some(&anchor)).await;
                        if placed.is_err() {
                            notices.but(tr!("anchors.ask.anchorsFailed"));
                        }
                    });
                }
            }
            if busy.try_set(false).is_some() {
                return;
            }
            match opened {
                Err(why) => {
                    sent.set(None);
                    // It was not written here yet: it is there now, for whoever tries again.
                    if !own {
                        text.update(|text| add(text, &said));
                    }
                    refused(&why, fault, error);
                }
                Ok(it) => {
                    about.set_value(None);
                    if own {
                        goes.clears();
                    }
                    target.begun();
                    // One that went to another conversation meanwhile stays there: this one is in the list.
                    if chat.id.get_untracked().is_none() {
                        chat.id.set(Some(it.session_id));
                    }
                }
            }
        });
    };
    let send = Callback::new(move |at_once| {
        let said = text.get_untracked();
        if busy.get_untracked() || said.trim().is_empty() {
            return;
        }
        if goes.can_leave(at_once, error) {
            leaves(said, goes.files.ids(), goes.namer.points(), None, true);
        }
    });
    // A question that was asked from a page leaves by itself, once one knows where it opens and how things are named.
    Effect::new(move |_| {
        let is_known = !matches!(&*here.projects.state.read(), Answer::Waiting);
        if !is_known || !goes.namer.is_ready() || busy.get() {
            return;
        }
        let Some(Question {
            said,
            about: thing,
            anchor,
            project,
        }) = chat.asked.get()
        else {
            return;
        };
        chat.asked.set(None);
        let named = thing.as_ref().and_then(|it| goes.namer.name_of(it));
        let points = thing.filter(|_| named.is_some());
        let points = points.map(|Thing { kind, id, .. }| Point { kind, id });
        let said = match named {
            Some(name) => format!("{said} {name}"),
            None => said,
        };
        about.set_value(anchor);
        match untrack(move || target.is_off()) {
            // Nobody is there to answer: it waits where one writes, and why is said over it.
            Some(_) => text.update(|text| add(text, &said)),
            None => leaves(
                said,
                Vec::new(),
                points.into_iter().collect(),
                project,
                false,
            ),
        }
    });
    view! {
        <Refused fault=fault target=target on_send=send />
        <Composer with=goes busy=busy error=error purpose="new" on_send=send turn=None />
    }
}

/// The next message: at the end of the turn when there is one under way.
#[component]
pub fn Reply(id: Uuid, heard: Heard, talk: Talk, seen: Reading<ConversationSeen>) -> impl IntoView {
    let text = heard.draft;
    let here = Here::using();
    // The project that it is about.
    let slug = Memo::new(move |_| Some(seen.ready()?.project_slug));
    let project = Signal::derive(move || {
        let (slug, all) = (slug.get()??, here.projects.ready()?);
        all.into_iter().find(|it| it.slug == slug).map(|it| it.id)
    });
    let open = Open {
        id,
        seen,
        heard,
        talk,
    };
    let target = Target::new(slug.into(), Some(open));
    let goes = With::new(text, project, Some(id), target);
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let fault = RwSignal::new(None::<Fault>);
    let send = Callback::new(move |at_once: bool| {
        let said = text.get_untracked();
        if busy.get_untracked() || said.trim().is_empty() {
            return;
        }
        error.set(None);
        fault.set(None);
        if !goes.can_leave(at_once, error) {
            return;
        }
        let (files, points) = (goes.files.ids(), goes.namer.points());
        // What one says is said at the end.
        if heard.away.get_untracked() {
            heard.goes_to_the_end();
        }
        heard.follows.set(true);
        // It goes on somewhere else: this message goes there, and the next ones too.
        if let Some(to) = target.moves.get_untracked() {
            busy.set(true);
            leptos::task::spawn_local(async move {
                let with = Move {
                    provider: &to.provider,
                    model: &to.model,
                    message: &said,
                    attachments: &files,
                    refs: &points,
                };
                let path = format!("{}/switch-provider", at(id));
                let moved = api::change(Method::POST, &path, Some(&with)).await;
                if busy.try_set(false).is_some() {
                    return;
                }
                match moved {
                    Ok(()) => {
                        goes.clears();
                        target.moves.set(None);
                        seen.again();
                    }
                    Err(why) => refused(&why, fault, error),
                }
            });
            return;
        }
        if heard.works.get_untracked() && !at_once {
            let ask = Ask::UserMessage {
                content: &said,
                queue: true,
                attachments: &files,
                refs: &points,
            };
            match talk.says(&ask) {
                true => goes.clears(),
                false => error.set(Some(tr!("front.chat.notSent"))),
            }
            return;
        }
        // The answer of the server says that it was taken. Until then, the text stays where it is.
        busy.set(true);
        leptos::task::spawn_local(async move {
            let with = Next {
                content: &said,
                attachments: &files,
                refs: &points,
            };
            let path = format!("{}/messages", at(id));
            let sent = api::change(Method::POST, &path, Some(&with)).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match sent {
                Ok(()) => goes.clears(),
                Err(why) => refused(&why, fault, error),
            }
        });
    });
    view! {
        <Refused fault=fault target=target on_send=send />
        <Composer with=goes busy=busy error=error purpose="reply" on_send=send turn=Some(Turn::of(heard)) />
    }
}

/// The messages that wait for the end of the turn: written again where they are, taken away, first, or at once.
#[component]
pub fn Queue(heard: Heard, talk: Talk) -> impl IntoView {
    let notices = use_notices();
    let does = move |change: QueueChange| {
        let is_said = talk.says(&Ask::QueueOp { op: change });
        if !is_said {
            notices.failed(tr!("front.chat.notSent"));
        }
        is_said
    };
    // The one that is written again, and what it becomes.
    let (edited, text) = (RwSignal::new(None::<Uuid>), RwSignal::new(String::new()));
    let field = NodeRef::<html::Textarea>::new();
    Effect::new(move |_| {
        let Some(field) = field.get() else { return };
        // The page stays where it is: an iPhone would bring the field to its middle.
        let quietly = web_sys::FocusOptions::new();
        quietly.set_prevent_scroll(true);
        let _ = field.focus_with_options(&quietly);
        let end = field.value().encode_utf16().count() as u32;
        let _ = field.set_selection_range(end, end);
    });
    let saves = move || {
        let Some(id) = edited.get_untracked() else {
            return;
        };
        let was = heard.waiting.with_untracked(|all| {
            let it = all.iter().find(|it| it.id == id);
            it.map(|it| Message::of(&it.content).text)
        });
        let now = text.get_untracked();
        // It left meanwhile, or it says the same.
        let is_same = was.is_none_or(|was| was.trim() == now.trim());
        if is_same || does(QueueChange::Edit { id, content: &now }) {
            edited.set(None);
        }
    };
    let row = move |it: Waiting| {
        let (id, first) = (it.id, it.prioritized);
        let said = Message::of(&it.content);
        let with = said.files.len() + said.points.len();
        let whole = StoredValue::new(said.text);
        let writes = move |_| {
            text.set(whole.get_value());
            edited.set(Some(id));
        };
        let keys = move |event: web_sys::KeyboardEvent| match event.key().as_str() {
            "Enter" if !event.shift_key() && !event.is_composing() => {
                event.prevent_default();
                saves();
            }
            "Escape" => {
                event.stop_propagation();
                edited.set(None);
            }
            _ => {}
        };
        // Pressed, they would take the focus of the field first, and what one wrote would be kept.
        let stays = |event: web_sys::MouseEvent| event.prevent_default();
        let (goes, drawing) = match first {
            true => (tr!("front.chat.sendNow"), lu::LuZap),
            false => (tr!("front.chat.sendFirst"), lu::LuArrowUpToLine),
        };
        let (label, title) = (goes.clone(), goes);
        let shown = move || {
            match edited.get() == Some(id) {
            true => view! {
                <textarea node_ref=field rows="1" dir="auto" enterkeyhint="done" aria-label=tr!("projects.common.edit") prop:value=text
                    on:input=move |event| text.set(event_target_value(&event)) on:keydown=keys on:blur=move |_| saves()></textarea>
                <button type="button" class="po-icon-button" aria-label=tr!("siteKnowledge.note.save") title=tr!("siteKnowledge.note.save")
                    on:mousedown=stays on:click=move |_| saves()>{icon(lu::LuCheck)}</button>
                <button type="button" class="po-icon-button" aria-label=tr!("ui.cancel") title=tr!("ui.cancel")
                    on:mousedown=stays on:click=move |_| edited.set(None)>{icon(lu::LuX)}</button>
            }
            .into_any(),
            false => {
                let (label, title) = (label.clone(), title.clone());
                let goes = move |_| {
                    does(match first {
                        true => QueueChange::SendNow { id },
                        false => QueueChange::Prioritize { id },
                    });
                };
                view! {
                    {first.then(|| view! { <span class="po-tag-s po-tag-s--beside">{tr!("front.chat.next")}</span> })}
                    <bdi title=whole.get_value()>{words::gist(&whole.get_value())}</bdi>
                    {(with > 0).then(|| view! { <span class="po-tag-s">{icon(lu::LuPaperclip)}{with}</span> })}
                    <button type="button" class="po-icon-button" aria-label=tr!("projects.common.edit") title=tr!("projects.common.edit") on:click=writes>{icon(lu::LuPencil)}</button>
                    <button type="button" class="po-icon-button" aria-label=tr!("front.chat.sendNever") title=tr!("front.chat.sendNever")
                        on:click=move |_| { does(QueueChange::Remove { id }); }>{icon(lu::LuTrash2)}</button>
                    <button type="button" class="po-icon-button" class:po-icon-button--on=first aria-label=label title=title on:click=goes>{icon(drawing)}</button>
                }
                .into_any()
            }
        }
        };
        view! { <li class:po-queue-first=first>{shown}</li> }
    };
    view! {
        <Show when=move || !heard.waiting.read().is_empty()>
            <div class="po-queue">
                <p class="po-hint">{tr!("front.chat.waits")}</p>
                <ul><For each=move || heard.waiting.get() key=|it| (it.id, it.content.clone(), it.prioritized) let(it)>{row(it)}</For></ul>
            </div>
        </Show>
    }
}
