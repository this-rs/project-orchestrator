//! What one reads, and where one writes.

use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::ConversationSeen;
use po_contract::events::EntityType;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::ResizeObserver;

use super::asks::Waits;
use super::called::Block;
use super::head::{Head, NewHead, Open};
use super::heard::{AT_ONCE, Heard, Kept, read, the_last, watches};
use super::scope::Scope;
use super::welcome::Welcome;
use super::{
    Aside, Chat, View, anchors, around, at, beside, called, compacts, composer, demands, draft,
    export, held, piece, row, stops, times, title, tool, tree,
};
use crate::api;
use crate::live::{self, Line};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::talk::line;
use crate::talk::transcript::{Turn, Voice};
use crate::tr;
use crate::ui::{Empty, RelativeTime, RowsToCome, Tone, TryAgain, copied, icon, use_notices};

/// What the page keeps clear at its bottom: the end of what one reads, and the notices.
fn covers(high: Option<f64>) {
    let root = document().document_element();
    let Some(root) = root.and_then(|it| it.dyn_into::<web_sys::HtmlElement>().ok()) else {
        return;
    };
    let _ = match high {
        Some(high) => root.style().set_property("--po-dock", &format!("{high}px")),
        None => root.style().remove_property("--po-dock").map(drop),
    };
}

/// Where one writes floats over what one reads, which goes under it: the end of what is read stays clear of it.
#[component]
fn Dock(
    /// It got higher, or lower.
    #[prop(optional, into)]
    on_height: Option<Callback<()>>,
    children: Children,
) -> impl IntoView {
    let dock = NodeRef::<html::Div>::new();
    let kept = StoredValue::new_local(None::<(ResizeObserver, Closure<dyn FnMut()>)>);
    Effect::new(move |_| {
        let Some(dock) = dock.get() else { return };
        let measured = dock.clone();
        let changes = Closure::new(move || {
            // Never a pixel less than what it covers.
            let high = measured.get_bounding_client_rect().height().ceil();
            covers(Some(high));
            if let Some(on_height) = on_height {
                on_height.try_run(());
            }
        });
        if let Ok(observer) = ResizeObserver::new(changes.as_ref().unchecked_ref()) {
            observer.observe(&dock);
            kept.set_value(Some((observer, changes)));
        }
    });
    on_cleanup(move || {
        kept.with_value(|kept| {
            if let Some((observer, _)) = kept {
                observer.disconnect();
            }
        });
        covers(None);
    });
    view! { <div node_ref=dock class="po-dock">{children()}</div> }
}

/// What one began to write there, kept as one writes it.
fn written(of: draft::Of) -> RwSignal<String> {
    let text = RwSignal::new(draft::kept(&of));
    Effect::new(move |before: Option<()>| {
        let text = text.read();
        if before.is_some() {
            draft::keep(&of, &text);
        }
    });
    text
}

// ============================================================================
// One that has not begun
// ============================================================================

#[component]
pub fn New() -> impl IntoView {
    let here = Here::using();
    // Each workspace has its own.
    move || {
        let slug = here.slug.get();
        let text = written(draft::Of::Workspace(slug));
        // What was sent, until the server says that the conversation is there.
        let sent = RwSignal::new(None::<String>);
        let body = move || {
            match sent.get() {
            None => view! { <Welcome text=text /> }.into_any(),
            Some(said) => view! {
                <ol class="po-turns">
                    <li class="po-turn po-turn--person"><div class="po-bubble"><p dir="auto">{said}</p></div></li>
                </ol>
                <p class=format!("po-status po-talk-state {}", Tone::Progress.class()) role="status">
                    {icon(Tone::Progress.icon())}{tr!("front.chat.opens")}
                </p>
            }
            .into_any(),
        }
        };
        view! {
            <NewHead />
            <Scope />
            <div class="po-chat-talk">
                <div class="po-chat-said"><div class="po-chat-measure">{body}</div></div>
                <Dock><composer::First text=text sent=sent /></Dock>
            </div>
        }
    }
}

// ============================================================================
// One that has
// ============================================================================

#[component]
pub fn Conversation(id: Uuid) -> impl IntoView {
    let (chat, live, here) = (Chat::using(), live::using(), Here::using());
    let session = reading(move || {
        live.follow(EntityType::ChatSession);
        async move { api::get::<ConversationSeen>(&at(id)).await }
    });
    let it = Memo::new(move |_| session.ready());
    // What it links to is in its own workspace, whatever the page that is under it.
    let slug = Memo::new(move |_| {
        let own = it.read().as_ref().and_then(|it| it.workspace_slug.clone());
        own.unwrap_or_else(|| here.slug.get())
    });
    provide_context(Here { slug, ..here });
    let open: Open = RwSignal::new(None);
    let name = Callback::new(move |title: String| {
        session.amend(|it| it.session.title = Some(title));
    });
    // Once: what comes later is said by the line.
    let first = reading(move || the_last(AT_ONCE, read(id)));
    let gone = Memo::new(
        move |_| matches!(&*session.state.read(), Answer::Failed(why) if why.is_not_there()),
    );
    let parent = Memo::new(move |_| it.read().as_ref()?.spawned_by.as_ref()?.parent_session_id);
    let elders = elders(parent);
    let place = times::Place::new();
    let body = move || {
        if gone.get() {
            let begins = move |_| chat.begins();
            let action = move || {
                view! {
                    <button type="button" class="vw-bouton" on:click=begins>{tr!("chatA-messages.panel.newConversation")}</button>
                }
            };
            return view! { <Empty title=tr!("front.chat.notFound") action=action /> }.into_any();
        }
        match first.get() {
            Answer::Waiting => {
                view! { <div class="po-chat-said"><div class="po-chat-measure"><RowsToCome /></div></div> }.into_any()
            }
            Answer::Failed(why) => {
                let again = Callback::new(move |()| first.again());
                view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
            }
            Answer::Ready(kept) => {
                view! { <Said id=id it=it kept=kept session=session open=open /> }.into_any()
            }
        }
    };
    view! {
        <Head id=id it=it gone=gone open=open on_name=name on_links=Callback::new(move |()| session.again()) />
        <Origin it=it open=open elders=elders />
        <anchors::Anchors id=id />
        <div class="po-chat-talk">{body}</div>
        <Show when=move || chat.aside.get() == Some(Aside::Tree)>
            <Beside title=tr!("chatA-messages.panel.assistantTree")><tree::Tree id=id elders=elders /></Beside>
        </Show>
        <Show when=move || chat.aside.get() == Some(Aside::Times)>
            <Beside title=tr!("session.timeline.title") grows=true>
                {move || open.get().map(|(heard, _, children)| view! { <times::Times heard=heard children=children place=place /> })}
            </Beside>
        </Show>
    }
}

/// What is beside the conversation, or over it where there is no room for both.
#[component]
fn Beside(
    title: String,
    /// It can take the place of the conversation.
    #[prop(optional)]
    grows: bool,
    children: Children,
) -> impl IntoView {
    let chat = Chat::using();
    let fills = RwSignal::new(false);
    let grown = move || {
        let (is_whole, fills) = (chat.view.get() == View::Whole, fills.get());
        is_whole && fills
    };
    let grow_says = move || match grown() {
        true => tr!("session.timeline.back"),
        false => tr!("session.timeline.openPage"),
    };
    let grow = move |_| {
        let is_grown = grown();
        fills.set(!is_grown);
        if !is_grown {
            chat.view.set(View::Whole);
        }
    };
    let closes = move || chat.aside.set(None);
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.key() == "Escape" && !event.default_prevented() {
            event.prevent_default();
            event.stop_propagation();
            closes();
        }
    };
    // The keyboard goes there, unless one is among the conversations, or writes.
    let aside = NodeRef::<leptos::html::Aside>::new();
    Effect::new(move |_| {
        let Some(aside) = aside.get() else { return };
        let held = document().active_element();
        let stays = held.and_then(|it| it.closest(".po-chat-list, textarea").ok().flatten());
        if stays.is_none() {
            let _ = aside.focus();
        }
    });
    view! {
        <aside node_ref=aside tabindex="-1" class="po-chat-aside" class=("po-chat-aside--fills", grown) aria-label=title.clone() on:keydown=keys>
            <header class="po-chat-head"><h2>{title.clone()}</h2>
                {grows.then(|| view! {
                    <button type="button" class="po-icon-button po-chat-wide" aria-label=grow_says title=grow_says on:click=grow>
                        {move || icon(if grown() { lu::LuMinimize2 } else { lu::LuMaximize2 })}</button>
                })}
                <button type="button" class="po-icon-button" aria-label=tr!("ui.close") title=tr!("ui.close") on:click=move |_| closes()>{icon(lu::LuX)}</button></header>
            <div class="po-chat-aside-body">{children()}</div>
        </aside>
    }
}

/// Those that it comes from, the first one first: each knows only the one that opened it.
fn elders(parent: Memo<Option<Uuid>>) -> Reading<Vec<(Uuid, String)>> {
    /// An agent of an agent of an agent: there are no more of them than that.
    const MOST: usize = 8;
    reading(move || {
        let mut next = parent.get();
        async move {
            let mut all: Vec<(Uuid, String)> = Vec::new();
            while let Some(id) =
                next.filter(|id| all.len() < MOST && all.iter().all(|it| it.0 != *id))
            {
                // One that is gone ends the line: those that are known are still a way back.
                let Ok(it) = api::get::<ConversationSeen>(&at(id)).await else {
                    break;
                };
                all.push((id, title(&it)));
                next = it.spawned_by.and_then(|it| it.parent_session_id);
            }
            all.reverse();
            Ok(all)
        }
    })
}

/// Where it comes from, whether one can write in it, and whether one hears it.
#[component]
fn Origin(
    it: Memo<Option<ConversationSeen>>,
    open: Open,
    elders: Reading<Vec<(Uuid, String)>>,
) -> impl IntoView {
    let chat = Chat::using();
    let parent = Memo::new(move |_| it.read().as_ref()?.spawned_by.as_ref()?.parent_session_id);
    let mirror = Memo::new(move |_| it.read().as_ref().is_some_and(|it| it.mirror_of.is_some()));
    let cut = Memo::new(move |_| {
        open.get()
            .is_some_and(|(_, talk, _)| talk.state.get() == Line::Cut)
    });
    view! {
        <Show when=move || parent.get().is_some()>
            <nav class="po-band po-elders" aria-label=tr!("chatA-messages.panel.backToParent")>
                {move || it.read().as_ref().and_then(row::origin)}
                <For each=move || elders.ready().unwrap_or_default() key=|it| it.0 let((id, title))>
                    <button type="button" class="po-link" title=title.clone() on:click=move |_| chat.opens(id)><bdi>{title.clone()}</bdi></button>
                    {icon(lu::LuChevronRight)}
                </For>
                // Until they are read, the one that opened it is known, and not what it is called.
                <Show when=move || elders.ready().is_none_or(|it| it.is_empty())>
                    <button type="button" class="po-link" on:click=move |_| { if let Some(id) = parent.get_untracked() { chat.opens(id) } }>
                        {tr!("chatA-messages.panel.backToParent")}</button>
                </Show>
                <b><bdi>{move || it.read().as_ref().map(title)}</bdi></b>
            </nav>
        </Show>
        <Show when=move || mirror.get()>
            <p class="po-band po-band--mirror" role="note">{icon(lu::LuEye)}{tr!("chatA-messages.panel.mirrorBanner")}</p>
        </Show>
        <Show when=move || cut.get()>
            <p class="po-band po-band--cut" role="status">{icon(lu::LuWifiOff)}{tr!("front.chat.cut")}</p>
        </Show>
    }
}

#[component]
fn Said(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    kept: Kept,
    session: Reading<ConversationSeen>,
    open: Open,
) -> impl IntoView {
    let chat = Chat::using();
    let heard = Heard::new(id, kept, written(draft::Of::Session(id)));
    let talk = line::open(id, heard);
    provide_context(tool::whole::Of(id));
    provide_context(beside::Followed {
        runs: heard.runs,
        shows: heard.shows,
    });
    leptos::task::spawn_local(heard.asks_what_runs());
    let stops = stops::Stops::new(id, heard, session);
    let children = around::opened(id, heard, session);
    around::Where::provide(children);
    open.set(Some((heard, talk, children)));
    on_cleanup(move || {
        open.try_set(None);
    });
    watches(heard);
    heard.to_the_end();
    let notices = use_notices();
    // Somebody looked for a message of it: it is shown, and not its end.
    Effect::new(move |_| {
        let Some((_, to)) = chat.sought.get().filter(|it| it.0 == id) else {
            return;
        };
        chat.sought.set(None);
        leptos::task::spawn_local(async move {
            if let Err(why) = heard.goes_to(to).await {
                notices.failed(why.said());
            }
        });
    });
    // What it is about, and its title, change with what is said in it.
    Effect::new(move |before: Option<bool>| {
        let works = heard.works.get();
        if before == Some(true) && !works {
            session.again();
        }
        works
    });
    // It goes on with another engine: what it runs on is read again.
    Effect::new(move |before: Option<Option<String>>| {
        let engine = heard.standing.with(|it| it.engine.clone());
        if before.is_some_and(|before| before != engine) {
            session.again();
        }
        engine
    });
    let reads = RwSignal::new(false);
    let more = move |later: bool| {
        if reads.get_untracked() {
            return;
        }
        reads.set(true);
        leptos::task::spawn_local(async move {
            let read = match later {
                true => heard.later().await,
                false => heard.more().await,
            };
            if let Err(why) = read {
                notices.failed(why.said());
            }
            reads.try_set(false);
        });
    };
    // A conversation that somebody else writes: one can only read it.
    let mirror = Memo::new(move |_| it.read().as_ref().is_some_and(|it| it.mirror_of.is_some()));
    // What one writes in it goes to it, and not to the one that opened it.
    let parent = Memo::new(move |_| {
        let it = it.read();
        let by = it.as_ref()?.spawned_by.as_ref()?;
        by.parent_session_id.filter(|_| by.kind == "conversation")
    });
    // Somebody talks in it, and not an agent: what is asked of a person is asked there.
    let is_held = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .is_some_and(|it| it.spawned_by.is_none() && it.mirror_of.is_none())
    });
    let waits = Memo::new(move |_| heard.asked.get());
    let empty = move || heard.turns.read().is_empty() && !heard.works.get();
    let higher = Callback::new(move |()| {
        if heard.follows.get_untracked() {
            heard.to_the_end();
        }
    });
    view! {
        <div class="po-chat-said" tabindex="0" role="region" aria-label=tr!("chatA-messages.panel.chatTitle")>
            <div class="po-chat-measure">
                <Show when=move || heard.earlier.get()>
                    <button class="vw-bouton po-more" type="button" disabled=reads on:click=move |_| more(false)>{tr!("front.chat.earlier")}</button>
                </Show>
                <Show when=empty><Empty title=tr!("front.chat.empty") /></Show>
                <ol class="po-turns" aria-live="polite" aria-busy=move || heard.works.get().to_string()>
                    <For each=move || heard.turns.get() key=|it| it.0 let(turn)>
                        <Speaks key=turn.0 turn=turn.1 heard=heard mirror=mirror />
                    </For>
                </ol>
                <Show when=move || heard.away.get()>
                    <button class="vw-bouton po-more" type="button" disabled=reads on:click=move |_| more(true)>{tr!("front.chat.later")}</button>
                </Show>
                <Show when=move || heard.compacts.get() && !heard.away.get()><compacts::Compacts /></Show>
                <Show when=move || heard.works.get() && !heard.away.get()>
                    <p class="po-works" role="status"><i></i><i></i><i></i><span>{tr!("front.chat.works")}</span>
                        <Show when=move || stops.can.get()>
                            <button type="button" class="po-link" on:click=move |_| stops.chooses.set(true)>{tr!("front.chat.stopTools")}</button>
                        </Show>
                    </p>
                </Show>
                <div node_ref=heard.end class="po-talk-end"></div>
            </div>
        </div>
        <Dock on_height=higher>
            <Show when=move || heard.away.get()>
                <p class="po-dock-says" role="status">{icon(lu::LuHistory)}<span>{tr!("front.chat.passage")}</span>
                    <button type="button" class="po-link" on:click=move |_| heard.goes_to_the_end()>{tr!("front.chat.toTheEnd")}</button>
                </p>
            </Show>
            <Show when=move || !heard.follows.get() && !heard.away.get()>
                <button type="button" class="po-talk-down" aria-label=tr!("chatA-page.scrollBottom")
                    title=tr!("chatA-page.scrollBottom") on:click=move |_| heard.goes_to_the_end()>{icon(lu::LuArrowDown)}</button>
            </Show>
            <Show when=move || !mirror.get() fallback=|| view! { <p class="po-dock-says">{icon(lu::LuEye)}{tr!("front.chat.readOnly")}</p> }>
                {move || parent.get().map(|parent| view! {
                    <p class="po-dock-says" role="note">
                        {icon(lu::LuLink2)}<span>{tr!("chatA-messages.panel.subagentNotice")}</span>
                        <button type="button" class="po-link" on:click=move |_| chat.opens(parent)>{tr!("chatA-messages.panel.openParent")}</button>
                    </p>
                })}
                <demands::Secrets id=id heard=heard />
                <demands::Places is_held=is_held />
                <held::Outages heard=heard />
                <held::Held heard=heard />
                <around::Around id=id heard=heard seen=session children=children stops=stops />
                <composer::Queue heard=heard talk=talk />
                {move || waits.get().map(|it| view! { <Waits it=it heard=heard talk=talk /> })}
                // What one was writing, and its files, wait there.
                <div class="po-reply" hidden=move || waits.read().is_some()><composer::Reply id=id heard=heard talk=talk seen=session /></div>
            </Show>
        </Dock>
    }
}

/// `820`, `12.4k`, `1.2M`.
pub fn few(n: u64) -> String {
    let short = |n: f64, unit: &str| {
        let said = if n < 100.0 {
            format!("{n:.1}")
        } else {
            format!("{n:.0}")
        };
        format!("{}{unit}", said.trim_end_matches(".0"))
    };
    match n {
        ..1_000 => n.to_string(),
        1_000..1_000_000 => short(n as f64 / 1e3, "k"),
        _ => short(n as f64 / 1e6, "M"),
    }
}

/// What one said, and then the other. Who speaks is seen by its place, and written for whoever does not see it.
#[component]
fn Speaks(key: i64, turn: ArcRwSignal<Turn>, heard: Heard, mirror: Memo<bool>) -> impl IntoView {
    let notices = use_notices();
    let turn = RwSignal::from(turn);
    let voice = turn.with_untracked(|turn| turn.voice);
    let (class, named) = match voice {
        Voice::Person => ("po-turn po-turn--person", tr!("front.chat.user")),
        Voice::Assistant => ("po-turn", tr!("front.chat.assistant")),
    };
    let speaker = Memo::new(move |_| turn.with(Turn::speaker));
    let blocks = Memo::new(move |_| turn.with(called::blocks));
    let end = Memo::new(move |_| turn.with(|turn| turn.end.clone()));
    let at = Memo::new(move |_| turn.with(|turn| turn.at));
    let copy = move |_| {
        copied(
            notices,
            turn.with_untracked(export::said),
            tr!("chatA-messages.panel.copied"),
        )
    };
    // One that is still said has no foot: it is not over.
    let is_said = Memo::new(move |_| voice == Voice::Person || end.read().is_some());
    let cost = move || {
        let end = end.get()?;
        let mut says = vec![piece::lasts(end.ms as i64)];
        says.extend(
            end.tokens
                .map(|(read, wrote)| format!("↑ {} ↓ {}", few(read), few(wrote))),
        );
        says.extend(
            end.usd
                .filter(|usd| *usd > 0.0)
                .map(|usd| format!("${usd:.2}")),
        );
        says.extend(end.model);
        Some(
            says.into_iter()
                .map(|it| view! { <span><bdi>{it}</bdi></span> })
                .collect_view(),
        )
    };
    let foot = move || {
        is_said.get().then(|| view! {
        <p class="po-turn-foot">
            <button type="button" class="po-icon-button" aria-label=tr!("siteChat.providerState.copy") title=tr!("siteChat.providerState.copy")
                on:click=copy>{icon(lu::LuCopy)}</button>
            {move || at.get().map(|at| view! { <RelativeTime ms=at /> })}
            {cost}
        </p>
    })
    };
    let one = move |rank: usize| {
        view! { <piece::Shown turn=turn rank=rank heard=heard mirror=mirror /> }
    };
    let block = move |(it, _): (Block, usize)| match it {
        Block::One(rank) => one(rank).into_any(),
        Block::Many(first) | Block::Beside(first) => {
            let many = Memo::new(move |_| {
                let blocks = blocks.read();
                let known = blocks.iter().find(|known| known.0 == it);
                known.map_or(0, |it| it.1)
            });
            if matches!(it, Block::Beside(_)) {
                return view! { <beside::Several turn=turn first=first many=many /> }.into_any();
            }
            view! {
                <called::Group turn=turn first=first many=many>
                    <For each=move || first..first + many.get() key=|rank| *rank let(rank)>{one(rank)}</For>
                </called::Group>
            }
            .into_any()
        }
    };
    let pieces = view! { <For each=move || blocks.get() key=|it| it.0 let(it)>{block(it)}</For> };
    let pieces = match voice {
        Voice::Person => view! { <div class="po-bubble">{pieces}</div> }.into_any(),
        Voice::Assistant => pieces.into_any(),
    };
    view! {
        <li class=class class=("po-turn--found", move || heard.found.get() == Some(key)) id=format!("turn-{key}") data-chat-voice=move || speaker.get().map(|voice| match voice {
            Voice::Person => "person",
            Voice::Assistant => "assistant",
        })>
            <span class="po-unseen">{move || speaker.get().map(|_| named.clone())}</span>
            {pieces}
            {foot}
        </li>
    }
}
