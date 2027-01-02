//! What a turn is made of, drawn: a text, a call and what it gave, a request that somebody answers.

use std::sync::Arc;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{Point, Reply};
use po_contract::engines::Fault;

use super::asks::Asks;
use super::called::Called;
use super::cited;
use super::engine::{self, efforts};
use super::heard::Heard;
use super::look::Attached;
use super::permit::Permits;
use super::trouble::{Trouble, Ways};
use super::{Chat, at};
use crate::api;
use crate::shell::Here;
use crate::talk::fault;
use crate::talk::message::Message;
use crate::talk::transcript::{Call, Piece, Turn, Voice, Word};
use crate::tr;
use crate::ui::{Tone, Written, icon, things, use_notices};

/// How long something took: `850 ms`, `12 s`, `3 min 4 s`, `2 h 5 min`, `3 d 4 h`.
pub fn lasts(ms: i64) -> String {
    match ms {
        ..1_000 => format!("{} ms", ms.max(0)),
        1_000..60_000 => tr!("ui.time.seconds", n = ms / 1_000),
        60_000..3_600_000 => tr!(
            "ui.time.minutesSeconds",
            m = ms / 60_000,
            s = ms / 1_000 % 60
        ),
        3_600_000..86_400_000 => tr!(
            "ui.time.hoursMinutes",
            h = ms / 3_600_000,
            m = ms / 60_000 % 60
        ),
        _ => tr!(
            "ui.time.daysHours",
            d = ms / 86_400_000,
            h = ms / 3_600_000 % 24
        ),
    }
}

/// The same piece: a text is not read to know it.
#[derive(Clone)]
pub struct Same(pub Arc<Piece>);

impl PartialEq for Same {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Text,
    Thought,
    Call,
    Permission,
    Question,
    Word,
    Gone,
}

/// A piece of a turn. What one unfolded in it, or is typing, stays when it changes.
#[component]
pub fn Shown(turn: RwSignal<Turn>, rank: usize, heard: Heard, mirror: Memo<bool>) -> impl IntoView {
    let piece = Memo::new(move |_| turn.with(|turn| turn.pieces.get(rank).cloned().map(Same)));
    let kind = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
        Some(Piece::Text { .. }) => Kind::Text,
        Some(Piece::Thought(_)) => Kind::Thought,
        Some(Piece::Call(_)) => Kind::Call,
        Some(Piece::Permission(_)) => Kind::Permission,
        Some(Piece::Question(_)) => Kind::Question,
        Some(Piece::Word(_)) => Kind::Word,
        // It is drawn with those that are next to it.
        Some(Piece::Beside(_)) | None => Kind::Gone,
    });
    let text = move || match piece.read().as_ref().map(|it| &*it.0) {
        Some(Piece::Text { said, .. } | Piece::Thought(said)) => said.clone(),
        _ => String::new(),
    };
    let voice = turn.with_untracked(|turn| turn.voice);
    let names = cited::names_in(turn);
    move || match kind.get() {
        Kind::Text if voice == Voice::Person => {
            view! { <Typed said=Signal::derive(text) turn=turn /> }.into_any()
        }
        Kind::Text => view! { <Written text=Signal::derive(text) then=Some(names) /> }.into_any(),
        Kind::Thought => view! {
            <details class="po-thought">
                <summary>{icon(lu::LuBrain)}{tr!("front.chat.thought")}</summary>
                <Written text=Signal::derive(text) />
            </details>
        }
        .into_any(),
        Kind::Call => {
            let call = Memo::new(move |before: Option<&Option<Call>>| {
                let now = match piece.read().as_ref().map(|it| &*it.0) {
                    Some(Piece::Call(call)) => Some(call.clone()),
                    _ => None,
                };
                now.or_else(|| before.cloned().flatten())
            });
            view! { <Called call=call /> }.into_any()
        }
        Kind::Permission => {
            let it = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
                Some(Piece::Permission(it)) => Some(it.clone()),
                _ => None,
            });
            view! { <Permits it=it heard=heard mirror=mirror /> }.into_any()
        }
        Kind::Question => {
            let it = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
                Some(Piece::Question(it)) => Some(it.clone()),
                _ => None,
            });
            view! { <Asks it=it heard=heard /> }.into_any()
        }
        Kind::Word => {
            let word = move || match piece.get().map(|it| it.0) {
                Some(it) => match &*it {
                    Piece::Word(Word::MaxTurns) => {
                        Some(view! { {said(&Word::MaxTurns)}<GoesOn heard=heard /> }.into_any())
                    }
                    Piece::Word(Word::Fault(it)) => {
                        let it = (**it).clone();
                        Some(
                            view! { <Failed fault=it turn=turn heard=heard mirror=mirror /> }
                                .into_any(),
                        )
                    }
                    // It ended with that: the card says it, and what to do.
                    Piece::Word(Word::Notice(says)) if ended_with(&turn.read(), says) => None,
                    Piece::Word(word) => Some(said(word)),
                    _ => None,
                },
                None => None,
            };
            view! { {word} }.into_any()
        }
        Kind::Gone => ().into_any(),
    }
}

/// What a person said, and what they said it with.
#[component]
fn Typed(#[prop(into)] said: Signal<String>, turn: RwSignal<Turn>) -> impl IntoView {
    let here = Here::using();
    let names = cited::names_in(turn);
    let message = Memo::new(move |_| Message::of(&said.read()));
    let with = move || {
        let Message {
            mut points, text, ..
        } = message.get();
        // One that the text names is seen there, where it is named, once the server said what it is.
        let known = turn.with(|turn| turn.known.clone());
        let named = |it: &Point| {
            let known = known
                .iter()
                .find(|known| known.kind == it.kind && known.id == it.id);
            known.cloned()
        };
        points
            .retain(|it| named(it).is_none() || !text.contains(&format!("{}:{}", it.kind, it.id)));
        if points.is_empty() {
            return None;
        }
        let point = move |it: Point| {
            let drawing = things::drawing_of(&it.kind);
            let (known, kind) = (named(&it), things::kind_of(&it.kind));
            if known.as_ref().is_some_and(|it| !it.is_read()) {
                let says = format!("{kind} — {}", cited::unread());
                return view! { <span class="po-fact po-fact--unread">{icon(drawing)}<bdi>{says}</bdi></span> }.into_any();
            }
            let says = known.map_or_else(|| things::short(&it.kind, &it.id), |it| cited::name(&it));
            let to = here.leads_to(&it.kind, &it.id);
            view! { <a class="po-fact po-fact--leads" href=move || to.get() title=kind>{icon(drawing)}<bdi>{says}</bdi></a> }.into_any()
        };
        let points = points.into_iter().map(point).collect_view();
        Some(view! { <p class="po-typed-with">{points}</p> })
    };
    // They stay when what is known of the message changes: a picture is read once.
    let files = Memo::new(move |_| message.read().files.clone());
    view! {
        <Written text=Signal::derive(move || message.read().text.clone()) then=Some(names) />
        <Show when=move || !files.read().is_empty()>
            <p class="po-typed-with"><For each=move || files.get() key=|it| it.id.clone() let(it)><Attached file=it /></For></p>
        </Show>
        {with}
    }
}

/// The turn stopped because it was too long: one tells it to go on.
#[component]
fn GoesOn(heard: Heard) -> impl IntoView {
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let press = move |_| {
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            // The word that the server knows: it is not read as something that somebody said.
            let with = Reply {
                content: "Continue",
                ..Reply::default()
            };
            let path = format!("{}/messages", at(heard.id));
            if let Err(why) = api::change(Method::POST, &path, Some(&with)).await {
                wrong.try_set(Some(why.said()));
            }
            busy.try_set(false);
        });
    };
    view! {
        <Show when=move || !heard.works.get()>
            <button type="button" class="vw-bouton po-goes-on" disabled=busy on:click=press>{icon(lu::LuPlay)}{tr!("siteSkills.personaBuilder.continue")}</button>
        </Show>
        {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
    }
}

fn ended_with(turn: &Turn, says: &str) -> bool {
    turn.pieces.iter().any(|it| match &**it {
        Piece::Word(Word::Fault(it)) => fault::title(&it.code).as_deref() == Some(says),
        _ => false,
    })
}

/// What the engine of this turn ran into. On the last one, what was said can be sent again.
#[component]
fn Failed(fault: Fault, turn: RwSignal<Turn>, heard: Heard, mirror: Memo<bool>) -> impl IntoView {
    let (chat, notices) = (Chat::using(), use_notices());
    let key = turn.with_untracked(|it| it.key);
    let is_last = Memo::new(move |_| {
        // What is said after it without anybody asking is no other turn.
        let is_last = heard.turns.with(|all| {
            let mut later = all.iter().rev().take_while(|it| it.0 != key);
            later.all(|it| it.1.read_untracked().voice == Voice::Assistant)
        });
        is_last && !heard.works.get() && !heard.away.get() && !mirror.get()
    });
    let busy = RwSignal::new(false);
    let again = Callback::new(move |()| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            if let Err(why) = heard.says_again().await {
                notices.failed(why.said());
            }
            busy.try_set(false);
        });
    });
    let begins = Callback::new(move |()| chat.begins());
    move || {
        let ways = match is_last.get() {
            true => Ways {
                again: Some(again),
                begins: Some(begins),
                ..Ways::default()
            },
            false => Ways::default(),
        };
        view! { <Trouble fault=fault.clone() ways=ways /> }
    }
}

/// What it can call from here on.
fn begins(model: &Option<String>, tools: usize, servers: &[(String, bool)]) -> AnyView {
    let one = |(name, answers): &(String, bool)| {
        let class = if *answers {
            "po-dot po-dot--well"
        } else {
            "po-dot po-dot--wrong"
        };
        view! { <li><i class=class></i><bdi>{name.clone()}</bdi></li> }
    };
    let servers = (!servers.is_empty()).then(|| {
        view! {
            <p>{tr!("session.init.mcpServers", count = servers.len())}</p>
            <ul>{servers.iter().map(one).collect_view()}</ul>
        }
    });
    view! {
        <details class="po-begins">
            <summary>{icon(lu::LuChevronRight)}{tr!("session.init.title")}{model.clone().map(|it| view! { <span>{it}</span> })}</summary>
            <div><p>{tr!("session.init.tools", count = tools)}</p>{servers}</div>
        </details>
    }
    .into_any()
}

/// It went on with another engine: what was told again, and where it went when that is somewhere else.
fn moved(
    from: &str,
    to: &str,
    told: Option<(u64, u64)>,
    by_itself: bool,
    there: Option<&str>,
) -> AnyView {
    let (from, to) = (engine::name_of(from), engine::name_of(to));
    let says = match told {
        Some((relayed, omitted)) => tr!(
            "app.chat.relayed",
            from = from,
            to = to,
            relayed = relayed,
            omitted = omitted
        ),
        None => format!("{from} → {to}"),
    };
    let chat = Chat::using();
    let there = there.and_then(|it| uuid::Uuid::parse_str(it).ok());
    let there = there.filter(|it| chat.id.get_untracked() != Some(*it));
    let goes = there.map(|id| {
        view! {
            <span>{tr!("app.chat.relayedOut", to = to)}" "
                <button type="button" class="po-link" on:click=move |_| chat.opens(id)>{tr!("app.chat.openContinuation")}</button></span>
        }
    });
    view! {
        <div class="po-word">{icon(lu::LuArrowRightLeft)}<p>{says}
            {by_itself.then(|| view! { <span>{tr!("app.chat.relayedAuto")}</span> })}{goes}</p></div>
    }
    .into_any()
}

fn said(word: &Word) -> AnyView {
    let line = |tone: Tone, says: String, more: String| {
        view! {
            <div class=format!("po-word {}", tone.class()) role=(tone == Tone::Danger).then_some("alert")>
                {icon(tone.icon())}<p>{says}{(!more.is_empty()).then(|| view! { <span>{more}</span> })}</p>
            </div>
        }
        .into_any()
    };
    match word {
        Word::Wrong(why) if why.trim().is_empty() => {
            line(Tone::Danger, tr!("ui.errorState.title"), String::new())
        }
        Word::Wrong(why) => line(Tone::Danger, why.clone(), String::new()),
        // It has a card of its own.
        Word::Fault(it) => line(Tone::Danger, it.message.clone(), String::new()),
        Word::Notice(says) => line(Tone::Warning, says.clone(), String::new()),
        Word::Moved {
            from,
            to,
            told,
            by_itself,
            there,
        } => moved(from, to, *told, *by_itself, there.as_deref()),
        Word::Outage {
            engine,
            is_back,
            cause,
            lasted,
        } => {
            let name = engine::name_of(engine);
            let (tone, says) = match is_back {
                true => (
                    Tone::Success,
                    tr!("app.chat.providerOutage.up", provider = name),
                ),
                false => (
                    Tone::Danger,
                    tr!("app.chat.providerOutage.down", provider = name),
                ),
            };
            let lasted = lasted.map(|ms| lasts(ms as i64));
            let more: Vec<String> = lasted.into_iter().chain(cause.clone()).collect();
            line(tone, says, more.join(" · "))
        }
        Word::Closed(why) => {
            let says = match why.as_str() {
                "idle" => tr!("app.chat.sessionClosed.idle"),
                "error" => tr!("app.chat.sessionClosed.error"),
                _ => tr!("app.chat.sessionClosed.closed"),
            };
            line(Tone::Neutral, says, String::new())
        }
        Word::Gone(why) => line(Tone::Warning, tr!("front.chat.gone"), why.clone()),
        Word::MaxTurns => line(Tone::Warning, tr!("app.chat.maxTurns"), String::new()),
        Word::Model(model) => line(
            Tone::Neutral,
            tr!("siteKnowledge.timeline.modelChanged", model = model),
            String::new(),
        ),
        Word::Effort {
            effort,
            requested,
            source,
            reason,
        } => {
            let (level, why) = efforts::said(effort, requested, source, reason);
            let says = format!("{} → {level}", tr!("routing.effort.title"));
            line(Tone::Neutral, says, why)
        }
        Word::Begins {
            model,
            tools,
            servers,
        } => begins(model, *tools, servers),
        Word::Compacted { before, by } => {
            let by = by.as_deref().map(|by| match by {
                "auto" => tr!("chatA-messages.compact.trigger.auto"),
                "manual" => tr!("chatA-messages.compact.trigger.manual"),
                other => other.to_string(),
            });
            let before =
                before.map(|n| tr!("chatA-messages.compact.tokens", count = (n + 500) / 1_000));
            view! {
                <p class="po-compacted"><i></i>{tr!("chatA-messages.compact.label")}
                    {by.map(|it| view! { <b>{it}</b> })}{before.map(|it| view! { <span>{it}</span> })}</p>
            }
            .into_any()
        }
        Word::Recovered { tokens, ms, well } => match well {
            true => line(
                Tone::Neutral,
                tr!("app.chat.compactionRecovered", tokens = tokens, ms = ms),
                String::new(),
            ),
            false => line(
                Tone::Warning,
                tr!("app.chat.compactionRecoveryFailed", ms = ms),
                String::new(),
            ),
        },
        Word::Again { attempt, of, why } => line(
            Tone::Warning,
            tr!("front.chat.again", n = attempt, of = of),
            why.clone(),
        ),
    }
}
