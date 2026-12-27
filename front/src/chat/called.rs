//! The calls of a turn: each in one line, those that follow each other together, and all of one once it is unfolded.

use std::sync::Arc;

use gloo_timers::callback::Interval;
use icondata_lu as lu;
use leptos::prelude::*;

use super::piece::{Same, lasts};
use super::tool::whole::{Rest, Whole};
use super::tool::{self, Tool, tool_of};
use crate::talk::transcript::{Call, Piece, Turn, Went};
use crate::ui::{Written, icon};
use crate::{tr, trn};

fn how(went: Went) -> (&'static str, String) {
    match went {
        Went::Runs => ("po-rail po-rail--runs", tr!("siteChat.toolCall.running")),
        Went::Well => ("po-rail po-rail--well", tr!("front.chat.went")),
        Went::Wrong => ("po-rail po-rail--wrong", tr!("ui.status.failed")),
        Went::Asked => ("po-rail po-rail--asked", tr!("front.chat.permission")),
        Went::Cut => ("po-rail", tr!("siteChat.toolCall.cancelled")),
    }
}

fn now_ms() -> i64 {
    js_sys::Date::now() as i64
}

/// The time, each second, for as long as `runs`: what is under way says for how long.
fn while_it_runs(runs: Memo<bool>) -> RwSignal<i64> {
    let now = RwSignal::new(now_ms());
    let goes = StoredValue::new_local(None::<Interval>);
    Effect::new(move |_| {
        let each = runs.get().then(|| {
            now.set(now_ms());
            Interval::new(1_000, move || {
                now.try_set(now_ms());
            })
        });
        goes.set_value(each);
    });
    now
}

/// How long it took, or has taken so far.
fn took(call: &Call, now: i64) -> Option<String> {
    let began = call.began?;
    match call.went {
        Went::Runs => (now - began >= 1_000).then(|| lasts((now - began) / 1_000 * 1_000)),
        _ => call
            .ended
            .map(|it| it - began)
            .filter(|it| *it >= 100)
            .map(lasts),
    }
}

/// A call: what it is in one line, and all of it once it is unfolded.
#[component]
pub fn Called(call: Memo<Option<Call>>) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let whole = Whole::provide(call);
    // What it says beside, and what is called inside, come many at a time: the line and the drawing do not change with them.
    let one = Memo::new(move |_| {
        let mut call = call.get()?;
        call.lines.clear();
        call.inside.clear();
        Some(whole.of(call))
    });
    let runs = Memo::new(move |_| one.read().as_ref().is_some_and(|it| it.went == Went::Runs));
    let now = while_it_runs(runs);
    let head = move || {
        let call = one.get()?;
        let tool = tool_of(&call);
        let (rail, says) = how(call.went);
        Some(view! {
            <i class=rail role="img" aria-label=says.clone() title=says></i>{icon(lu::LuChevronRight)}
            <span class=tool.class()>{icon(tool.icon())}</span>
            <b>{tool.name(&call)}</b><span class="po-call-gist" dir="auto">{tool.gist(&call)}</span>
            {tool.mark(&call)}
        })
    };
    let many = Memo::new(move |_| call.read().as_ref().map_or(0, |it| it.inside.len()));
    let inside = move || {
        let says = || {
            trn!(
                "chatA-activity.agent.toolOne",
                "chatA-activity.agent.toolMany",
                many.get()
            )
        };
        (many.get() > 0).then(|| view! { <span class="po-call-took">{says()}</span> })
    };
    let time = move || one.read().as_ref().and_then(|it| took(it, now.get()));
    let id = call.with_untracked(|it| it.as_ref().map(|it| it.id.clone()));
    view! {
        <details class="po-call" data-call=id on:toggle=move |event| unfolded.set(event_target::<web_sys::Element>(&event).has_attribute("open"))>
            <summary>{head}{inside}<span class="po-call-took">{time}</span></summary>
            // What is not looked at is not drawn: a turn can hold hundreds of them.
            <Show when=move || unfolded.get()>
                <div class="po-call-whole">
                    {move || one.get().map(|it| tool_of(&it).whole(&it))}
                    <Rest whole=whole />
                    <Beside call=call />
                    {move || one.get().and_then(|it| tool_of(&it).end(&it))}
                </div>
            </Show>
        </details>
    }
}

/// What a sub-agent does, and what a command says after it was left to itself.
#[component]
fn Beside(call: Memo<Option<Call>>) -> impl IntoView {
    let lines = Memo::new(move |_| {
        let call = call.read();
        let lines = call.as_ref().map(|call| call.lines.join("\n"));
        lines.unwrap_or_default()
    });
    let inside = Memo::new(move |_| {
        let call = call.read();
        let all = call.as_ref().map(|call| call.inside.as_slice());
        let all = all.unwrap_or_default().iter().cloned();
        all.map(Same).collect::<Vec<_>>()
    });
    let beside = move || {
        let lines = lines.get();
        (!lines.is_empty()).then(|| {
            view! { <p class="po-code-name">{tr!("chatA-activity.card.latestOutput")}</p><tool::Text said=lines /> }
        })
    };
    let one = move |rank: usize| {
        let piece = Memo::new(move |_| inside.read().get(rank).cloned());
        let is_call =
            piece.with_untracked(|it| matches!(it.as_ref().map(|it| &*it.0), Some(Piece::Call(_))));
        if is_call {
            let call = Memo::new(move |_| match piece.read().as_ref().map(|it| &*it.0) {
                Some(Piece::Call(call)) => Some(call.clone()),
                _ => None,
            });
            return view! { <Called call=call /> }.into_any();
        }
        let text = Signal::derive(move || match piece.read().as_ref().map(|it| &*it.0) {
            Some(Piece::Text { said, .. }) => said.clone(),
            _ => String::new(),
        });
        view! { <Written text=text /> }.into_any()
    };
    let many = Memo::new(move |_| inside.read().len());
    view! {
        <Show when=move || { many.get() > 0 }>
            <div class="po-call-inside"><For each=move || 0..many.get() key=|rank| *rank let(rank)>{one(rank)}</For></div>
        </Show>
        {beside}
    }
}

/// Several calls in a row: how many, of what, and how they went. One looks at them when one wants to.
#[component]
pub fn Group(
    turn: RwSignal<Turn>,
    first: usize,
    many: Memo<usize>,
    children: ChildrenFn,
) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let all = move || {
        turn.with(|turn| {
            let pieces = turn.pieces.iter().skip(first).take(many.get());
            let calls = pieces.filter_map(|it| match &**it {
                Piece::Call(call) => Some(call.clone()),
                _ => None,
            });
            calls.collect::<Vec<_>>()
        })
    };
    let runs = Memo::new(move |_| all().iter().any(|it| it.went == Went::Runs));
    let now = while_it_runs(runs);
    let head = move || {
        let all = all();
        // As much of the mark as there are of each: it says how they went before one reads.
        let part = |went: Went| {
            let n = all.iter().filter(|it| it.went == went).count();
            (n > 0).then(|| {
                let (class, says) = how(went);
                (
                    view! { <i class=class style=format!("flex-grow: {n}")></i> },
                    format!("{n} · {says}"),
                )
            })
        };
        let parts = [Went::Wrong, Went::Cut, Went::Runs, Went::Well].map(part);
        let (parts, says): (Vec<_>, Vec<_>) = parts.into_iter().flatten().unzip();
        let mut names: Vec<String> = Vec::new();
        for name in all.iter().map(|it| tool_of(it).name(it)) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let more = names.len().saturating_sub(3);
        names.truncate(3);
        if more > 0 {
            names.push(format!("+{more}"));
        }
        // What is under way matters more than what was.
        let last = all.iter().rev().find(|it| it.went == Went::Runs);
        let last = last.map(|it| {
            let tool = tool_of(it);
            view! { <span class=tool.class()>{icon(tool.icon())}</span><span class="po-call-gist" dir="auto">{tool.gist(it)}</span> }
        });
        let names = last
            .is_none()
            .then(|| view! { <span class="po-call-gist">{names.join(", ")}</span> });
        let says = says.join("\n");
        view! {
            <span class="po-rails" role="img" aria-label=says.clone() title=says>{parts}</span>{icon(lu::LuChevronRight)}
            <b>{trn!("chatA-activity.agent.toolOne", "chatA-activity.agent.toolMany", all.len())}</b>{last}{names}
        }
    };
    let time = move || {
        let now = now.get();
        let one = |it: &Call| {
            let end = if it.went == Went::Runs {
                Some(now)
            } else {
                it.ended
            };
            Some((end? - it.began?).max(0))
        };
        let all: i64 = all().iter().filter_map(one).sum();
        (all >= 100).then(|| lasts(all))
    };
    view! {
        <details class="po-call po-call--many" on:toggle=move |event| {
            // Those that are inside say it too.
            if event.target() == event.current_target() {
                unfolded.set(event_target::<web_sys::Element>(&event).has_attribute("open"));
            }
        }>
            <summary>{head}<span class="po-call-took">{time}</span></summary>
            <Show when=move || unfolded.get()><div class="po-call-all">{children()}</div></Show>
        </details>
    }
}

/// How what is said is put on the page: by itself, or with those that go with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Block {
    One(usize),
    /// Several calls, from this one on.
    Many(usize),
}

/// The calls that follow each other are together. One that holds others is not among them: it is a conversation.
pub fn blocks(turn: &Turn) -> Vec<(Block, usize)> {
    let is_plain = |it: &Arc<Piece>| match &**it {
        Piece::Call(call) => call.inside.is_empty() && tool_of(call) != Tool::Agent,
        _ => false,
    };
    let mut all: Vec<(Block, usize)> = Vec::new();
    let mut last_is_plain = false;
    for (rank, piece) in turn.pieces.iter().enumerate() {
        let plain = is_plain(piece);
        match all.last_mut() {
            Some((block, many)) if plain && last_is_plain => {
                if let Block::One(first) = *block {
                    *block = Block::Many(first);
                }
                *many += 1;
            }
            _ => all.push((Block::One(rank), 1)),
        }
        last_is_plain = plain;
    }
    all
}
