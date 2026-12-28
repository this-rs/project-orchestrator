//! The calls of a turn: each in one line, those that follow each other together, and all of one once it is unfolded.

use std::sync::Arc;

use icondata_lu as lu;
use leptos::prelude::*;
use serde_json::Value;

use super::Chat;
use super::around::Where;
use super::beside::{Goes, Its, Pieces, Whole as All, comes, how as goes_how, now_ms, ticks};
use super::piece::{Same, lasts};
use super::tool::whole::{Rest, Whole};
use super::tool::{Tool, tool_of};
use crate::talk::transcript::{Call, Piece, Turn, Went};
use crate::ui::icon;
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

fn while_it_runs(runs: Memo<bool>) -> RwSignal<i64> {
    let now = RwSignal::new(now_ms());
    ticks(now, runs.into());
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

/// Whether the turn does not wait for it.
fn is_left(call: &Call) -> bool {
    let left = call.input.get("run_in_background").and_then(Value::as_bool);
    let always = ["monitor", "workflow"];
    left == Some(true) || always.iter().any(|it| call.tool.eq_ignore_ascii_case(it))
}

/// The colour of an agent, among six: the same one each time.
fn hue(id: &str) -> u32 {
    let add = |sum: u32, it: u8| sum.wrapping_mul(31).wrapping_add(u32::from(it));
    id.bytes().fold(0, add) % 6 + 1
}

/// Whether one of them is this call.
fn holds(all: &[Arc<Piece>], id: &str) -> bool {
    let is_it = |it: &Arc<Piece>| matches!(&**it, Piece::Call(call) if call.id == id || holds(&call.inside, id));
    all.iter().any(is_it)
}

/// A call: what it is in one line, and all of it once it is unfolded.
#[component]
pub fn Called(call: Memo<Option<Call>>) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let whole = Whole::provide(call);
    // What it says beside, and what is called inside, come many at a time: the line and the drawing do not change with them.
    let one = Memo::new(move |_| {
        let mut call = call.get()?;
        // It was left to itself: what it gave only says so.
        if call.beside.take().is_some() && is_left(&call) {
            call.result = None;
        }
        call.inside.clear();
        Some(whole.of(call))
    });
    let runs = Memo::new(move |_| one.read().as_ref().is_some_and(|it| it.went == Went::Runs));
    let now = while_it_runs(runs);
    // It goes on beside the turn: what the call gave only says that it began.
    let beside = Memo::new(move |_| call.read().as_ref()?.beside.clone().map(Its));
    let goes = Goes::new(beside, one);
    let head = move || {
        let call = one.get()?;
        let tool = tool_of(&call);
        let (rail, says) = match goes.state.get() {
            Some(state) => {
                let (rail, says, _) = goes_how(state);
                (rail, says)
            }
            None => how(call.went),
        };
        Some(view! {
            <i class=rail role="img" aria-label=says.clone() title=says></i>{icon(lu::LuChevronRight)}
            <span class=tool.class()>{icon(tool.drawing(&call))}</span>
            <b>{tool.name(&call)}</b><span class="po-call-gist" dir="auto">{tool.gist(&call)}</span>
            {tool.mark(&call)}
        })
    };
    let many = Memo::new(move |_| call.read().as_ref().map_or(0, |it| it.inside.len()));
    // How many of them run now, when it is not known by its line.
    let run = Memo::new(move |_| {
        let is_one = |it: &Arc<Piece>| matches!(&**it, Piece::Call(it) if it.went == Went::Runs);
        let call = call.read();
        let all = call.as_ref().map(|it| it.inside.iter());
        all.map_or(0, |all| all.filter(|it| is_one(it)).count())
    });
    let inside = move || {
        let says = || {
            trn!(
                "chatA-activity.agent.toolOne",
                "chatA-activity.agent.toolMany",
                many.get()
            )
        };
        let run = (run.get() > 0).then(|| {
            view! { <b class="po-call-run">{tr!("chatA-activity.agent.running", count = run.get())}</b> }
        });
        (many.get() > 0).then(|| view! { <span class="po-call-took">{says()}{run}</span> })
    };
    let time = move || match goes.state.get() {
        Some(_) => goes.took(),
        None => one.read().as_ref().and_then(|it| took(it, now.get())),
    };
    let far = move || {
        goes.far()
            .map(|it| view! { <span class="po-call-far">{it}</span> })
    };
    let stands = move || {
        let (_, says, tone) = goes_how(goes.state.get()?);
        Some(view! { <span class=format!("po-status {}", tone.class())>{says}</span> })
    };
    let goes_on = Memo::new(move |_| beside.read().is_some());
    let id = call.with_untracked(|it| it.as_ref().map(|it| it.id.clone()));
    // Several agents work at once: each has a colour, by which one follows it.
    let is_agent = Memo::new(move |_| {
        one.read()
            .as_ref()
            .is_some_and(|it| tool_of(it) == Tool::Agent)
    });
    let hue = id.as_deref().map_or(0, hue);
    let named = StoredValue::new(id.clone());
    let there = Memo::new(move |_| named.with_value(|it| Where::of(it.as_deref()?)));
    let goes_there = move || {
        let there = there.get().filter(|_| is_agent.get())?;
        let chat = Chat::using();
        let opens = move |event: web_sys::MouseEvent| {
            // It is in the line that unfolds the call.
            event.prevent_default();
            event.stop_propagation();
            chat.opens(there);
        };
        Some(view! {
            <button type="button" class="po-icon-button po-agent-opens" aria-label=tr!("chatA-tools.agent.open")
                title=tr!("chatA-tools.agent.openTitle") on:click=opens>{icon(lu::LuArrowUpRight)}</button>
        })
    };
    let (fold, named) = (NodeRef::new(), id.clone());
    comes(
        fold,
        move |it| named.as_deref() == Some(it),
        move |id| call.with_untracked(|it| it.as_ref().is_some_and(|it| holds(&it.inside, id))),
    );
    view! {
        <details node_ref=fold class="po-call" class=("po-agent", move || is_agent.get()) style=("--po-agent", format!("var(--po-agent-{hue})")) data-call=id on:toggle=move |event| unfolded.set(event_target::<web_sys::Element>(&event).has_attribute("open"))>
            <summary>{head}{inside}{far}{stands}<span class="po-call-took">{time}</span>{goes_there}</summary>
            // What is not looked at is not drawn: a turn can hold hundreds of them.
            <Show when=move || unfolded.get()>
                <div class="po-call-whole">
                    {move || one.get().map(|it| tool_of(&it).whole(&it))}
                    <Rest whole=whole />
                    <Inside call=call />
                    <Show when=move || goes_on.get()><All goes=goes /></Show>
                    {move || one.get().and_then(|it| tool_of(&it).end(&it))}
                </div>
            </Show>
        </details>
    }
}

/// What a sub-agent does.
#[component]
fn Inside(call: Memo<Option<Call>>) -> impl IntoView {
    let inside = Memo::new(move |_| {
        let call = call.read();
        let all = call.as_ref().map(|call| call.inside.as_slice());
        let all = all.unwrap_or_default().iter().cloned();
        all.map(Same).collect::<Vec<_>>()
    });
    view! { <Pieces all=inside /> }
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
            view! { <span class=tool.class()>{icon(tool.drawing(it))}</span><span class="po-call-gist" dir="auto">{tool.gist(it)}</span> }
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
    let fold = NodeRef::new();
    comes(
        fold,
        |_| false,
        move |id| {
            turn.with_untracked(|turn| {
                let last = turn.pieces.len().min(first + many.get_untracked());
                turn.pieces.get(first..last).is_some_and(|it| holds(it, id))
            })
        },
    );
    view! {
        <details node_ref=fold class="po-call po-call--many" on:toggle=move |event| {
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
    /// What runs beside, and whose call is not here.
    Beside(usize),
}

/// The calls that follow each other are together. One that holds others is not among them: it is a conversation.
pub fn blocks(turn: &Turn) -> Vec<(Block, usize)> {
    let is_plain = |it: &Arc<Piece>| match &**it {
        Piece::Call(call) => call.inside.is_empty() && tool_of(call) != Tool::Agent,
        _ => false,
    };
    let is_beside = |it: &Arc<Piece>| matches!(**it, Piece::Beside(_));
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
            Some((Block::Beside(_), many)) if is_beside(piece) => *many += 1,
            _ if is_beside(piece) => all.push((Block::Beside(rank), 1)),
            _ => all.push((Block::One(rank), 1)),
        }
        last_is_plain = plain;
    }
    all
}
