//! What runs beside the turns, drawn as what it is: a terminal for a command, the agents of a workflow, what an agent did.

use std::collections::BTreeMap;
use std::sync::Arc;

use gloo_timers::callback::Interval;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::BesideTask;
use serde_json::Value;

use super::called::Called;
use super::piece::{Same, lasts};
use super::said::few;
use super::tool::{self, tool_of};
use crate::talk::beside::{Beside, Kind, State, facts};
use crate::talk::transcript::{Call, Piece, Turn};
use crate::ui::{Tone, Written, icon, words};
use crate::{tr, trn};

/// What the server follows in the conversation that is read, and what one wants to see of it.
#[derive(Clone, Copy)]
pub struct Followed {
    /// The commands and the monitors that run. None: it did not say yet.
    pub runs: RwSignal<Option<Vec<BesideTask>>>,
    pub shows: RwSignal<Option<String>>,
}

impl Followed {
    fn knows(self, id: Option<&str>) -> Option<bool> {
        let id = id?;
        self.runs
            .with(|all| Some(all.as_ref()?.iter().any(|it| it.id == id)))
    }
}

/// What is folded opens when one wants to see it, or something in it, and comes on the screen.
pub fn comes(
    fold: NodeRef<html::Details>,
    is_it: impl Fn(&str) -> bool + 'static,
    has_it: impl Fn(&str) -> bool + 'static,
) {
    let Some(Followed { shows, .. }) = use_context::<Followed>() else {
        return;
    };
    Effect::new(move |_| {
        let (Some(id), Some(fold)) = (shows.get(), fold.get()) else {
            return;
        };
        let is_it = is_it(&id);
        if !is_it && !has_it(&id) {
            return;
        }
        fold.set_open(true);
        if is_it {
            shows.set(None);
            // What it holds is drawn after this.
            request_animation_frame(move || {
                request_animation_frame(move || {
                    let how = web_sys::ScrollIntoViewOptions::new();
                    how.set_block(web_sys::ScrollLogicalPosition::Start);
                    fold.scroll_into_view_with_scroll_into_view_options(&how);
                    let _ = fold.class_list().add_1("po-call--shown");
                });
            });
        }
    });
}

pub fn now_ms() -> i64 {
    js_sys::Date::now() as i64
}

/// The time, each second, for as long as something `runs`: what is under way says for how long.
pub fn ticks(now: RwSignal<i64>, runs: Signal<bool>) {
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
}

/// The same thing: all that it said is not read to know it.
#[derive(Clone)]
pub struct Its(pub Arc<Beside>);

impl PartialEq for Its {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// One of them, where it is, and since when.
#[derive(Clone, Copy)]
pub struct Goes {
    what: Memo<Option<Its>>,
    /// The call that started it, when it is known.
    call: Memo<Option<Call>>,
    pub state: Memo<Option<State>>,
    now: RwSignal<i64>,
}

impl Goes {
    pub fn new(what: Memo<Option<Its>>, call: Memo<Option<Call>>) -> Self {
        let followed = use_context::<Followed>();
        let now = RwSignal::new(now_ms());
        let state = Memo::new(move |_| {
            let what = what.read();
            let Some(Its(it)) = what.as_ref() else {
                // It says nothing, and the server knows that it runs.
                let call = call.read();
                let id = call.as_ref()?.id.as_str();
                return (followed?.knows(Some(id)) == Some(true)).then_some(State::Runs);
            };
            let known = followed.and_then(|all| all.knows(it.id.as_deref()));
            Some(it.state(call.read().as_ref(), known, now.get()))
        });
        let is_open = Signal::derive(move || state.get().is_some_and(State::is_open));
        ticks(now, is_open);
        Self {
            what,
            call,
            state,
            now,
        }
    }

    fn with<T>(self, read: impl FnOnce(&Beside, Option<&Call>) -> T) -> Option<T> {
        let what = self.what.read();
        Some(read(&what.as_ref()?.0, self.call.read().as_ref()))
    }

    pub fn kind(self) -> Option<Kind> {
        self.with(Beside::kind)
    }

    /// How long it took, or has taken so far.
    pub fn took(self) -> Option<String> {
        let ms = match self.state.get()?.is_open() {
            true => {
                let called = self.call.read().as_ref().and_then(|it| it.began);
                self.now.get() - called.or_else(|| self.with(|it, _| it.began)?)?
            }
            false => self.with(|it, _| it.took())??,
        };
        (ms >= 1_000).then(|| lasts(ms / 1_000 * 1_000))
    }

    /// How far it is, in few words: its agents, or what it called.
    pub fn far(self) -> Option<String> {
        self.with(|it, _| {
            let workers = it.workers();
            if !workers.is_empty() {
                let done = workers.iter().filter(|it| !it.state.is_open()).count();
                return Some(tr!(
                    "chatA-activity.card.agents",
                    settled = done,
                    total = workers.len()
                ));
            }
            let mut used: Vec<_> = it.used.iter().collect();
            used.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let more = used.len().saturating_sub(4);
            let one = |(name, many): (&String, &usize)| {
                let call = Call {
                    tool: name.clone(),
                    ..Call::default()
                };
                let name = tool_of(&call).name(&call);
                match many {
                    1 => name,
                    many => format!("{name} ×{many}"),
                }
            };
            let mut all: Vec<_> = used.into_iter().take(4).map(one).collect();
            all.extend((more > 0).then(|| format!("+{more}")));
            (!all.is_empty()).then(|| all.join(" · "))
        })
        .flatten()
    }
}

/// How it goes: its line, its word, and the color of both.
pub fn how(state: State) -> (&'static str, String, Tone) {
    match state {
        State::Runs => (
            "po-rail po-rail--runs",
            tr!("chatA-activity.card.status.running"),
            Tone::Progress,
        ),
        State::Waits => (
            "po-rail",
            tr!("chatA-activity.card.status.queued"),
            Tone::Neutral,
        ),
        State::Done => (
            "po-rail po-rail--well",
            tr!("chatA-activity.card.status.done"),
            Tone::Success,
        ),
        State::Failed => (
            "po-rail po-rail--wrong",
            tr!("chatA-activity.card.status.failed"),
            Tone::Danger,
        ),
        State::Cancelled => (
            "po-rail",
            tr!("chatA-activity.card.status.cancelled"),
            Tone::Muted,
        ),
        State::Ended => (
            "po-rail",
            tr!("chatA-activity.card.status.ended"),
            Tone::Muted,
        ),
    }
}

pub fn drawing_of(kind: Kind) -> Icon {
    match kind {
        Kind::Workflow => lu::LuWorkflow,
        Kind::Agent => lu::LuBot,
        Kind::Shell => lu::LuTerminal,
        Kind::Monitor => lu::LuRadar,
        Kind::Said => lu::LuMessageSquare,
        Kind::Notice => lu::LuInfo,
        Kind::Other => lu::LuActivity,
    }
}

pub fn name_of(kind: Kind) -> String {
    match kind {
        Kind::Workflow => tr!("chatA-activity.card.kind.workflow"),
        Kind::Agent => tr!("chatA-activity.card.kind.agent"),
        Kind::Shell => tr!("chatA-activity.card.kind.shell"),
        Kind::Monitor => tr!("chatA-activity.card.kind.monitor"),
        Kind::Said => tr!("chatA-activity.card.kind.message"),
        Kind::Notice => tr!("chatA-activity.card.kind.notice"),
        Kind::Other => tr!("chatA-activity.card.kind.generic"),
    }
}

fn is_unfolded(event: &web_sys::Event) -> Option<bool> {
    // Those that are inside say it too.
    let it = event_target::<web_sys::Element>(event);
    (event.target() == event.current_target()).then(|| it.has_attribute("open"))
}

// ============================================================================
// All of one
// ============================================================================

/// What was said and done, in order: the last ones first, when there are many.
#[component]
pub fn Pieces(all: Memo<Vec<Same>>) -> impl IntoView {
    const FIRST: usize = 12;
    let every = RwSignal::new(false);
    let many = Memo::new(move |_| all.read().len());
    let from = Memo::new(move |_| match every.get() {
        true => 0,
        // One more is not worth a button.
        false => many
            .get()
            .checked_sub(FIRST)
            .filter(|it| *it > 1)
            .unwrap_or(0),
    });
    let one = move |rank: usize| {
        let piece = Memo::new(move |_| all.read().get(rank).cloned());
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
    view! {
        <Show when=move || { many.get() > 0 }>
            <div class="po-call-inside">
                <Show when=move || { from.get() > 0 }>
                    <button type="button" class="po-link" on:click=move |_| every.set(true)>{move || tr!("front.chat.before", count = from.get())}</button>
                </Show>
                <For each=move || from.get()..many.get() key=|rank| *rank let(rank)>{one(rank)}</For>
            </div>
        </Show>
    }
}

/// What it wrote, as a terminal shows it: its end, and the rest when one asks.
#[component]
fn Printed(
    goes: Goes,
    /// It is a terminal: one sees that it writes, even when it wrote nothing yet.
    #[prop(optional)]
    writes: bool,
) -> impl IntoView {
    const FIRST: usize = 12;
    let every = RwSignal::new(false);
    let lines = Memo::new(move |_| goes.with(|it, _| it.lines.clone()).unwrap_or_default());
    let hidden = Memo::new(move |_| match every.get() {
        true => 0,
        false => lines
            .read()
            .len()
            .checked_sub(FIRST)
            .filter(|it| *it > 1)
            .unwrap_or(0),
    });
    let lost = Memo::new(move |_| goes.with(|it, _| it.before).unwrap_or_default());
    let shown = move || lines.read()[hidden.get()..].join("\n");
    let runs = move || writes && goes.state.get() == Some(State::Runs);
    view! {
        <Show when=move || { hidden.get() > 0 }>
            <button type="button" class="po-link" on:click=move |_| every.set(true)>
                {move || trn!("chatA-activity.card.earlierLineOne", "chatA-activity.card.earlierLineMany", hidden.get())}
            </button>
        </Show>
        <Show when=move || hidden.get() == 0 && (lost.get() > 0)>
            <p class="po-tool-wait">{move || trn!("front.chat.linesLost.one", "front.chat.linesLost.other", lost.get())}</p>
        </Show>
        <Show when=move || !lines.read().is_empty() || runs()>
            <pre class="po-code" tabindex="0" dir="ltr">{shown}<Show when=runs><i class="po-caret" aria-hidden="true"></i></Show></pre>
        </Show>
    }
}

/// How a command ended.
fn exit(goes: Goes) -> Option<impl IntoView> {
    let code = goes
        .with(|it, _| it.field(&["exit_code", "exitCode"]))
        .flatten()?;
    let class = match code.as_str() {
        "0" => "po-tag-s po-tag-s--good",
        _ => "po-tag-s po-tag-s--bad",
    };
    Some(view! { <span class=class>"exit "{code}</span> })
}

/// A command, or a monitor: what was typed, what it wrote, and how it ended.
#[component]
fn Terminal(goes: Goes) -> impl IntoView {
    // Its call shows it already.
    let command = Memo::new(move |_| {
        let known = goes.call.read().is_some();
        goes.with(|it, call| it.command(call))
            .flatten()
            .filter(|_| !known)
    });
    let exit = move || exit(goes);
    let is_silent = Memo::new(move |_| {
        let ended = goes.state.get().is_some_and(|it| !it.is_open());
        ended && goes.with(|it, _| it.lines.is_empty()).unwrap_or(true)
    });
    let file = Memo::new(move |_| goes.with(|it, _| it.field(&["output_file"])).flatten());
    let wrong = move || goes.state.get() == Some(State::Failed);
    view! {
        <Show when=move || command.read().is_some() || !is_silent.get()>
            <div class="po-term" class:po-term--wrong=wrong>
                {move || command.get().map(|it| view! {
                    <div class="po-term-typed" dir="ltr"><code tabindex="0"><b aria-hidden="true">"$ "</b>{it}</code><p>{exit}</p></div>
                })}
                <Printed goes=goes writes=true />
            </div>
        </Show>
        {move || file.get().map(|it| view! {
            <p class="po-code-name">{tr!("activity.param.outputFile")}" "<code dir="ltr">{it}</code></p>
        })}
        <Show when=move || is_silent.get() && file.read().is_some()>
            <p class="po-hint">{tr!("chatA-activity.card.outputInFile")}</p>
        </Show>
    }
}

/// The agents of a workflow: how many are done, and what each does.
#[component]
fn Workers(goes: Goes) -> impl IntoView {
    let all = Memo::new(move |_| goes.with(|it, _| it.workers()).unwrap_or_default());
    let share = move || {
        let all = all.read();
        let done = all.iter().filter(|it| !it.state.is_open()).count();
        (done as f64 / all.len().max(1) as f64 * 100.0).round()
    };
    let one = |it: crate::talk::beside::Worker| {
        let (_, says, tone) = how(it.state);
        view! {
            <li><p><b title=it.name.clone()><bdi>{it.name.clone()}</bdi></b><span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span></p>
                {it.does.map(|it| view! { <p class="po-hint"><bdi>{it}</bdi></p> })}</li>
        }
    };
    view! {
        <Show when=move || !all.read().is_empty()>
            <p class="po-todos-far"><span style=move || format!("--po-share: {}%", share())></span><b>{move || goes.far()}</b></p>
            <ul class="po-workers">{move || all.get().into_iter().map(one).collect_view()}</ul>
        </Show>
    }
}

/// When it said what.
#[component]
fn Moments(goes: Goes) -> impl IntoView {
    let many = Memo::new(move |_| goes.with(|it, _| it.many).unwrap_or_default());
    let time = |at: i64| {
        let at = js_sys::Date::new(&(at as f64).into());
        String::from(at.to_locale_time_string(crate::texts::current().language.tag))
    };
    let named = |what: &str| match what {
        "task_started" => tr!("activity.lifecycle.started"),
        "task_progress" => tr!("activity.lifecycle.progress"),
        "task_updated" => tr!("activity.lifecycle.updated"),
        "task_notification" => tr!("activity.lifecycle.finished"),
        what => what.to_string(),
    };
    let one = move |it: &crate::talk::beside::Moment| {
        view! { <li><time>{it.at.map(time)}</time><b>{named(&it.what)}</b><span dir="auto">{it.said.clone()}</span></li> }
    };
    let all = move || {
        goes.with(|it, _| {
            let lost = it.many - it.moments.len();
            let lost = (lost > 0).then(|| {
                let says = trn!(
                    "chatA-activity.card.hiddenEventOne",
                    "chatA-activity.card.hiddenEventMany",
                    lost
                );
                view! { <li class="po-hint">{says}</li> }
            });
            (lost, it.moments.iter().map(one).collect_view())
        })
    };
    let says = move || {
        let many = trn!(
            "chatA-activity.card.eventOne",
            "chatA-activity.card.eventMany",
            many.get()
        );
        format!("{} · {many}", tr!("chatA-activity.card.timeline"))
    };
    view! {
        <details class="po-agent-asked"><summary>{icon(lu::LuChevronRight)}{says}</summary><ul class="po-moments">{all}</ul></details>
    }
}

/// All of it. A command that its call already shows is not said again.
#[component]
pub fn Whole(goes: Goes) -> impl IntoView {
    let kind = Memo::new(move |_| goes.kind());
    let pieces = Memo::new(move |_| {
        let all = goes.with(|it, _| it.pieces.iter().cloned().map(Same).collect());
        all.unwrap_or_default()
    });
    let result = Memo::new(move |_| {
        // The answer of the call says it whole.
        if goes
            .call
            .read()
            .as_ref()
            .is_some_and(|it| it.result.is_some())
        {
            return None;
        }
        goes.with(|it, call| it.result(call).map(str::to_string))
            .flatten()
    });
    let known = move || goes.call.read().is_some();
    let tags = move || {
        let all = goes.with(|it, call| {
            let agent = it
                .of_type(call)
                .map(str::to_string)
                .filter(|_| call.is_none());
            [
                (tr!("activity.param.agent"), agent),
                (tr!("activity.param.model"), it.field(&["model"])),
                (tr!("activity.param.taskId"), it.field(&["task_id"])),
            ]
        });
        let all = all.into_iter().flatten();
        let all = all.filter_map(|(name, it)| Some((name, it?)));
        let all = all.map(|(name, it)| view! { <span class="po-tag-s" title=name>{it}</span> });
        let all: Vec<_> = all.collect();
        // Its call says what was typed, and not how it ended.
        let ended = known().then(|| exit(goes)).flatten();
        let any = !all.is_empty() || ended.is_some();
        any.then(|| view! { <p class="po-tags">{ended}{all}</p> })
    };
    let spent = move || {
        let it = goes.with(|it, _| it.spent())?;
        let calls = it.calls.map(|n| {
            trn!(
                "chatA-activity.card.toolUseOne",
                "chatA-activity.card.toolUseMany",
                n as usize
            )
        });
        let tokens = it
            .tokens
            .map(|n| tr!("chatA-activity.card.tokens", count = few(n)));
        let all: Vec<String> = [tokens, calls, it.ms.map(lasts)]
            .into_iter()
            .flatten()
            .collect();
        (!all.is_empty()).then(|| view! { <p class="po-hint">{all.join(" · ")}</p> })
    };
    let answer = move || {
        let text = result.get()?;
        Some(view! {
            <p class="po-code-name">{tr!("chatA-activity.card.result")}</p>
            <div class="po-agent-says"><Written text=Signal::stored(text) /></div>
        })
    };
    let raw = move || {
        let data = goes
            .with(|it, _| it.data.clone())
            .filter(|it| !it.is_empty())?;
        let said = serde_json::to_string_pretty(&Value::Object(data)).unwrap_or_default();
        Some(view! {
            <details class="po-agent-asked"><summary>{icon(lu::LuChevronRight)}{tr!("chatA-activity.card.rawPayload")}</summary><tool::Text said=said kind="json" /></details>
        })
    };
    let details = move || {
        let all = goes.with(|it, _| facts(&it.data))?;
        let one = |(name, said): (String, String)| {
            view! { <dt>{words::spelled(&name)}</dt><dd dir="auto">{said}</dd> }
        };
        (!all.is_empty()).then(
            || view! { <dl class="po-facts-all">{all.into_iter().map(one).collect_view()}</dl> },
        )
    };
    let body = move || {
        match kind.get() {
        Some(Kind::Shell | Kind::Monitor) => view! { <Terminal goes=goes />{tags} }.into_any(),
        Some(Kind::Workflow) => {
            view! { <Workers goes=goes /><Pieces all=pieces />{answer}{spent}{tags}<Moments goes=goes />{raw} }
                .into_any()
        }
        Some(Kind::Agent) => {
            view! { <Pieces all=pieces /><Printed goes=goes />{answer}{spent}{tags}<Moments goes=goes />{raw} }
                .into_any()
        }
        // Its title is its first line.
        Some(Kind::Said) => view! { <Pieces all=pieces />{tags} }.into_any(),
        Some(Kind::Other) if !known() => {
            view! { <Pieces all=pieces /><Printed goes=goes />{answer}{details}<Moments goes=goes />{raw} }
                .into_any()
        }
        Some(Kind::Notice | Kind::Other) => {
            view! { <Pieces all=pieces /><Printed goes=goes />{answer}{spent} }.into_any()
        }
        None => ().into_any(),
    }
    };
    view! { {body} }
}

// ============================================================================
// Those whose call is not here
// ============================================================================

/// One of them: what it is and how it goes, and all of it once it is unfolded.
#[component]
fn Alone(goes: Goes) -> impl IntoView {
    let failed = goes.state.get_untracked() == Some(State::Failed);
    let unfolded = RwSignal::new(failed);
    let id = goes.what.with_untracked(|it| it.as_ref()?.0.id.clone());
    let (fold, named) = (NodeRef::new(), id.clone());
    comes(fold, move |it| named.as_deref() == Some(it), |_| false);
    let head = move || {
        let kind = goes.kind()?;
        let (rail, says, _) = how(goes.state.get()?);
        let title = goes.with(Beside::title).flatten();
        let lines = goes.with(|it, call| it.command(call)).flatten();
        let lines = lines.filter(|_| kind == Kind::Shell);
        let more = lines.map_or(0, |it| {
            it.lines().filter(|it| !it.trim().is_empty()).count()
        });
        let more = more.checked_sub(1).filter(|it| *it > 0);
        Some(view! {
            <i class=rail role="img" aria-label=says.clone() title=says></i>{icon(lu::LuChevronRight)}
            <span class="po-call-icon po-call-icon--away" title=name_of(kind)>{icon(drawing_of(kind))}</span>
            <b class:po-typed-name=kind == Kind::Shell dir="auto">{title.unwrap_or_else(|| name_of(kind))}</b>
            {more.map(|it| view! { <span class="po-tag-s">"+"{it}</span> })}
            <span class="po-call-gist" dir="auto">{move || goes.far()}</span>
        })
    };
    let stands = move || {
        let (_, says, tone) = how(goes.state.get()?);
        Some(view! { <span class=format!("po-status {}", tone.class())>{says}</span> })
    };
    view! {
        <details node_ref=fold class="po-call" open=failed data-beside=id on:toggle=move |event| {
            if let Some(is) = is_unfolded(&event) { unfolded.set(is) }
        }>
            <summary>{head}{stands}<span class="po-call-took">{move || goes.took()}</span></summary>
            <Show when=move || unfolded.get()><div class="po-call-whole"><Whole goes=goes /></div></Show>
        </details>
    }
}

/// Those of a turn that follow each other: how many, and how they go. What the engine says of itself is told apart: nobody
/// works.
#[component]
pub fn Several(turn: RwSignal<Turn>, first: usize, many: Memo<usize>) -> impl IntoView {
    let one = move |rank: usize| {
        let what = Memo::new(move |_| {
            turn.with(|turn| match &**turn.pieces.get(rank)? {
                Piece::Beside(it) => Some(Its(it.clone())),
                _ => None,
            })
        });
        Goes::new(what, Memo::new(|_| None))
    };
    // Each is made once, and stays: its time runs with it.
    let made = StoredValue::new(BTreeMap::<usize, Goes>::new());
    let owner = Owner::current();
    let all = Memo::new(move |_| {
        let ranks: Vec<usize> = (first..first + many.get()).collect();
        for rank in &ranks {
            if !made.with_value(|made| made.contains_key(rank)) {
                let goes = match &owner {
                    Some(owner) => owner.with(|| one(*rank)),
                    None => one(*rank),
                };
                made.update_value(|made| {
                    made.insert(*rank, goes);
                });
            }
        }
        ranks
    });
    let goes = move |rank: usize| made.with_value(|made| made[&rank]);
    let of = move |notices: bool| {
        let all = all.get().into_iter();
        let of = all.filter(move |rank| (goes(*rank).kind() == Some(Kind::Notice)) == notices);
        of.collect::<Vec<_>>()
    };
    let work = Memo::new(move |_| of(false));
    let notices = Memo::new(move |_| of(true));
    let failed = work.with_untracked(|all| {
        let mut all = all.iter();
        all.any(|rank| goes(*rank).state.get_untracked() == Some(State::Failed))
    });
    let unfolded = RwSignal::new(failed);
    let head = move || {
        let states: Vec<State> = work
            .read()
            .iter()
            .filter_map(|it| goes(*it).state.get())
            .collect();
        let count = |any: &[State]| states.iter().filter(|it| any.contains(it)).count();
        let part = |any: &[State]| {
            let n = count(any);
            (n > 0).then(|| view! { <i class=how(any[0]).0 style=format!("flex-grow: {n}")></i> })
        };
        let rails = [
            part(&[State::Failed]),
            part(&[State::Cancelled, State::Ended, State::Waits]),
            part(&[State::Runs]),
            part(&[State::Done]),
        ];
        let says = [
            (count(&[State::Runs]), "running"),
            (count(&[State::Waits]), "queued"),
            (count(&[State::Failed]), "failed"),
            (count(&[State::Done]), "done"),
            (count(&[State::Cancelled, State::Ended]), "ended"),
        ];
        let says = says
            .into_iter()
            .filter(|it| it.0 > 0)
            .map(|(n, what)| match what {
                "running" => tr!("chatA-activity.bg.summary.running", count = n),
                "queued" => tr!("chatA-activity.bg.summary.queued", count = n),
                "failed" => tr!("chatA-activity.bg.summary.failed", count = n),
                "done" => tr!("chatA-activity.bg.summary.done", count = n),
                _ => tr!("chatA-activity.bg.summary.ended", count = n),
            });
        let says: Vec<String> = says.collect();
        let says = match says.is_empty() {
            true => tr!("chatA-activity.bg.noWork"),
            false => says.join(" · "),
        };
        view! {
            <span class="po-rails" aria-hidden="true">{rails}</span>{icon(lu::LuChevronRight)}
            <b>{tr!("chatA-activity.bg.title")}</b><span class="po-call-gist">{says}</span>
        }
    };
    let told = move |rank: usize| {
        let it = goes(rank);
        let line = it.with(|it, call| {
            let said = it
                .lines
                .iter()
                .map(|it| it.trim())
                .find(|it| !it.is_empty());
            (it.title(call), said.map(str::to_string))
        });
        line.map(
            |(title, said)| view! { <li><code>{title}</code><span dir="auto">{said}</span></li> },
        )
    };
    let engine = move || {
        let n = notices.read().len();
        (n > 0).then(|| {
            let says = trn!("chatA-activity.bg.noticeOne", "chatA-activity.bg.noticeMany", n);
            view! {
                <details class="po-agent-asked"><summary>{icon(lu::LuChevronRight)}{says}</summary>
                    <ul class="po-moments">{move || notices.get().into_iter().map(told).collect_view()}</ul></details>
            }
        })
    };
    let fold = NodeRef::new();
    comes(
        fold,
        |_| false,
        move |id| {
            let all = all.get_untracked().into_iter();
            all.map(goes)
                .any(|it| it.with(|it, _| it.id.as_deref() == Some(id)) == Some(true))
        },
    );
    // One alone says it all by itself.
    let is_one = Memo::new(move |_| work.read().len() == 1 && notices.read().is_empty());
    let cards = move || {
        view! { <For each=move || work.get() key=|rank| *rank let(rank)><Alone goes=goes(rank) /></For> }
    };
    view! {
        <Show when=move || !is_one.get() fallback=cards>
            <details node_ref=fold class="po-call po-call--many" open=failed on:toggle=move |event| {
                if let Some(is) = is_unfolded(&event) { unfolded.set(is) }
            }>
                <summary>{head}</summary>
                <Show when=move || unfolded.get()><div class="po-call-all">{cards}{engine}</div></Show>
            </details>
        </Show>
    }
}
