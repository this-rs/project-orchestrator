//! When everything happened in the conversation, along one line of time: its turns, its calls, its agents, and what waited
//! for somebody. One comes closer, goes along it, and asks what a bar is; from there one is led to where it was said.
//!
//! All of the conversation is read, its end first. What is drawn is what one looks at, and bars that cannot be told apart
//! are one until one comes closer: a long conversation costs what a short one does.

use std::collections::HashMap;
use std::sync::Arc;

use gloo_timers::callback::Timeout;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::{ConversationSeen, HistoryEvent, UsageSeen};
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{PointerEvent, ResizeObserver, WheelEvent};

use super::beside::{self, now_ms};
use super::heard::{AT_ONCE, Heard, Sought, between, read, the_last};
use super::piece::lasts;
use super::said::few;
use super::tool::tool_of;
use super::{Chat, at, engine, storage, title};
use crate::api::{self, Asked};
use crate::reading::{Reading, reading};
use crate::talk::timeline::{
    Axis, Bar, Branch, Family, Gap, Kind, Label, Ran, Row, Span, State, Tick, View, at_once, bars,
    light, rows, spans, ticks, tree,
};
use crate::talk::transcript::{Call, Voice};
use crate::ui::{icon, use_notices};
use crate::{texts, tr};

/// Whether one looks at rows, or at a tree. The React screens keep it under the same name.
const KEPT_AT: &str = "po.timeline.view";
const TREE: &str = "tree";
/// What is told is drawn again so long after it, at the soonest.
const TOGETHER_MS: u32 = 300;
/// Under so many points, a bar is a mark.
const SMALLEST: f64 = 6.0;
/// A bar that is wider than this says what it is.
const SAYS: f64 = 46.0;
/// The pointer moved that far: it goes along the line, and does not press.
const STILL: f64 = 4.0;
const CLOSER: f64 = 1.5;
const FURTHER: f64 = 0.2;
/// So many rows of the tree at once, the last ones.
const ROWS: usize = 200;
const PARTS: usize = 120;

/// Everything that is drawn, and the conversations that some of it leads to.
#[derive(Default, PartialEq)]
struct Told {
    spans: Vec<Span>,
    /// By the name of a span.
    talks: HashMap<String, (Uuid, String)>,
    /// Those that were said in another conversation, and which one.
    of: HashMap<String, Uuid>,
}

/// The same, laid out.
#[derive(PartialEq)]
struct Laid {
    told: Arc<Told>,
    axis: Axis,
    rows: Vec<Row>,
    tree: Vec<Branch>,
}

fn kind_of(it: &Span, is_a_talk: bool) -> String {
    match it.kind {
        _ if is_a_talk => tr!("session.timeline.trace.child"),
        Kind::Turn => tr!("session.timeline.trace.kind.request"),
        Kind::Call => tr!("session.timeline.trace.kind.tool"),
        Kind::Agent => tr!("session.timeline.trace.kind.agent"),
        Kind::Wait => tr!("session.timeline.trace.kind.permission"),
        Kind::Word => match it.label {
            Label::Wrong(_) => tr!("session.timeline.trace.kind.error"),
            Label::Outage(_) => tr!("session.timeline.trace.kind.outage"),
            _ => tr!("session.timeline.trace.kind.marker"),
        },
    }
}

fn drawing_of(it: &Span) -> Icon {
    match (it.kind, &it.label) {
        (Kind::Turn, _) => lu::LuMessageSquare,
        (Kind::Call, _) => lu::LuWrench,
        (Kind::Agent, _) => lu::LuBot,
        (Kind::Wait, _) => lu::LuHand,
        (_, Label::Wrong(_) | Label::Outage(_)) => lu::LuTriangleAlert,
        _ => lu::LuInfo,
    }
}

fn state_of(state: State) -> String {
    match state {
        State::Runs => tr!("session.timeline.status.running"),
        State::Waits => tr!("session.timeline.status.blocked"),
        State::Done => tr!("session.timeline.status.done"),
        State::Wrong => tr!("session.timeline.status.error"),
        State::Cut => tr!("session.timeline.status.cancelled"),
        State::Unknown => tr!("session.timeline.status.unknown"),
    }
}

fn tool_named(tool: &str) -> String {
    let call = Call {
        tool: tool.to_string(),
        ..Default::default()
    };
    tool_of(&call).name(&call)
}

impl Told {
    fn name(&self, it: &Span) -> String {
        if let Some((_, name)) = self.talks.get(&it.id).filter(|_| it.call.is_none()) {
            return name.clone();
        }
        let or = |said: &str, other: String| match said.is_empty() {
            true => other,
            false => said.to_string(),
        };
        match &it.label {
            Label::Asked(said) => or(said, tr!("siteKnowledge.timeline.request")),
            Label::Tool(tool, says) if says.is_empty() => tool_named(tool),
            Label::Tool(_, says) if it.kind == Kind::Agent => says.clone(),
            Label::Tool(tool, says) => format!("{} · {says}", tool_named(tool)),
            Label::Permission(tool) => {
                format!(
                    "{} · {}",
                    tr!("siteKnowledge.timeline.waiting"),
                    tool_named(tool)
                )
            }
            Label::Question(said) => or(said, tr!("siteKnowledge.timeline.waiting")),
            Label::Wrong(said) => or(said, tr!("siteKnowledge.timeline.error")),
            Label::Model(it) => tr!("siteKnowledge.timeline.modelChanged", model = it),
            Label::Effort(it) => format!("{} → {it}", tr!("routing.effort.title")),
            Label::Moved(_, to) => {
                tr!("siteKnowledge.timeline.relayed", to = engine::name_of(to))
            }
            Label::Compacted => tr!("siteKnowledge.timeline.compacted"),
            Label::Outage(it) => engine::name_of(it),
            Label::Closed => tr!("front.chat.times.closed"),
        }
    }

    /// In one line, all that one can know of it without pressing.
    fn whole(&self, it: &Span, now: i64) -> String {
        let is_a_talk = it.call.is_none() && self.talks.contains_key(&it.id);
        let ms = it.end(now) - it.from;
        let all = [
            Some(kind_of(it, is_a_talk)),
            Some(self.name(it)),
            Some(state_of(it.state)),
            (ms > 0).then(|| lasts(ms)),
        ];
        all.into_iter().flatten().collect::<Vec<_>>().join(" — ")
    }

    fn rank_of(&self, id: &str) -> Option<usize> {
        self.spans.iter().position(|it| it.id == id)
    }
}

/// `14:03:27.418`, as whoever reads writes it.
fn clock(at: i64) -> String {
    let how = js_sys::Object::new();
    let set = |name: &str, value: JsValue| {
        let _ = js_sys::Reflect::set(&how, &name.into(), &value);
    };
    for part in ["hour", "minute", "second"] {
        set(part, "2-digit".into());
    }
    set("fractionalSecondDigits", 3.into());
    set("hour12", false.into());
    let at = js_sys::Date::new(&JsValue::from_f64(at as f64));
    let tag = texts::current().language.tag;
    at.to_locale_time_string_with_options(tag, &how).into()
}

/// How long after the start, as short as its steps let it be.
fn since(ms: i64, step: i64) -> String {
    let (s, m, h) = (ms / 1_000, ms / 60_000, ms / 3_600_000);
    if m == 0 {
        return match step {
            ..1_000 if s == 0 => format!("{ms} ms"),
            ..1_000 => format!("{:.1} s", ms as f64 / 1_000.0),
            _ => format!("{s} s"),
        };
    }
    match (h, step >= 60_000) {
        (0, true) => format!("{m} min"),
        (0, false) => format!("{m}:{:02}", s % 60),
        (_, true) => format!("{h} h {:02}", m % 60),
        (_, false) => format!("{h}:{:02}:{:02}", m % 60, s % 60),
    }
}

/// What came before what is on the page: read from the latest, a page after the other.
#[derive(Clone, Copy)]
struct Past {
    /// So many come before what was on the page when one asked.
    first: usize,
    events: StoredValue<Vec<HistoryEvent>>,
    /// How many are here, and how many there are. None: all of them are.
    far: RwSignal<Option<(usize, usize)>>,
    failed: RwSignal<bool>,
}

impl Past {
    fn reads(self, heard: Heard, then: Callback<()>) {
        let first = self.first;
        let to = move || first - self.events.with_value(Vec::len);
        self.failed.set(false);
        self.far.set((to() > 0).then(|| (first - to(), first)));
        leptos::task::spawn_local(async move {
            loop {
                if self.events.is_disposed() || to() == 0 {
                    break;
                }
                let end = to();
                let from = end.saturating_sub(AT_ONCE * 2);
                let page = between(from, end, read(heard.id)).await;
                if self.events.is_disposed() {
                    return;
                }
                let Ok(page) = page else {
                    self.failed.set(true);
                    break;
                };
                self.events.update_value(|all| {
                    all.splice(0..0, page.into_iter().map(light));
                });
                self.far.set(Some((first - to(), first)));
                then.run(());
            }
            self.far.try_set(None);
        });
    }
}

/// How wide something is, for as long as it is there.
fn width_of(what: NodeRef<html::Div>) -> RwSignal<f64> {
    let width = RwSignal::new(0.0);
    let kept = StoredValue::new_local(None::<(ResizeObserver, Closure<dyn FnMut()>)>);
    Effect::new(move |_| {
        let Some(it) = what.get() else { return };
        let element = it.clone();
        let changes = Closure::<dyn FnMut()>::new(move || {
            let now = f64::from(element.client_width());
            if width.try_get_untracked().is_some_and(|was| was != now) {
                width.set(now);
            }
        });
        if let Ok(observer) = ResizeObserver::new(changes.as_ref().unchecked_ref()) {
            observer.observe(&it);
            kept.set_value(Some((observer, changes)));
        }
    });
    on_cleanup(move || {
        kept.with_value(|it| {
            if let Some((observer, _)) = it {
                observer.disconnect();
            }
        });
    });
    width
}

/// One line of what is drawn.
#[derive(Clone, PartialEq)]
struct Drawn {
    key: String,
    name: String,
    /// Which one it is, when several rows have the same name.
    rank: Option<usize>,
    kind: Kind,
    depth: usize,
    /// So many are under it, and whether they are shown.
    folds: Option<(usize, bool)>,
    spans: Vec<usize>,
}

/// Where one is in it. It is kept while one goes to the conversation and comes back.
#[derive(Clone, Copy)]
pub struct Place {
    /// What was said in the conversations whose calls one wants to see here.
    opened: StoredValue<HashMap<Uuid, Vec<HistoryEvent>>>,
    /// None: all of it.
    mine: RwSignal<Option<View>>,
    follows: RwSignal<bool>,
    chosen: RwSignal<Option<String>>,
}

impl Place {
    pub fn new() -> Self {
        Self {
            opened: StoredValue::new(HashMap::new()),
            mine: RwSignal::new(None),
            follows: RwSignal::new(true),
            chosen: RwSignal::new(None),
        }
    }
}

/// What one does with the line.
#[derive(Clone, Copy)]
struct Line {
    laid: Memo<Arc<Laid>>,
    now: RwSignal<i64>,
    mine: RwSignal<Option<View>>,
    follows: RwSignal<bool>,
    chosen: RwSignal<Option<String>>,
    view: Memo<View>,
}

impl Line {
    fn total(self) -> f64 {
        self.laid.with_untracked(|it| it.axis.total)
    }

    fn looks(self, view: View) {
        self.mine
            .set(Some(view).filter(|it| !it.is_all(self.total())));
        self.follows.set(false);
    }

    fn zooms(self, by: f64, share: f64) {
        let follows = self.follows.get_untracked();
        self.looks(self.view.get_untracked().zoomed(by, share, self.total()));
        self.follows.set(follows);
    }

    fn goes(self, share: f64) {
        self.looks(self.view.get_untracked().moved(share, self.total()));
    }

    fn place(self, id: &str) -> Option<(f64, f64)> {
        let now = self.now.get_untracked();
        self.laid.with_untracked(|laid| {
            let it = &laid.told.spans[laid.told.rank_of(id)?];
            Some((laid.axis.at(it.from), laid.axis.at(it.end(now))))
        })
    }

    fn frames(self, id: &str) {
        if let Some((from, to)) = self.place(id) {
            self.looks(View::around(from, to, self.total()));
        }
    }

    /// It is asked about, and it is on the screen.
    fn chooses(self, id: String) {
        if let Some((from, to)) = self.place(&id) {
            let view = self.view.get_untracked();
            let with = view.with(from, to, self.total());
            if with != view {
                self.looks(with);
            }
        }
        self.chosen.set(Some(id));
    }
}

/// What another conversation did, under the span that it is here. Its own turns are not said: it is one thing.
fn of_another(span: &str, talk: Uuid, events: &[HistoryEvent]) -> Vec<Span> {
    let named = |id: &str| format!("{talk}/{id}");
    let all = spans(events.iter(), false);
    let turns: Vec<String> = all
        .iter()
        .filter(|it| it.kind == Kind::Turn)
        .map(|it| it.id.clone())
        .collect();
    let calls = all.into_iter().filter(|it| it.kind != Kind::Turn);
    calls
        .map(|it| Span {
            id: named(&it.id),
            parent: Some(match &it.parent {
                Some(by) if !turns.contains(by) => named(by),
                _ => span.to_string(),
            }),
            ..it
        })
        .collect()
}

/// Reads what another conversation did, its last things when there are many.
async fn opens(place: Place, talk: Uuid, then: Callback<()>) -> Asked<()> {
    const MOST: usize = 1_000;
    let said = the_last(MOST, read(talk)).await?.events();
    let said = said.into_iter().map(light).collect();
    let is_there = place.opened.try_update_value(|all| all.insert(talk, said));
    if is_there.is_some() {
        then.run(());
    }
    Ok(())
}

#[component]
pub fn Times(
    heard: Heard,
    children: Reading<Vec<ConversationSeen>>,
    place: Place,
) -> impl IntoView {
    let past = Past {
        first: heard.first(),
        events: StoredValue::new(Vec::new()),
        far: RwSignal::new(None),
        failed: RwSignal::new(false),
    };
    let told = RwSignal::new(Arc::<Told>::default());
    let now = RwSignal::new(now_ms());
    let reads = move || {
        let works = heard.works.try_get_untracked().unwrap_or_default();
        let read = past.events.try_with_value(|past| {
            heard.with_events(|kept, said| {
                // One read more of it on the page meanwhile: that is not to be counted twice.
                let first = kept.first().map_or(i64::MAX, |it| it.seq);
                let past = past.iter().filter(|it| it.seq < first);
                spans(past.chain(kept).chain(said), works)
            })
        });
        let Some(mut spans) = read.flatten() else {
            return;
        };
        let mut talks = HashMap::new();
        for it in children.known().unwrap_or_default() {
            let call = it.spawned_by.as_ref().and_then(|by| by.tool_use_id.clone());
            let known = call.filter(|call| spans.iter().any(|it| it.id == *call));
            let leads = (it.session.id, title(&it));
            let Some(from) = it.created_at else { continue };
            let works = it.session.activity.as_ref().is_some_and(|it| it.streaming);
            // Its call is there already, and is the same thing.
            let Some(call) = known else {
                let id = it.session.id.to_string();
                talks.insert(id.clone(), leads);
                let from = from.timestamp_millis();
                let turns = spans.iter().filter(|it| it.kind == Kind::Turn);
                let turn = turns.take_while(|it| it.from <= from).last();
                let parent = turn.map(|it| it.id.clone());
                spans.push(Span {
                    id,
                    kind: Kind::Agent,
                    state: if works { State::Runs } else { State::Done },
                    label: Label::Asked(String::new()),
                    from,
                    to: (!works).then(|| it.session.updated_at.timestamp_millis()),
                    parent,
                    call: None,
                    ran: Ran::Unsaid,
                    model: Some(it.model).filter(|it| !it.is_empty()),
                    engine: it.provider_id,
                    given: None,
                    gave: None,
                });
                continue;
            };
            talks.insert(call, leads);
        }
        let mut of = HashMap::new();
        place.opened.with_value(|opened| {
            for (span, (talk, _)) in talks.iter() {
                let Some(events) = opened.get(talk) else {
                    continue;
                };
                for it in of_another(span, *talk, events) {
                    of.insert(it.id.clone(), *talk);
                    spans.push(it);
                }
            }
        });
        now.set(now_ms());
        told.set(Arc::new(Told { spans, talks, of }));
    };
    // What comes together is read once.
    let soon = StoredValue::new_local(None::<Timeout>);
    let again = Callback::new(move |()| {
        if soon.try_with_value(Option::is_none) == Some(true) {
            soon.set_value(Some(Timeout::new(TOGETHER_MS, move || {
                if soon.try_set_value(None).is_none() {
                    reads();
                }
            })));
        }
    });
    reads();
    past.reads(heard, again);
    Effect::new(move |before: Option<()>| {
        heard.tells.track();
        heard.works.track();
        if before.is_some() {
            again.run(());
        }
    });
    // One of them went on: what it did is read again, if one looks at it.
    Effect::new(move |before: Option<()>| {
        children.state.track();
        if before.is_some() {
            again.run(());
            let opened = place
                .opened
                .with_value(|it| it.keys().copied().collect::<Vec<_>>());
            for talk in opened {
                leptos::task::spawn_local(async move {
                    let _ = opens(place, talk, again).await;
                });
            }
        }
    });
    let runs = Memo::new(move |_| told.with(|it| it.spans.iter().any(Span::is_open)));
    beside::ticks(now, runs.into());

    let laid = Memo::new(move |_| {
        let (told, now) = (told.get(), now.get());
        // What waits for somebody can wait for days: it does not make the line longer.
        let end = |it: &Span| match it.state {
            State::Waits if it.to.is_none() => it.from,
            _ => it.end(now),
        };
        let axis = Axis::of(told.spans.iter().map(|it| (it.from, end(it))));
        Arc::new(Laid {
            rows: rows(&told.spans, now),
            tree: tree(&told.spans),
            axis,
            told,
        })
    });
    let Place {
        mine,
        follows,
        chosen,
        ..
    } = place;
    let view = Memo::new(move |_| {
        let total = laid.with(|it| it.axis.total);
        match mine.get() {
            None => View::all(total),
            Some(view) if follows.get() && runs.get() => view.at_the_end(total),
            Some(view) => view.moved(0.0, total),
        }
    });
    let line = Line {
        laid,
        now,
        mine,
        follows,
        chosen,
        view,
    };
    let kept = storage().and_then(|it| it.get_item(KEPT_AT).ok()?);
    let as_tree = RwSignal::new(kept.as_deref() == Some(TREE));
    let is_empty = move || laid.with(|it| it.told.spans.is_empty());
    view! {
        <div class="po-times" class=("po-times--tree", as_tree)>
            <Tools line=line runs=runs as_tree=as_tree />
            <Used heard=heard />
            {move || past.far.get().map(|(here, all)| view! {
                <p class="po-times-says" role="status">{tr!("session.timeline.trace.loading", loaded = here, total = all)}</p>
            })}
            <Show when=move || past.failed.get()>
                <p class="po-times-says po-times-says--wrong" role="alert">{tr!("session.timeline.trace.failed")}
                    <button type="button" class="po-link" on:click=move |_| past.reads(heard, again)>{tr!("session.timeline.trace.retry")}</button></p>
            </Show>
            <Show when=move || !is_empty() fallback=move || view! {
                <Show when=move || past.far.read().is_none()>
                    <div class="po-empty"><p class="po-empty-title">{tr!("session.timeline.empty")}</p><p>{tr!("session.timeline.emptyHint")}</p></div>
                </Show>
            }>
                <Overview line=line />
                <Rows line=line as_tree=as_tree />
                <About line=line heard=heard place=place again=again />
            </Show>
        </div>
    }
}

/// What the conversation read and wrote.
#[component]
fn Used(heard: Heard) -> impl IntoView {
    // It is counted when a turn ends.
    let used = reading(move || {
        heard.works.track();
        async move { api::get::<UsageSeen>(&format!("{}/usage", at(heard.id))).await }
    });
    move || {
        let it = used.ready().filter(|it| it.turns_with_usage > 0)?;
        let title = tr!(
            "ui.cost.sessionCacheTitle",
            with = it.turns_with_usage,
            turns = it.turns
        );
        let cache = |read: u64| match it.cache_hit_ratio {
            Some(ratio) => {
                let ratio = format!("{:.0} %", ratio * 100.0);
                tr!("ui.cost.cacheReadRatio", n = few(read), ratio = ratio)
            }
            None => tr!("ui.cost.cacheRead", n = few(read)),
        };
        let all = [
            it.input_tokens.map(|n| tr!("ui.cost.tokensIn", n = few(n))),
            it.output_tokens
                .map(|n| tr!("ui.cost.tokensOut", n = few(n))),
            it.cache_read_tokens.map(cache),
        ];
        let all = all.into_iter().flatten().collect::<Vec<_>>().join(" · ");
        Some(view! { <p class="po-times-used" title=title>{all}</p> })
    }
}

#[component]
fn Tools(line: Line, runs: Memo<bool>, as_tree: RwSignal<bool>) -> impl IntoView {
    let way = |tree: bool, says: String| {
        let is_it = move || as_tree.get() == tree;
        let press = move |_| {
            as_tree.set(tree);
            if let Some(storage) = storage() {
                let _ = storage.set_item(KEPT_AT, if tree { TREE } else { "tracks" });
            }
        };
        view! { <button type="button" aria-pressed=move || is_it().to_string() on:click=press>{says}</button> }
    };
    let button = |says: String, drawing: Icon, does: Callback<()>| {
        view! {
            <button type="button" class="po-icon-button" aria-label=says.clone() title=says on:click=move |_| does.run(())>{icon(drawing)}</button>
        }
    };
    let peak = move || {
        let (calls, most) = line.laid.with(|laid| {
            let is_a_call = |it: &&Span| matches!(it.kind, Kind::Call | Kind::Agent);
            let calls = laid.told.spans.iter().filter(is_a_call).count();
            let most = at_once(&laid.told.spans, &laid.axis, line.now.get(), PARTS);
            (calls, most.into_iter().max().unwrap_or(0))
        });
        (calls > 0).then(|| view! {
            <span class="po-times-count">{tr!("session.timeline.calls", n = calls)}{(most > 1).then(|| format!(" · {}", tr!("session.timeline.peak", n = most)))}</span>
        })
    };
    view! {
        <div class="po-times-tools">
            <div class="po-times-ways" role="group" aria-label=tr!("session.timeline.view.label")>
                {way(false, tr!("session.timeline.view.tracks"))}{way(true, tr!("session.timeline.view.tree"))}
            </div>
            {peak}
            <Show when=move || runs.get() && line.mine.read().is_some() && !line.follows.get()>
                {button(tr!("session.timeline.trace.follow"), lu::LuRadio, Callback::new(move |()| line.follows.set(true)))}
            </Show>
            <Show when=move || line.mine.read().is_some()>
                {button(tr!("session.timeline.trace.fit"), lu::LuMaximize, Callback::new(move |()| line.mine.set(None)))}
            </Show>
            {button(tr!("session.timeline.trace.zoomOut"), lu::LuZoomOut, Callback::new(move |()| line.zooms(1.0 / CLOSER, 0.5)))}
            {button(tr!("session.timeline.trace.zoomIn"), lu::LuZoomIn, Callback::new(move |()| line.zooms(CLOSER, 0.5)))}
        </div>
    }
}

/// All of the line, small: how much went on at once, and the part that one looks at.
#[component]
fn Overview(line: Line) -> impl IntoView {
    let place = NodeRef::<html::Div>::new();
    let pulled = RwSignal::new(false);
    let goes = move |event: &PointerEvent| {
        let Some(place) = place.get_untracked() else {
            return;
        };
        let place = place.get_bounding_client_rect();
        let share = (f64::from(event.client_x()) - place.left()) / place.width().max(1.0);
        let total = line.total();
        line.looks(line.view.get_untracked().centred(share * total, total));
    };
    let begins = move |event: PointerEvent| {
        if line.mine.read_untracked().is_none() {
            return;
        }
        if let Some(place) = place.get_untracked() {
            let _ = place.set_pointer_capture(event.pointer_id());
        }
        pulled.set(true);
        goes(&event);
    };
    let shape = move || {
        let all = line
            .laid
            .with(|it| at_once(&it.told.spans, &it.axis, line.now.get(), PARTS));
        let most = all.iter().copied().max().unwrap_or(0).max(1) as f64;
        let mut path = String::from("M0 24");
        for (n, it) in all.iter().enumerate() {
            let high = 24.0 - 20.0 * *it as f64 / most;
            path.push_str(&format!("L{n} {high:.1}L{} {high:.1}", n + 1));
        }
        path + &format!("L{PARTS} 24Z")
    };
    let gaps = move || {
        line.laid.with(|it| {
            let total = it.axis.total;
            let one = |gap: Gap| {
                let style = format!(
                    "left:{:.3}%;width:{:.3}%",
                    gap.at / total * 100.0,
                    gap.width / total * 100.0
                );
                view! { <i class="po-times-gap" style=style></i> }
            };
            it.axis.gaps().map(one).collect_view()
        })
    };
    let window = move || {
        let (view, total) = (line.view.get(), line.laid.with(|it| it.axis.total));
        format!(
            "left:{:.3}%;width:{:.3}%",
            view.from / total * 100.0,
            view.width() / total * 100.0
        )
    };
    view! {
        <div node_ref=place class="po-times-all" class:po-times-all--near=move || line.mine.read().is_some() role="img"
            aria-label=tr!("session.timeline.trace.overview") on:pointerdown=begins
            on:pointermove=move |event| if pulled.get_untracked() { goes(&event) }
            on:pointerup=move |_| pulled.set(false) on:pointercancel=move |_| pulled.set(false)>
            <svg viewBox=format!("0 0 {PARTS} 24") preserveAspectRatio="none" aria-hidden="true"><path d=shape></path></svg>
            {gaps}
            <span class="po-times-window" style=window></span>
        </div>
    }
}

/// The bar that the pointer is on, and where it is in the timeline.
#[derive(Clone, PartialEq)]
struct Over {
    id: String,
    many: usize,
    left: f64,
    top: f64,
    is_high: bool,
}

impl Over {
    /// So wide is what is said of it, at most.
    const WIDTH: f64 = 280.0;
    /// Over it there is not always room for that.
    const HEIGHT: f64 = 90.0;

    fn of(event: &PointerEvent) -> Option<Self> {
        let target: web_sys::Element = event.target()?.dyn_into().ok()?;
        let bar = target.closest(".po-times-bar").ok().flatten()?;
        let all = bar.closest(".po-times").ok().flatten()?;
        let (its, all) = (
            bar.get_bounding_client_rect(),
            all.get_bounding_client_rect(),
        );
        let is_high = its.top() - all.top() > Self::HEIGHT;
        let edge = if is_high {
            its.top() - 6.0
        } else {
            its.bottom() + 6.0
        };
        let most = (all.width() - Self::WIDTH - 8.0).max(8.0);
        Some(Self {
            id: bar.get_attribute("data-span")?,
            many: bar.get_attribute("data-many")?.parse().ok()?,
            left: (its.left().max(all.left()) - all.left()).clamp(8.0, most),
            top: edge - all.top(),
            is_high,
        })
    }

    fn says(&self, line: Line) -> Option<impl IntoView + use<>> {
        let laid = line.laid.get();
        let it = &laid.told.spans[laid.told.rank_of(&self.id)?];
        let (name, facts) = match self.many {
            1 => {
                let ms = it.end(line.now.get()) - it.from;
                let is_a_talk = it.call.is_none() && laid.told.talks.contains_key(&it.id);
                let kind = kind_of(it, is_a_talk);
                let first = format!("{kind} · {}", state_of(it.state));
                let long = (ms > 0).then(|| format!("{} · ", lasts(ms)));
                let then = format!("{}{}", long.unwrap_or_default(), clock(it.from));
                (laid.told.name(it), Some((first, then)))
            }
            many => (tr!("front.chat.times.several", count = many), None),
        };
        let facts = facts.map(|(first, then)| view! { <span>{first}</span><span>{then}</span> });
        let style = format!("left:{:.0}px;top:{:.0}px", self.left, self.top);
        Some(view! {
            <div class="po-times-over" class:po-times-over--high=self.is_high style=style aria-hidden="true"><b dir="auto">{name}</b>{facts}</div>
        })
    }
}

/// What the pointer does with the line, until it lets it go.
#[derive(Clone)]
struct Grip {
    /// Where each finger is, as a share of the width.
    fingers: Vec<(i32, f64)>,
    /// Where they were, and what one looked at.
    was: Vec<f64>,
    view: View,
    moved: bool,
}

#[component]
fn Rows(line: Line, as_tree: RwSignal<bool>) -> impl IntoView {
    let track = NodeRef::<html::Div>::new();
    let wide = width_of(track);
    let width = move || match wide.get() {
        0.0 => 400.0,
        it => it,
    };
    // The last turn is open; the others are when one asks.
    let turned = RwSignal::new(HashMap::<String, bool>::new());
    let more = RwSignal::new(ROWS);
    let drawn = Memo::new(move |_| {
        let laid = line.laid.get();
        let told = &laid.told;
        if !as_tree.get() {
            let one = |it: &Row| {
                let (name, kind) = match it.family {
                    Family::Turns => (tr!("session.timeline.tracks.family.turns"), Kind::Turn),
                    Family::Calls => (tr!("session.timeline.tracks.family.tools"), Kind::Call),
                    Family::Agents => (tr!("session.timeline.tracks.family.agents"), Kind::Agent),
                    Family::Of(by) => {
                        let agent = told.name(&told.spans[by]);
                        (tr!("session.timeline.tracks.of", agent = agent), Kind::Call)
                    }
                    Family::Waits => (tr!("session.timeline.tracks.family.waits"), Kind::Wait),
                    Family::Words => (tr!("session.timeline.tracks.family.signals"), Kind::Word),
                };
                Drawn {
                    key: format!("{:?}/{}", it.family, it.rank),
                    name,
                    rank: (it.many > 1).then_some(it.rank + 1),
                    kind,
                    depth: 0,
                    folds: None,
                    spans: it.spans.clone(),
                }
            };
            return laid.rows.iter().map(one).collect::<Vec<_>>();
        }
        let turned = turned.read();
        let is_a_turn = |it: &Branch| told.spans[it.span].kind == Kind::Turn;
        let last = laid.tree.iter().rposition(is_a_turn);
        let mut all = Vec::new();
        let mut hidden = 0;
        for (n, it) in laid.tree.iter().enumerate() {
            if n < hidden {
                continue;
            }
            let span = &told.spans[it.span];
            let is_open = turned.get(&span.id).copied();
            let is_open = is_open.unwrap_or(it.depth > 0 || Some(n) == last);
            if !is_open {
                hidden = n + 1 + it.under;
            }
            all.push(Drawn {
                key: span.id.clone(),
                name: told.name(span),
                rank: None,
                kind: span.kind,
                depth: it.depth,
                folds: (it.under > 0).then_some((it.under, is_open)),
                spans: vec![it.span],
            });
        }
        all
    });
    let earlier = move || drawn.with(|it| it.len().saturating_sub(more.get()));
    let shown = move || {
        let skip = earlier();
        drawn.with(|it| it[skip..].to_vec())
    };

    // One pulls the line with the pointer, and comes closer with two fingers.
    let grip = StoredValue::new(None::<Grip>);
    let dragged = StoredValue::new(false);
    let share = move |x: i32| {
        let Some(track) = track.get_untracked() else {
            return 0.5;
        };
        let place = track.get_bounding_client_rect();
        (f64::from(x) - place.left()) / place.width().max(1.0)
    };
    let begins = move |event: PointerEvent| {
        if event.pointer_type() == "mouse" && event.button() != 0 {
            return;
        }
        dragged.set_value(false);
        let at = (event.pointer_id(), share(event.client_x()));
        grip.update_value(|grip| {
            let mut fingers = grip.take().map(|it| it.fingers).unwrap_or_default();
            fingers.retain(|it| it.0 != at.0);
            fingers.push(at);
            fingers.truncate(2);
            *grip = Some(Grip {
                was: fingers.iter().map(|it| it.1).collect(),
                moved: fingers.len() > 1,
                view: line.view.get_untracked(),
                fingers,
            });
        });
    };
    let area = NodeRef::<html::Div>::new();
    let over = RwSignal::new(None::<Over>);
    let moves = move |event: PointerEvent| {
        let is_free = event.pointer_type() == "mouse" && event.buttons() == 0;
        let now_over = is_free.then(|| Over::of(&event)).flatten();
        if over.with_untracked(|it| *it != now_over) {
            over.set(now_over);
        }
        let now = share(event.client_x());
        let total = line.total();
        let to = grip.try_update_value(|grip| {
            let grip = grip.as_mut()?;
            grip.fingers
                .iter_mut()
                .find(|it| it.0 == event.pointer_id())?
                .1 = now;
            if let [one, two] = grip.fingers[..] {
                return Some(
                    grip.view
                        .pinched((grip.was[0], grip.was[1]), (one.1, two.1), total),
                );
            }
            let by = grip.was[0] - now;
            if !grip.moved && (by * wide.get_untracked()).abs() < STILL {
                return None;
            }
            grip.moved = true;
            Some(grip.view.moved(by, total))
        });
        if let Some(to) = to.flatten() {
            if !dragged.get_value() {
                dragged.set_value(true);
                if let Some(area) = area.get_untracked() {
                    let _ = area.set_pointer_capture(event.pointer_id());
                }
            }
            line.looks(to);
        }
    };
    let ends = move |event: PointerEvent| {
        grip.update_value(|grip| {
            let Some(it) = grip.as_mut() else { return };
            it.fingers.retain(|it| it.0 != event.pointer_id());
            match it.fingers.first() {
                None => *grip = None,
                Some(one) => {
                    (it.was, it.view) = (vec![one.1], line.view.get_untracked());
                }
            }
        });
    };
    let wheels = move |event: WheelEvent| {
        let (x, y) = (event.delta_x(), event.delta_y());
        if event.ctrl_key() || event.meta_key() {
            event.prevent_default();
            line.zooms((-y * 0.002).exp(), share(event.client_x()));
        } else if x.abs() > y.abs() || event.shift_key() {
            event.prevent_default();
            let by = if x.abs() > y.abs() { x } else { y };
            line.goes(by / width());
        }
    };
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.ctrl_key() || event.meta_key() || event.alt_key() {
            return;
        }
        let key = event.key();
        let walks = |along: isize, across: isize| {
            let all = drawn.get_untracked();
            line.laid.with_untracked(|laid| {
                let spans = &laid.told.spans;
                let chosen = line.chosen.get_untracked();
                let here = chosen.and_then(|id| {
                    let rank = laid.told.rank_of(&id)?;
                    let row = all.iter().position(|it| it.spans.contains(&rank))?;
                    let place = all[row].spans.iter().position(|it| *it == rank)?;
                    Some((row, place))
                });
                let Some((row, place)) = here else {
                    // The last thing that was asked.
                    let turn = all.iter().rev().find(|it| it.kind == Kind::Turn);
                    let rank = turn.or(all.first())?.spans.last()?;
                    return Some(spans[*rank].id.clone());
                };
                let row = row.checked_add_signed(across)?.min(all.len() - 1);
                let its = &all[row].spans;
                let rank = match across {
                    0 => {
                        let to = match along {
                            isize::MIN => 0,
                            isize::MAX => its.len() - 1,
                            by => place.checked_add_signed(by)?.min(its.len() - 1),
                        };
                        its[to]
                    }
                    _ => {
                        let at = spans[laid.told.rank_of(&line.chosen.get_untracked()?)?].from;
                        *its.iter().min_by_key(|it| (spans[**it].from - at).abs())?
                    }
                };
                Some(spans[rank].id.clone())
            })
        };
        let to = match key.as_str() {
            "w" | "W" => return (event.prevent_default(), line.zooms(CLOSER, 0.5)).1,
            "s" | "S" => return (event.prevent_default(), line.zooms(1.0 / CLOSER, 0.5)).1,
            "a" | "A" => return (event.prevent_default(), line.goes(-FURTHER)).1,
            "d" | "D" => return (event.prevent_default(), line.goes(FURTHER)).1,
            "0" => return (event.prevent_default(), line.mine.set(None)).1,
            "z" | "Z" => {
                if let Some(id) = line.chosen.get_untracked() {
                    event.prevent_default();
                    line.frames(&id);
                }
                return;
            }
            "Escape" => {
                if line.chosen.read_untracked().is_some() {
                    event.prevent_default();
                    event.stop_propagation();
                    line.chosen.set(None);
                }
                return;
            }
            "ArrowRight" => walks(1, 0),
            "ArrowLeft" => walks(-1, 0),
            "ArrowDown" => walks(0, 1),
            "ArrowUp" => walks(0, -1),
            "Home" => walks(isize::MIN, 0),
            "End" => walks(isize::MAX, 0),
            _ => return,
        };
        event.prevent_default();
        if let Some(to) = to {
            line.chooses(to);
        }
    };
    // The row of what one chose is on the screen.
    Effect::new(move |_| {
        let chosen = line.chosen.get();
        let Some(area) = area.get_untracked().filter(|_| chosen.is_some()) else {
            return;
        };
        request_animation_frame(move || {
            let row = area.query_selector(".po-times-row:has(.po-times-bar--chosen)");
            if let Some(row) = row.ok().flatten() {
                let how = web_sys::ScrollIntoViewOptions::new();
                how.set_block(web_sys::ScrollLogicalPosition::Nearest);
                row.scroll_into_view_with_scroll_into_view_options(&how);
            }
        });
    });

    let ruler = move || {
        let view = line.view.get();
        line.laid.with(|laid| {
            let (step, all) = ticks(&laid.axis, view, 74.0 / width());
            let one = |it: Tick| {
                let style = format!("left:{:.3}%", it.share * 100.0);
                view! { <span style=style>{since(it.since, step)}</span> }
            };
            all.into_iter()
                .filter(|it| it.share <= 0.94)
                .map(one)
                .collect_view()
        })
    };
    let gaps = move || {
        let view = line.view.get();
        line.laid.with(|laid| {
            let one = |gap: Gap| {
                let (from, to) = (view.share(gap.at), view.share(gap.at + gap.width));
                (to > 0.0 && from < 1.0).then(|| {
                    let style = format!(
                        "left:{:.3}%;width:{:.3}%",
                        from * 100.0,
                        (to - from) * 100.0
                    );
                    let says = tr!("session.timeline.idle", d = lasts(gap.ms / 1_000 * 1_000));
                    view! { <i class="po-times-gap" style=style title=says></i> }
                })
            };
            laid.axis.gaps().filter_map(one).collect_view()
        })
    };
    let row = move |key: String| {
        let it = Memo::new(move |before: Option<&Option<Drawn>>| {
            let now = drawn.with(|all| all.iter().find(|it| it.key == key).cloned());
            // It goes away: it is drawn as it was until then.
            now.or_else(|| before.cloned().flatten())
        });
        let name = move || {
            let it = it.read();
            let it = it.as_ref()?;
            let rank = it.rank.map(|it| view! { <i>{it}</i> });
            Some(view! { <bdi title=it.name.clone()>{it.name.clone()}</bdi>{rank} })
        };
        let folds = move || {
            let it = it.read();
            let (under, is_open) = it.as_ref()?.folds?;
            let key = it.as_ref()?.key.clone();
            let says = match is_open {
                true => tr!("session.timeline.trace.collapse"),
                false => tr!("session.timeline.trace.expand"),
            };
            let press = move |_| {
                turned.update(|all| {
                    all.insert(key.clone(), !is_open);
                });
            };
            Some(view! {
                <button type="button" class="po-times-fold" aria-expanded=is_open.to_string() aria-label=says title=format!("{under}") on:click=press>
                    {icon(lu::LuChevronRight)}</button>
            })
        };
        let style = move || {
            let it = it.read();
            let depth = it.as_ref().map_or(0, |it| it.depth.min(5));
            format!("--po-depth:{depth}")
        };
        let all = move || {
            let (view, now) = (line.view.get(), line.now.get());
            let laid = line.laid.get();
            let its = it.read();
            let its = its
                .as_ref()
                .map(|it| it.spans.as_slice())
                .unwrap_or_default();
            let its: Vec<usize> = its
                .iter()
                .copied()
                .filter(|it| *it < laid.told.spans.len())
                .collect();
            let drawn = bars(
                &its,
                &laid.told.spans,
                &laid.axis,
                view,
                now,
                SMALLEST / width(),
            );
            let one = |bar: Bar| view! { <OneBar bar=bar laid=laid.clone() line=line dragged=dragged width=width() /> };
            drawn.into_iter().map(one).collect_view()
        };
        view! {
            <div class="po-times-row" style=style><span class="po-times-name">{folds}{name}</span><div class="po-times-track">{all}</div></div>
        }
    };
    let help = match super::composer::is_touched() {
        true => tr!("session.timeline.tracks.helpTouch"),
        false => tr!("session.timeline.tracks.help"),
    };
    view! {
        <div class="po-times-area" tabindex="0" role="group" aria-label=move || match as_tree.get() {
            true => tr!("session.timeline.trace.label"),
            false => tr!("session.timeline.tracks.label"),
        } on:keydown=keys on:wheel=wheels>
            <div class="po-times-row po-times-ruler"><span class="po-times-name"></span><div node_ref=track class="po-times-track">{ruler}</div></div>
            <div node_ref=area class="po-times-rows" on:pointerdown=begins on:pointermove=moves on:pointerup=ends on:pointercancel=ends
                on:pointerleave=move |_| over.set(None)>
                <div class="po-times-gaps"><span></span><div>{gaps}</div></div>
                <Show when=move || { earlier() > 0 }>
                    <button type="button" class="po-link po-times-earlier" on:click=move |_| more.update(|it| *it += ROWS)>
                        {move || tr!("session.timeline.earlier", n = earlier())}</button>
                </Show>
                <For each=shown key=|it| it.key.clone() let(it)>{row(it.key)}</For>
            </div>
        </div>
        {move || over.get().and_then(|it| it.says(line))}
        <p class="po-times-help">{help}</p>
    }
}

/// A bar, or several that are too small to be told apart: pressed, those come closer.
#[component]
fn OneBar(
    bar: Bar,
    laid: Arc<Laid>,
    line: Line,
    dragged: StoredValue<bool>,
    width: f64,
) -> impl IntoView {
    let it = &laid.told.spans[bar.span];
    let (from, to) = (bar.from.max(-0.02), bar.to.min(1.02));
    let points = (to - from) * width;
    let is_mark = points < SMALLEST;
    let style = match is_mark {
        true => format!("left:{:.3}%", (from + to) * 50.0),
        false => format!(
            "left:{:.3}%;width:{:.3}%",
            from * 100.0,
            (to - from) * 100.0
        ),
    };
    let kind = match (it.kind, it.state) {
        (Kind::Turn, _) => "turn",
        (Kind::Call, _) => "call",
        (Kind::Agent, _) => "agent",
        (Kind::Wait, _) => "wait",
        (Kind::Word, State::Wrong) => "wrong",
        (Kind::Word, _) => "word",
    };
    let state = match it.state {
        State::Runs => " po-times-bar--runs",
        State::Waits => " po-times-bar--waits",
        State::Wrong if it.kind != Kind::Word => " po-times-bar--failed",
        State::Cut | State::Unknown => " po-times-bar--cut",
        _ => "",
    };
    let mark = if is_mark { " po-times-bar--mark" } else { "" };
    let class = format!("po-times-bar po-times-bar--{kind}{state}{mark}");
    let name = laid.told.name(it);
    let whole = match bar.many {
        1 => laid.told.whole(it, line.now.get_untracked()),
        n => tr!("front.chat.times.several", count = n),
    };
    let id = StoredValue::new(it.id.clone());
    let is_chosen = move || {
        bar.many == 1
            && line
                .chosen
                .with(|it| it.as_deref() == Some(&*id.get_value()))
    };
    let press = move |_| {
        if dragged.get_value() {
            return;
        }
        match bar.many {
            1 => line.chosen.set(Some(id.get_value())),
            _ => {
                let view = line.view.get_untracked();
                let at = |share: f64| view.from + share * view.width();
                line.looks(View::around(at(bar.from), at(bar.to), line.total()));
            }
        }
    };
    let frames = move |_| {
        if bar.many == 1 {
            line.frames(&id.get_value());
        }
    };
    let says = (points >= SAYS).then(|| view! { <span>{name}</span> });
    let many = (bar.many > 1 && points >= 20.0).then(|| view! { <span>{bar.many}</span> });
    view! {
        <button type="button" tabindex="-1" class=class class:po-times-bar--chosen=is_chosen class:po-times-bar--many={bar.many > 1} style=style
            data-span=id.get_value() data-many=bar.many aria-label=whole aria-pressed=move || is_chosen().to_string() on:click=press on:dblclick=frames>{many}{says}</button>
    }
}

/// How long it took by itself: without what it caused.
fn own_time(spans: &[Span], it: &Span, now: i64) -> i64 {
    let its = spans
        .iter()
        .filter(|one| one.parent.as_deref() == Some(&it.id));
    let mut its: Vec<_> = its
        .filter(|one| one.kind != Kind::Word)
        .map(|one| (one.from.max(it.from), one.end(now).min(it.end(now))))
        .filter(|(from, to)| from < to)
        .collect();
    its.sort_unstable();
    let (mut taken, mut until) = (0, it.from);
    for (from, to) in its {
        taken += (to - from.max(until)).max(0);
        until = until.max(to);
    }
    it.end(now) - it.from - taken
}

/// What one asked about. It is not drawn again while the time goes: one reads it.
#[derive(Clone, PartialEq)]
struct Chosen {
    it: Span,
    name: String,
    /// The conversation that it is, and the one that it was said in when it is not this one.
    talk: Option<Uuid>,
    of: Option<Uuid>,
    /// What caused it, the first cause first.
    by: Vec<(String, String)>,
    /// What it did is there.
    is_known: bool,
}

impl Chosen {
    fn of(line: Line) -> Option<Self> {
        /// An agent of an agent of an agent.
        const MOST: usize = 8;
        let chosen = line.chosen.get()?;
        let laid = line.laid.get();
        let told = &laid.told;
        let it = told.spans[told.rank_of(&chosen)?].clone();
        let mut by = Vec::new();
        let mut next = it.parent.clone();
        while let Some(rank) = next
            .filter(|_| by.len() < MOST)
            .and_then(|it| told.rank_of(&it))
        {
            let one = &told.spans[rank];
            by.push((one.id.clone(), told.name(one)));
            next = one.parent.clone();
        }
        by.reverse();
        let is_its_own = |one: &Span| one.parent.as_deref() == Some(&it.id);
        Some(Self {
            name: told.name(&it),
            talk: told.talks.get(&it.id).map(|it| it.0),
            of: told.of.get(&it.id).copied(),
            is_known: told.spans.iter().any(is_its_own),
            by,
            it,
        })
    }
}

/// What it was given, what it gave, and the way to where it was said.
#[component]
fn About(line: Line, heard: Heard, place: Place, again: Callback<()>) -> impl IntoView {
    let (chat, notices) = (Chat::using(), use_notices());
    let chosen = Memo::new(move |_| Chosen::of(line));
    let fact = |name: String, says: String| view! { <div><dt>{name}</dt><dd>{says}</dd></div> };
    let facts = move || {
        let Chosen { it, .. } = chosen.get()?;
        let laid = line.laid.get();
        let now = line.now.get();
        let (ms, own) = (it.end(now) - it.from, own_time(&laid.told.spans, &it, now));
        // When, and how long after the first thing.
        let at = |time: i64| format!("{} ({})", clock(time), since(time - laid.axis.first(), 1));
        let runs_on = [it.engine.as_deref().map(engine::name_of), it.model.clone()];
        let runs_on = runs_on
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" · ");
        let end = match it.to {
            Some(to) => at(to),
            None if it.is_open() => tr!("session.timeline.trace.detail.running"),
            None => "—".to_string(),
        };
        Some(view! {
            <dl>
                {(ms > 0).then(|| fact(tr!("session.timeline.trace.detail.total"), lasts(ms)))}
                {(own != ms && own >= 0).then(|| fact(tr!("session.timeline.trace.detail.self"), lasts(own)))}
                {fact(tr!("session.timeline.trace.detail.start"), at(it.from))}
                {(ms > 0 || it.is_open()).then(|| fact(tr!("session.timeline.trace.detail.end"), end))}
                {(!runs_on.is_empty()).then(|| fact(tr!("session.timeline.trace.detail.model"), runs_on))}
            </dl>
        })
    };
    let about = move || {
        let Chosen {
            it,
            name,
            talk,
            of,
            by,
            is_known,
        } = chosen.get()?;
        let is_a_talk = it.call.is_none() && talk.is_some();
        let text = |name: String, says: Option<String>| {
            says.map(|says| view! { <section><h4>{name}</h4><pre dir="auto" tabindex="0">{says}</pre></section> })
        };
        let given = tr!("session.timeline.trace.detail.input");
        let gave = match it.label {
            Label::Outage(_) => tr!("session.timeline.trace.detail.cause"),
            _ => tr!("session.timeline.trace.detail.output"),
        };
        let ran = match it.ran {
            Ran::Refused => Some(tr!("session.timeline.trace.detail.notRun")),
            Ran::Unseen => Some(tr!("session.timeline.trace.detail.runUnseen")),
            _ => None,
        };
        let by = (!by.is_empty()).then(|| {
            let one = |(id, name): (String, String)| {
                let title = name.clone();
                view! { <button type="button" class="po-link" title=title on:click=move |_| line.chooses(id.clone())><bdi>{name}</bdi></button>{icon(lu::LuChevronRight)} }
            };
            view! { <p class="po-times-by" role="group" aria-label=tr!("front.chat.times.by")>{by.into_iter().map(one).collect_view()}</p> }
        });
        let leads = {
            let (call, from, kind) = (it.call.clone(), it.from, it.kind);
            let words = match &it.label {
                Label::Asked(said) => said.clone(),
                _ => String::new(),
            };
            move |_| {
                chat.leaves_narrow_aside();
                let to = Sought {
                    at: from,
                    voice: if kind == Kind::Turn {
                        Voice::Person
                    } else {
                        Voice::Assistant
                    },
                    words: words.clone(),
                };
                if let Some(of) = of {
                    return chat.opens_at(of, to);
                }
                if let Some(call) = call.clone().filter(|it| heard.has(it)) {
                    return heard.shows_it(call);
                }
                leptos::task::spawn_local(async move {
                    if let Err(why) = heard.goes_to(to).await {
                        notices.failed(why.said());
                    }
                });
            }
        };
        let reads = RwSignal::new(false);
        let unfolds = move |talk: Uuid| {
            reads.set(true);
            leptos::task::spawn_local(async move {
                if let Err(why) = opens(place, talk, again).await {
                    notices.failed(why.said());
                }
                reads.try_set(false);
            });
        };
        let id = it.id.clone();
        let lasted = it.is_open() || it.end(0) > it.from;
        Some(view! {
            <section class="po-times-about" aria-label=tr!("session.timeline.trace.detail.title")>
                {by}
                <header>{icon(drawing_of(&it))}<p aria-live="polite"><b dir="auto">{name}</b><small>{kind_of(&it, is_a_talk)}" · "{state_of(it.state)}</small></p>
                    <button type="button" class="po-icon-button" aria-label=tr!("session.timeline.trace.detail.close") title=tr!("session.timeline.trace.detail.close")
                        on:click=move |_| line.chosen.set(None)>{icon(lu::LuX)}</button></header>
                {ran.map(|says| view! { <p class="po-low">{says}</p> })}
                {facts}
                <p class="po-times-does">
                    {(!is_a_talk).then(|| view! { <button type="button" class="vw-bouton" on:click=leads>{icon(lu::LuCornerRightUp)}{tr!("session.timeline.trace.detail.goTo")}</button> })}
                    {talk.map(|talk| view! {
                        <button type="button" class="vw-bouton" on:click=move |_| { chat.opens(talk); chat.leaves_narrow_aside(); }>{icon(lu::LuMessageSquare)}{tr!("session.timeline.trace.detail.openSession")}</button>
                    })}
                    {talk.filter(|_| !is_known).map(|talk| view! {
                        <button type="button" class="vw-bouton" disabled=reads on:click=move |_| unfolds(talk)>{icon(lu::LuListTree)}{tr!("front.chat.times.unfold")}</button>
                    })}
                    {lasted.then(|| view! { <button type="button" class="vw-bouton" on:click=move |_| line.frames(&id)>{icon(lu::LuZoomIn)}{tr!("session.timeline.trace.detail.zoom")}</button> })}
                </p>
                {text(given, it.given.clone())}
                {text(gave, it.gave.clone())}
            </section>
        })
    };
    view! { {about} }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_time_is_as_short_as_its_steps_let_it_be() {
        for (ms, step, says) in [
            (250, 50, "250 ms"),
            (1_250, 100, "1.2 s"),
            (12_000, 2_000, "12 s"),
            (125_000, 5_000, "2:05"),
            (300_000, 60_000, "5 min"),
            (3_725_000, 5_000, "1:02:05"),
            (7_500_000, 300_000, "2 h 05"),
        ] {
            assert_eq!(since(ms, step), says);
        }
    }

    #[test]
    fn its_own_time_is_without_what_it_caused() {
        let said = [
            json!({"type": "user_message", "content": "a", "created_at": 10.0}),
            json!({"type": "tool_use", "id": "x", "tool": "Bash", "input": {}, "created_at": 12.0}),
            json!({"type": "tool_use", "id": "y", "tool": "Bash", "input": {}, "created_at": 13.0}),
            json!({"type": "tool_result", "id": "x", "result": "", "created_at": 15.0}),
            json!({"type": "tool_result", "id": "y", "result": "", "created_at": 16.0}),
            json!({"type": "result", "created_at": 20.0}),
        ];
        let said: Vec<HistoryEvent> = said
            .into_iter()
            .map(|it| serde_json::from_value(it).unwrap())
            .collect();
        let all = spans(said.iter(), false);
        // Ten seconds, of which two calls took four: they went on together for two of them.
        assert_eq!(own_time(&all, &all[0], 0), 6_000);
        assert_eq!(own_time(&all, &all[1], 0), 3_000);
    }

    #[test]
    fn what_another_conversation_did_is_under_it() {
        let said = [
            json!({"type": "user_message", "content": "a", "created_at": 10.0, "seq": 1}),
            json!({"type": "tool_use", "id": "x", "tool": "Agent", "input": {}, "created_at": 12.0, "seq": 2}),
            json!({"type": "tool_use", "id": "y", "tool": "Bash", "input": {}, "parent_tool_use_id": "x", "created_at": 13.0, "seq": 3}),
        ];
        let said: Vec<HistoryEvent> = said
            .into_iter()
            .map(|it| serde_json::from_value(it).unwrap())
            .collect();
        let talk = Uuid::nil();
        let all = of_another("call", talk, &said);
        let of = |n: usize| (all[n].id.clone(), all[n].parent.clone().unwrap());
        assert_eq!(all.len(), 2);
        assert_eq!(of(0), (format!("{talk}/x"), "call".to_string()));
        assert_eq!(of(1), (format!("{talk}/y"), format!("{talk}/x")));
    }
}
