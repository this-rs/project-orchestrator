//! All the conversations that come from the same one: what each does, what it cost, and all of them together. One goes from
//! the one to the other there, and stops one with all that it opened.

use std::collections::HashSet;

use gloo_net::http::Method;
use gloo_timers::callback::Interval;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{ActivitySeen, Branch, ConversationSeen, Interrupted};
use po_contract::events::EntityType;
use uuid::Uuid;

use super::doing::doing;
use super::piece::lasts;
use super::row::short_model;
use super::{Chat, at, bare, engine};
use crate::api;
use crate::live;
use crate::reading::{Answer, Reading, reading};
use crate::ui::{Confirm, RowsToCome, Sheet, TryAgain, icon, use_notices};
use crate::{tr, trn};

/// The program of the server: a conversation that names no engine runs on it.
const ITSELF: &str = "claude-code";
/// Deeper than this, one more level would leave no place for a name.
const DEEPEST: usize = 5;

fn is_at_work(it: &ActivitySeen) -> bool {
    it.streaming
}

fn works(it: &Branch) -> bool {
    it.activity.as_ref().is_some_and(is_at_work)
}

/// One of them, where it is among the others.
#[derive(Debug, Clone, PartialEq)]
struct Placed {
    it: Branch,
    depth: usize,
    /// So many come from it, however far; and so many of those, itself too, are at work.
    under: usize,
    live: usize,
    /// Those that it comes from, in the tree.
    elders: Vec<Uuid>,
}

/// Each one after the one that opened it. The first one is at the top, whatever it comes from.
fn placed(all: &[Branch]) -> Vec<Placed> {
    fn put(all: &[Branch], at: usize, elders: &[Uuid], out: &mut Vec<Placed>) -> (usize, usize) {
        let it = &all[at];
        let here = out.len();
        out.push(Placed {
            it: it.clone(),
            depth: elders.len(),
            under: 0,
            live: 0,
            elders: elders.to_vec(),
        });
        let mut line = elders.to_vec();
        line.push(it.session_id);
        let (mut under, mut live) = (0, usize::from(works(it)));
        for (child, one) in all.iter().enumerate() {
            let is_its_own = one.parent_session_id == Some(it.session_id);
            if child != at && is_its_own && !line.contains(&one.session_id) {
                let (its, at_work) = put(all, child, &line, out);
                under += its + 1;
                live += at_work;
            }
        }
        (out[here].under, out[here].live) = (under, live);
        (under, live)
    }
    let mut out = Vec::with_capacity(all.len());
    if !all.is_empty() {
        put(all, 0, &[], &mut out);
    }
    out
}

/// What several cost. `false`: one of them does not say, and it cost that at least.
fn sum<'a>(all: impl Iterator<Item = &'a Branch>) -> Option<(f64, bool)> {
    let (mut usd, mut known, mut is_whole) = (0.0, false, true);
    for it in all {
        match it.cost_usd {
            Some(its) => (usd, known) = (usd + its, true),
            None => is_whole = false,
        }
    }
    known.then_some((usd, is_whole))
}

fn dollars((usd, is_whole): (f64, bool)) -> String {
    let least = if is_whole { "" } else { "≥ " };
    match usd {
        usd if usd > 0.0 && usd < 0.01 => format!("{least}${usd:.4}"),
        usd => format!("{least}${usd:.2}"),
    }
}

/// By engine and by model: how many, and what they cost. The one that cost the most is first.
fn by_model(all: &[Branch]) -> Vec<(String, String, usize, Option<(f64, bool)>)> {
    let of = |it: &Branch| {
        let engine = it.provider_id.clone().unwrap_or_else(|| ITSELF.to_string());
        (engine, it.model.clone().unwrap_or_default())
    };
    let mut kinds: Vec<(String, String)> = Vec::new();
    for it in all {
        let kind = of(it);
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    let row = |kind: (String, String)| {
        let its: Vec<_> = all.iter().filter(|it| of(it) == kind).collect();
        let costs = sum(its.iter().copied());
        (kind.0, kind.1, its.len(), costs)
    };
    let mut rows: Vec<_> = kinds.into_iter().map(row).collect();
    let usd = |it: &Option<(f64, bool)>| it.map_or(0.0, |it| it.0);
    rows.sort_by(|a, b| usd(&b.3).total_cmp(&usd(&a.3)));
    rows
}

/// Whether there is a tree to look at: it opened some, or another one opened it.
pub fn has_one(it: &ConversationSeen) -> bool {
    let by = it.spawned_by.as_ref();
    it.children > 0 || by.is_some_and(|by| by.parent_session_id.is_some())
}

/// From the first of them, and not from the one that is read: its brothers are there too.
fn read(id: Uuid, first: Reading<Vec<(Uuid, String)>>) -> Reading<Vec<Branch>> {
    const EVERY_MS: u32 = 5_000;
    let live = live::using();
    let top = Memo::new(move |_| match &*first.state.read() {
        Answer::Waiting => None,
        Answer::Ready(all) => Some(all.first().map_or(id, |it| it.0)),
        Answer::Failed(_) => Some(id),
    });
    let all = reading(move || {
        live.follow(EntityType::ChatSession);
        let top = top.get();
        async move {
            match top {
                None => std::future::pending().await,
                Some(top) => api::get::<Vec<Branch>>(&format!("{}/tree", at(top))).await,
            }
        }
    });
    let runs = Memo::new(move |_| all.ready().is_some_and(|all| all.iter().any(works)));
    let asks = StoredValue::new_local(None::<Interval>);
    Effect::new(move |_| {
        asks.set_value(runs.get().then(|| {
            Interval::new(EVERY_MS, move || {
                if !document().hidden() {
                    all.again();
                }
            })
        }));
    });
    all
}

#[component]
pub fn Tree(id: Uuid, elders: Reading<Vec<(Uuid, String)>>) -> impl IntoView {
    let all = read(id, elders);
    let nodes = Memo::new(move |_| placed(&all.ready().unwrap_or_default()));
    let folded = RwSignal::new(HashSet::<Uuid>::new());
    let shown = move || {
        let folded = folded.read();
        let is_there = |it: &Placed| !it.elders.iter().any(|it| folded.contains(it));
        nodes.get().into_iter().filter(is_there).collect::<Vec<_>>()
    };
    let body = move || match &*all.state.read() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why.clone() again=again /> }
                .into_any()
        }
        Answer::Ready(them) => {
            let sums = (them.len() > 1).then(|| view! { <Sums all=them.clone() /> });
            view! {
                {sums}
                <ul class="po-tree">
                    <For each=shown key=|it| serde_json::to_string(&it.it).unwrap_or_default() + &format!("{}-{}", it.under, it.live) let(it)>
                        <Node it=it here=id folded=folded on_stop=Callback::new(move |()| all.again()) />
                    </For>
                </ul>
            }
            .into_any()
        }
    };
    view! { {body} }
}

/// What they cost together, by what they run on.
#[component]
fn Sums(all: Vec<Branch>) -> impl IntoView {
    let nodes = placed(&all);
    let whole = nodes.first().and_then(|it| it.it.subtree_cost_usd);
    let whole = whole.map(|usd| (usd, true)).or_else(|| sum(all.iter()));
    let unknown = || tr!("siteChat.discussions.unknown");
    let deep = nodes.iter().map(|it| it.depth).max().unwrap_or(0);
    let live = nodes
        .iter()
        .filter(|it| it.depth == 1 && works(&it.it))
        .count();
    let first = all.first();
    let limits = [
        first
            .and_then(|it| it.max_depth)
            .map(|max| tr!("siteChat.discussions.depth", depth = deep, max = max)),
        first
            .and_then(|it| it.max_children)
            .map(|max| tr!("siteChat.discussions.children", live = live, max = max)),
    ];
    let limits = limits.into_iter().flatten().collect::<Vec<_>>().join(" · ");
    let row = |(engine, model, many, costs): (String, String, usize, Option<(f64, bool)>)| {
        let model = (!model.is_empty()).then(|| short_model(&model).to_string());
        view! {
            <tr><th scope="row">{move || engine::name_of(&engine)}{model.map(|it| view! { <small>{it}</small> })}</th>
                <td>{many}</td><td>{costs.map_or_else(unknown, dollars)}</td></tr>
        }
    };
    view! {
        <section class="po-tree-sums">
            <p><span>{tr!("siteChat.discussions.treeCost")}</span><b>{whole.map_or_else(unknown, dollars)}</b></p>
            {(!limits.is_empty()).then(|| view! { <p class="po-low">{limits}</p> })}
            <table>
                <caption class="po-unseen">{tr!("siteChat.discussions.tableCaption")}</caption>
                <thead><tr><th scope="col">{tr!("siteChat.discussions.colProvider")}</th><th scope="col">{tr!("siteChat.discussions.colSessions")}</th>
                    <th scope="col">{tr!("siteChat.discussions.colCost")}</th></tr></thead>
                <tbody>{by_model(&all).into_iter().map(row).collect_view()}</tbody>
            </table>
        </section>
    }
}

#[component]
fn Node(
    it: Placed,
    here: Uuid,
    folded: RwSignal<HashSet<Uuid>>,
    on_stop: Callback<()>,
) -> impl IntoView {
    let (chat, notices) = (Chat::using(), use_notices());
    let Placed {
        it,
        depth,
        under,
        live,
        ..
    } = it;
    let id = it.session_id;
    let named = it
        .title
        .as_deref()
        .map(str::trim)
        .filter(|it| !it.is_empty());
    let named = named.map_or_else(|| tr!("siteRest.discussion.untitled"), bare);
    let is_folded = Memo::new(move |_| folded.read().contains(&id));
    let folds = move |_| {
        folded.update(|all| {
            if !all.remove(&id) {
                all.insert(id);
            }
        });
    };
    let does = it.activity.as_ref().and_then(doing);
    let state = match does {
        Some(does) => view! { <span class=format!("po-doing {}", does.tone.class()) title=does.whole><i class="po-dot" class:po-dot--works=does.moves></i>{does.says}</span> }.into_any(),
        None => view! { <span class="po-tree-over">{tr!("siteRest.discussion.status.completed")}</span> }.into_any(),
    };
    let time = it.created_at.zip(it.updated_at);
    let time = time.map(|(from, to)| (to - from).num_milliseconds());
    let time = time
        .filter(|it| *it >= 1_000)
        .map(|ms| lasts(ms / 1_000 * 1_000));
    let engine = it.provider_id.clone().unwrap_or_else(|| ITSELF.to_string());
    let model = it.model.as_deref().map(|it| short_model(it).to_string());
    let with_its_own = it.subtree_cost_usd.filter(|_| under > 0);
    let with_its_own = with_its_own.map(|usd| {
        let usd = dollars((usd, true));
        let label = tr!("siteRest.discussion.subtreeCost", value = usd);
        view! { <span title=label.clone() aria-label=label>"Σ "{usd}</span> }
    });
    let asked = RwSignal::new(false);
    let busy = RwSignal::new(false);
    let stops = move || {
        asked.set(false);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let with = serde_json::json!({"scope": "turn_and_tools", "cascade": true});
            let path = format!("{}/interrupt", at(id));
            let said = api::write::<Interrupted>(Method::POST, &path, &with).await;
            busy.try_set(false);
            match said {
                Ok(it) => {
                    let (stopped, total) = match it.cascade {
                        Some(all) => (all.stopped, all.total),
                        None => (usize::from(it.delivered), live),
                    };
                    let says = tr!(
                        "siteChat.discussions.stoppedReport",
                        stopped = stopped,
                        total = total
                    );
                    if stopped >= total {
                        notices.done(says)
                    } else {
                        notices.but(says)
                    }
                    on_stop.run(());
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let stop = (live > 0).then(|| {
        let action = match live {
            1 => tr!("siteChat.discussions.stop"),
            _ => tr!("siteChat.discussions.stopSubtree"),
        };
        let label = tr!("siteChat.discussions.stopAria", action = action, name = named);
        let press = move |_| if live > 1 { asked.set(true) } else { stops() };
        view! {
            <button type="button" class="po-icon-button po-icon-button--danger" disabled=busy aria-label=label.clone() title=label
                on:click=press>{icon(lu::LuSquare)}</button>
        }
    });
    let sure = Confirm {
        title: tr!("siteChat.discussions.stopSubtree"),
        what_happens: trn!(
            "siteChat.discussions.confirmStop.one",
            "siteChat.discussions.confirmStop.other",
            live
        ),
    };
    let sure = StoredValue::new((sure.title, sure.what_happens));
    let close = Callback::new(move |()| asked.set(false));
    let style = format!("--po-depth: {}", depth.min(DEEPEST));
    let label = move || match is_folded.get() {
        true => tr!("siteRest.discussion.expand"),
        false => tr!("siteRest.discussion.collapse"),
    };
    view! {
        <li class="po-tree-one" class:po-tree-one--here=id == here style=style>
            {match under {
                0 => view! { <span class="po-tree-leaf"></span> }.into_any(),
                _ => view! {
                    <button type="button" class="po-tree-fold" aria-expanded=move || (!is_folded.get()).to_string() aria-label=label title=label
                        on:click=folds>{icon(lu::LuChevronRight)}</button>
                }.into_any(),
            }}
            <button type="button" class="po-tree-name" title=named.clone() aria-current=(id == here).then_some("true")
                on:click=move |_| { chat.opens(id); chat.leaves_narrow_aside(); }>
                <bdi>{named.clone()}</bdi>
                <span class="po-tree-facts">
                    {state}
                    {it.message_count.map(|n| view! { <span>{trn!("siteRest.discussion.messages.one", "siteRest.discussion.messages.other", n)}</span> })}
                    {time.map(|it| view! { <span>{it}</span> })}
                    <span>{move || engine::name_of(&engine)}{model.map(|it| format!(" · {it}"))}</span>
                    {it.cost_usd.map(|usd| view! { <span>{dollars((usd, true))}</span> })}
                    {with_its_own}
                </span>
            </button>
            {stop}
        </li>
        <Show when=move || asked.get()>
            <Sheet title=sure.with_value(|it| it.0.clone()) on_close=close actions=move || view! {
                <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
                <button type="button" class="vw-bouton vw-bouton--danger" on:click=move |_| stops()>{tr!("siteChat.discussions.stopAll")}</button>
            }><p class="po-sheet-text">{sure.with_value(|it| it.1.clone())}</p></Sheet>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn branch(id: u128, parent: Option<u128>, streaming: bool, cost: Option<f64>) -> Branch {
        let said = json!({
            "session_id": Uuid::from_u128(id), "parent_session_id": parent.map(Uuid::from_u128), "cost_usd": cost,
            "activity": {"live": true, "streaming": streaming}, "model": if id > 2 { "small" } else { "large" },
        });
        serde_json::from_value(said).unwrap()
    }

    #[test]
    fn each_comes_after_the_one_that_opened_it() {
        let all = [
            branch(1, Some(99), false, None),
            branch(2, Some(1), false, None),
            branch(3, Some(1), true, None),
            branch(4, Some(2), true, None),
        ];
        let said: Vec<_> = placed(&all)
            .iter()
            .map(|it| (it.it.session_id.as_u128(), it.depth, it.under, it.live))
            .collect();
        assert_eq!(
            said,
            [(1, 0, 3, 2), (2, 1, 1, 1), (4, 2, 0, 1), (3, 1, 0, 1)]
        );
        assert!(placed(&[]).is_empty());
        // Two that say that they opened each other do not go round.
        let round = [
            branch(1, Some(2), false, None),
            branch(2, Some(1), false, None),
        ];
        assert_eq!(placed(&round).len(), 2);
    }

    #[test]
    fn what_is_not_known_is_not_nothing() {
        let all = [
            branch(1, None, false, Some(0.2)),
            branch(3, Some(1), false, Some(1.0)),
            branch(4, Some(1), false, None),
        ];
        assert_eq!(sum(all.iter()).map(dollars).as_deref(), Some("≥ $1.20"));
        assert_eq!(sum(all[2..].iter()), None);
        assert_eq!(dollars((0.004, true)), "$0.0040");
        let rows = by_model(&all);
        assert_eq!((rows[0].1.as_str(), rows[0].2), ("small", 2));
        assert_eq!(rows[1].3.map(dollars).as_deref(), Some("$0.20"));
    }
}
