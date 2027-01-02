//! Stopping what runs beside the turns, or the tools of the turn, and not the turn.
//!
//! What is sent is a signal, once: nothing sends it again by itself, since what did not answer in time may have been done,
//! and the tools that began since would be stopped too. What came of it stays on the screen until the thing is over.

use std::collections::{BTreeMap, BTreeSet};

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{ConversationSeen, Cut, Interrupted};
use serde_json::json;
use uuid::Uuid;

use super::around::{One, Who};
use super::at;
use super::beside::now_ms;
use super::heard::Heard;
use super::piece::lasts;
use crate::api::{self, Failure};
use crate::reading::Reading;
use crate::ui::{Sheet, icon};
use crate::{tr, trn};

#[derive(Debug, Clone, PartialEq)]
pub enum Stop {
    Sent,
    /// What came of it, and whether the signal went.
    Told {
        says: String,
        went: bool,
    },
}

#[derive(Clone, Copy)]
pub struct Stops {
    id: Uuid,
    pub each: RwSignal<BTreeMap<String, Stop>>,
    /// All the tools, at once.
    pub tools: RwSignal<Option<Stop>>,
    /// The engine can stop the tools, and leave the turn.
    pub can: Memo<bool>,
    /// One chooses which ones.
    pub chooses: RwSignal<bool>,
}

fn why(failure: &Failure) -> String {
    match failure {
        Failure::Refused { status: 401, .. } => {
            tr!("chatA-activity.cancel.unauthenticatedNotice")
        }
        Failure::Refused { status: 403, .. } => tr!("chatA-activity.cancel.forbiddenNotice"),
        // The server that runs it did not answer: nobody knows, and it is not « already over ».
        Failure::Refused { status: 409, .. } => tr!("chatA-activity.cancelAll.ownerUnreachable"),
        Failure::Refused { status: 422, .. } => tr!("chatA-activity.cancel.taskRefusedNotice"),
        Failure::Refused { status: 504, .. } | Failure::Late => {
            tr!("chatA-activity.cancel.timeoutNotice")
        }
        _ => tr!("chatA-activity.cancel.unknownNotice"),
    }
}

fn told(answer: Result<Cut, Failure>) -> Stop {
    let (says, went) = match answer {
        Err(failure) => (why(&failure), false),
        Ok(Cut { capped: true, .. }) => (tr!("chatA-activity.cancelAll.capped"), false),
        Ok(cut) if cut.killed_pids.is_empty() => (tr!("chatA-activity.bar.noPid"), false),
        Ok(cut) => {
            let says = trn!(
                "chatA-activity.bar.stoppedOne",
                "chatA-activity.bar.stoppedMany",
                cut.killed_pids.len()
            );
            (says, true)
        }
    };
    Stop::Told { says, went }
}

impl Stops {
    pub fn new(id: Uuid, heard: Heard, seen: Reading<ConversationSeen>) -> Self {
        let can = Memo::new(move |_| {
            let standing = heard.standing.read();
            let now = standing.capabilities.as_ref().and_then(|it| it.tool_cancel);
            now.or_else(|| seen.ready()?.runs.capabilities?.tool_cancel) == Some(true)
        });
        Self {
            id,
            can,
            chooses: RwSignal::new(false),
            each: RwSignal::new(BTreeMap::new()),
            tools: RwSignal::new(None),
        }
    }

    pub fn is_sent(self, one: &str) -> bool {
        self.each.with(|all| all.get(one) == Some(&Stop::Sent))
    }

    /// Those that are over say nothing more.
    pub fn forgets(self, all: &[One]) {
        let is_over = |id: &String| !all.iter().any(|it| it.id == *id);
        if self.each.with_untracked(|each| each.keys().any(is_over)) {
            self.each.update(|each| each.retain(|id, _| !is_over(id)));
        }
        if all.is_empty()
            && self
                .tools
                .with_untracked(|it| matches!(it, Some(Stop::Told { went: true, .. })))
        {
            self.tools.set(None);
        }
    }

    /// One of them: a command, a monitor, or a conversation that this one opened.
    pub fn one(self, it: &One) {
        let (id, run) = (it.id.clone(), it.run);
        if self
            .each
            .with_untracked(|all| all.get(&id) == Some(&Stop::Sent))
        {
            return;
        }
        self.each.update(|all| {
            all.insert(id.clone(), Stop::Sent);
        });
        let of = at(self.id);
        leptos::task::spawn_local(async move {
            let stop = match run {
                Some(run) => {
                    let path = format!("{}/interrupt", at(run));
                    let said = api::write::<Interrupted>(Method::POST, &path, &json!({})).await;
                    match said {
                        // It ends, and is no more in the list: there is nothing to say.
                        Ok(it) if it.delivered => None,
                        Ok(_) => Some(Stop::Told {
                            says: tr!("front.chat.nothingStopped"),
                            went: false,
                        }),
                        Err(failure) => Some(Stop::Told {
                            says: why(&failure),
                            went: false,
                        }),
                    }
                }
                None => {
                    let task = String::from(js_sys::encode_uri_component(&id));
                    let path = format!("{of}/cancel-task/{task}");
                    Some(told(api::write(Method::POST, &path, &json!({})).await))
                }
            };
            self.each.try_update(|all| match stop {
                Some(stop) => all.insert(id, stop),
                None => all.remove(&id),
            });
        });
    }

    /// The tools of the turn, those of the sub-agents, and what runs beside. The turn goes on.
    pub fn every(self) {
        if self.tools.with_untracked(|it| *it == Some(Stop::Sent)) {
            return;
        }
        self.tools.set(Some(Stop::Sent));
        let path = format!("{}/cancel-tools", at(self.id));
        leptos::task::spawn_local(async move {
            let stop = told(api::write(Method::POST, &path, &json!({})).await);
            self.tools.try_set(Some(stop));
        });
    }
}

/// So many minutes after it began, one is old.
const OLD_MIN: i64 = 10;

fn group_of(who: Who) -> (usize, String) {
    match who {
        Who::Agent | Who::Workflow => (0, tr!("chatA-activity.stopDialog.group.agent")),
        Who::Shell => (1, tr!("chatA-activity.stopDialog.group.background")),
        Who::Monitor => (2, tr!("chatA-activity.stopDialog.group.monitor")),
        Who::Run => (3, tr!("chatA-activity.stopDialog.group.other")),
    }
}

/// Which ones, or all of them. Nothing is sent before one says so.
#[component]
pub fn Choice(all: Memo<Vec<One>>, stops: Stops, on_close: Callback<()>) -> impl IntoView {
    let now = now_ms();
    let ticked = RwSignal::new(all.with_untracked(|all| {
        let all = all.iter().map(|it| it.id.clone());
        all.collect::<BTreeSet<_>>()
    }));
    // One that ended meanwhile is no more there.
    let chosen = Memo::new(move |_| {
        let ticked = ticked.read();
        let all = all.read();
        let all = all.iter().filter(|it| ticked.contains(&it.id));
        all.cloned().collect::<Vec<_>>()
    });
    let is_every = Memo::new(move |_| chosen.read().len() == all.read().len());
    let out = move || chosen.read().iter().filter(|it| !it.stops()).count();
    let keeps = move |keep: Callback<One, bool>| {
        ticked.set(all.with_untracked(|all| {
            let all = all.iter().filter(|it| !keep.run((*it).clone()));
            all.map(|it| it.id.clone()).collect()
        }));
    };
    let quick = move |says: String, title: Option<String>, keep: Callback<One, bool>| {
        view! { <button type="button" class="vw-bouton vw-bouton--petit" title=title on:click=move |_| keeps(keep)>{says}</button> }
    };
    let of = move |rank: usize| move |it: One| group_of(it.who).0 == rank;
    let has = move |rank: usize| all.with_untracked(|all| all.iter().cloned().any(of(rank)));
    let is_young = move |it: One| it.began.is_none_or(|at| now - at < OLD_MIN * 60_000);
    let quicks = move || {
        view! {
            <p class="po-stop-quick" role="group" aria-label=tr!("chatA-activity.stopDialog.quick.label")>
                {quick(tr!("chatA-activity.stopDialog.quick.all"), None, Callback::new(|_| false))}
                {quick(tr!("chatA-activity.stopDialog.quick.none"), None, Callback::new(|_| true))}
                {quick(tr!("chatA-activity.stopDialog.quick.onlyOld"), Some(tr!("chatA-activity.stopDialog.quick.onlyOldHint", minutes = OLD_MIN)), Callback::new(is_young))}
                {has(1).then(|| quick(tr!("chatA-activity.stopDialog.quick.keepBackground"), None, Callback::new(of(1))))}
                {has(2).then(|| quick(tr!("chatA-activity.stopDialog.quick.keepMonitors"), None, Callback::new(of(2))))}
                {has(0).then(|| quick(tr!("chatA-activity.stopDialog.quick.keepAgents"), None, Callback::new(of(0))))}
            </p>
        }
    };
    let row = move |it: One| {
        let id = StoredValue::new(it.id.clone());
        let is_ticked = move || ticked.with(|all| id.with_value(|id| all.contains(id)));
        let turns = move |_| {
            ticked.update(|all| {
                let id = id.get_value();
                if !all.remove(&id) {
                    all.insert(id);
                }
            });
        };
        view! {
            <li><label><input type="checkbox" prop:checked=is_ticked on:change=turns />
                {icon(it.who.drawing())}<bdi title=it.title.clone()>{it.title.clone()}</bdi>
                <span class="po-hint">{it.began.map(|at| lasts((now - at).max(0) / 1_000 * 1_000))}</span></label></li>
        }
    };
    let groups = move || {
        let all = all.get();
        let mut groups = BTreeMap::<usize, (String, Vec<One>)>::new();
        for it in all {
            let (rank, name) = group_of(it.who);
            groups.entry(rank).or_insert((name, Vec::new())).1.push(it);
        }
        let one = |(name, all): (String, Vec<One>)| {
            let labelled = name.clone();
            view! { <section aria-label=labelled><h3 class="po-hint">{name}</h3><ul class="po-stop-all">{all.into_iter().map(row).collect_view()}</ul></section> }
        };
        groups.into_values().map(one).collect_view()
    };
    let is_none = Memo::new(move |_| all.read().is_empty());
    let sends = move |_| {
        if is_every.get_untracked() {
            stops.every();
        } else {
            for it in chosen.get_untracked().iter().filter(|it| it.stops()) {
                stops.one(it);
            }
        }
        on_close.run(());
    };
    let says = move || match (is_none.get(), chosen.read().len()) {
        (true, _) => tr!("chatA-activity.cancelAll.confirm"),
        (_, n) => trn!(
            "chatA-activity.stopDialog.confirmOne",
            "chatA-activity.stopDialog.confirmMany",
            n
        ),
    };
    // Ticked, and none of them can be stopped by itself.
    let off = move || !is_every.get() && chosen.read().iter().all(|it| !it.stops());
    let actions = move || {
        view! {
            <button type="button" class="vw-bouton" on:click=move |_| on_close.run(())>{tr!("ui.cancel")}</button>
            <button type="button" class="vw-bouton vw-bouton--danger" disabled=off on:click=sends>{icon(lu::LuSquare)}{says}</button>
        }
    };
    view! {
        <Sheet title=tr!("chatA-activity.stopDialog.title") on_close=on_close actions=actions>
            <div class="po-stop">
                <p class="po-hint">{tr!("chatA-activity.stopDialog.description")}</p>
                <Show when=move || !is_none.get() fallback=|| view! { <p>{tr!("chatA-activity.stopDialog.empty")}</p> }>
                    {quicks}
                    <p class="po-hint" role="status">{move || tr!("chatA-activity.stopDialog.selected", selected = chosen.read().len(), total = all.read().len())}</p>
                    {groups}
                </Show>
                <Show when=move || !is_every.get()>
                    <p class="po-hint">{tr!("chatA-activity.stopDialog.foregroundWarning")}</p>
                </Show>
                <Show when=move || !is_every.get() && (out() > 0)>
                    <p class="po-hint">{move || tr!("chatA-activity.stopDialog.untargetableWarning", count = out())}</p>
                </Show>
            </div>
        </Sheet>
    }
}
