//! What makes a protocol start by itself: an event of PO, what is asked of it, and the protocol that it starts.

mod write;

use std::collections::BTreeSet;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::triggers::{TriggerSeen, WaitsFor};
use uuid::Uuid;

use self::write::Write;
use super::notes::with_all;
use super::parts::takes_away;
use super::plans::InProject;
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api::{self, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Reading, Shape, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, FilterBar, HowItWorks, ListGroup, Page,
    RelativeTime, Row, RowMenu, RowsToCome, Select, Tone, TryAgain, icon, things, use_notices,
};

type All = Reading<Vec<TriggerSeen>>;

/// The filter of those that wait for no kind in particular.
const ANY: &str = "*";
const ON: &str = "enabled";
const OFF: &str = "disabled";

fn at(id: Uuid) -> String {
    format!("/api/event-triggers/{id}")
}

/// `task`, `status_changed` and `completed`: what it waits for, in words.
fn event(waits: &WaitsFor) -> String {
    let kind = match waits.entity_type_pattern.as_deref() {
        Some(kind) => things::kind_of(kind),
        None => tr!("front.triggers.anyKind"),
    };
    let does = match waits.action_pattern.as_deref() {
        Some(action) => things::did(action),
        None => tr!("front.triggers.anyAction"),
    };
    match write::comes_to(waits) {
        Some(states) => format!("{kind} · {does} → {}", states.join(", ")),
        None => format!("{kind} · {does}"),
    }
}

/// What else is asked of the event, a line for each: `priority = 10, 20`.
fn conditions(waits: &WaitsFor) -> Vec<String> {
    let is_said = write::comes_to(waits).is_some();
    let others = waits.conditions();
    let others = others.filter(|(name, _)| !(is_said && *name == write::NEW_STATUS));
    others
        .map(|(name, value)| write::line(name, value))
        .collect()
}

/// `1 h 30 min`: how long it does not answer after it did.
fn waits_for(seconds: u32) -> String {
    crate::chat::lasts(i64::from(seconds) * 1000)
}

/// Whether what it says of itself has all these words.
fn says(it: &TriggerSeen, words: &str) -> bool {
    let waits = &it.waits_for;
    let mut all = vec![it.name.clone(), event(waits)];
    all.extend(it.protocol_name.clone());
    all.extend(waits.entity_type_pattern.clone());
    all.extend(waits.action_pattern.clone());
    all.extend(
        waits
            .conditions()
            .map(|(name, value)| write::line(name, value)),
    );
    let all = all.join(" ").to_lowercase();
    let mut words = words.split_whitespace();
    words.all(|word| all.contains(&word.to_lowercase()))
}

/// Turns it on or off. What is shown changes at once, and comes back if the server did not do it.
fn turns(all: All, it: &TriggerSeen) -> Action {
    let notices = use_notices();
    let (id, name, on) = (it.id, it.name.clone(), !it.enabled);
    let (label, drawing) = match on {
        true => (tr!("siteOps.triggers.enable"), lu::LuZap),
        false => (tr!("siteOps.triggers.disable"), lu::LuZapOff),
    };
    Action::new(label, drawing, move || {
        let done = match on {
            true => tr!("siteOps.triggers.enabledToast", name = name.clone()),
            false => tr!("siteOps.triggers.disabledToast", name = name.clone()),
        };
        all.amend(|all| {
            if let Some(it) = all.iter_mut().find(|it| it.id == id) {
                it.enabled = on;
            }
        });
        leptos::task::spawn_local(async move {
            let to = if on { "enable" } else { "disable" };
            let to = format!("{}/{to}", at(id));
            match api::change(Method::POST, &to, None::<&()>).await {
                Ok(()) => notices.done(done),
                Err(why) => notices.failed(why.said()),
            }
            all.again();
        });
    })
}

/// Why nothing starts.
fn wrong(says: String) -> impl IntoView {
    view! { <span class=format!("po-status {}", Tone::Danger.class())>{icon(lu::LuTriangleAlert)}{says}</span> }
}

#[component]
fn TriggerRow(
    it: TriggerSeen,
    all: All,
    /// The one that is written again.
    edits: RwSignal<Option<TriggerSeen>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let (id, enabled) = (it.id, it.enabled);
    let again = Callback::new(move |()| all.again());
    let edited = StoredValue::new(it.clone());
    let remove = move || {
        takes_away(notices, at(id), tr!("siteOps.triggers.deleted"), again);
    };
    let delete = Action::new(tr!("siteOps.triggers.delete"), lu::LuTrash2, remove);
    let sure = tr!("siteOps.triggers.deleteDescription", name = it.name.clone());
    let actions = vec![
        turns(all, &it),
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.get_value()))
        }),
        delete.once_sure(tr!("siteOps.triggers.deleteTitle"), sure),
    ];
    let starts = match it.protocol_name.clone() {
        Some(name) => {
            let says = tr!("front.triggers.starts", name = name);
            view! {
                <a class="po-fact po-fact--leads" href=here.one(Concept::Protocols, it.protocol_id)>
                    {icon(Concept::Protocols.icon())}<bdi>{says}</bdi>
                </a>
            }
            .into_any()
        }
        None => wrong(tr!("front.triggers.gone")).into_any(),
    };
    let is_known = it.waits_for.is_known();
    let never = (!is_known).then(|| wrong(tr!("front.triggers.never")));
    let asks = conditions(&it.waits_for);
    let asks = asks.into_iter().map(|says| view! { <code>{says}</code> });
    let asks = asks.collect_view();
    let cooldown = (it.cooldown_secs > 0).then(|| {
        let says = tr!(
            "front.triggers.cooldown",
            time = waits_for(it.cooldown_secs)
        );
        view! { <Fact drawing=lu::LuTimer title=tr!("siteOps.triggers.cooldown") says=says /> }
    });
    let (waits, project) = (event(&it.waits_for), it.project_scope);
    let when = it.updated_at.timestamp_millis();
    let menu_of = it.name.clone();
    // One that can start nothing is what one has to look at.
    let tone = match enabled && (it.protocol_name.is_none() || !is_known) {
        true => Tone::Danger,
        false => Tone::Muted,
    };
    view! {
        <Row title=it.name over=Signal::stored(!enabled) tone=Signal::stored(tone)
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || view! {
                <span class="po-fact po-fact--whole">{icon(lu::LuRadio)}<bdi>{waits}</bdi></span>
                {never}
                {asks}
                {starts}
                <InProject id=project />
                {cooldown}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

#[component]
pub fn Triggers() -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, kind, project) = (kept("q"), kept("status"), kept("kind"), kept("project"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("status", status),
        ("kind", kind),
        ("project", project),
    ]);
    let all: All = reading(move || {
        for what in [EntityType::Trigger, EntityType::Protocol] {
            live.follow(what);
        }
        let slug = here.slug.get();
        let at = with_query("/api/event-triggers", &[("workspace_slug", Some(&*slug))]);
        async move { api::get::<Vec<TriggerSeen>>(&at).await }
    });
    let read = Memo::new(move |_| all.ready());
    let shown = Memo::new(move |_| {
        let (status, kind, project) = (status.read(), kind.read(), project.read());
        let words = looked_for.read();
        let mut kept = read.get()?;
        kept.retain(|it| {
            let of = it.waits_for.entity_type_pattern.as_deref().unwrap_or(ANY);
            let scope = it.project_scope.map(|it| it.to_string());
            (status.is_empty() || it.enabled == (*status == ON))
                && (kind.is_empty() || of == *kind)
                && (project.is_empty() || scope.is_none_or(|it| it == *project))
                && says(it, &words)
        });
        Some(kept)
    });
    let of = move |on: bool| {
        Memo::new(move |_| {
            let shown = shown.get().unwrap_or_default().into_iter();
            shown.filter(|it| it.enabled == on).collect::<Vec<_>>()
        })
    };
    let (on, off) = (of(true), of(false));

    let ways = [
        (ON, tr!("siteOps.triggers.enabled")),
        (OFF, tr!("siteOps.triggers.disabled")),
    ];
    let ways = ways.map(|(value, says)| Choice::new(value, says));
    let ways = StoredValue::new(with_all(tr!("siteOps.triggers.allStatuses"), ways));
    let named = |kind: &str| match kind {
        ANY => tr!("siteOps.triggers.anyEntity"),
        kind => things::kind_of(kind),
    };
    // The kinds that some of them wait for, and the one of the address.
    let kinds = Signal::derive(move || {
        let read = read.read();
        let known = read.iter().flatten();
        let known = known.map(|it| it.waits_for.entity_type_pattern.as_deref().unwrap_or(ANY));
        let mut known: BTreeSet<String> = known.map(str::to_string).collect();
        known.extend(Some(kind.get()).filter(|it| !it.is_empty()));
        let known = known.into_iter().map(|it| {
            let says = named(&it);
            Choice::new(it, says)
        });
        with_all(tr!("siteOps.triggers.allEntityTypes"), known)
    });
    let filters = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let ways = ways.read_value();
        let way = ways.iter().skip(1).find(|it| it.value == *status.read());
        let way = way.map(|it| it.label.clone());
        let kind = Some(kind.get()).filter(|it| !it.is_empty());
        let kind = kind.map(|it| named(&it));
        of_project.chain(way).chain(kind).collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        for filter in [status, kind, project] {
            filter.set(String::new());
        }
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    let (writes, edits) = (RwSignal::new(false), RwSignal::new(None::<TriggerSeen>));
    let again = Callback::new(move |()| all.again());
    let new = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("front.triggers.new")}
            </button>
        }
    };
    let shape = Memo::new(move |_| {
        let nothing = shown.read().as_ref().is_none_or(Vec::is_empty);
        all.state.with(|answer| Shape::of(answer, |_| nothing))
    });
    let is_pristine = Memo::new(move |_| read.read().as_ref().is_some_and(Vec::is_empty));
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=5 /> }.into_any(),
        Shape::Failed(why) => view! {
            <TryAgain title=tr!("siteOps.triggers.loadFailed") why=why again=again />
        }
        .into_any(),
        Shape::Nothing if is_pristine.get() => view! {
            <Empty title=tr!("siteOps.triggers.emptyTitle") says=tr!("front.triggers.emptySays") action=ViewFnOnce::from(new) />
        }
        .into_any(),
        Shape::Nothing => view! {
            <Empty title=tr!("siteOps.triggers.noMatchTitle") says=tr!("siteOps.triggers.noMatchHint")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteKnowledge.shared.clear")}</button>
                }) />
        }
        .into_any(),
        Shape::Something => {
            let row = move |it| view! { <TriggerRow it=it all=all edits=edits /> };
            let part = move |title: String, some: Memo<Vec<TriggerSeen>>| {
                view! {
                    <Show when=move || !some.read().is_empty()>
                        <ListGroup title=title.clone() count=Signal::derive(move || some.read().len())>
                            <Each of=some row=row />
                        </ListGroup>
                    </Show>
                }
            };
            view! {
                {part(tr!("siteOps.triggers.enabled"), on)}
                {part(tr!("siteOps.triggers.disabled"), off)}
            }
            .into_any()
        }
    }
    };
    let count = Signal::derive(move || shown.read().as_ref().map(Vec::len));
    let written = move || {
        let was = edits.get();
        (was.is_some() || writes.get()).then(|| {
            let open = RwSignal::new(true);
            Effect::new(move |_| {
                if !open.get() {
                    writes.set(false);
                    edits.set(None);
                }
            });
            view! { <Write was=was project=project.get_untracked() open=open on_done=again /> }
        })
    };
    view! {
        <Page title=Concept::Triggers.name() says=tr!("nomenclature.triggers.description") count=count
            action=ViewFnOnce::from(new)
            under=ViewFnOnce::from(move || view! {
                <Explained key="triggers" what=tr!("nomenclature.triggers.what") why=tr!("nomenclature.triggers.why")
                    different=tr!("nomenclature.triggers.different") />
                <HowItWorks says=tr!("siteOps.triggers.explainer") />
                <FilterBar words=typed hint=tr!("siteOps.triggers.searchPlaceholder") on=filters on_clear=clear>
                    <OfProject value=project />
                    <Select label=tr!("siteOps.triggers.allStatuses") choices=ways.get_value() value=status />
                    <Select label=tr!("siteOps.triggers.allEntityTypes") choices=kinds value=kind />
                </FilterBar>
            })>
            {list}
        </Page>
        {written}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn trigger(waits: serde_json::Value) -> TriggerSeen {
        let mut it = json!({"id": Uuid::nil(), "name": "After a task", "enabled": true, "protocol_id": Uuid::nil(),
            "protocol_name": "Release", "cooldown_secs": 0, "project_scope": null, "updated_at": "2026-12-29T10:00:00Z"});
        it.as_object_mut()
            .unwrap()
            .extend(waits.as_object().unwrap().clone());
        serde_json::from_value(it).unwrap()
    }

    #[test]
    fn what_it_waits_for_is_said_and_found() {
        let it = trigger(
            json!({"entity_type_pattern": "task", "action_pattern": "status_changed",
            "payload_conditions": {"new_status": ["completed", "failed"]}}),
        );
        assert!(event(&it.waits_for).contains(" → "));
        assert!(conditions(&it.waits_for).is_empty());
        for words in ["", "release", "status_changed", "TASK completed", "after"] {
            assert!(says(&it, words), "{words}");
        }
        assert!(!says(&it, "after a plan"));
        // A state that such a thing cannot come to is shown as it was written.
        let odd = trigger(
            json!({"entity_type_pattern": "task", "action_pattern": "status_changed",
            "payload_conditions": {"new_status": ["completed", "eaten"]}}),
        );
        assert_eq!(
            conditions(&odd.waits_for),
            ["new_status = completed, eaten"]
        );
        let any = trigger(json!({}));
        assert!(conditions(&any.waits_for).is_empty());
        assert!(!event(&any.waits_for).is_empty());
    }
}
