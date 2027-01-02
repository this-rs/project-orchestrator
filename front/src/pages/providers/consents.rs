//! Who lets their content go to an engine: the projects, and what is outside of any. Nothing goes there before.
//!
//! What they say yes to is a place, and the key that opens it. When either changes, it is asked again.

use std::collections::BTreeSet;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::providers::{ChangeConsents, Consent, Consents, OfAProject};

use super::{CLAUDE_CODE, at, said};
use crate::api;
use crate::moment::{Moment, in_full};
use crate::reading::{Answer, Reading, reading};
use crate::session;
use crate::tr;
use crate::ui::{
    Action, Form, Row, RowMenu, Rows, RowsToCome, Search, Section, Tone, TryAgain, icon,
    use_notices,
};

/// From how many projects one looks for them by their names.
const MANY: usize = 10;

pub type Given = Reading<Consents>;

pub fn given(id: Memo<String>) -> Given {
    reading(move || {
        let id = id.get();
        async move {
            match id.as_str() {
                // Nobody is asked for it.
                CLAUDE_CODE => std::future::pending().await,
                id => api::get::<Consents>(&format!("{}/consents", at(id))).await,
            }
        }
    })
}

/// Whether something can go there at all.
pub fn is_open(it: &Consents) -> bool {
    let holds = |it: &Option<Consent>| it.as_ref().is_some_and(|it| it.valid);
    it.asks_nobody || holds(&it.outside) || it.projects.iter().any(|it| holds(&it.consent))
}

/// Which box is ticked, and what is different from what holds now.
fn changes(now: &Consents, ticked: &BTreeSet<String>, outside: Option<bool>) -> ChangeConsents {
    let holds = |it: &Option<Consent>| it.as_ref().is_some_and(|it| it.valid);
    let slugs = |keep: &dyn Fn(&OfAProject) -> bool| -> Vec<String> {
        let kept = now.projects.iter().filter(|it| keep(it));
        kept.map(|it| it.slug.clone()).collect()
    };
    ChangeConsents {
        origin: now.origin.clone(),
        allow: slugs(&|it| ticked.contains(&it.slug) && !holds(&it.consent)),
        // One that holds no more is not in the way: it is asked again, or taken back by itself.
        withdraw: slugs(&|it| !ticked.contains(&it.slug) && holds(&it.consent)),
        outside: outside.filter(|yes| *yes != holds(&now.outside)),
    }
}

#[component]
pub fn Projects(id: Memo<String>, name: Memo<String>, given: Given) -> impl IntoView {
    let chooses = RwSignal::new(false);
    let again = Callback::new(move |()| given.again());
    let body = move || {
        let it = match given.get() {
            Answer::Waiting => return view! { <RowsToCome rows=2 /> }.into_any(),
            Answer::Failed(why) => {
                return view! { <TryAgain title=tr!("front.engines.whoFailed") why=why again=again /> }.into_any();
            }
            Answer::Ready(it) => it,
        };
        if it.asks_nobody {
            return view! { <p class="po-low">{tr!("front.engines.asksNobody", origin = it.origin)}</p> }
                .into_any();
        }
        let is_shut = !is_open(&it);
        let origin = StoredValue::new(it.origin.clone());
        let outside = it.outside.clone().map(|consent| {
            let title = tr!("front.engines.outside");
            view! { <Yes id=id title=title slug=None consent=consent origin=origin again=again /> }
        });
        let gave = it.projects.into_iter().filter_map(|it| {
            let title = it.name.clone().unwrap_or_else(|| it.slug.clone());
            let consent = it.consent?;
            let slug = Some(it.slug);
            Some(view! { <Yes id=id title=title slug=slug consent=consent origin=origin again=again /> })
        });
        let gave = gave.collect_view();
        view! {
            {is_shut.then(|| view! {
                <p class=format!("po-status {}", Tone::Warning.class())>{icon(lu::LuTriangleAlert)}
                    <span>{tr!("front.engines.nobodyYet", name = name.get())}</span></p>
            })}
            <Rows label=tr!("providerAdmin.settings.sectionConsent")>{outside}{gave}</Rows>
        }
        .into_any()
    };
    let choose = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit" disabled=move || given.ready().is_none_or(|it| it.asks_nobody)
                on:click=move |_| chooses.set(true)>{icon(lu::LuListChecks)}{tr!("front.engines.choose")}</button>
        }
    };
    view! {
        <Section title=tr!("providerAdmin.settings.sectionConsent") says=tr!("providerAdmin.settings.consentDescription")
            action=ViewFnOnce::from(choose)>
            {body}
        </Section>
        {move || chooses.get().then(|| given.known()).flatten().map(|it| view! {
            <Choose id=id.get_untracked() now=it open=chooses on_done=again />
        })}
    }
}

/// One that said yes.
#[component]
fn Yes(
    id: Memo<String>,
    title: String,
    /// None: what is outside of any project.
    slug: Option<String>,
    consent: Consent,
    origin: StoredValue<String>,
    again: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let can = slug.is_some() || session::decides_for_all();
    let slug = StoredValue::new(slug);
    let change = move |yes: bool, done: String| {
        let slug = slug.get_value();
        let all = |yes: bool| slug.iter().filter(move |_| yes).cloned().collect();
        let with = ChangeConsents {
            origin: origin.get_value(),
            allow: all(yes),
            withdraw: all(!yes),
            outside: slug.is_none().then_some(yes),
        };
        let to = format!("{}/consents", at(&id.read_untracked()));
        leptos::task::spawn_local(async move {
            match api::change(Method::PUT, &to, Some(&with)).await {
                Ok(()) => notices.done(done),
                Err(why) => notices.failed(said(&why)),
            }
            again.try_run(());
        });
    };
    let (takes, gives) = (title.clone(), title.clone());
    let less = Action::new(
        tr!("providerAdmin.consent.revoke"),
        lu::LuShieldOff,
        move || change(false, tr!("front.engines.withdrawn", who = takes.clone())),
    );
    let more = (!consent.valid).then(|| {
        Action::new(
            tr!("providerAdmin.consent.allowAgain"),
            lu::LuShieldCheck,
            move || change(true, tr!("front.engines.allowed", who = gives.clone())),
        )
    });
    let actions: Vec<Action> = more.into_iter().chain([less]).collect();
    let menu_of = title.clone();
    let when = in_full(&Moment::at(consent.consented_at.timestamp_millis()));
    let tone = match consent.valid {
        true => Tone::Success,
        false => Tone::Warning,
    };
    let (word, drawing) = match consent.valid {
        true => (
            tr!("providerAdmin.common.consentState.allowed"),
            lu::LuShieldCheck,
        ),
        false => (
            tr!("providerAdmin.common.consentState.invalidated"),
            lu::LuShieldAlert,
        ),
    };
    let why = (!consent.valid).then(|| tr!("front.engines.elsewhere", origin = consent.origin));
    view! {
        <Row title=title says=why.unwrap_or_default() tone=Signal::stored(tone)
            facts=ViewFnOnce::from(move || view! {
                <span class=format!("po-status {}", tone.class())>{icon(drawing)}{word}</span>
                <span class="po-fact po-fact--whole"><bdi>{tr!("front.engines.saidBy", who = consent.consented_by, when = when)}</bdi></span>
            })
            menu=ViewFnOnce::from(move || can.then(|| view! { <RowMenu of=menu_of actions=actions /> })) />
    }
}

/// All the projects, and a box for each.
#[component]
fn Choose(id: String, now: Consents, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let holds = |it: &Option<Consent>| it.as_ref().is_some_and(|it| it.valid);
    let gave = now.projects.iter().filter(|it| holds(&it.consent));
    let ticked = RwSignal::new(gave.map(|it| it.slug.clone()).collect::<BTreeSet<_>>());
    let outside = RwSignal::new(holds(&now.outside));
    let decides = session::decides_for_all();
    let words = RwSignal::new(String::new());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    // One that is gone says nothing any more: it is only taken back.
    let there: Vec<(String, String)> = now
        .projects
        .iter()
        .filter_map(|it| Some((it.slug.clone(), it.name.clone()?)))
        .collect();
    let is_long = there.len() > MANY;
    let there = StoredValue::new(there);
    let shown = Memo::new(move |_| {
        let words = words.read().trim().to_lowercase();
        let mut all = there.get_value();
        all.retain(|(slug, name)| name.to_lowercase().contains(&words) || slug.contains(&words));
        all
    });
    let origin = now.origin.clone();
    let now = StoredValue::new(now);
    let to = StoredValue::new(format!("{}/consents", at(&id)));
    let save = move || {
        let said_outside = decides.then(|| outside.get_untracked());
        let with = now.with_value(|now| changes(now, &ticked.read_untracked(), said_outside));
        if with.allow.is_empty() && with.withdraw.is_empty() && with.outside.is_none() {
            return open.set(false);
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let done = api::change(Method::PUT, &to.get_value(), Some(&with)).await;
            on_done.try_run(());
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => {
                    notices.done(tr!("front.engines.whoSaved"));
                    open.set(false);
                }
                Err(why) => wrong.set(Some(said(&why))),
            }
        });
    };
    let every = move |yes: bool| {
        let shown = shown.get_untracked();
        ticked.update(|ticked| {
            for (slug, _) in shown {
                match yes {
                    true => drop(ticked.insert(slug)),
                    false => drop(ticked.remove(&slug)),
                }
            }
        });
    };
    let one = move |(slug, name): (String, String)| {
        let (its, it) = (slug.clone(), slug);
        let checked = move || ticked.read().contains(&its);
        let ticks = move |event: web_sys::Event| {
            let yes = event_target_checked(&event);
            ticked.update(|ticked| match yes {
                true => drop(ticked.insert(it.clone())),
                false => drop(ticked.remove(&it)),
            });
        };
        view! { <label class="po-box"><input type="checkbox" prop:checked=checked on:change=ticks /><span><bdi>{name}</bdi></span></label> }
    };
    view! {
        <Form title=tr!("front.engines.chooseTitle") save=tr!("providerAdmin.ui.save") open=open busy=busy on_save=save>
            <p class="po-sheet-text">{tr!("front.engines.leavesFor", origin = origin)}</p>
            {is_long.then(|| view! { <Search words=words hint=tr!("front.engines.lookProject") /> })}
            <p class="po-every">
                <button type="button" class="po-link" on:click=move |_| every(true)>{tr!("routing.menu.selectAll")}</button>
                <button type="button" class="po-link" on:click=move |_| every(false)>{tr!("routing.menu.clearAll")}</button>
            </p>
            <div class="po-boxes">
                <For each=move || shown.get() key=|(slug, _)| slug.clone() let(it)>{one(it)}</For>
            </div>
            {decides.then(|| view! {
                <label class="po-box po-box--apart"><input type="checkbox" prop:checked=outside
                    on:change=move |event| outside.set(event_target_checked(&event)) />
                    <span>{tr!("front.engines.outside")}<small>{tr!("front.engines.outsideSays")}</small></span></label>
            })}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn now() -> Consents {
        let gave = |valid: bool| {
            json!({"origin": "https://x", "consented_by": "me",
            "consented_at": "2026-12-29T10:00:00Z", "valid": valid})
        };
        let all = json!({"origin": "https://x", "asks_nobody": false, "outside": null, "projects": [
            {"slug": "a", "name": "A", "consent": gave(true)},
            {"slug": "b", "name": "B", "consent": gave(false)},
            {"slug": "c", "name": "C", "consent": null},
            {"slug": "gone", "name": null, "consent": gave(false)},
        ]});
        serde_json::from_value(all).unwrap()
    }

    #[test]
    fn only_what_changes_is_sent() {
        let ticked = |all: &[&str]| all.iter().map(|it| it.to_string()).collect::<BTreeSet<_>>();
        let same = changes(&now(), &ticked(&["a"]), Some(false));
        assert!(same.allow.is_empty() && same.withdraw.is_empty() && same.outside.is_none());
        let more = changes(&now(), &ticked(&["b", "c"]), Some(true));
        assert_eq!(
            (more.allow, more.withdraw),
            (
                vec!["b".to_string(), "c".to_string()],
                vec!["a".to_string()]
            )
        );
        assert_eq!(more.outside, Some(true));
        // Whoever does not decide for everybody says nothing of what is outside.
        assert_eq!(changes(&now(), &ticked(&["a"]), None).outside, None);
    }

    #[test]
    fn it_is_open_once_somebody_said_yes_to_where_it_is_now() {
        let mut it = now();
        assert!(is_open(&it));
        it.projects.remove(0);
        assert!(!is_open(&it));
        it.asks_nobody = true;
        assert!(is_open(&it));
    }
}
