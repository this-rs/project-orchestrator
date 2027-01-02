//! Who is asked first, for the whole server: the engine of a conversation that names none, and the one of what is
//! delegated.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::engines::{Engine, Engines};
use po_contract::settings::{Role, Roles as Both};

use super::{CLAUDE_CODE, page_of};
use crate::api;
use crate::pages::parts::sends;
use crate::reading::Reading;
use crate::session;
use crate::tr;
use crate::ui::{Choice, Facts, Form, Section, Select, use_notices};

pub const AT: &str = "/api/chat/roles";

/// What this one is asked first for.
pub fn first_asked(roles: &Both, default: &Option<String>, id: &str) -> Vec<String> {
    let is = |role: &Option<Role>| role.as_ref().is_some_and(|it| it.provider == id);
    // Where nobody was named, the server says who answers.
    let opens = is(&roles.pilot) || (roles.pilot.is_none() && default.as_deref() == Some(id));
    let opens = opens.then(|| tr!("front.engines.opens"));
    let runs = is(&roles.executor).then(|| tr!("front.engines.runs"));
    opens.into_iter().chain(runs).collect()
}

/// The role as it was when it is the same engine: the model or the name that somebody pinned to it stays.
pub fn given(was: &Option<Role>, id: String) -> Option<Role> {
    if id.is_empty() {
        return None;
    }
    match was {
        Some(it) if it.provider == id => was.clone(),
        _ => Some(Role {
            provider: id,
            model: None,
            alias: None,
        }),
    }
}

fn named(engines: &[Engine], id: &str) -> String {
    let it = engines.iter().find(|it| it.id == id);
    it.map_or_else(|| id.to_string(), |it| it.label.clone())
}

#[component]
pub fn Roles(engines: Reading<Engines>, roles: Reading<Both>) -> impl IntoView {
    let changes = RwSignal::new(false);
    let decides = session::decides_for_all();
    let shown = move || {
        let (roles, engines) = (roles.ready()?, engines.ready()?);
        let says = |role: &Option<Role>, nobody: String| match role {
            None => view! { <span class="po-low">{nobody}</span> }.into_any(),
            Some(it) => {
                let name = named(&engines.providers, &it.provider);
                let model = it.model.clone().or(it.alias.clone());
                let model = model.map(|it| format!(" · {it}"));
                view! { <a class="po-link" href=page_of(&it.provider)>{name}</a>{model} }.into_any()
            }
        };
        let default = match &engines.default_provider {
            Some(id) => tr!(
                "front.engines.byDefault",
                name = named(&engines.providers, id)
            ),
            None => tr!("providerAdmin.roles.noUsable"),
        };
        let items = vec![
            (tr!("front.engines.opens"), says(&roles.pilot, default)),
            (
                tr!("front.engines.runs"),
                says(&roles.executor, tr!("front.engines.sameOne")),
            ),
        ];
        Some(view! { <Facts items=items /> })
    };
    let done = Callback::new(move |()| {
        roles.again();
        engines.again();
    });
    // As it was when it was opened: what is read again meanwhile does not take what one chose.
    let form = move || {
        changes.get().then(|| {
            let (was, engines) = (roles.known()?, engines.known()?);
            Some(view! { <Change was=was engines=engines.providers open=changes on_done=done /> })
        })
    };
    let change = move || {
        decides.then(|| view! {
            <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| changes.set(true)>{tr!("projects.common.edit")}</button>
        })
    };
    view! {
        <Section title=tr!("front.engines.firstTitle") says=tr!("front.engines.firstSays") action=ViewFnOnce::from(change)>
            {shown}
        </Section>
        {form}
    }
}

#[component]
fn Change(
    was: Both,
    engines: Vec<Engine>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let chosen = |role: &Option<Role>| {
        let id = role.as_ref().map(|it| it.provider.clone());
        RwSignal::new(id.unwrap_or_default())
    };
    let (pilot, executor) = (chosen(&was.pilot), chosen(&was.executor));
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None));
    let choices = |role: &Option<Role>, nobody: String| {
        let mut all = vec![Choice::new("", nobody)];
        all.extend(engines.iter().map(|it| Choice::new(&*it.id, &*it.label)));
        // One that is gone is still the one that was chosen.
        if let Some(it) = role
            .as_ref()
            .filter(|it| all.iter().all(|one| one.value != it.provider))
        {
            all.push(Choice::new(&*it.provider, &*it.provider));
        }
        all
    };
    let pilots = choices(&was.pilot, tr!("front.engines.nobodyNamed"));
    let executors = choices(&was.executor, tr!("front.engines.sameOne"));
    let save = move || {
        // Both are written at once: the one that is not touched keeps the model that somebody pinned.
        let with = Both {
            pilot: given(&was.pilot, pilot.get_untracked()),
            executor: given(&was.executor, executor.get_untracked()),
        };
        let done = move || {
            on_done.try_run(());
            notices.done(tr!("providerAdmin.roles.saved"));
        };
        wrong.set(None);
        sends(with, Method::PUT, AT.into(), open, busy, wrong, done);
    };
    view! {
        <Form title=tr!("front.engines.firstTitle") save=tr!("providerAdmin.ui.save") open=open busy=busy on_save=save>
            <Select label=tr!("front.engines.opens") choices=pilots value=pilot titled=true />
            <Select label=tr!("front.engines.runs") choices=executors value=executor titled=true />
            <p class="po-hint">{tr!("front.engines.firstSays")}</p>
            {move || wrong.get().map(|why: String| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

/// What one engine is asked first for, and to make it so: from its own page.
#[component]
pub fn OfOne(
    id: Memo<String>,
    engines: Reading<Engines>,
    roles: Reading<Both>,
    /// Nobody lets anything go there: it would be asked, and refused.
    is_shut: Memo<bool>,
) -> impl IntoView {
    let notices = use_notices();
    let decides = session::decides_for_all();
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    // Read just before it is written: both roles are replaced, and somebody may have changed the other.
    let gives = move |pilots: bool, yes: bool| {
        busy.set(true);
        wrong.set(None);
        let id = id.get_untracked();
        leptos::task::spawn_local(async move {
            let writes = async {
                let mut both: Both = api::get(AT).await?;
                let role = match pilots {
                    true => &mut both.pilot,
                    false => &mut both.executor,
                };
                *role = match yes {
                    true => given(role, id),
                    false => role.take().filter(|it| it.provider != id),
                };
                api::change(Method::PUT, AT, Some(&both)).await
            };
            let done = writes.await;
            roles.again();
            engines.again();
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => notices.done(tr!("providerAdmin.roles.saved")),
                Err(why) => wrong.set(Some(why.said())),
            }
        });
    };
    let one = move |pilots: bool| {
        let is_it = Memo::new(move |_| {
            let both = roles.ready().unwrap_or_default();
            let role = if pilots { both.pilot } else { both.executor };
            role.is_some_and(|it| it.provider == *id.read())
        });
        // Nobody was named, and it is the one that answers.
        let by_default = Memo::new(move |_| {
            let nobody = roles.ready().is_some_and(|it| it.pilot.is_none());
            let default = engines.ready().and_then(|it| it.default_provider);
            pilots && nobody && default.as_deref() == Some(&*id.read())
        });
        let (name, says) = match pilots {
            true => (tr!("front.engines.opens"), tr!("front.engines.opensSays")),
            false => (tr!("front.engines.runs"), tr!("front.engines.runsSays")),
        };
        let ticks = move |event: web_sys::Event| {
            let yes = event_target_checked(&event);
            // It is ticked once the server did it, and not before.
            event_target::<web_sys::HtmlInputElement>(&event).set_checked(!yes);
            gives(pilots, yes);
        };
        view! {
            <label class="po-box"><input type="checkbox" prop:checked=move || is_it.get() || by_default.get()
                disabled=move || !decides || busy.get() || by_default.get() on:change=ticks />
                <span>{name}<small>{says}
                    {move || by_default.get().then(|| format!(" {}", tr!("front.engines.nobodyElse")))}</small></span></label>
        }
    };
    let is_first = Memo::new(move |_| {
        let both = roles.ready().unwrap_or_default();
        let id = id.read();
        [both.pilot, both.executor]
            .into_iter()
            .flatten()
            .any(|it| it.provider == *id && it.provider != CLAUDE_CODE)
    });
    view! {
        <div class="po-boxes po-boxes--open">{one(true)}{one(false)}</div>
        <Show when=move || is_first.get() && is_shut.get()>
            <p class="po-hint po-tone--warning">{tr!("front.engines.firstButShut")}</p>
        </Show>
        {(!decides).then(|| view! { <p class="po-hint">{tr!("front.engines.onlyWhoDecides")}</p> })}
        {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn role(id: &str, model: Option<&str>) -> Option<Role> {
        Some(Role {
            provider: id.into(),
            model: model.map(str::to_string),
            alias: None,
        })
    }

    #[test]
    fn an_engine_that_stays_keeps_the_model_that_was_pinned_to_it() {
        let was = role("local", Some("review"));
        assert_eq!(given(&was, "local".into()), was);
        assert_eq!(given(&was, "other".into()), role("other", None));
        assert_eq!(given(&was, String::new()), None);
    }

    #[test]
    fn who_answers_where_nobody_was_named_is_said_too() {
        let none = Both {
            pilot: None,
            executor: None,
        };
        let default = Some("claude-code".to_string());
        assert_eq!(first_asked(&none, &default, "claude-code").len(), 1);
        assert!(first_asked(&none, &default, "deepseek").is_empty());
        let both = Both {
            pilot: role("deepseek", None),
            executor: role("deepseek", None),
        };
        assert_eq!(first_asked(&both, &default, "deepseek").len(), 2);
        assert!(first_asked(&both, &default, "claude-code").is_empty());
    }
}
