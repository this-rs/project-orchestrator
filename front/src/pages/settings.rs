//! Settings are outside a workspace. Personal model selection, server defaults and
//! permission to send project content are separate API concerns.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::settings::{
    AutoModels, DelegationLimits, NewProvider, ProviderFields, ProviderSeen, ProvidersSeen, Role,
    Roles, Selection, SetLimit,
};

use super::operations::{rows, show};
use super::parts::{AddButton, filled, sends};
use crate::api::{self, encoded};
use crate::reading::{Reading, reading};
use crate::session::{self, Session};
use crate::tr;
use crate::ui::{Choice, Fact, Facts, Field, Form, Page, Row, Section, Select, use_notices};

mod catalog_policy;
mod chat_policy;
mod checks;
mod desktop;
mod routing;

const PROVIDERS: &str = "/api/chat/providers";
const MODELS: &str = "/api/chat/auto-models";
const ROLES: &str = "/api/chat/roles";
const LIMITS: &str = "/api/chat/delegation-limits";

pub(super) fn administrator() -> bool {
    match session::using().get_untracked() {
        Session::In(user) => user.is_none_or(|account| account.is_root),
        _ => false,
    }
}

fn save_button(open: RwSignal<bool>) -> impl IntoView {
    view! {
        <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| open.set(true)>
            {tr!("projects.common.edit")}
        </button>
    }
}

fn succeeded(done: Callback<()>) -> impl Fn() + Copy + Send + 'static {
    let notices = use_notices();
    move || {
        done.try_run(());
        notices.done(tr!("front.catalog.saved"));
    }
}

#[component]
pub fn Settings() -> impl IntoView {
    let personal = matches!(session::using().get_untracked(), Session::In(Some(_)));
    let admin = administrator();
    let limits = reading(|| api::get::<DelegationLimits>(LIMITS));
    view! {
        <main class="po-alone">
            <Page title=tr!("front.settings.title")
                action=ViewFnOnce::from(|| view! { <a class="vw-bouton" href="/next/">{tr!("nav.workspaces")}</a> })>
                <a class="po-link" href="/next/providers">{tr!("front.settings.providers")}</a>
                {(admin && desktop::available()).then(|| view! { <desktop::Preferences /> })}
                {personal.then(|| view! { <MyModels /> })}
                {admin.then(|| view! { <chat_policy::ChatPolicy /> })}
                {show(limits, move |data| {
                    let edit = RwSignal::new(false);
                    let done = Callback::new(move |()| limits.again());
                    let value = data.max_live_children.to_string();
                    let range = format!("{} – {}", data.min_live_children, data.max_live_children_ceiling);
                    view! {
                        <Section title=tr!("front.settings.server")
                            action=ViewFnOnce::from(move || admin.then(|| save_button(edit)))>
                            <Facts items=vec![(tr!("front.settings.limit"),value.clone().into_any())] />
                            {move || edit.get().then(|| view! {
                                <Limit open=edit value=value.clone() range=range.clone() done=done />
                            })}
                        </Section>
                    }.into_any()
                })}
            </Page>
        </main>
    }
}

#[component]
fn Limit(open: RwSignal<bool>, value: String, range: String, done: Callback<()>) -> impl IntoView {
    let value = RwSignal::new(value);
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let saved = succeeded(done);
    let save = move || {
        let Ok(max_live_children) = value.read_untracked().parse() else {
            return error.set(Some(tr!("forms.error.required")));
        };
        sends(
            SetLimit { max_live_children },
            Method::PUT,
            LIMITS.into(),
            open,
            busy,
            error,
            saved,
        );
    };
    view! {
        <Form title=tr!("front.settings.server") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <Field label=tr!("front.settings.limit") kind="number" value=value error=error autofocus=true />
            <p class="po-hint">{range}</p>
        </Form>
    }
}

#[component]
fn MyModels() -> impl IntoView {
    let choices = reading(|| async {
        let pool = api::get::<AutoModels>(MODELS).await?;
        let available = api::get::<ProvidersSeen>(PROVIDERS).await?;
        Ok((pool, available))
    });
    let done = Callback::new(move |()| choices.again());
    show(choices, move |(pool, available)| {
        let open = RwSignal::new(false);
        let labels = pool
            .models
            .iter()
            .map(|it| format!("{} · {}", it.provider, it.model))
            .collect::<Vec<_>>();
        let current = if labels.is_empty() {
            tr!("front.settings.all")
        } else {
            labels.join(", ")
        };
        view! {
            <Section title=tr!("front.settings.auto") action=ViewFnOnce::from(move || save_button(open))>
                <p>{current}</p>
                {move || open.get().then(|| view! {
                    <ChooseModels open=open pool=pool.clone() available=available.clone() done=done />
                })}
            </Section>
        }.into_any()
    })
}

fn model_options(mut selected: Vec<Selection>, available: ProvidersSeen) -> Vec<Selection> {
    // A provider can be temporarily unavailable. Opening and saving the form must
    // preserve every previous choice, including models absent from this listing.
    for provider in available.providers {
        for model in provider.models {
            let item = Selection {
                provider: provider.id.clone(),
                model: model.id,
            };
            if !selected.contains(&item) {
                selected.push(item)
            }
        }
    }
    selected
}

#[component]
fn ChooseModels(
    open: RwSignal<bool>,
    pool: AutoModels,
    available: ProvidersSeen,
    done: Callback<()>,
) -> impl IntoView {
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let items = model_options(pool.models.clone(), available);
    let selected = RwSignal::new(pool.models);
    let controls = items.into_iter().map(|item| {
        let label = format!("{} · {}", item.provider, item.model);
        let value = item.clone();
        let checked = move || selected.read().contains(&value);
        let toggle = move |ev| selected.update(|all| {
            all.retain(|known| known != &item);
            if event_target_checked(&ev) { all.push(item.clone()); }
        });
        view! { <label><input type="checkbox" prop:checked=checked on:change=toggle /> " " {label}</label> }
    }).collect_view();
    let saved = succeeded(done);
    let save = move || {
        let pool = AutoModels {
            models: selected.get_untracked(),
        };
        sends(pool, Method::PUT, MODELS.into(), open, busy, error, saved);
    };
    view! {
        <Form title=tr!("front.settings.auto") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <p class="po-hint">{tr!("front.settings.autoHint")}</p>
            {controls}
            {move || error.get().map(|why| view! { <p role="alert">{why}</p> })}
        </Form>
    }
}

#[component]
pub fn Providers() -> impl IntoView {
    let providers = reading(|| api::get::<ProvidersSeen>(PROVIDERS));
    let roles = reading(|| api::get::<Roles>(ROLES));
    let create = RwSignal::new(false);
    let can_add = matches!(session::using().get_untracked(), Session::In(Some(_)));
    let admin = administrator();
    let done = Callback::new(move |()| providers.again());
    view! {
        <main class="po-alone">
            <Page title=tr!("front.settings.providers") says=tr!("front.settings.consent")
                action=ViewFnOnce::from(|| view! { <a class="vw-bouton" href="/next/settings">{tr!("front.settings.title")}</a> })>
                <Section title=tr!("front.settings.instances")
                    action=ViewFnOnce::from(move || can_add.then(|| view! {
                        <AddButton says=tr!("ui.create") on_press=move || create.set(true) />
                    }))>
                    {show(providers, move |data| rows(data.providers, move |provider| {
                        let edit = RwSignal::new(false);
                        let editable = can_add && !provider.builtin && provider.kind == "openai_compatible";
                        let models = provider.models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ");
                        let label = provider.label.clone();
                        let source = provider.endpoint_origin.clone().unwrap_or_else(|| provider.kind.clone());
                        let state = provider.health.state.clone();
                        let allowed = provider.allowed_for_project == Some(true);
                        let id = provider.id.clone();
                        view! {
                            <Row title=label says=models facts=ViewFnOnce::from(move || view! {
                                <Fact says=id /><Fact says=source /><Fact says=state />
                                {provider.is_default.then(|| view! { <Fact says=tr!("forms.default") /> })}
                                {(!allowed).then(|| view! { <Fact says=tr!("front.settings.restricted") /> })}
                            }) menu=ViewFnOnce::from(move || editable.then(|| save_button(edit))) />
                            {move || edit.get().then(|| view! {
                                <Instance open=edit before=provider.clone() done=done />
                            })}
                        }
                    }))}
                    {move || create.get().then(|| view! { <Instance open=create done=done /> })}
                </Section>
                {admin.then(|| view! { <catalog_policy::CatalogPolicy /> <routing::Routing /> <checks::Checks /> })}
                {show(roles, move |current| {
                    view! { <ServerRoles current=current providers=providers done=Callback::new(move |()| roles.again()) /> }.into_any()
                })}
            </Page>
        </main>
    }
}

#[component]
fn Instance(
    open: RwSignal<bool>,
    #[prop(optional)] before: Option<ProviderSeen>,
    done: Callback<()>,
) -> impl IntoView {
    let label = RwSignal::new(before.as_ref().map(|p| p.label.clone()).unwrap_or_default());
    let model = RwSignal::new(
        before
            .as_ref()
            .and_then(|p| p.models.first())
            .map(|m| m.id.clone())
            .unwrap_or_default(),
    );
    let id = RwSignal::new(String::new());
    let url = RwSignal::new(String::new());
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let existing = before.map(|p| p.id);
    let new = existing.is_none();
    let saved = succeeded(done);
    let save = move || {
        let (Some(label), Some(default_model)) = (filled(label), filled(model)) else {
            return error.set(Some(tr!("forms.error.required")));
        };
        let fields = ProviderFields {
            label,
            default_model,
        };
        if let Some(id) = &existing {
            let at = format!("{PROVIDERS}/{}", encoded(id));
            sends(fields, Method::PATCH, at, open, busy, error, saved);
            return;
        }
        let (Some(id), Some(base_url)) = (filled(id), filled(url)) else {
            return error.set(Some(tr!("forms.error.required")));
        };
        // This form never takes authentication material. The server independently
        // validates the endpoint and applies its network policy.
        let safe = web_sys::Url::new(&base_url).is_ok_and(|at| {
            matches!(at.protocol().as_str(), "http:" | "https:")
                && at.username().is_empty()
                && at.password().is_empty()
                && at.search().is_empty()
                && at.hash().is_empty()
        });
        if !safe {
            return error.set(Some(tr!("front.settings.invalid")));
        }
        let provider = NewProvider {
            id,
            kind: "openai_compatible",
            base_url,
            fields,
        };
        sends(
            provider,
            Method::POST,
            PROVIDERS.into(),
            open,
            busy,
            error,
            saved,
        );
    };
    view! {
        <Form title=tr!("front.settings.compatible") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=label error=error autofocus=true />
            {new.then(|| view! {
                <Field label=tr!("front.settings.id") value=id />
                <Field label=tr!("front.settings.base") value=url kind="url" />
            })}
            <Field label=tr!("front.catalog.model") value=model />
            <p class="po-hint">{tr!("front.settings.consent")}</p>
        </Form>
    }
}

fn selected(role: &Option<Role>, id: String) -> Option<Role> {
    if id.is_empty() {
        return None;
    }
    match role {
        Some(assigned) if assigned.provider == id => role.clone(),
        _ => Some(Role {
            provider: id,
            model: None,
            alias: None,
        }),
    }
}

#[component]
fn ServerRoles(
    current: Roles,
    providers: Reading<ProvidersSeen>,
    done: Callback<()>,
) -> impl IntoView {
    let open = RwSignal::new(false);
    let admin = administrator();
    let chosen = |role: &Option<Role>| {
        role.as_ref()
            .map(|r| r.provider.clone())
            .unwrap_or_default()
    };
    let pilot_id = chosen(&current.pilot);
    let executor_id = chosen(&current.executor);
    let default = tr!("providers.run.modelAliasInherit");
    let display = |role: &Option<Role>| match role {
        None => default.clone(),
        Some(r) => match r.model.as_ref().or(r.alias.as_ref()) {
            Some(m) => format!("{} · {}", r.provider, m),
            None => r.provider.clone(),
        },
    };
    let facts = vec![
        (
            tr!("front.settings.pilot"),
            display(&current.pilot).into_any(),
        ),
        (
            tr!("front.settings.executor"),
            display(&current.executor).into_any(),
        ),
    ];
    let editor = move || {
        if !open.get() {
            return None;
        }
        let mut choices = vec![Choice::new("", default.clone())];
        for p in providers.ready()?.providers {
            choices.push(Choice::new(p.id.clone(), format!("{} · {}", p.label, p.id)));
        }
        for id in [&pilot_id, &executor_id] {
            if !choices.iter().any(|c| &c.value == id) {
                choices.push(Choice::new(id, id));
            }
        }
        let pilot = RwSignal::new(pilot_id.clone());
        let executor = RwSignal::new(executor_id.clone());
        let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
        let current = current.clone();
        let saved = succeeded(Callback::new(move |()| {
            done.run(());
            providers.again();
        }));
        let save = move || {
            // The endpoint replaces both roles. Retain the exact alias/model of any
            // untouched role rather than silently clearing a pinned selection.
            let roles = Roles {
                pilot: selected(&current.pilot, pilot.get_untracked()),
                executor: selected(&current.executor, executor.get_untracked()),
            };
            sends(roles, Method::PUT, ROLES.into(), open, busy, error, saved);
        };
        Some(view! {
            <Form title=tr!("front.settings.server") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
                <Select label=tr!("front.settings.pilot") choices=choices.clone() value=pilot titled=true />
                <Select label=tr!("front.settings.executor") choices=choices value=executor titled=true />
                <p class="po-hint">{tr!("front.settings.consent")}</p>
                {move || error.get().map(|why| view! { <p role="alert">{why}</p> })}
            </Form>
        })
    };
    view! {
        <Section title=tr!("front.settings.server")
            action=ViewFnOnce::from(move || view! {
                <Show when=move || admin && providers.ready().is_some()>
                    {save_button(open)}
                </Show>
            })>
            <Facts items=facts />
            {editor}
        </Section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_one_role_does_not_drop_the_pin_of_the_other() {
        let pinned = Some(Role {
            provider: "local".into(),
            alias: Some("review".into()),
            model: None,
        });
        assert_eq!(selected(&pinned, "local".into()), pinned);
        assert!(selected(&pinned, String::new()).is_none());
        let changed = selected(&pinned, "other".into()).unwrap();
        assert_eq!(changed.provider, "other");
        assert_eq!(changed.alias, None);
    }

    #[test]
    fn offline_models_remain_selectable() {
        let pool = vec![Selection {
            provider: "offline".into(),
            model: "analysis".into(),
        }];
        assert_eq!(
            model_options(
                pool.clone(),
                ProvidersSeen {
                    providers: Vec::new()
                }
            ),
            pool
        );
    }
}
