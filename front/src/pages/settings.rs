//! Settings are outside a workspace. Personal model selection, server defaults and
//! permission to send project content are separate API concerns.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::engines::{Engines, Pick};
use po_contract::settings::{AutoModels, DelegationLimits, SetLimit};

use super::operations::show;
use super::parts::sends;
use crate::api;
use crate::reading::reading;
use crate::session::{self, Session};
use crate::tr;
use crate::ui::{Facts, Field, Form, Page, Section, use_notices};

mod desktop;
mod phone;

const PROVIDERS: &str = "/api/chat/providers";
const MODELS: &str = "/api/chat/auto-models";
const LIMITS: &str = "/api/chat/delegation-limits";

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
    let admin = session::decides_for_all();
    let limits = reading(|| api::get::<DelegationLimits>(LIMITS));
    view! {
        <main class="po-alone">
            <Page title=tr!("front.settings.title")
                action=ViewFnOnce::from(|| view! { <a class="vw-bouton" href="/next/">{tr!("nav.workspaces")}</a> })>
                <a class="po-link" href="/next/providers">{tr!("front.settings.providers")}</a>
                {(admin && desktop::available()).then(|| view! { <desktop::Preferences /> })}
                {phone::is_of_use().then(|| view! { <phone::Phone /> })}
                {personal.then(|| view! { <MyModels /> })}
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
        let available = api::get::<Engines>(PROVIDERS).await?;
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

fn model_options(mut selected: Vec<Pick>, available: Engines) -> Vec<Pick> {
    // A provider can be temporarily unavailable. Opening and saving the form must
    // preserve every previous choice, including models absent from this listing.
    for provider in available.providers {
        for model in provider.models {
            let item = Pick {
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
    available: Engines,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_models_remain_selectable() {
        let pool = vec![Pick {
            provider: "offline".into(),
            model: "analysis".into(),
        }];
        assert_eq!(
            model_options(
                pool.clone(),
                Engines {
                    default_provider: None,
                    providers: Vec::new(),
                    routing: None,
                }
            ),
            pool
        );
    }
}
