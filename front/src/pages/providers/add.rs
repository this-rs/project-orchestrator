//! To plug an engine in. One says which, and gives its key: what is known of it is filled already, and what comes next is
//! done in one go. The page of the engine has the rest: whether it answers, its models, who may use it.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::use_navigate;
use po_contract::providers::{Draft, Instance};

use super::key::{Key, KeyFields, KeyRest};
use super::machine::{Place, PlaceFields};
use super::rules::{
    By, COSTS, PRESETS, Preset, by, cost_name, elsewhere, kind_name, origin, slug, wrong_address,
    wrong_id, wrong_machine,
};
use super::{PROVIDERS, page_of, said};
use crate::api;
use crate::nav;
use crate::pages::parts::filled;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, Sheet, icon, use_notices};

#[component]
pub fn Add(
    /// How the others are called: two cannot have the same identifier.
    taken: Vec<String>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let chosen = RwSignal::new(None::<Preset>);
    let taken = StoredValue::new(taken);
    let one = move |it: Preset| {
        view! {
            <li><button type="button" on:click=move |_| chosen.set(Some(it))>
                <b>{it.name()}</b><span>{it.says()}</span>
            </button></li>
        }
    };
    let which = move || {
        view! {
            <Sheet title=tr!("providerAdmin.settings.addProvider") on_close=Callback::new(move |()| open.set(false))
                actions=move || view! {
                    <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| open.set(false)>{tr!("ui.cancel")}</button>
                }>
                <ul class="po-presets">{PRESETS.map(one).collect_view()}</ul>
            </Sheet>
        }
    };
    move || {
        match chosen.get() {
        None => which().into_any(),
        Some(it) => view! {
            <Says preset=it taken=taken.get_value() open=open on_done=on_done back=Callback::new(move |()| chosen.set(None)) />
        }
        .into_any(),
    }
    }
}

/// A name that nothing else has: `deepseek`, then `deepseek-2`.
fn free(id: &str, taken: &[String]) -> String {
    let others = (2..).map(|n| format!("{id}-{n}"));
    let mut names = std::iter::once(id.to_string()).chain(others);
    let is_free = |it: &String| !taken.contains(it);
    names.find(is_free).unwrap_or_default()
}

#[component]
fn Says(
    preset: Preset,
    taken: Vec<String>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
    /// To another one.
    back: Callback<()>,
) -> impl IntoView {
    let (notices, go) = (use_notices(), use_navigate());
    let text = |it: &str| RwSignal::new(it.to_string());
    let reached = by(preset.kind);
    let is_generic = preset.id.is_empty();
    let name = match is_generic {
        true => text(""),
        false => text(&preset.name()),
    };
    let id = RwSignal::new(match is_generic {
        true => String::new(),
        false => free(preset.id, &taken),
    });
    let (address, model, cost) = (text(preset.at), text(preset.model), text(preset.cost));
    let (no_name, no_id, no_address) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(None),
    );
    let key = Key::new(preset.key_at);
    let place = Place::new();
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    // It is there, and what comes after was not all done: it is not made twice.
    let made = RwSignal::new(None::<String>);
    let taken = StoredValue::new(taken);
    let rest = NodeRef::<leptos::html::Details>::new();

    // How it is called everywhere: what one says, or what its name makes.
    let called = Memo::new(move |_| match reached {
        By::Machine => elsewhere(&name.read()),
        _ => match id.read().trim() {
            "" => slug(&name.read()),
            id => id.to_string(),
        },
    });
    let shown = Memo::new(move |_| match slug(&name.read()).is_empty() {
        true => elsewhere("") + &tr!("providerWizard.step1.namePlaceholderToken"),
        false => called.get(),
    });
    let draft = move || {
        let id = called.get_untracked();
        let label = filled(name);
        no_name.set(label.is_none().then(|| tr!("forms.error.required")));
        taken.with_value(|taken| match reached {
            By::Machine if label.is_some() => {
                no_name.set(wrong_machine(&name.read_untracked(), taken));
            }
            By::Machine => {}
            // Its name makes it: when there is none, one thing is missing and not two.
            _ => no_id.set(wrong_id(&id, taken).filter(|_| label.is_some() || !id.is_empty())),
        });
        let base_url = filled(address).unwrap_or_default();
        no_address.set(match reached {
            By::Address => wrong_address(&base_url),
            _ => None,
        });
        let machine = match reached {
            By::Machine => Some(place.says()),
            _ => None,
        };
        let reference = key.reference(&id, false);
        // What is folded is opened when it is there that something is wrong.
        let is_inside = no_id.read_untracked().is_some()
            || key.is_wrong_inside()
            || (!is_generic && no_address.read_untracked().is_some());
        if let Some(rest) = rest.get_untracked().filter(|_| is_inside) {
            rest.set_open(true);
        }
        let all = [no_name, no_id, no_address];
        if all.iter().any(|it| it.read_untracked().is_some()) {
            return None;
        }
        let draft = Draft {
            id,
            kind: preset.kind.to_string(),
            preset: preset.preset.map(str::to_string),
            label: label?,
            base_url: (reached == By::Address).then_some(base_url),
            default_model: filled(model),
            cost_source: cost.get_untracked(),
            credential_ref: reference?,
            machine: match machine {
                Some(says) => Some(says?),
                None => None,
            },
        };
        Some(draft)
    };
    let save = move || {
        let is_made = made.get_untracked();
        let Some(draft) = (match &is_made {
            // The identifier is its own now.
            Some(_) => key
                .reference(&called.get_untracked(), false)
                .map(|credential_ref| Draft {
                    credential_ref,
                    ..Draft::default()
                }),
            None => draft(),
        }) else {
            return;
        };
        busy.set(true);
        wrong.set(None);
        let go = go.clone();
        leptos::task::spawn_local(async move {
            if !key.opens().await {
                busy.try_set(false);
                return;
            }
            let plugs = async {
                let id = match is_made {
                    Some(id) => id,
                    None => {
                        let it: Instance = api::write(Method::POST, PROVIDERS, &draft).await?;
                        made.try_set(Some(it.id.clone()));
                        it.id
                    }
                };
                key.gives(&id, &draft.credential_ref).await?;
                Ok::<_, api::Failure>(id)
            };
            let done = plugs.await;
            on_done.try_run(());
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(id) => {
                    notices.done(tr!("front.engines.added", name = name.get_untracked()));
                    open.set(false);
                    let there = format!("{}?try=1", page_of(&id));
                    go(nav::within(&there), NavigateOptions::default());
                }
                Err(why) => wrong.set(Some(said(&why))),
            }
        });
    };

    let costs = COSTS.map(|it| Choice::new(it, cost_name(it))).to_vec();
    let costs = Signal::stored(costs);
    let named = move || {
        let label = match reached {
            By::Machine => tr!("providerWizard.step1.machineName"),
            _ => tr!("providerAdmin.form.displayName"),
        };
        view! { <Field label=label value=name error=no_name autofocus=is_generic /> }
    };
    let addressed = move || {
        view! {
            <Field label=tr!("providerAdmin.form.baseUrl") value=address error=no_address kind="url" hint="https://api.example.com/v1" />
        }
    };
    // What nobody can guess is asked first: a name when it has none, where it is when it is one's own.
    let is_ones_own = preset.cost == "free";
    let first = match reached {
        By::Address if is_generic => view! { <div class="po-form-pair">{named()}{addressed()}</div> }.into_any(),
        By::Address if is_ones_own => addressed().into_any(),
        By::Machine => view! {
            {named()}
            <p class="po-hint">{move || tr!("providerWizard.step1.idHelpRemote", id = shown.get())}</p>
            <PlaceFields place=place />
        }
        .into_any(),
        By::Program => {
            let says = match preset.kind {
                "codex" => tr!("providerWizard.step1.codexNoUrl"),
                _ => tr!("providerWizard.step1.acpNoUrl"),
            };
            view! { <p class="po-hint">{says}</p> }.into_any()
        }
        By::Address => ().into_any(),
    };
    let others = move || {
        view! {
            {(!is_generic).then(named)}
            {(reached != By::Machine).then(|| view! {
                <Field label=tr!("providerWizard.step1.identifier") value=id error=no_id hint=called.get_untracked() />
                <p class="po-hint">{tr!("providerWizard.step1.idHelp")}</p>
            })}
            {(reached == By::Address && !is_generic && !is_ones_own).then(addressed)}
            <div class="po-form-pair">
                <Field label=tr!("providerAdmin.form.defaultModel") value=model hint=preset.such_as />
                <Select label=tr!("providerAdmin.form.costSource") choices=costs value=cost titled=true />
            </div>
            <p class="po-hint">{tr!("front.engines.modelLater")}</p>
        }
    };
    let goes = Memo::new(move |_| match reached {
        By::Address => origin(&address.read()),
        _ => None,
    });
    let title = match is_generic {
        true => kind_name(preset.kind),
        false => preset.name(),
    };
    view! {
        <Form title=title save=tr!("providerWizard.nav.saveAndTest") open=open busy=busy on_save=save>
            <p class="po-preset-said">
                <button type="button" class="po-link" on:click=move |_| back.run(())>{icon(lu::LuArrowLeft)}{tr!("front.engines.another")}</button>
                <span>{preset.says()}</span>
            </p>
            <fieldset class="po-entry--bare" disabled=move || made.read().is_some()>
                {first}
            </fieldset>
            <KeyFields key=key kind=Signal::stored(preset.kind.to_string()) />
            <details class="po-rest" node_ref=rest>
                <summary>{tr!("front.engines.rest")}</summary>
                <fieldset class="po-entry--bare" disabled=move || made.read().is_some()>{others()}</fieldset>
                <div class="po-entry--bare"><KeyRest key=key engine=called /></div>
            </details>
            {move || goes.get().map(|origin| view! { <p class="po-hint">{tr!("front.engines.goesTo", origin = origin)}</p> })}
            {move || made.read().is_some().then(|| view! { <p class="po-hint po-tone--warning">{tr!("front.engines.madeNotDone")}</p> })}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_one_of_the_same_kind_has_a_name_of_its_own() {
        let taken = ["deepseek".to_string(), "deepseek-2".to_string()];
        assert_eq!(free("deepseek", &taken), "deepseek-3");
        assert_eq!(free("ollama", &taken), "ollama");
    }
}
