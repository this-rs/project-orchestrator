//! What one changes of an engine that is there: how it is called, where it is, what it is said to do. Its key has a form
//! of its own.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::providers::{Instance, Machine, Patch};

use super::machine::{Place, PlaceFields, USUAL};
use super::rules::{By, COSTS, by, cost_name, origin, window, wrong_address};
use super::{at, said};
use crate::api;
use crate::pages::parts::filled;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, use_notices};

/// What was typed, when it is not what it was.
fn other(now: &str, was: &str) -> Option<String> {
    (now != was).then(|| now.to_string())
}

/// Whether it reads pictures: somebody says so, or nobody does.
fn seen(vision: Option<bool>) -> &'static str {
    match vision {
        None => "",
        Some(true) => "yes",
        Some(false) => "no",
    }
}

/// What changes of a machine. None: it is the same, said again. What was emptied is sent as such: what is not said stays.
fn moved(it: Machine, was: &Instance) -> Option<Machine> {
    let port = |it: Option<u16>| it.unwrap_or(USUAL);
    let is_same = it.host_key.is_none()
        && Some(&it.host) == was.host.as_ref()
        && it.ssh_user == was.ssh_user
        && port(it.ssh_port) == port(was.ssh_port)
        && Some(&it.remote_cwd) == was.remote_cwd.as_ref()
        && it.allow_trust == was.allow_trust;
    (!is_same).then(|| Machine {
        ssh_user: Some(it.ssh_user.unwrap_or_default()),
        ssh_port: Some(port(it.ssh_port)),
        ..it
    })
}

#[component]
pub fn Edit(
    it: Instance,
    /// The models that it lists: one of them can be the default.
    models: Vec<String>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let text = |it: String| RwSignal::new(it);
    let reached = by(&it.kind);
    let is_generic = it.kind == "openai_compatible";
    let (name, address) = (text(it.label.clone()), text(it.base_url.clone()));
    let model = text(it.default_model.clone().unwrap_or_default());
    let cost = text(it.cost_source.clone());
    let takes = text(
        it.context_window
            .map(|it| it.to_string())
            .unwrap_or_default(),
    );
    let vision = text(seen(it.vision).to_string());
    let probes = RwSignal::new(it.vision_probe);
    let place = Place::of(&it);
    let (no_address, no_window) = (RwSignal::new(None), RwSignal::new(None));
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let was = StoredValue::new(it.clone());
    let patch = move || {
        let was = was.get_value();
        let typed = filled(address).unwrap_or_default();
        no_address.set(match reached {
            By::Address => wrong_address(&typed),
            _ => None,
        });
        let window = window(&takes.read_untracked());
        no_window.set(window.clone().err());
        let machine = match reached {
            By::Machine => moved(place.says()?, &was),
            _ => None,
        };
        if no_address.read_untracked().is_some() {
            return None;
        }
        let window = window.ok()?;
        let vision = match &**vision.read_untracked() {
            "yes" => Some(true),
            "no" => Some(false),
            _ => None,
        };
        let label = filled(name).unwrap_or_else(|| was.id.clone());
        let default = filled(model).unwrap_or_default();
        Some(Patch {
            label: other(&label, &was.label),
            base_url: other(&typed, &was.base_url).filter(|_| reached == By::Address),
            default_model: other(&default, was.default_model.as_deref().unwrap_or_default()),
            cost_source: other(&cost.read_untracked(), &was.cost_source),
            credential_ref: None,
            context_window: (window != was.context_window).then_some(window),
            vision: (is_generic && vision != was.vision).then_some(vision),
            vision_probe: Some(probes.get_untracked())
                .filter(|it| is_generic && *it != was.vision_probe),
            machine,
        })
    };
    let save = move || {
        let Some(patch) = patch() else { return };
        if patch.is_empty() {
            return open.set(false);
        }
        busy.set(true);
        wrong.set(None);
        let to = was.with_value(|it| at(&it.id));
        leptos::task::spawn_local(async move {
            let done = api::change(Method::PATCH, &to, Some(&patch)).await;
            if done.is_ok() {
                on_done.try_run(());
            }
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => {
                    notices.done(tr!("front.engines.saved"));
                    open.set(false);
                }
                Err(why) => wrong.set(Some(said(&why))),
            }
        });
    };
    // What the projects said yes to is where it was.
    let moves = move || {
        let moved = match reached {
            By::Address => {
                let origin = origin(&address.read());
                origin.is_some_and(|it| was.with_value(|was| was.origin != it))
            }
            By::Machine | By::Program => false,
        };
        let says = match reached {
            By::Machine => Some(tr!("providerAdmin.form.originMoved")),
            _ if moved => Some(tr!("providerAdmin.form.urlChangeHelp")),
            _ => None,
        };
        says.map(|says| view! { <p class="po-hint" class:po-tone--warning=moved>{says}</p> })
    };
    let costs = COSTS.map(|it| Choice::new(it, cost_name(it))).to_vec();
    let sees = vec![
        Choice::new("", tr!("providerAdmin.form.visionUnknown")),
        Choice::new("yes", tr!("providerAdmin.form.visionYes")),
        Choice::new("no", tr!("providerAdmin.form.visionNo")),
    ];
    let named = StoredValue::new(models);
    let modelled = move || {
        let known = named.get_value();
        if known.is_empty() {
            return view! { <Field label=tr!("providerAdmin.form.defaultModel") value=model /> }
                .into_any();
        }
        let now = model.get_untracked();
        let own = Some(now).filter(|it| !it.is_empty() && !known.contains(it));
        let first = Choice::new("", tr!("providerAdmin.form.noDefaultModel"));
        let known = own.into_iter().chain(known);
        let all: Vec<_> = std::iter::once(first)
            .chain(known.map(|it| Choice::new(it.clone(), it)))
            .collect();
        view! { <Select label=tr!("providerAdmin.form.defaultModel") choices=all value=model titled=true /> }.into_any()
    };
    let takes_hint = move || match takes.read().trim().is_empty() {
        true => tr!("providerAdmin.form.declaredWindowHelpUnknown"),
        false => tr!("providerAdmin.form.declaredWindowHelp"),
    };
    view! {
        <Form title=tr!("providerAdmin.form.editAria", name = it.label) save=tr!("providerAdmin.ui.save") open=open busy=busy on_save=save>
            <div class="po-form-pair">
                <Field label=tr!("providerAdmin.form.displayName") value=name autofocus=true hint=it.id.clone() />
                {modelled()}
            </div>
            {match reached {
                By::Address => view! {
                    <Field label=tr!("providerAdmin.form.baseUrl") value=address error=no_address kind="url" />
                }
                .into_any(),
                By::Machine => view! { <PlaceFields place=place /> }.into_any(),
                By::Program => ().into_any(),
            }}
            {moves}
            <div class="po-form-pair">
                <Select label=tr!("providerAdmin.form.costSource") choices=costs value=cost titled=true />
                <Field label=tr!("providerAdmin.form.declaredWindow") value=takes error=no_window hint="128000" />
            </div>
            <p class="po-hint">{takes_hint}</p>
            {is_generic.then(|| view! {
                <Select label=tr!("providerAdmin.form.vision") choices=sees value=vision titled=true />
                <label class="po-box"><input type="checkbox" prop:checked=probes
                    on:change=move |event| probes.set(event_target_checked(&event)) />
                    <span>{tr!("providerAdmin.form.visionProbe")}<small>{tr!("providerAdmin.form.visionProbeHelp")}</small></span></label>
            })}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_that_is_said_again_does_not_change() {
        let was = Instance {
            host: Some("build".into()),
            ssh_user: Some("me".into()),
            ssh_port: Some(USUAL),
            remote_cwd: Some("/work".into()),
            ..Instance::default()
        };
        let same = Machine {
            host: "build".into(),
            ssh_user: Some("me".into()),
            remote_cwd: "/work".into(),
            ..Machine::default()
        };
        assert_eq!(moved(same.clone(), &was), None);
        // Nobody in particular any more: it is said, and not left out.
        let less = Machine {
            ssh_user: None,
            ..same
        };
        let less = moved(less, &was).unwrap();
        assert_eq!(
            (less.ssh_user, less.ssh_port),
            (Some(String::new()), Some(USUAL))
        );
    }
}
