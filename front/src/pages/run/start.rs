//! Starting a plan: who does it, and how much it may spend. All of it can be left to the server.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::engines::{Engine, Engines, Model};
use po_contract::plan_runs::StartRun;
use uuid::Uuid;

use crate::api::{self, with_query};
use crate::chat::unusable;
use crate::pages::parts::filled;
use crate::reading::reading;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, use_notices};

/// What it does has a price that one can hold to. One that does not say where its price comes from is an older server's:
/// only the program of the machine told what it cost then.
fn is_priced(engine: &Engine) -> bool {
    match engine.cost_source.as_deref() {
        Some(source) => matches!(source, "reported" | "priced"),
        None => is_ours(engine),
    }
}

fn is_ours(engine: &Engine) -> bool {
    matches!(&*engine.kind, "claude_code" | "claude_code_remote")
}

/// An amount that was typed: nothing leaves it to the server.
pub fn amount<T: std::str::FromStr + PartialOrd + Default>(
    typed: Option<String>,
) -> Result<Option<T>, ()> {
    let Some(typed) = typed else { return Ok(None) };
    let typed: String = typed.replace(',', ".");
    let typed: String = typed.chars().filter(|it| !it.is_whitespace()).collect();
    let amount: T = typed.parse().map_err(|_| ())?;
    (amount > T::default()).then_some(Some(amount)).ok_or(())
}

fn named(it: &Model) -> Choice {
    Choice::new(&*it.id, it.label.clone().unwrap_or_else(|| it.id.clone()))
}

#[component]
pub fn Start(
    plan: Uuid,
    #[prop(into)] title: String,
    /// The project of the plan, by its slug: it says who may work for it.
    project: Option<String>,
    open: RwSignal<bool>,
    /// It is on its way.
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let field = || RwSignal::new(String::new());
    let (provider, model, dollars, tokens) = (field(), field(), field(), field());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None));
    let engines = reading(move || {
        let at = with_query(
            "/api/chat/providers",
            &[("project_slug", project.as_deref())],
        );
        async move { api::get::<Engines>(&at).await }
    });
    let all = Memo::new(move |_| engines.ready());
    // What one does not choose, PO does.
    let is_full = Memo::new(move |_| {
        let all = all.read();
        let rule = all.as_ref().and_then(|it| it.routing.as_ref());
        rule.is_some_and(|it| it.mode == "full")
    });
    let can = Memo::new(move |_| {
        let all = all.get().map(|it| it.providers).unwrap_or_default();
        let (cannot, can): (Vec<_>, Vec<_>) =
            all.into_iter().partition(|it| unusable(it).is_some());
        let why = |it: &Engine| Some(format!("{} : {}", it.label, unusable(it)?));
        (can, cannot.iter().filter_map(why).collect::<Vec<_>>())
    });
    let choices = Signal::derive(move || {
        let server = Choice::new("", tr!("providers.run.serverDefault"));
        let (can, _) = can.get();
        let can = can.iter().map(|it| Choice::new(&*it.id, &*it.label));
        std::iter::once(server).chain(can).collect::<Vec<_>>()
    });
    // The one that would do it, when it is known.
    let who = Memo::new(move |_| {
        let all = all.get()?;
        let id = Some(provider.get()).filter(|it| !it.is_empty());
        let id = id.or(all.default_provider)?;
        all.providers.into_iter().find(|it| it.id == id)
    });
    Effect::new(move |_| {
        provider.track();
        model.set(String::new());
    });
    let models = Signal::derive(move || {
        let default = Choice::new("", tr!("providers.run.defaultModel"));
        let who = who.get().filter(|_| !provider.read().is_empty());
        let models = who.map(|it| it.models).unwrap_or_default();
        std::iter::once(default)
            .chain(models.iter().map(named))
            .collect::<Vec<_>>()
    });
    let is_priced = Memo::new(move |_| who.read().as_ref().is_none_or(is_priced));
    let is_elsewhere = Memo::new(move |_| who.read().as_ref().is_some_and(|it| !is_ours(it)));
    let start = move || {
        let (max_cost_usd, max_tokens) = match is_priced.get_untracked() {
            true => (amount(filled(dollars)), Ok(None)),
            // Without a price nor a number of tokens, nothing would ever stop it: the server refuses it.
            false => (
                Ok(None),
                amount(filled(tokens)).and_then(|it| it.map(Some).ok_or(())),
            ),
        };
        let (Ok(max_cost_usd), Ok(max_tokens)) = (max_cost_usd, max_tokens) else {
            wrong.set(Some(tr!("front.run.noAmount")));
            return;
        };
        let with = StartRun {
            max_cost_usd,
            max_tokens,
            provider: filled(provider),
            model: filled(model),
            ..StartRun::default()
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let at = format!("/api/plans/{plan}/run");
            match api::change(Method::POST, &at, Some(&with)).await {
                Ok(()) => {
                    notices.done(tr!("siteOps.runnerDashboard.runStarted"));
                    open.try_set(false);
                    on_done.run(());
                }
                // Why is what one needs to put it right: it stays in the sheet.
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                }
            }
            busy.try_set(false);
        });
    };
    let budget = move || {
        match is_priced.get() {
        true => view! {
            <Field label=tr!("front.run.budgetUsd") hint=tr!("front.run.serverBudget") value=dollars error=wrong />
        }
        .into_any(),
        false => view! {
            <p class="po-hint">{tr!("providers.run.noPrice")}</p>
            <Field label=tr!("providers.run.tokensBudget") hint="250 000" value=tokens error=wrong />
        }
        .into_any(),
    }
    };
    view! {
        <Form title=tr!("front.run.startTitle") save=tr!("siteOps.runTargetDialog.launch") open=open busy=busy on_save=start>
            <p class="po-sheet-text"><bdi>{title}</bdi></p>
            <Show when=move || !is_full.get() fallback=|| view! { <p class="po-hint">{tr!("routing.runTarget.poChooses")}</p> }>
                <Select label=tr!("front.run.by") choices=choices value=provider titled=true />
                <Show when=move || models.read().len().gt(&1)>
                    <Select label=tr!("forms.persona.modelPreference") choices=models value=model titled=true />
                </Show>
                {move || can.get().1.into_iter().map(|why| view! { <p class="po-hint">{why}</p> }).collect_view()}
            </Show>
            {budget}
            <Show when=move || is_elsewhere.get()><p class="po-hint">{tr!("providers.run.thirdParty")}</p></Show>
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_amount_is_read_as_one_writes_it() {
        let said = |it: &str| Some(it.to_string());
        assert_eq!(amount::<f64>(said("2,5")), Ok(Some(2.5)));
        assert_eq!(amount::<u64>(said("250 000")), Ok(Some(250_000)));
        assert_eq!(amount::<f64>(None), Ok(None));
        for wrong in ["0", "-1", "two", "NaN"] {
            assert_eq!(amount::<f64>(said(wrong)), Err(()), "{wrong}");
        }
    }

    #[test]
    fn a_budget_in_dollars_needs_a_price() {
        let engine = |kind: &str, source: Option<&str>| -> Engine {
            serde_json::from_value(
                json!({"id": "a", "kind": kind, "label": "A", "health": {"state": "ok"},
                "cost_source": source}),
            )
            .unwrap()
        };
        assert!(is_priced(&engine("openai_compatible", Some("priced"))));
        assert!(!is_priced(&engine("openai_compatible", Some("unknown"))));
        assert!(!is_priced(&engine("claude_code", Some("subscription"))));
        assert!(is_priced(&engine("claude_code", None)));
        assert!(!is_priced(&engine("openai_compatible", None)));
    }
}
