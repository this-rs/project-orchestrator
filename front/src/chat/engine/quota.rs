//! The account of an engine is spent, or that of some of its models: until when, and how to try again all the same.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::engines::{Held, Quota as Spent, QuotaRead};

use crate::api;
use crate::moment::{Moment, in_full};
use crate::tr;
use crate::ui::{RelativeTime, Tone, icon};

fn until(held: &Held) -> Option<String> {
    held.reset_known
        .then(|| in_full(&Moment::at(held.resets_at_ms)))
}

/// Nothing is said when nothing is held, or when it is not known.
#[component]
pub fn Quota(engine: String, name: String) -> impl IntoView {
    let path = StoredValue::new(format!(
        "/api/chat/providers/{}/quota",
        api::encoded(&engine)
    ));
    let spent = RwSignal::new(None::<Spent>);
    let (sure, busy, wrong) = (
        RwSignal::new(false),
        RwSignal::new(false),
        RwSignal::new(None::<String>),
    );
    leptos::task::spawn_local(async move {
        let read = api::get::<QuotaRead>(&path.get_value()).await;
        let now = read.ok().and_then(|it| it.quota);
        spent.try_set(now.filter(|it| it.exhausted.is_some() || !it.model_holds.is_empty()));
    });
    let name = StoredValue::new(name);
    let forgets = move |_| {
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let done = api::change(Method::DELETE, &path.get_value(), None::<&()>).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => spent.set(None),
                Err(_) => wrong.set(Some(tr!("routing.quota.failed"))),
            }
        });
    };
    move || {
        let it = spent.get()?;
        let account = it.exhausted.as_ref().map(|held| {
            let says = match until(held) {
                Some(time) => tr!("routing.quota.accountUntil", time = time),
                None => tr!("routing.quota.accountOpen"),
            };
            let window = held
                .window
                .as_ref()
                .map(|it| tr!("routing.quota.accountWindow", window = it));
            says + &window.unwrap_or_default()
        });
        let of_models = it.model_holds.iter().map(|held| match until(held) {
            Some(time) => tr!("routing.quota.familyUntil", model = held.model, time = time),
            None => tr!("routing.quota.familyOpen", model = held.model),
        });
        let lines = account.into_iter().chain(of_models);
        let lines = lines.map(|it| view! { <span>{it}</span> }).collect_view();
        let what = {
            let name = name.get_value();
            match (&it.exhausted, it.model_holds.first()) {
                (Some(held), _) => match until(held) {
                    Some(time) => tr!("routing.quota.confirmWhatAccount", name = name, time = time),
                    None => tr!("routing.quota.confirmWhatAccountOpen", name = name),
                },
                (None, Some(first)) => {
                    let models: Vec<&str> =
                        it.model_holds.iter().map(|it| it.model.as_str()).collect();
                    let list = models.join(", ");
                    match until(first) {
                        Some(time) => {
                            tr!("routing.quota.confirmWhatFamily", list = list, time = time)
                        }
                        None => tr!("routing.quota.confirmWhatFamilyOpen", list = list),
                    }
                }
                (None, None) => String::new(),
            }
        };
        let seen = it.observed_at_ms;
        let asks = move || {
            match sure.get() {
            true => view! {
                <b>{tr!("routing.quota.confirmTitle", name = name.get_value())}</b>
                <span>{tr!("routing.quota.confirmBody", what = what.clone())}</span>
                <button type="button" class="po-link" disabled=busy on:click=forgets>{tr!("routing.quota.confirmYes")}</button>
                <button type="button" class="po-link" on:click=move |_| sure.set(false)>{tr!("routing.quota.cancel")}</button>
            }
            .into_any(),
            false => view! {
                <button type="button" class="po-link" aria-label=tr!("routing.quota.unlockAria", name = name.get_value())
                    on:click=move |_| sure.set(true)>{tr!("routing.quota.unlock")}</button>
            }
            .into_any(),
        }
        };
        Some(view! {
            <div class="po-quota">
                {icon(Tone::Warning.icon())}
                <p>{lines}<small><RelativeTime ms=seen /></small>{asks}</p>
                {wrong.get().map(|why| view! { <p role="alert">{why}</p> })}
            </div>
        })
    }
}
