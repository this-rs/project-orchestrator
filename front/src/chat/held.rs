//! What a turn that says nothing waits for: somebody who opens the safe, or a model that does not answer.

use icondata_lu as lu;
use leptos::prelude::*;

use super::beside::{now_ms, ticks};
use super::engine;
use super::heard::Heard;
use super::piece::lasts;
use crate::safe::Opening;
use crate::talk::transcript::Why;
use crate::tr;
use crate::ui::icon;

/// The engines that answer nobody: the turn waits, and goes on when they do.
#[component]
pub fn Outages(heard: Heard) -> impl IntoView {
    move || {
        let all = heard.outages.get();
        let first = all.first()?;
        let name = engine::name_of(&first.engine);
        let failures = (first.failures > 0)
            .then(|| tr!("app.chat.providerOutage.failures", n = first.failures));
        let others =
            (all.len() > 1).then(|| tr!("app.chat.providerOutage.alsoDown", n = all.len() - 1));
        let more = failures
            .into_iter()
            .chain(others)
            .chain(first.cause.clone());
        let more = more.collect::<Vec<_>>().join(" · ");
        Some(view! {
            <div class="po-dock-says po-outage" role="alert">
                {icon(lu::LuCloudOff)}<span><b>{tr!("app.chat.providerOutage.down", provider = name)}</b>" "{tr!("app.chat.providerOutage.banner")}
                    {(!more.is_empty()).then(|| view! { <small>{more}</small> })}</span>
            </div>
        })
    }
}

#[component]
pub fn Held(heard: Heard) -> impl IntoView {
    let hold = Memo::new(move |_| heard.held.get());
    let is_held = Memo::new(move |_| hold.read().is_some());
    let is_safe = Memo::new(move |_| {
        let hold = hold.read();
        hold.as_ref().is_some_and(|it| it.why == Why::Safe)
    });
    let now = RwSignal::new(now_ms());
    ticks(now, is_held.into());
    // Who heard it late knows when it began; who heard no hour counts from now.
    let from = Memo::new(move |_| {
        let since = hold.read().as_ref()?.since;
        Some(since.unwrap_or_else(now_ms))
    });
    let elapsed = move || lasts((now.get() - from.get().unwrap_or_default()).max(1_000));
    let opens = RwSignal::new(false);
    Effect::new(move |_| {
        if !is_safe.get() {
            opens.set(false);
        }
    });
    let model = move || match hold.get()?.why {
        Why::Safe => None,
        Why::Model { again: None, says } => Some(says),
        Why::Model {
            again: Some(it), ..
        } => {
            // Half a second is said as one: it is asked again soon, and not at once.
            let delay = lasts(it.in_ms.max(1_000));
            Some(tr!(
                "session.modelWait.retry",
                attempt = it.attempt,
                max = it.of,
                delay = delay
            ))
        }
    };
    view! {
        <Show when=move || is_held.get()>
            <Show when=move || is_safe.get() fallback=move || view! {
                <p class="po-dock-says">{icon(lu::LuClock)}<span><span role="status">{model}</span>" · "{elapsed}</span></p>
            }>
                <div class="po-dock-says po-held">
                    {icon(lu::LuLock)}<span role="status" aria-live="off">{move || tr!("session.vaultWait.banner", elapsed = elapsed())}</span>
                    <Show when=move || !opens.get()>
                        <button type="button" class="po-link" on:click=move |_| opens.set(true)>{tr!("session.vaultWait.unlock")}</button>
                    </Show>
                    // The turn waits for it, and goes on by itself: nothing is sent again.
                    <Show when=move || opens.get()>
                        <Opening bare=true on_open=Callback::new(|()| {}) done=tr!("front.chat.goesOn") />
                    </Show>
                </div>
            </Show>
        </Show>
    }
}
