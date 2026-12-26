use gloo_timers::callback::Interval;
use leptos::prelude::*;

use crate::moment::{Moment, ago, in_full};

/// Heard twice a minute: what says `5m` says `6m` when it is time.
#[derive(Clone, Copy)]
struct TimeGoes(Trigger);

const HALF_A_MINUTE_MS: u32 = 30_000;

/// Called once, at the root.
pub fn provide_time() {
    let goes = Trigger::new();
    Interval::new(HALF_A_MINUTE_MS, move || goes.notify()).forget();
    provide_context(TimeGoes(goes));
}

/// How long ago, and the whole date for whoever stops on it.
#[component]
pub fn RelativeTime(
    /// Milliseconds since 1970.
    ms: i64,
    #[prop(optional, into)] before: String,
) -> impl IntoView {
    let at = Moment::at(ms);
    let goes = use_context::<TimeGoes>();
    let said = move || {
        if let Some(TimeGoes(goes)) = goes {
            goes.track();
        }
        format!("{before}{}", ago(&at, &Moment::now()))
    };
    view! { <time class="po-when" title=in_full(&at)>{said}</time> }
}
