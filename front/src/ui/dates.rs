use leptos::prelude::*;

use crate::moment::{Moment, ago, in_full};

/// How long ago, and the whole date for whoever stops on it.
#[component]
pub fn RelativeTime(
    /// Milliseconds since 1970.
    ms: i64,
    #[prop(optional, into)] before: String,
) -> impl IntoView {
    let at = Moment::at(ms);
    let said = format!("{before}{}", ago(&at, &Moment::now()));
    view! { <time class="po-when" title=in_full(&at)>{said}</time> }
}
