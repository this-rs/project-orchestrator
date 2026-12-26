use icondata_core::Icon;
use leptos::prelude::*;

/// A drawing that goes with words. It is never the only thing that says something.
pub fn icon(drawing: Icon) -> impl IntoView {
    view! {
        <svg class="po-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
            stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" inner_html=drawing.data></svg>
    }
}
