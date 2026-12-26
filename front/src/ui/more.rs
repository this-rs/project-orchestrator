use leptos::html;
use leptos::prelude::*;
use wasm_bindgen::prelude::*;
use web_sys::{IntersectionObserver, IntersectionObserverEntry, IntersectionObserverInit};

use crate::reading::{Known, Paged};
use crate::tr;

/// The end of a list that has more: it asks for the next page when it comes near the screen, or when one presses it.
#[component]
pub fn More<T: Known + Clone + Send + Sync + 'static>(list: Paged<T>) -> impl IntoView {
    let end = NodeRef::<html::Button>::new();
    let watches =
        StoredValue::new_local(None::<(IntersectionObserver, Closure<dyn FnMut(js_sys::Array)>)>);
    Effect::new(move |_| {
        let Some(end) = end.get() else { return };
        let near = Closure::new(move |seen: js_sys::Array| {
            let is_near = |it: JsValue| {
                it.unchecked_into::<IntersectionObserverEntry>()
                    .is_intersecting()
            };
            // One that failed is asked again by hand.
            if seen.iter().any(is_near) && !matches!(list.coming.get_untracked(), Some(Err(_))) {
                list.more();
            }
        });
        let options = IntersectionObserverInit::new();
        // The margin is that of what scrolls, not of the window.
        options.set_root(end.closest(".po-content").ok().flatten().as_ref());
        options.set_root_margin("400px");
        let heard = near.as_ref().unchecked_ref();
        if let Ok(observer) = IntersectionObserver::new_with_options(heard, &options) {
            observer.observe(&end);
            watches.set_value(Some((observer, near)));
        }
    });
    on_cleanup(move || {
        watches.with_value(|watches| {
            if let Some((observer, _)) = watches {
                observer.disconnect();
            }
        });
    });
    let says = move || match &*list.coming.read() {
        None => tr!("ui.loadMore.more"),
        Some(Ok(())) => tr!("ui.loadMore.loading"),
        Some(Err(_)) => tr!("ui.loadMore.failed"),
    };
    view! {
        <button type="button" node_ref=end class="vw-bouton po-more" on:click=move |_| list.more()>{says}</button>
    }
}
