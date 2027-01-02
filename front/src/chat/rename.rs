//! The name of a conversation, changed where one reads it.

use gloo_net::http::Method;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::Rename;
use uuid::Uuid;

use super::at;
use crate::api;
use crate::tr;
use crate::ui::use_notices;

/// Its name, written over in its place. `Enter` keeps it, and so does going elsewhere; Escape leaves it as it was.
#[component]
pub fn Renames(
    id: Uuid,
    before: String,
    open: RwSignal<bool>,
    /// What it is called from now on.
    #[prop(into)]
    on_done: Callback<String>,
) -> impl IntoView {
    let notices = use_notices();
    let field = NodeRef::<html::Input>::new();
    let was = StoredValue::new(before.clone());
    Effect::new(move |_| {
        if let Some(field) = field.get() {
            let _ = field.focus();
            field.select();
        }
    });
    let keep = move || {
        // Leaving the field after `Enter` or Escape says nothing more: it is no longer there when one leaves it.
        let field = field.try_get_untracked().flatten();
        let Some(field) = field.filter(|_| open.try_get_untracked() == Some(true)) else {
            return;
        };
        let to = field.value().trim().to_string();
        open.set(false);
        if to.is_empty() || to == was.get_value().trim() {
            return;
        }
        leptos::task::spawn_local(async move {
            let with = Rename { title: &to };
            match api::change(Method::PATCH, &at(id), Some(&with)).await {
                Ok(()) => {
                    on_done.try_run(to);
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let keys = move |event: web_sys::KeyboardEvent| match &*event.key() {
        "Enter" if !event.is_composing() => {
            event.prevent_default();
            keep();
        }
        "Escape" => {
            // The panel would close with it.
            event.stop_propagation();
            open.set(false);
        }
        _ => {}
    };
    view! {
        <input node_ref=field class="po-chats-rename" aria-label=tr!("forms.field.title") value=before
            on:keydown=keys on:blur=move |_| keep() />
    }
}
