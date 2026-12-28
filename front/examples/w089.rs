//! Test-only Leptos control surface. Never included in the shipped bundle.
//! The native test owns the disposable vault, the user login and the unlock
//! proof. This page sends only four fixed intents and sees fixed receipts.

#[cfg(target_arch = "wasm32")]
mod page {
    use leptos::prelude::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(catch, js_name = confirmFixtureWrite)]
        async fn confirm(command: &str) -> Result<JsValue, JsValue>;
    }

    const COMMANDS: [(&str, &str, &str); 4] = [
        ("putSecret", "Create test item", "204 · 1 item"),
        ("createGrant", "Grant for ten minutes", "201 · 1 grant"),
        ("answer", "Decline request", "200 · declined"),
        ("deleteSecret", "Delete test item", "204 · 0 items"),
    ];

    #[component]
    pub fn Fixture() -> impl IntoView {
        let next = RwSignal::new(0);
        let busy = RwSignal::new(false);
        let status = RwSignal::new("Ready");
        let actions = COMMANDS.into_iter().enumerate().map(|(index, (name, title, expected))| {
            let activate = move |_| {
                if busy.get_untracked() || next.get_untracked() != index {
                    return;
                }
                busy.set(true);
                leptos::task::spawn_local(async move {
                    let receipt = confirm(name).await.ok().and_then(|v| v.as_string());
                    if receipt.as_deref() == Some(expected) {
                        status.set(expected);
                        next.set(index + 1);
                        busy.set(false);
                    } else {
                        // A missing acknowledgement cannot safely be retried.
                        status.set("Unconfirmed");
                    }
                });
            };
            view! {
                <button type="button" disabled=move || busy.get() || next.get() != index on:click=activate>
                    {title}
                </button>
            }
        }).collect_view();
        view! {<main>{actions}<output>{status}</output></main>}
    }
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    leptos::mount::mount_to_body(page::Fixture);
}
