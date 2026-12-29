use leptos::prelude::*;

use super::menu::unique;

/// Things that are on or off, one under the other.
#[component]
pub fn Switches(children: Children) -> impl IntoView {
    view! { <ul class="po-rows po-switches">{children()}</ul> }
}

/// One of them: what it is, what it changes, and whether it is on. It moves once the server said yes. The button is that
/// of `this_ui::design::interrupteur`, which would be made again, and lose the focus, while the server answers.
#[component]
pub fn Switch(
    #[prop(into)] title: String,
    #[prop(into)] says: String,
    #[prop(into)] on: Signal<bool>,
    #[prop(into)] busy: Signal<bool>,
    turns: impl Fn(bool) + 'static,
) -> impl IntoView {
    let id = unique("switch");
    view! {
        <li class="po-switch-row">
            <div><strong id=id.clone()>{title}</strong><p>{says}</p></div>
            <button type="button" class="vw-interrupteur" role="switch" aria-labelledby=id
                aria-checked=move || on.get().to_string() disabled=busy
                on:click=move |_| turns(!on.get_untracked())></button>
        </li>
    }
}
