use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use wasm_bindgen::JsCast;

use super::icon;
use super::menu::unique;
use crate::tr;

/// A sheet above the page: the rest cannot be reached while it is there. `<dialog>` holds the focus and hears Escape.
///
/// It is that of `this-ui` (`design::feuille`), whose close button says « Fermer » in every language.
#[component]
pub fn Sheet<A: IntoView + 'static>(
    #[prop(into)] title: String,
    on_close: Callback<()>,
    /// The buttons, at the bottom.
    actions: impl FnOnce() -> A + 'static,
    children: Children,
) -> impl IntoView {
    let dialog = NodeRef::<html::Dialog>::new();
    let titled = unique("sheet");
    let its_title = titled.clone();
    // Where one was: they go back there.
    let from = document().active_element();
    let from =
        StoredValue::new_local(from.and_then(|it| it.dyn_into::<web_sys::HtmlElement>().ok()));
    Effect::new(move |_| {
        if let Some(dialog) = dialog.get().filter(|it| !it.open()) {
            let _ = dialog.show_modal();
        }
    });
    on_cleanup(move || {
        if let Some(from) = from.get_value() {
            let _ = from.focus();
        }
    });
    let escapes = move |event: web_sys::Event| {
        event.prevent_default();
        on_close.run(());
    };
    // On the veil itself, not in the sheet.
    let beside = move |event: web_sys::MouseEvent| {
        if event.target() == event.current_target() {
            on_close.run(());
        }
    };
    view! {
        <dialog node_ref=dialog class="vw-voile" aria-labelledby=its_title on:cancel=escapes on:mousedown=beside>
            <div class="vw-feuille">
                <header class="vw-feuille-tete">
                    <h2 class="vw-feuille-titre" id=titled>{title}</h2>
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--icone"
                        aria-label=tr!("ui.close") on:click=move |_| on_close.run(())>
                        {icon(lu::LuX)}
                    </button>
                </header>
                {children()}
                <footer class="vw-feuille-pied">{actions()}</footer>
            </div>
        </dialog>
    }
}

/// What a field says under it, once something was wrong in it.
fn wrong(id: &str, error: RwSignal<Option<String>>) -> impl IntoView + use<> {
    let id = format!("{id}-error");
    move || {
        error
            .get()
            .map(|says| view! { <p class="vw-champ-erreur" id=id.clone() role="alert">{says}</p> })
    }
}

#[component]
pub fn Field(
    #[prop(into)] label: String,
    value: RwSignal<String>,
    #[prop(optional, into)] hint: String,
    #[prop(optional)] error: Option<RwSignal<Option<String>>>,
    #[prop(default = "text")] kind: &'static str,
    #[prop(optional)] complete: Option<&'static str>,
    #[prop(optional)] autofocus: bool,
) -> impl IntoView {
    let id = unique("field");
    let error = error.unwrap_or_else(|| RwSignal::new(None));
    let described = format!("{id}-error");
    view! {
        <div class="vw-champ" class=("vw-champ--ko", move || error.read().is_some())>
            <label class="vw-champ-label" for=id.clone()>{label}</label>
            <input class="vw-champ-saisie" id=id.clone() type=kind placeholder=hint autocomplete=complete
                autofocus=autofocus prop:value=value
                aria-invalid=move || error.read().is_some().then_some("true")
                aria-describedby=move || error.read().is_some().then(|| described.clone())
                on:input=move |event| { error.set(None); value.set(event_target_value(&event)); } />
            {wrong(&id, error)}
        </div>
    }
}

#[component]
pub fn TextArea(
    #[prop(into)] label: String,
    value: RwSignal<String>,
    #[prop(optional, into)] hint: String,
    #[prop(optional)] error: Option<RwSignal<Option<String>>>,
    #[prop(default = 3)] rows: u32,
    #[prop(optional)] autofocus: bool,
) -> impl IntoView {
    let id = unique("field");
    let error = error.unwrap_or_else(|| RwSignal::new(None));
    let described = format!("{id}-error");
    view! {
        <div class="vw-champ" class=("vw-champ--ko", move || error.read().is_some())>
            <label class="vw-champ-label" for=id.clone()>{label}</label>
            <textarea class="vw-champ-saisie po-area" id=id.clone() rows=rows placeholder=hint autofocus=autofocus
                prop:value=value
                aria-invalid=move || error.read().is_some().then_some("true")
                aria-describedby=move || error.read().is_some().then(|| described.clone())
                on:input=move |event| { error.set(None); value.set(event_target_value(&event)); }></textarea>
            {wrong(&id, error)}
        </div>
    }
}

/// A sheet that one fills, and saves or leaves.
#[component]
pub fn Form(
    #[prop(into)] title: String,
    #[prop(into)] save: String,
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
    on_save: impl Fn() + Send + 'static,
    children: Children,
) -> impl IntoView {
    let close = Callback::new(move |()| open.set(false));
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        if !busy.get_untracked() {
            on_save();
        }
    };
    const FORM: &str = "po-form";
    view! {
        <Sheet title=title on_close=close actions=move || view! {
            <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
            <button type="submit" form=FORM class="vw-bouton vw-bouton--primaire" disabled=busy>{save}</button>
        }>
            <form id=FORM class="po-form" on:submit=submit>{children()}</form>
        </Sheet>
    }
}
