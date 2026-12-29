//! What opens under a button. The browser holds it above the rest, closes it when one clicks elsewhere or on Escape, and
//! gives the focus back (`popover`).

use std::sync::atomic::{AtomicU32, Ordering};

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::ev;
use leptos::html;
use leptos::prelude::*;
use this_ui::design::rang_suivant;
use wasm_bindgen::prelude::*;

use super::{Sheet, icon};
use crate::tr;

/// A name that nothing else has in the page.
pub fn unique(what: &str) -> String {
    static LAST: AtomicU32 = AtomicU32::new(0);
    format!("po-{what}-{}", LAST.fetch_add(1, Ordering::Relaxed))
}

/// The menu that an item is in.
#[derive(Clone, Copy)]
struct Held(NodeRef<html::Div>);

fn call(on: &web_sys::HtmlElement, method: &str) {
    let method = js_sys::Reflect::get(on, &method.into());
    if let Some(method) = method
        .ok()
        .and_then(|it| it.dyn_into::<js_sys::Function>().ok())
    {
        let _ = method.call0(on);
    }
}

fn opens(event: &web_sys::Event) -> bool {
    let state = js_sys::Reflect::get(event, &"newState".into());
    state.is_ok_and(|state| state.as_string().as_deref() == Some("open"))
}

/// Under the button, or above it when it is low on the screen. Never out of it.
fn place(
    menu: &web_sys::HtmlElement,
    button: &web_sys::HtmlElement,
    from_the_end: bool,
    most: f64,
) {
    const GAP: f64 = 4.0;
    let Some(window) = web_sys::window() else {
        return;
    };
    let size = |side: Result<JsValue, JsValue>| side.ok().and_then(|it| it.as_f64()).unwrap_or(0.0);
    let (width, height) = (size(window.inner_width()), size(window.inner_height()));
    let at = button.get_bounding_client_rect();
    let across = if from_the_end {
        format!("left:auto;right:{}px", (width - at.right()).max(8.0))
    } else {
        format!(
            "right:auto;left:{}px",
            at.left().min(width - most - 8.0).max(8.0)
        )
    };
    let along = if at.bottom() > height * 0.6 {
        let room = at.top() - GAP - 8.0;
        format!(
            "top:auto;bottom:{}px;max-height:{room}px",
            height - at.top() + GAP
        )
    } else {
        let room = height - at.bottom() - GAP - 8.0;
        format!(
            "bottom:auto;top:{}px;max-height:{room}px",
            at.bottom() + GAP
        )
    };
    let _ = menu.set_attribute("style", &format!("--po-panel:{most}px;{across};{along}"));
}

fn items(menu: &web_sys::HtmlElement) -> Vec<web_sys::HtmlElement> {
    let found = menu.query_selector_all("[role^=menuitem]");
    let found = found
        .map(|found| js_sys::Array::from(&found))
        .unwrap_or_default();
    found
        .iter()
        .filter_map(|item| item.dyn_into().ok())
        .collect()
}

/// A button, and what it opens.
#[component]
pub fn Menu<F: IntoView + 'static>(
    /// What the button is called, for whoever does not see it.
    #[prop(into)]
    label: Signal<String>,
    /// What the button shows.
    face: impl FnOnce() -> F + 'static,
    #[prop(optional, into)] class: String,
    /// Along the end of the button rather than its start.
    #[prop(optional)]
    from_the_end: bool,
    /// Just before it opens: what is in it can depend on where the button is.
    #[prop(optional, into)]
    before_it_opens: Option<Callback<web_sys::Element>>,
    children: Children,
) -> impl IntoView {
    let id = unique("menu");
    let (menu, button) = (NodeRef::<html::Div>::new(), NodeRef::<html::Button>::new());
    let is_open = RwSignal::new(false);
    provide_context(Held(menu));

    let before = move |event: web_sys::Event| {
        if let (true, Some(menu), Some(button)) = (opens(&event), menu.get(), button.get()) {
            if let Some(before) = before_it_opens {
                before.run((**button).clone());
            }
            place(&menu, &button, from_the_end, 256.0);
        }
    };
    let after = move |event: web_sys::Event| {
        is_open.set(opens(&event));
        let Some(menu) = menu.get().filter(|_| opens(&event)) else {
            return;
        };
        let items = items(&menu);
        let chosen = items
            .iter()
            .find(|item| item.get_attribute("aria-checked").as_deref() == Some("true"));
        if let Some(first) = chosen.or(items.first()) {
            let _ = first.focus();
        }
    };
    let moves = move |event: web_sys::KeyboardEvent| {
        let Some(menu) = menu.get() else { return };
        let items = items(&menu);
        let focused = document().active_element();
        let at = items
            .iter()
            .position(|item| focused.as_ref() == Some(item.as_ref()));
        if let Some(next) = rang_suivant(&event.key(), at.unwrap_or(0), items.len()) {
            event.prevent_default();
            let _ = items[next].focus();
        }
    };
    view! {
        <button type="button" node_ref=button class=format!("po-menu-button {class}") popovertarget=id.clone()
            aria-haspopup="menu" aria-expanded=move || is_open.get().to_string() aria-label=label title=label>
            {face()}
        </button>
        <div node_ref=menu id=id class="po-menu" popover="auto" role="menu" aria-label=label
            on:keydown=moves on:toggle=after on:beforetoggle=before>
            {children()}
        </div>
    }
}

/// A button, and a panel that it opens. What is in it is made when it opens, and stays while one works in it.
#[component]
pub fn Opens<F: IntoView + 'static>(
    #[prop(into)] label: Signal<String>,
    face: impl FnOnce() -> F + 'static,
    #[prop(optional, into)] class: String,
    /// How wide it is, where there is room.
    width: f64,
    children: ChildrenFn,
) -> impl IntoView {
    let id = unique("panel");
    let (panel, button) = (NodeRef::<html::Div>::new(), NodeRef::<html::Button>::new());
    let is_open = RwSignal::new(false);
    let before = move |event: web_sys::Event| {
        if let (true, Some(panel), Some(button)) = (opens(&event), panel.get(), button.get()) {
            is_open.set(true);
            place(&panel, &button, false, width);
        }
    };
    let after = move |event: web_sys::Event| {
        is_open.set(opens(&event));
        if let Some(panel) = panel.get().filter(|_| opens(&event)) {
            let _ = panel.focus();
        }
    };
    let children = StoredValue::new(children);
    view! {
        <button type="button" node_ref=button class=format!("po-menu-button {class}") popovertarget=id.clone()
            aria-haspopup="dialog" aria-expanded=move || is_open.get().to_string() aria-label=label title=label>
            {face()}
        </button>
        <div node_ref=panel id=id class="po-menu po-panel" popover="auto" role="dialog" tabindex="-1" aria-label=label
            on:toggle=after on:beforetoggle=before>
            <Show when=move || is_open.get()>{children.with_value(|it| it())}</Show>
        </div>
    }
}

#[component]
pub fn MenuItem(
    on_choice: impl Fn() + 'static,
    /// It is what is chosen now, among others.
    #[prop(optional, into)]
    chosen: Option<Signal<bool>>,
    #[prop(optional)] danger: bool,
    children: Children,
) -> impl IntoView {
    let Held(menu) = expect_context();
    let choose = move |_: ev::MouseEvent| {
        if let Some(menu) = menu.get_untracked() {
            call(&menu, "hidePopover");
        }
        on_choice();
    };
    let role = if chosen.is_some() {
        "menuitemradio"
    } else {
        "menuitem"
    };
    view! {
        <button type="button" role=role class="po-menu-item" class:po-menu-item--danger=danger tabindex="-1"
            aria-checked=move || chosen.map(|chosen| chosen.get().to_string()) on:click=choose>
            {children()}
            {chosen.map(|chosen| view! {
                <Show when=move || chosen.get()>{icon(lu::LuCheck)}</Show>
            })}
        </button>
    }
}

/// What is asked before something that cannot be undone.
#[derive(Clone)]
pub struct Confirm {
    pub title: String,
    pub what_happens: String,
}

#[derive(Clone)]
pub struct Action {
    pub label: String,
    pub icon: Icon,
    pub run: Callback<()>,
    /// It takes something away: it is written in red, and asked twice.
    pub confirm: Option<Confirm>,
}

impl Action {
    pub fn new(label: String, icon: Icon, run: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            label,
            icon,
            run: Callback::new(move |()| run()),
            confirm: None,
        }
    }

    pub fn once_sure(mut self, title: String, what_happens: String) -> Self {
        self.confirm = Some(Confirm {
            title,
            what_happens,
        });
        self
    }
}

/// What can be done with anything, wherever it is shown. It is said once for all the menus: each gives the button that
/// opens it, whose place says what it is about.
#[derive(Clone, Copy)]
pub struct WithAnything(pub Callback<web_sys::Element, Vec<Action>>);

/// What can be done with one thing, behind three dots.
#[component]
pub fn RowMenu(
    /// What the thing is called.
    #[prop(into)]
    of: Signal<String>,
    actions: Vec<Action>,
) -> impl IntoView {
    let asked = RwSignal::new(None::<Action>);
    let label = Signal::derive(move || tr!("ui.actionsFor", name = of.get()));
    let (anything, everywhere) = (use_context::<WithAnything>(), RwSignal::new(Vec::new()));
    let before = Callback::new(move |button: web_sys::Element| {
        if let Some(WithAnything(actions)) = anything {
            everywhere.set(actions.run(button));
        }
    });
    let also = move || {
        let all = everywhere.get().into_iter().map(|it| {
            let run = it.run;
            view! { <MenuItem on_choice=move || run.run(())>{icon(it.icon)}<span>{it.label}</span></MenuItem> }
        });
        all.collect_view()
    };
    view! {
        <Menu label=label class="po-row-menu" from_the_end=true before_it_opens=before face=|| icon(lu::LuEllipsis)>
            {also}
            {actions.into_iter().map(|action| {
                let (label, drawing, danger) = (action.label.clone(), action.icon, action.confirm.is_some());
                let choose = move || match action.confirm {
                    Some(_) => asked.set(Some(action.clone())),
                    None => action.run.run(()),
                };
                view! { <MenuItem on_choice=choose danger=danger>{icon(drawing)}<span>{label}</span></MenuItem> }
            }).collect_view()}
        </Menu>
        <OnceSure asked=asked />
    }
}

/// What will happen is said before it does, for an action that has something to say: a button only sets it as asked.
#[component]
pub fn OnceSure(asked: RwSignal<Option<Action>>) -> impl IntoView {
    move || {
        let action = asked.get()?;
        let Confirm {
            title,
            what_happens,
        } = action.confirm.clone()?;
        let close = Callback::new(move |()| asked.set(None));
        let sure = move |_| {
            asked.set(None);
            action.run.run(());
        };
        let label = action.label.clone();
        Some(view! {
            <Sheet title=title on_close=close actions=move || view! {
                <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>
                    {tr!("ui.cancel")}
                </button>
                <button type="button" class="vw-bouton vw-bouton--danger" on:click=sure>{label}</button>
            }>
                <p class="po-sheet-text">{what_happens}</p>
            </Sheet>
        })
    }
}
