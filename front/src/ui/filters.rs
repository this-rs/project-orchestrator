use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;

use super::icon;
use super::menu::unique;
use crate::tr;

/// Looks for words. Escape empties it.
#[component]
pub fn Search(words: RwSignal<String>, #[prop(into)] hint: String) -> impl IntoView {
    let field = NodeRef::<html::Input>::new();
    let clear = move || {
        words.set(String::new());
        if let Some(field) = field.get() {
            let _ = field.focus();
        }
    };
    let name = hint.trim_end_matches(['.', '…']).to_string();
    view! {
        <div class="po-search">
            {icon(lu::LuSearch)}
            <input node_ref=field type="search" placeholder=hint aria-label=name prop:value=words
                on:input=move |event| words.set(event_target_value(&event))
                on:keydown=move |event| {
                    if event.key() == "Escape" && !words.read_untracked().is_empty() {
                        event.prevent_default();
                        clear();
                    }
                } />
            <Show when=move || !words.read().is_empty()>
                <button type="button" class="po-search-clear" aria-label=tr!("ui.filterBar.clearSearch")
                    on:click=move |_| clear()>
                    {icon(lu::LuX)}
                </button>
            </Show>
        </div>
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub value: String,
    pub label: String,
}

impl Choice {
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
        }
    }
}

/// One among several: the list of the system, which every phone and every reader of screens knows.
#[component]
pub fn Select(
    #[prop(into)] label: String,
    #[prop(into)] choices: Signal<Vec<Choice>>,
    value: RwSignal<String>,
    /// The name is seen above it, and not only heard.
    #[prop(optional)]
    titled: bool,
) -> impl IntoView {
    let id = unique("select");
    let name = (!titled).then(|| label.clone());
    view! {
        <div class="vw-champ">
            {titled.then(|| view! { <label class="vw-champ-label" for=id.clone()>{label}</label> })}
            <span class="po-select">
                <select id=id aria-label=name prop:value=value on:change=move |event| value.set(event_target_value(&event))>
                    <For each=move || choices.get() key=|choice| choice.value.clone() let(choice)>
                        <option value=choice.value.clone() selected=move || *value.read() == choice.value>
                            {choice.label.clone()}
                        </option>
                    </For>
                </select>
                {icon(lu::LuChevronDown)}
            </span>
        </div>
    }
}

/// What a list is looked at through: words, and the filters, behind a button that says how many are on.
#[component]
pub fn FilterBar(
    /// The words that are looked for. Without them, there are only the filters.
    #[prop(optional)]
    words: Option<RwSignal<String>>,
    #[prop(optional, into)] hint: String,
    /// What each filter that is on keeps.
    #[prop(into)]
    on: Signal<Vec<String>>,
    on_clear: Callback<()>,
    /// Next to the words: how they are looked for.
    #[prop(optional, into)]
    beside: ViewFnOnce,
    children: ChildrenFn,
) -> impl IntoView {
    let id = unique("filters");
    let is_open = RwSignal::new(!on.read_untracked().is_empty());
    let count = move || on.read().len();
    let label = move || match count() {
        0 => tr!("ui.filterBar.filters"),
        n => tr!("ui.filterBar.filtersActive", count = n),
    };
    let panel = id.clone();
    view! {
        <div class="po-filters">
            <div class="po-filters-line">
                {words.map(|words| view! { <Search words=words hint=hint /> })}
                {beside.run()}
                <button type="button" class="po-icon-button" class:po-icon-button--on=move || count() != 0
                    aria-expanded=move || is_open.get().to_string() aria-controls=id aria-label=label title=label
                    on:click=move |_| is_open.update(|it| *it = !*it)>
                    {icon(lu::LuSlidersHorizontal)}
                    <Show when=move || count() != 0><span class="po-count-badge" aria-hidden="true">{count}</span></Show>
                </button>
            </div>
            <div id=panel class="po-filters-panel" hidden=move || !is_open.get()>{children()}</div>
            <Show when=move || count() != 0>
                <p class="po-filters-on">
                    <span>{move || on.read().join(" · ")}</span>
                    <button type="button" class="po-link" on:click=move |_| on_clear.run(())>{tr!("ui.clear")}</button>
                </p>
            </Show>
        </div>
    }
}
