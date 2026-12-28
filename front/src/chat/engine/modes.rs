//! What the tools of the conversation may do, next to where one writes.

use icondata_lu as lu;
use leptos::prelude::*;

use super::settings::Settings;
use super::{Mode, Target};
use crate::tr;
use crate::ui::{Menu, MenuItem, icon, use_notices};

impl Mode {
    pub(super) fn class(self) -> &'static str {
        match self {
            Self::Trust => "po-mode po-mode--trust",
            Self::AutoEdits => "po-mode po-mode--edits",
            Self::Ask => "po-mode po-mode--asks",
            Self::PlanOnly => "po-mode",
        }
    }
}

/// Those that only Claude Code has: they are read, and never asked for.
fn its_own(word: &str) -> Option<String> {
    match word {
        "auto" => Some(tr!("toolPolicy.native.auto.short")),
        "dontAsk" => Some(tr!("toolPolicy.native.dontAsk.short")),
        _ => None,
    }
}

#[component]
pub fn ModeMenu(target: Target) -> impl IntoView {
    let notices = use_notices();
    let word = Memo::new(move |_| target.mode_word());
    let is_claude = Memo::new(move |_| target.is_claude());
    let mode = Memo::new(move |_| Mode::read(&word.read()));
    let usual = Memo::new(move |_| Some(Mode::read(&target.known.rule.ready()?.mode)));
    let name = move || {
        let own = its_own(&word.read()).filter(|_| is_claude.get());
        own.unwrap_or_else(|| mode.get().name(is_claude.get()))
    };
    let label =
        Signal::derive(move || format!("{} : {}", tr!("siteChat.permissions.modeTitle"), name()));
    let one = move |it: Mode| {
        let is_it = Signal::derive(move || mode.get() == it);
        let chooses = move || {
            if !target.sets_mode(it) {
                notices.failed(tr!("front.chat.notSent"));
            }
        };
        let is_refused = move || it == Mode::Trust && target.is_never_trusted();
        view! {
            <Show when=move || !is_refused()
                fallback=|| view! { <p class="po-menu-says">{tr!("toolPolicy.trustRequiresSandbox")}</p> }>
                <MenuItem chosen=is_it on_choice=chooses>
                    <i class=it.class()></i><span>{move || it.name(is_claude.get())}</span>
                    {move || (usual.get() == Some(it)).then(|| view! { <small>{tr!("chatA-input.composer.default")}</small> })}
                </MenuItem>
            </Show>
        }
    };
    let sets = RwSignal::new(false);
    view! {
        <Show when=move || sets.get()><Settings target=target open=sets /></Show>
        <Menu label=label class="po-runs"
            face=move || view! { <i class=move || mode.get().class()></i><span>{name}</span>{icon(lu::LuChevronDown)} }>
            {Mode::ALL.map(one).collect_view()}
            <hr />
            <MenuItem on_choice=move || sets.set(true)>{icon(lu::LuSlidersHorizontal)}<span>{tr!("siteChat.permissions.title")}"…"</span></MenuItem>
        </Menu>
    }
}
