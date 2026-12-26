use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::decisions::DecisionStatus;

use super::icon;
use super::menu::{Menu, MenuItem};
use crate::tr;

/// What a status asks of whoever looks. A shape goes with each colour: neither says it alone, the word does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    Info,
    Progress,
    Success,
    Warning,
    Danger,
    Muted,
}

impl Tone {
    pub fn class(self) -> &'static str {
        match self {
            Self::Neutral => "po-tone--neutral",
            Self::Info => "po-tone--info",
            Self::Progress => "po-tone--progress",
            Self::Success => "po-tone--success",
            Self::Warning => "po-tone--warning",
            Self::Danger => "po-tone--danger",
            Self::Muted => "po-tone--muted",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Neutral => lu::LuCircleDashed,
            Self::Info => lu::LuCircleDot,
            Self::Progress => lu::LuCirclePlay,
            Self::Success => lu::LuCircleCheck,
            Self::Warning => lu::LuCircleAlert,
            Self::Danger => lu::LuCircleX,
            Self::Muted => lu::LuCircleMinus,
        }
    }

    /// Whether it earns a mark at the edge of a row: what moves or waits, and not what is over.
    pub fn calls(self) -> bool {
        matches!(
            self,
            Self::Info | Self::Progress | Self::Warning | Self::Danger
        )
    }
}

/// The statuses of a kind of thing: their word, their tone, and those that one can choose.
pub trait Status: Clone + PartialEq + Send + Sync + 'static {
    fn all() -> Vec<Self>;
    fn tone(&self) -> Tone;
    fn word(&self) -> String;
}

impl Status for DecisionStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Proposed => Tone::Info,
            Self::Accepted => Tone::Success,
            Self::Deprecated => Tone::Warning,
            Self::Superseded => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Proposed => tr!("ui.status.proposed"),
            Self::Accepted => tr!("ui.status.accepted"),
            Self::Deprecated => tr!("ui.status.deprecated"),
            Self::Superseded => tr!("ui.status.superseded"),
        }
    }
}

fn shown<S: Status>(status: &S) -> impl IntoView + use<S> {
    let tone = status.tone();
    view! {
        <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{status.word()}</span>
    }
}

/// The status of something, that one can change where it is written.
#[component]
pub fn StatusChoice<S: Status>(
    #[prop(into)] status: Signal<S>,
    on_choice: Callback<S>,
) -> impl IntoView {
    let label = move || tr!("ui.status.menuLabel", status = status.read().word());
    view! {
        <Menu label=Signal::derive(label) class="po-status-choice"
            face=move || view! { {move || shown(&*status.read())}{icon(lu::LuChevronDown)} }>
            {S::all().into_iter().map(|it| {
                let (mine, chosen) = (it.clone(), it.clone());
                let is_it = Signal::derive(move || *status.read() == mine);
                view! {
                    <MenuItem chosen=is_it on_choice=move || on_choice.run(chosen.clone())>
                        {shown(&it)}
                    </MenuItem>
                }
            }).collect_view()}
        </Menu>
    }
}
