use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::decisions::DecisionStatus;
use po_contract::deployments::DeploymentStatus;
use po_contract::notes::{NoteImportance, NoteStatus};
use po_contract::objectives::MilestoneStatus;
use po_contract::personas::PersonaStatus;
use po_contract::plans::PlanStatus;
use po_contract::projects::ReleaseStatus;
use po_contract::protocols::RunStatus;
use po_contract::rfcs::RfcStatus;
use po_contract::skills::SkillStatus;
use po_contract::tasks::{StepStatus, TaskStatus};
use serde::de::DeserializeOwned;

use super::icon;
use super::menu::{Menu, MenuItem};
use super::words::spelled;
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
    /// Those that one can choose from here, this one among them.
    fn next(&self) -> Vec<Self> {
        Self::all()
    }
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

impl Status for NoteStatus {
    fn all() -> Vec<Self> {
        vec![
            Self::Active,
            Self::NeedsReview,
            Self::Stale,
            Self::Obsolete,
            Self::Archived,
        ]
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Active => Tone::Success,
            Self::NeedsReview => Tone::Warning,
            Self::Stale => Tone::Neutral,
            Self::Obsolete => Tone::Danger,
            Self::Archived => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Active => tr!("ui.status.active"),
            Self::NeedsReview => tr!("ui.status.needs_review"),
            Self::Stale => tr!("ui.status.stale"),
            Self::Obsolete => tr!("ui.status.obsolete"),
            Self::Archived => tr!("ui.status.archived"),
        }
    }
}

impl Status for NoteImportance {
    fn all() -> Vec<Self> {
        vec![Self::Low, Self::Medium, Self::High, Self::Critical]
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Low => Tone::Muted,
            Self::Medium => Tone::Neutral,
            Self::High => Tone::Warning,
            Self::Critical => Tone::Danger,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Low => tr!("ui.status.low"),
            Self::Medium => tr!("ui.status.medium"),
            Self::High => tr!("ui.status.high"),
            Self::Critical => tr!("ui.status.critical"),
        }
    }
}

impl Status for RfcStatus {
    fn all() -> Vec<Self> {
        Self::all().collect()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Draft | Self::Other(_) => Tone::Neutral,
            Self::Proposed | Self::UnderReview => Tone::Info,
            Self::Accepted | Self::Implemented => Tone::Success,
            Self::Planning | Self::InProgress => Tone::Progress,
            Self::Rejected => Tone::Danger,
            Self::Superseded => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Draft => tr!("ui.status.draft"),
            Self::Proposed => tr!("ui.status.proposed"),
            Self::UnderReview => tr!("ui.status.under_review"),
            Self::Accepted => tr!("ui.status.accepted"),
            Self::Planning => tr!("ui.status.planning"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Implemented => tr!("ui.status.implemented"),
            Self::Rejected => tr!("ui.status.rejected"),
            Self::Superseded => tr!("ui.status.superseded"),
            Self::Other(name) => spelled(name),
        }
    }
}

impl Status for PlanStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Draft => Tone::Neutral,
            Self::Approved => Tone::Info,
            Self::InProgress => Tone::Progress,
            Self::Completed => Tone::Success,
            Self::Cancelled => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Draft => tr!("ui.status.draft"),
            Self::Approved => tr!("ui.status.approved"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Completed => tr!("ui.status.completed"),
            Self::Cancelled => tr!("ui.status.cancelled"),
        }
    }
}

impl Status for TaskStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Pending => Tone::Neutral,
            Self::InProgress => Tone::Progress,
            Self::Blocked | Self::Interrupted => Tone::Warning,
            Self::Completed => Tone::Success,
            Self::Failed => Tone::Danger,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Pending => tr!("ui.status.pending"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Blocked => tr!("ui.status.blocked"),
            Self::Completed => tr!("ui.status.completed"),
            Self::Failed => tr!("ui.status.failed"),
            Self::Interrupted => tr!("ui.status.interrupted"),
        }
    }
}

impl Status for MilestoneStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Planned => Tone::Neutral,
            Self::Open => Tone::Info,
            Self::InProgress => Tone::Progress,
            Self::Completed => Tone::Success,
            Self::Closed => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Planned => tr!("ui.status.planned"),
            Self::Open => tr!("ui.status.open"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Completed => tr!("ui.status.completed"),
            Self::Closed => tr!("ui.status.closed"),
        }
    }
}

impl Status for ReleaseStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Planned => Tone::Neutral,
            Self::InProgress => Tone::Progress,
            Self::Released => Tone::Success,
            Self::Cancelled => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Planned => tr!("ui.status.planned"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Released => tr!("ui.status.released"),
            Self::Cancelled => tr!("ui.status.cancelled"),
        }
    }
}

impl Status for DeploymentStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Pending => Tone::Neutral,
            Self::Running => Tone::Progress,
            Self::Succeeded => Tone::Success,
            Self::Failed => Tone::Danger,
            Self::RolledBack => Tone::Warning,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Pending => tr!("deployments.status.pending"),
            Self::Running => tr!("deployments.status.running"),
            Self::Succeeded => tr!("deployments.status.succeeded"),
            Self::Failed => tr!("deployments.status.failed"),
            Self::RolledBack => tr!("deployments.status.rolled_back"),
        }
    }
}

impl Status for PersonaStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Active => Tone::Success,
            Self::Emerging => Tone::Info,
            Self::Dormant => Tone::Neutral,
            Self::Archived => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Active => tr!("ui.status.active"),
            Self::Emerging => tr!("ui.status.emerging"),
            Self::Dormant => tr!("ui.status.dormant"),
            Self::Archived => tr!("ui.status.archived"),
        }
    }
}

impl Status for SkillStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    /// One does not come back from the archives: that is an action of its own, which asks first.
    fn next(&self) -> Vec<Self> {
        let can = |to: &Self| to == self || (*to != Self::Archived && self.can_transition_to(*to));
        Self::all().into_iter().filter(can).collect()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Active => Tone::Success,
            Self::Emerging | Self::Imported => Tone::Info,
            Self::Dormant => Tone::Neutral,
            Self::Archived => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Active => tr!("ui.status.active"),
            Self::Emerging => tr!("ui.status.emerging"),
            Self::Imported => tr!("ui.status.imported"),
            Self::Dormant => tr!("ui.status.dormant"),
            Self::Archived => tr!("ui.status.archived"),
        }
    }
}

impl Status for RunStatus {
    fn all() -> Vec<Self> {
        vec![
            Self::Running,
            Self::Completed,
            Self::Failed,
            Self::Cancelled,
        ]
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Running => Tone::Progress,
            Self::Completed => Tone::Success,
            Self::Failed => Tone::Danger,
            Self::Cancelled => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Running => tr!("ui.status.running"),
            Self::Completed => tr!("ui.status.completed"),
            Self::Failed => tr!("ui.status.failed"),
            Self::Cancelled => tr!("ui.status.cancelled"),
        }
    }
}

impl Status for StepStatus {
    fn all() -> Vec<Self> {
        Self::ALL.to_vec()
    }

    fn tone(&self) -> Tone {
        match self {
            Self::Pending => Tone::Neutral,
            Self::InProgress => Tone::Progress,
            Self::Completed => Tone::Success,
            Self::Skipped => Tone::Muted,
        }
    }

    fn word(&self) -> String {
        match self {
            Self::Pending => tr!("ui.status.pending"),
            Self::InProgress => tr!("ui.status.in_progress"),
            Self::Completed => tr!("ui.status.completed"),
            Self::Skipped => tr!("ui.status.skipped"),
        }
    }
}

/// How much something matters, from 1 to 10: `P8`. Nothing when nobody said it.
#[component]
pub fn Priority(of: Option<i32>) -> impl IntoView {
    let of = of.filter(|n| *n > 0)?;
    let (tone, says) = match of {
        9.. => (Tone::Danger, tr!("ui.priority.critical", n = of)),
        7.. => (Tone::Warning, tr!("ui.priority.high", n = of)),
        4.. => (Tone::Neutral, tr!("ui.priority.normal", n = of)),
        _ => (Tone::Muted, tr!("ui.priority.low", n = of)),
    };
    Some(
        view! { <span class=format!("po-priority {}", tone.class()) title=says.clone() aria-label=says>"P"{of}</span> },
    )
}

/// A status that is only said.
pub fn shown<S: Status>(status: &S) -> impl IntoView + use<S> {
    let tone = status.tone();
    view! {
        <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{status.word()}</span>
    }
}

/// How something stands, from its kind and the word of the wire: one that is not known here is said with that word.
pub fn stands(kind: &str, status: &str) -> AnyView {
    fn of<S: Status + DeserializeOwned>(status: &str) -> Option<AnyView> {
        let status = serde_json::from_value::<S>(status.into()).ok()?;
        Some(shown(&status).into_any())
    }
    let known = match kind {
        "task" => of::<TaskStatus>(status),
        "plan" => of::<PlanStatus>(status),
        "step" => of::<StepStatus>(status),
        "note" => of::<NoteStatus>(status),
        "decision" => of::<DecisionStatus>(status),
        "milestone" | "workspace_milestone" => of::<MilestoneStatus>(status),
        "release" => of::<ReleaseStatus>(status),
        "deployment" => of::<DeploymentStatus>(status),
        "rfc" => of::<RfcStatus>(status),
        "protocol_run" => of::<RunStatus>(status),
        _ => None,
    };
    known.unwrap_or_else(|| {
        view! { <span class="po-status">{super::words::spelled(status)}</span> }.into_any()
    })
}

/// The status of something, that one can change where it is written.
#[component]
pub fn StatusChoice<S: Status>(
    #[prop(into)] status: Signal<S>,
    on_choice: Callback<S>,
) -> impl IntoView {
    let label = move || tr!("ui.status.menuLabel", status = status.read().word());
    let next = Memo::new(move |_| status.read().next());
    let choices = move |next: Vec<S>| {
        let one = move |it: S| {
            let (mine, chosen) = (it.clone(), it.clone());
            let is_it = Signal::derive(move || *status.read() == mine);
            view! {
                <MenuItem chosen=is_it on_choice=move || on_choice.run(chosen.clone())>
                    {shown(&it)}
                </MenuItem>
            }
        };
        view! {
            <Menu label=Signal::derive(label) class="po-status-choice"
                face=move || view! { {move || shown(&*status.read())}{icon(lu::LuChevronDown)} }>
                {next.into_iter().map(one).collect_view()}
            </Menu>
        }
        .into_any()
    };
    // Nowhere to go: it is only said.
    move || match next.get() {
        next if next.len() < 2 => shown(&*status.read()).into_any(),
        next => choices(next),
    }
}
