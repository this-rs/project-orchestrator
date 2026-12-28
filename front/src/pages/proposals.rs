use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::notes::NoteImportance;
use po_contract::rfcs::{RfcContent, RfcGoes, RfcSection, RfcSeen, RfcStatus, RfcWay};
use uuid::Uuid;

mod form;
pub(super) use form::ProposalForm;

use super::notes::{Tags, page, with_all};
use crate::address::{keep, settle};
use crate::api::{self, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, Shape, paged};
use crate::shell::Here;
use crate::texts;
use crate::ui::{
    Action, Choice, Confirm, Each, Empty, Explained, Fact, FilterBar, ListGroup, More, Notices,
    Page, RelativeTime, Row, RowMenu, RowsToCome, Select, Status, TryAgain, icon, shown,
    use_notices, words,
};
use crate::{tr, trn};

/// How many are read at once.
const AT_ONCE: usize = 100;
/// The filter that keeps everything.
const ALL: &str = "";

impl Known for RfcSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

pub fn at(id: Uuid) -> String {
    format!("/api/rfcs/{id}")
}

// ============================================================================
// How one goes on
// ============================================================================

/// What makes a proposal go on, as it is said on a button.
pub fn word_of(trigger: &str) -> String {
    match trigger {
        "propose" => tr!("siteRest.lifecycle.trigger.propose"),
        "submit_review" => tr!("siteRest.lifecycle.trigger.submitReview"),
        "accept" => tr!("siteRest.lifecycle.trigger.accept"),
        "reject" => tr!("siteRest.lifecycle.trigger.reject"),
        "supersede" => tr!("siteRest.lifecycle.trigger.supersede"),
        "revise" => tr!("siteRest.lifecycle.trigger.revise"),
        "replan" => tr!("siteRest.lifecycle.trigger.replan"),
        "start_planning" => tr!("siteRest.lifecycle.trigger.startPlanning"),
        "start_work" => tr!("siteRest.lifecycle.trigger.startWork"),
        "complete" => tr!("siteRest.lifecycle.trigger.complete"),
        other => words::spelled(other),
    }
}

pub fn drawing_of(trigger: &str) -> Icon {
    match trigger {
        "propose" | "submit_review" => lu::LuSend,
        "accept" => lu::LuThumbsUp,
        "reject" | "supersede" => lu::LuThumbsDown,
        "revise" | "replan" => lu::LuUndo2,
        "start_planning" | "start_work" | "complete" => lu::LuRocket,
        _ => lu::LuArrowRight,
    }
}

/// Where a way leads.
pub fn leads_to(way: &RfcWay) -> RfcStatus {
    RfcStatus::from(way.target_state.clone())
}

/// `→ Accepted`, in the way that one reads.
pub fn towards(status: &str) -> String {
    let arrow = match texts::current().language.right_to_left {
        true => '←',
        false => '→',
    };
    format!("{arrow} {status}")
}

/// It goes back to a step of before.
pub fn goes_back(way: &RfcWay) -> bool {
    matches!(&*way.trigger, "revise" | "replan")
}

/// What is asked before the ways that nothing comes back from.
pub fn asked_before(way: &RfcWay, title: &str) -> Option<Confirm> {
    match &*way.trigger {
        "reject" => Some(Confirm {
            title: tr!("siteRest.lifecycle.confirm.rejectTitle"),
            what_happens: tr!(
                "siteRest.lifecycle.confirm.rejectDescription",
                title = title
            ),
        }),
        "supersede" => Some(Confirm {
            title: tr!("siteRest.lifecycle.confirm.supersedeTitle"),
            what_happens: tr!(
                "siteRest.lifecycle.confirm.supersedeDescription",
                title = title
            ),
        }),
        _ => None,
    }
}

/// Makes a proposal go on, and says where it went. `then` has what it became, or nothing when it did not move.
pub fn goes(
    notices: Notices,
    id: Uuid,
    trigger: String,
    then: impl FnOnce(Option<RfcSeen>) + 'static,
) {
    leptos::task::spawn_local(async move {
        let word = word_of(&trigger);
        let goes = RfcGoes { action: trigger };
        let to = format!("{}/transition", at(id));
        match api::write::<RfcSeen>(Method::POST, &to, &goes).await {
            Ok(now) => {
                notices.done(tr!(
                    "siteKnowledge.rfc.transitionDone",
                    transition = word,
                    state = now.status.word()
                ));
                then(Some(now));
            }
            Err(why) => {
                let failed = tr!("siteKnowledge.rfc.fireFailed", trigger = word);
                notices.failed(format!("{failed} — {}", why.said()));
                then(None);
            }
        }
    });
}

// ============================================================================
// The list
// ============================================================================

/// What waits for somebody first, and what is over last.
fn place_of(status: &RfcStatus) -> u8 {
    match status {
        RfcStatus::UnderReview => 0,
        RfcStatus::Proposed => 1,
        RfcStatus::Draft => 2,
        RfcStatus::Accepted => 3,
        RfcStatus::Planning => 4,
        RfcStatus::InProgress => 5,
        RfcStatus::Other(_) => 6,
        RfcStatus::Implemented => 7,
        RfcStatus::Rejected => 8,
        RfcStatus::Superseded => 9,
    }
}

pub fn is_over(status: &RfcStatus) -> bool {
    place_of(status) > 6
}

/// By where they stand: each group keeps the order of the list.
fn in_groups(all: Vec<RfcSeen>) -> Vec<(RfcStatus, Vec<RfcSeen>)> {
    let mut groups: Vec<(RfcStatus, Vec<RfcSeen>)> = Vec::new();
    for rfc in all {
        match groups.iter_mut().find(|(status, _)| *status == rfc.status) {
            Some((_, items)) => items.push(rfc),
            None => groups.push((rfc.status.clone(), vec![rfc])),
        }
    }
    groups.sort_by_key(|(status, _)| place_of(status));
    groups
}

/// What a proposal is about: the problem when it says one, or how it begins.
pub fn says_of(sections: &[RfcSection]) -> String {
    let problem = sections
        .iter()
        .find(|it| it.title.to_lowercase().contains("problem"));
    let first = problem.or(sections.first());
    first.map(|it| words::gist(&it.content)).unwrap_or_default()
}

#[component]
pub fn Proposals() -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, project) = (kept("q"), kept("status"), kept("project"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for), ("status", status), ("project", project)]);

    let rfcs = paged(AT_ONCE, move || {
        // It is a note: whatever moves it is told as a change of one.
        live.follow(EntityType::Note);
        let (slug, project) = (here.slug.get(), project.get());
        let (status, words) = (status.get(), looked_for.get());
        move |offset: usize, limit: usize| {
            let (offset, limit) = (offset.to_string(), limit.to_string());
            let kept = |value: &str| Some(value.trim().to_string()).filter(|it| !it.is_empty());
            let (project, status, words) = (kept(&project), kept(&status), kept(&words));
            let query = [
                ("workspace_slug", Some(&*slug)),
                ("project_id", project.as_deref()),
                ("status", status.as_deref()),
                ("search", words.as_deref()),
                ("transitions", Some("true")),
                ("offset", Some(&*offset)),
                ("limit", Some(&*limit)),
            ];
            let at = with_query("/api/rfcs", &query);
            async move { page(&at).await }
        }
    });

    let statuses = RfcStatus::all().map(|it| Choice::new(it.as_str(), it.word()));
    let statuses = with_all(tr!("siteKnowledge.shared.allStatuses"), statuses);
    let on = {
        let statuses = statuses.clone();
        Signal::derive(move || {
            let of_project = here.project_named(&project.read());
            let status = status.read();
            let known = statuses.iter().find(|it| it.value == *status);
            let status = known.filter(|_| !status.is_empty());
            let on = of_project.into_iter();
            on.chain(status.map(|it| it.label.clone()))
                .collect::<Vec<_>>()
        })
    };
    let clear = Callback::new(move |()| {
        status.set(ALL.to_string());
        project.set(ALL.to_string());
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };

    let looks = Memo::new(move |_| !looked_for.read().trim().is_empty() || !on.read().is_empty());
    let groups = Memo::new(move |_| match rfcs.state.get() {
        Answer::Ready(pages) => in_groups(pages.items),
        _ => Vec::new(),
    });
    let of = move |status: &RfcStatus| {
        let status = status.clone();
        Signal::derive(move || {
            let groups = groups.read();
            let known = groups.iter().find(|(it, _)| *it == status);
            known.map(|(_, items)| items.clone()).unwrap_or_default()
        })
    };
    let every = move || -> Vec<RfcStatus> { groups.read().iter().map(|it| it.0.clone()).collect() };
    let row = move |rfc: RfcSeen| view! { <ProposalRow rfc=rfc rfcs=rfcs /> };
    let group = move |status: RfcStatus| {
        let items = of(&status);
        let count = Signal::derive(move || items.read().len());
        let title = status.word();
        // What one looks for is not hidden in a group that is folded.
        let open = Signal::derive(move || looks.get() || groups.read().len() == 1);
        if is_over(&status) {
            view! { <ListGroup title=title count=count open=open><Each of=items row=row /></ListGroup> }
                .into_any()
        } else {
            view! { <ListGroup title=title count=count><Each of=items row=row /></ListGroup> }
                .into_any()
        }
    };
    let has_more = Memo::new(move |_| {
        rfcs.state.with(|state| match state {
            Answer::Ready(pages) => pages.items.len() < pages.total,
            _ => false,
        })
    });
    let shape = Memo::new(move |_| {
        rfcs.state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| rfcs.again());
            view! { <TryAgain title=tr!("front.rfcs.loadFailed") why=why again=again /> }.into_any()
        }
        Shape::Nothing if looks.get() => view! {
            <Empty title=tr!("front.rfcs.noMatchTitle") says=tr!("front.rfcs.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteKnowledge.shared.clear")}</button>
                }) />
        }
        .into_any(),
        Shape::Nothing => view! {
            <Empty title=tr!("front.rfcs.emptyTitle") says=tr!("front.rfcs.emptyDescription") />
        }
        .into_any(),
        Shape::Something => view! {
            <For each=every key=|it| it.clone() children=group />
            <Show when=move || has_more.get()><More list=rfcs /></Show>
        }
        .into_any(),
    }
    };
    let count = Signal::derive(move || rfcs.total());
    let statuses = StoredValue::new(statuses);
    let writes = RwSignal::new(false);
    view! {
        <Page title=Concept::Proposals.name() says=tr!("nomenclature.proposals.description") count=count
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                    {icon(lu::LuPlus)}{tr!("front.rfcForm.new")}
                </button>
            })
            under=ViewFnOnce::from(move || view! {
                <Explained key="proposals" what=tr!("nomenclature.proposals.what") why=tr!("nomenclature.proposals.why")
                    different=tr!("nomenclature.proposals.different") />
                <FilterBar words=typed hint=tr!("front.rfcs.search") on=on on_clear=clear>
                    <OfProject value=project />
                    <Select label=tr!("siteKnowledge.shared.allStatuses") choices=statuses.get_value() value=status />
                </FilterBar>
            })>
            {list}
        </Page>
        <Show when=move || writes.get()>
            <ProposalForm open=writes project=project.get_untracked() on_saved=Callback::new(move |()| rfcs.again()) />
        </Show>
    }
}

/// Which project of the workspace, where there are several: its id.
#[component]
pub fn OfProject(value: RwSignal<String>) -> impl IntoView {
    let here = Here::using();
    let choices = Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        let known = known.map(|it| Choice::new(it.id.to_string(), it.name));
        with_all(tr!("siteKnowledge.shared.allProjects"), known)
    });
    view! {
        <Show when=move || { choices.read().len() > 2 }>
            <Select label=tr!("siteKnowledge.shared.allProjects") choices=choices value=value />
        </Show>
    }
}

#[component]
fn ProposalRow(rfc: RfcSeen, rfcs: Paged<RfcSeen>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = rfc.id;
    let action = |way: RfcWay| {
        let to = towards(&leads_to(&way).word());
        let label = format!("{} {to}", word_of(&way.trigger));
        let trigger = way.trigger.clone();
        let run = move || {
            goes(notices, id, trigger.clone(), move |now| match now {
                Some(now) => rfcs.amend(id, |it| *it = now),
                None => rfcs.again(),
            });
        };
        let mut action = Action::new(label, drawing_of(&way.trigger), run);
        action.confirm = asked_before(&way, &rfc.title);
        action
    };
    let ways = rfc.available_transitions.clone().unwrap_or_default();
    let actions: Vec<Action> = ways.into_iter().map(action).collect();
    let (status, importance) = (rfc.status, rfc.importance);
    let (parts, menu_of) = (rfc.sections.len(), rfc.title.clone());
    let when = rfc.created_at.timestamp_millis();
    // Said when it is more than usual.
    let matters = matches!(importance, NoteImportance::High | NoteImportance::Critical);
    let given_up = matches!(status, RfcStatus::Rejected | RfcStatus::Superseded);
    view! {
        <Row title=rfc.title href=here.one(Concept::Proposals, id) says=says_of(&rfc.sections)
            tone=Signal::stored(status.tone()) over=Signal::stored(given_up)
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || view! {
                {shown(&status)}
                {matters.then(|| shown(&importance))}
                {(parts > 1).then(|| view! { <Fact says=in_parts(parts) /> })}
                <Tags tags=rfc.tags />
            })
            menu=ViewFnOnce::from(move || (!actions.is_empty()).then(|| view! { <RowMenu of=menu_of actions=actions /> })) />
    }
}

pub fn in_parts(parts: usize) -> String {
    trn!(
        "siteKnowledge.rfc.section.one",
        "siteKnowledge.rfc.section.other",
        parts
    )
}

/// It was written as a note, whole: its one section has no name of its own.
pub fn is_whole(sections: &[RfcSection]) -> bool {
    matches!(sections, [one] if one.title == RfcContent::WHOLE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(title: &str, content: &str) -> RfcSection {
        RfcSection {
            title: title.into(),
            content: content.into(),
        }
    }

    #[test]
    fn a_proposal_is_known_by_its_problem() {
        let sections = [
            section("Context", "a cache"),
            section("The problem", "# Slow\nit is **slow**"),
        ];
        assert_eq!(says_of(&sections), "Slow it is slow");
        assert_eq!(says_of(&sections[..1]), "a cache");
        assert_eq!(says_of(&[]), "");
    }

    #[test]
    fn what_waits_comes_first_and_what_is_over_last() {
        let mut all: Vec<RfcStatus> = RfcStatus::all().collect();
        all.push(RfcStatus::Other("frozen".into()));
        all.sort_by_key(place_of);
        assert_eq!(all[0], RfcStatus::UnderReview);
        let over: Vec<_> = all.iter().filter(|it| is_over(it)).collect();
        assert_eq!(over, all[7..].iter().collect::<Vec<_>>());
    }
}
