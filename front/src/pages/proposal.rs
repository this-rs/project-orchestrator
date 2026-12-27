use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::rfcs::{RfcSection, RfcSeen, RfcStatus, RfcWay};
use uuid::Uuid;

use super::conversations::Conversations;
use super::one::{One, Without, named_here};
use super::proposals::{
    ProposalForm, asked_before, drawing_of, goes, goes_back, in_parts, is_over, is_whole, leads_to,
    towards, word_of,
};
use crate::api::{self, encoded};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{Concept, in_workspace};
use crate::reading::{Reading, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Confirm, Fact, Facts, Prose, RelativeTime, RowMenu, Section, Sheet, Status, Tone,
    copied, icon, shown, use_notices, words,
};

/// From so many parts, there are links to them.
const MANY: usize = 4;

/// One proposal: where it stands, what can come next, and what it says.
#[component]
pub fn Proposal() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let rfc = reading(move || {
        live.follow(EntityType::Note);
        let at = format!("/api/rfcs/{}", encoded(&id.read()));
        async move { api::get::<RfcSeen>(&at).await }
    });
    let without = Without {
        not_there: tr!("siteKnowledge.rfc.loadFailedTitle"),
        back: Concept::Proposals.name(),
        failed: tr!("siteKnowledge.rfc.loadFailedTitle"),
    };
    let title = |rfc: &RfcSeen| rfc.title.clone();
    let page = move |id, it| view! { <Whole id=id it=it rfc=rfc /> };
    view! { <One of=rfc among=Concept::Proposals title=title without=without page=page /> }
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<RfcSeen>>, rfc: Reading<RfcSeen>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let title = Signal::derive(move || {
        let it = it.read();
        it.as_ref().map(|it| it.title.clone()).unwrap_or_default()
    });
    let status = Memo::new(move |_| {
        let it = it.read();
        it.as_ref().map_or(RfcStatus::Draft, |it| it.status.clone())
    });
    let ways = Memo::new(move |_| {
        let it = it.read();
        let ways = it.as_ref().and_then(|it| it.available_transitions.clone());
        ways.unwrap_or_default()
    });

    // One step at a time: what is asked before it, then the step on its way.
    let asked = RwSignal::new(None::<RfcWay>);
    let goes_on = RwSignal::new(None::<String>);
    let go = move |way: RfcWay| {
        goes_on.set(Some(way.trigger.clone()));
        goes(notices, id, way.trigger, move |now| {
            match now {
                Some(now) => rfc.amend(|it| *it = now),
                None => rfc.again(),
            }
            goes_on.try_set(None);
        });
    };
    let step = move |way: RfcWay, first: bool| {
        let ends = asked_before(&way, "").is_some();
        let (word, to) = (word_of(&way.trigger), leads_to(&way).word());
        let (drawing, trigger) = (drawing_of(&way.trigger), way.trigger.clone());
        let on_its_way = move || goes_on.read().as_ref() == Some(&trigger);
        let press = move |_| match ends {
            true => asked.set(Some(way.clone())),
            false => go(way.clone()),
        };
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit" class=("vw-bouton--primaire", first)
                class=("vw-bouton--danger", ends) aria-busy=move || on_its_way().then_some("true")
                disabled=move || goes_on.read().is_some() on:click=press>
                {icon(drawing)}{word}<span class="po-step-to">{towards(&to)}</span>
            </button>
        }
    };
    // The step that takes it further comes first, by its title. The others are under where it stands.
    let further = Memo::new(move |_| {
        let ways = ways.read();
        let further = |way: &&RfcWay| asked_before(way, "").is_none() && !goes_back(way);
        ways.iter().find(further).cloned()
    });
    let others = Memo::new(move |_| {
        let first = further.read();
        let others = ways.get().into_iter();
        others
            .filter(|way| first.as_ref() != Some(way))
            .collect::<Vec<_>>()
    });

    let copy_markdown = move || {
        if let Some(it) = it.get_untracked() {
            let what = tr!("siteKnowledge.rfc.whatMarkdown");
            let done = tr!("siteKnowledge.rfc.copied", what = what);
            copied(notices, in_markdown(&it), done);
        }
    };
    let copy_id = move || {
        let what = tr!("siteKnowledge.rfc.whatId");
        let done = tr!("siteKnowledge.rfc.copied", what = what);
        copied(notices, id.to_string(), done);
    };
    let editing = RwSignal::new(false);
    let actions = vec![
        Action::new(tr!("siteKnowledge.shared.edit"), lu::LuPencil, move || {
            editing.set(true)
        }),
        Action::new(
            tr!("siteKnowledge.rfc.copyMarkdown"),
            lu::LuCopy,
            copy_markdown,
        ),
        Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuHash, copy_id),
    ];
    let facts = move || {
        let it = it.get()?;
        Some(view! {
            {shown(&it.importance)}
            <RelativeTime ms=it.created_at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.rfc.createdPrefix")) />
            {(it.sections.len() > 1).then(|| view! { <Fact says=in_parts(it.sections.len()) /> })}
            {it.tags.into_iter().map(|tag| view! { <bdi class="po-tag">"#"{tag}</bdi> }).collect_view()}
        })
    };
    let sections = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .map(|it| it.sections.clone())
            .unwrap_or_default()
    });
    let list = move || Concept::Proposals.at(&here.slug.read());
    let sure = move || {
        let way = asked.get()?;
        let Confirm {
            title,
            what_happens,
        } = asked_before(&way, &title.read_untracked())?;
        let word = word_of(&way.trigger);
        let close = Callback::new(move |()| asked.set(None));
        let yes = move |_| {
            asked.set(None);
            go(way.clone());
        };
        Some(view! {
            <Sheet title=title on_close=close actions=move || view! {
                <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
                <button type="button" class="vw-bouton vw-bouton--danger" on:click=yes>{word}</button>
            }>
                <p class="po-sheet-text">{what_happens}</p>
            </Sheet>
        })
    };

    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Proposals.icon())}{Concept::Proposals.name()}</a>
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does">
                        {move || further.get().map(|way| step(way, true))}
                        <RowMenu of=title actions=actions />
                    </div>
                </div>
                <div class="po-row-facts">{move || shown(&*status.read())}{facts}</div>
            </header>

            <Section title=tr!("siteKnowledge.rfc.lifecycle") says=tr!("siteKnowledge.rfc.lifecycleDescription")>
                <div class="po-card">
                    <Progress status=status next=Signal::derive(move || further.read().as_ref().map(leads_to)) />
                    {move || (ways.read().is_empty() && !is_over(&status.read())).then(|| view! {
                        <p class="po-hint">{tr!("siteKnowledge.rfc.noStep")}</p>
                    })}
                    {move || (!others.read().is_empty()).then(|| view! {
                        <div class="po-steps-other">{others.get().into_iter().map(|way| step(way, false)).collect_view()}</div>
                    })}
                </div>
            </Section>

            {move || view! { <Parts sections=sections.get() /> }}
            <Conversations of="note" id=id />

            <Section title=tr!("siteKnowledge.rfc.details")>
                {move || it.get().map(|it| view! { <Facts items=details(it, &here.slug.read()) /> })}
            </Section>
        </article>
        {sure}
        // Snapshot when opened so a live update cannot replace work in progress.
        {move || editing.get().then(|| it.get_untracked()).flatten().map(|before| view! {
            <ProposalForm open=editing before=before on_saved=Callback::new(move |()| rfc.again()) />
        })}
    }
}

/// How far it went: a bar of its steps, the sentence that says it, and their names. A project can have a life of its own
/// for its proposals: one that does not go by these steps only says where it stands.
#[component]
fn Progress(
    status: Memo<RfcStatus>,
    /// Where it goes from there, as the server says it.
    #[prop(into)]
    next: Signal<Option<RfcStatus>>,
) -> impl IntoView {
    const STEPS: [RfcStatus; 7] = RfcStatus::STEPS;
    let at = move || STEPS.iter().position(|step| *step == *status.read());
    let goes_by_them = Memo::new(move |_| {
        let known = !matches!(*status.read(), RfcStatus::Other(_));
        let after = at().and_then(|at| STEPS.get(at + 1));
        known && next.read().as_ref().is_none_or(|next| after == Some(next))
    });
    let bar = move || {
        let (at, tone) = (at(), status.read().tone().class());
        let given_up = matches!(*status.read(), RfcStatus::Rejected | RfcStatus::Superseded);
        let class = move |n: usize| match at {
            _ if given_up => tone,
            Some(at) if n < at => Tone::Success.class(),
            Some(at) if n == at => tone,
            _ => "",
        };
        (0..STEPS.len())
            .map(|n| view! { <span class=class(n)></span> })
            .collect_view()
    };
    let names = move || {
        let at = at();
        let name = move |(n, step): (usize, &RfcStatus)| {
            let (done, now) = (at.is_some_and(|at| n < at), at == Some(n));
            let drawing = match (done, now) {
                (true, _) => Some(lu::LuCheck),
                (_, true) => Some(step.tone().icon()),
                _ => None,
            };
            view! {
                <li class:po-step--done=done class:po-step--now=now aria-current=now.then_some("step")>
                    {drawing.map(icon)}{name_of(step)}
                    {done.then(|| view! { <span class="po-unseen">" "{tr!("siteKnowledge.lifecycle.doneSr")}</span> })}
                </li>
            }
        };
        STEPS.iter().enumerate().map(name).collect_view()
    };
    view! {
        <Show when=move || goes_by_them.get() fallback=move || shown(&*status.read())>
            <div class="po-steps-bar" aria-hidden="true">{bar}</div>
            <p class="po-steps-says">{move || sentence(&status.read())}</p>
            <ol class="po-steps" aria-label=tr!("siteKnowledge.lifecycle.stepsAria")>{names}</ol>
        </Show>
    }
}

/// A step, as a noun: what it is a time of.
fn name_of(step: &RfcStatus) -> String {
    match step {
        RfcStatus::Draft => tr!("siteRest.lifecycle.step.draft"),
        RfcStatus::Proposed => tr!("siteRest.lifecycle.step.proposed"),
        RfcStatus::UnderReview => tr!("siteRest.lifecycle.step.review"),
        RfcStatus::Accepted => tr!("siteRest.lifecycle.step.accepted"),
        RfcStatus::Planning => tr!("siteRest.lifecycle.step.planning"),
        RfcStatus::InProgress => tr!("siteRest.lifecycle.step.inProgress"),
        RfcStatus::Implemented => tr!("siteRest.lifecycle.step.implemented"),
        other => other.word(),
    }
}

/// Where it stands, in words: a colour never says it alone.
fn sentence(status: &RfcStatus) -> String {
    match status {
        RfcStatus::Rejected => return tr!("siteRest.lifecycle.closedRejected"),
        RfcStatus::Superseded => return tr!("siteRest.lifecycle.closedSuperseded"),
        _ => {}
    }
    let steps = RfcStatus::STEPS;
    let Some(at) = steps.iter().position(|step| step == status) else {
        return status.word();
    };
    let (step, total, status) = (at + 1, steps.len(), status.word());
    match steps.get(step) {
        Some(next) => tr!(
            "siteRest.lifecycle.position",
            step = step,
            total = total,
            status = status,
            next = name_of(next)
        ),
        None => tr!(
            "siteRest.lifecycle.done",
            step = step,
            total = total,
            status = status
        ),
    }
}

/// What it says, part by part.
#[component]
fn Parts(sections: Vec<RfcSection>) -> impl IntoView {
    let whole = is_whole(&sections);
    let links = (sections.len() >= MANY).then(|| {
        let link = |(n, it): (usize, &RfcSection)| {
            let to = format!("part-{n}");
            let at = format!("#{to}");
            // The page scrolls in its frame, and the address stays that of the proposal.
            let go = move |event: web_sys::MouseEvent| {
                event.prevent_default();
                if let Some(part) = document().get_element_by_id(&to) {
                    part.scroll_into_view();
                }
            };
            view! { <a href=at on:click=go><bdi>{it.title.clone()}</bdi></a> }
        };
        let links = sections.iter().enumerate().map(link).collect_view();
        view! { <nav class="po-jumps" aria-label=tr!("siteKnowledge.rfc.sections")>{links}</nav> }
    });
    let parts = sections.into_iter().enumerate().map(|(n, it)| {
        let title = if whole {
            tr!("siteKnowledge.rfc.content")
        } else {
            it.title
        };
        view! {
            <div id=format!("part-{n}")>
                <Section title=title.clone()>
                    <div class="po-card"><Prose text=words::under(&title, &it.content).to_string() /></div>
                </Section>
            </div>
        }
    });
    view! { {links}{parts.collect_view()} }
}

fn details(it: RfcSeen, workspace: &str) -> Vec<(String, AnyView)> {
    let run = match it.protocol_run_id {
        Some(run) => {
            let short: String = run.chars().take(8).collect();
            if crate::nav::standalone() {
                view! { <code>{short}</code> }.into_any()
            } else {
                let protocols = in_workspace(false, workspace, Concept::Protocols.segment());
                view! { <a class="po-link" href=protocols rel="external"><code>{short}</code></a> }
                    .into_any()
            }
        }
        None => tr!("siteKnowledge.rfc.notLinked").into_any(),
    };
    let created = in_full(&Moment::at(it.created_at.timestamp_millis()));
    let id = view! { <code>{it.id.to_string()}</code> };
    vec![
        (tr!("siteKnowledge.rfc.state"), shown(&it.status).into_any()),
        (
            tr!("siteKnowledge.rfc.importance"),
            shown(&it.importance).into_any(),
        ),
        (tr!("siteKnowledge.rfc.created"), created.into_any()),
        (tr!("siteKnowledge.rfc.author"), it.created_by.into_any()),
        (tr!("siteKnowledge.rfc.protocolRun"), run),
        (tr!("siteKnowledge.rfc.idLabel"), id.into_any()),
    ]
}

/// The whole of it, to paste elsewhere.
fn in_markdown(it: &RfcSeen) -> String {
    let mut out = format!(
        "# {}\n\n**Status:** {}\n**Importance:** {}\n**Created:** {}\n",
        it.title,
        it.status.as_str(),
        it.importance,
        it.created_at.to_rfc3339(),
    );
    if !it.tags.is_empty() {
        out.push_str(&format!("**Tags:** {}\n", it.tags.join(", ")));
    }
    out.push_str("\n---\n");
    for section in &it.sections {
        if !is_whole(&it.sections) {
            out.push_str(&format!("\n## {}\n", section.title));
        }
        out.push_str(&format!("\n{}\n", section.content.trim()));
    }
    out
}

#[cfg(test)]
mod tests {
    use po_contract::notes::NoteImportance;

    use super::*;

    #[test]
    fn it_is_copied_whole() {
        let section = |title: &str| RfcSection {
            title: title.into(),
            content: "it is slow\n".into(),
        };
        let mut rfc = RfcSeen {
            id: Uuid::nil(),
            title: "A cache".into(),
            status: RfcStatus::UnderReview,
            importance: NoteImportance::High,
            sections: vec![section("Content")],
            protocol_run_id: None,
            current_state: None,
            available_transitions: None,
            created_at: "2026-12-26T10:00:00Z".parse().unwrap(),
            updated_at: None,
            created_by: "api".into(),
            tags: vec!["io".into()],
        };
        let head = "# A cache\n\n**Status:** under_review\n**Importance:** high\n\
                    **Created:** 2026-12-26T10:00:00+00:00\n**Tags:** io\n\n---\n";
        assert_eq!(in_markdown(&rfc), format!("{head}\nit is slow\n"));
        rfc.sections.push(section("How"));
        let parts = "\n## Content\n\nit is slow\n\n## How\n\nit is slow\n";
        assert_eq!(in_markdown(&rfc), format!("{head}{parts}"));
    }
}
