use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::events::EntityType;
use po_contract::objectives::{
    AddPlanRequest, MilestoneStatus, ObjectiveOfProject as OfProject,
    ObjectiveOfWorkspace as OfWorkspace, ObjectiveSeen, PlanToward, TaskToward,
};
use po_contract::plans::{PlanSeen, TasksDone};
use po_contract::tasks::TaskStatus;
use uuid::Uuid;

use super::objectives::{Write, at, delete, stands};
use super::one::{One, Without, named_here};
use super::parts::{AddButton, Due};
use super::plans::Done;
use super::projects::page_of;
use super::relations::{LinkOne, Linked, unlink};
use crate::api::{self, encoded};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Known, Reading, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{
    Action, Fact, Facts, Prose, RelativeTime, Row, RowMenu, Section, Status, StatusChoice, copied,
    icon, shown, use_notices, words,
};

impl Known for OfProject {
    fn id(&self) -> Uuid {
        self.milestone.id
    }
}

impl Known for PlanToward {
    fn id(&self) -> Uuid {
        self.id
    }
}

#[component]
pub fn ObjectiveOfWorkspace() -> impl IntoView {
    page(|id| async move {
        let at = format!("/api/workspace-milestones/{id}");
        let it: OfWorkspace = api::get(&at).await?;
        Ok(OfProject {
            milestone: it.milestone,
            plans: it.plans,
            progress: it.progress,
        })
    })
}

#[component]
pub fn ObjectiveOfProject() -> impl IntoView {
    page(|id| async move {
        let at = format!("/api/milestones/{id}?include_tasks=false");
        api::get::<OfProject>(&at).await
    })
}

/// One objective, wherever it is kept: how far it is, and the plans that work toward it.
fn page<F>(read: impl Fn(String) -> F + 'static) -> impl IntoView
where
    F: Future<Output = api::Asked<OfProject>> + 'static,
{
    let (live, id) = (live::using(), named_here());
    let objective = reading(move || {
        for what in [
            EntityType::Milestone,
            EntityType::WorkspaceMilestone,
            EntityType::Plan,
            EntityType::Task,
        ] {
            live.follow(what);
        }
        read(encoded(&id.read()))
    });
    let without = Without {
        not_there: tr!("front.objectives.loadFailed"),
        back: Concept::Objectives.name(),
        failed: tr!("front.objectives.loadFailed"),
    };
    let title = |it: &OfProject| it.milestone.title.clone();
    let page = move |id, it| view! { <Whole id=id it=it objective=objective /> };
    view! { <One of=objective among=Concept::Objectives title=title without=without page=page /> }
}

/// What is open above the page.
#[derive(Debug, Clone, PartialEq)]
enum Doing {
    Itself(ObjectiveSeen),
    APlan,
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<OfProject>>, objective: Reading<OfProject>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let its = Memo::new(move |_| it.read().as_ref().map(|it| it.milestone.clone()));
    let plans = Memo::new(move |_| it.get().map(|it| it.plans).unwrap_or_default());
    let progress = Signal::derive(move || it.read().as_ref().map(|it| it.progress));
    // Where it is kept does not change.
    let place = its.get_untracked().as_ref().map(at).unwrap_or_default();
    let place = StoredValue::new(place);
    let title = Signal::derive(move || {
        let its = its.read();
        its.as_ref().map(|it| it.title.clone()).unwrap_or_default()
    });
    let status = Signal::derive(move || {
        let its = its.read();
        its.as_ref()
            .map_or(MilestoneStatus::Open, |it| it.status.clone())
    });
    let choose = Callback::new(move |status: MilestoneStatus| {
        stands(notices, place.get_value(), status.clone(), move || {
            objective.again()
        });
        objective.amend(move |it| it.milestone.status = status);
    });
    let doing = RwSignal::new(None::<Doing>);
    let go = StoredValue::new_local(use_navigate());
    let remove = move || {
        let to = Concept::Objectives.at(&here.slug.get_untracked());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &place.get_value(), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("front.objectives.deleted"));
                    go.try_with_value(|go| go(nav::within(&to), Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            doing.set(its.get_untracked().map(Doing::Itself))
        }),
        Action::new(tr!("milestones.detail.linkPlan"), lu::LuLink2, move || {
            doing.set(Some(Doing::APlan))
        }),
        Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuHash, move || {
            copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"))
        }),
        delete(remove),
    ];

    let project = Memo::new(move |_| {
        let of = its.read().as_ref()?.project_id?;
        let all = here.projects.ready()?;
        all.into_iter().find(|it| it.id == of)
    });
    let parents = move || {
        project.get().map(|it| {
            let at = page_of(&here.slug.read(), &it.slug);
            view! { <a class="po-parent" href=at>{icon(Concept::Projects.icon())}<bdi>{it.name}</bdi></a> }
        })
    };
    let facts = move || {
        let its = its.get()?;
        let over = its.status.is_over();
        let ended = its.closed_at.filter(|_| over);
        let tags = its.tags.into_iter();
        Some(view! {
            <Done of=progress />
            {its.target_date.map(|due| view! { <Due at=due over=over /> })}
            {ended.map(|at| {
                let before = format!("{} ", tr!("front.objectives.ended"));
                view! { <RelativeTime ms=at.timestamp_millis() before=before /> }
            })}
            {tags.map(|tag| view! { <bdi class="po-tag">"#"{tag}</bdi> }).collect_view()}
        })
    };
    let description = Memo::new(move |_| {
        let its = its.read();
        let its = its.as_ref();
        its.map(|it| words::under(&it.title, it.description.as_deref().unwrap_or_default()))
            .unwrap_or_default()
            .to_string()
    });
    let details = move || {
        let its = its.get()?;
        let when = |at: chrono::DateTime<chrono::Utc>| {
            in_full(&Moment::at(at.timestamp_millis())).into_any()
        };
        let whose = match its.project_id {
            Some(_) => project.get().map(|it| it.name),
            None => Some(tr!("front.objectives.wholeWorkspace")),
        };
        let all = [
            (tr!("forms.field.project"), whose.map(|it| it.into_any())),
            (
                tr!("planDetail.details.created"),
                Some(when(its.created_at)),
            ),
            (tr!("front.objectives.endedOn"), its.closed_at.map(when)),
            (
                tr!("planDetail.details.id"),
                Some(view! { <code>{its.id.to_string()}</code> }.into_any()),
            ),
        ];
        let known = all.into_iter();
        let known = known.filter_map(|(name, says)| Some((name, says?)));
        Some(view! { <Facts items=known.collect() /> })
    };
    let again = Callback::new(move |()| objective.again());
    let works = move |plan: PlanToward| {
        let at = format!("{}/plans/{}", place.read_value(), plan.id);
        row_of(
            plan,
            unlink(at, tr!("front.objectives.planUnlinked"), again),
        )
    };
    view! {
        <article class="po-page">
            <header class="po-thing">
                <div class="po-parents">{parents}</div>
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does"><RowMenu of=title actions=actions /></div>
                </div>
                <div class="po-row-facts"><StatusChoice status=status on_choice=choose />{facts}</div>
            </header>
            <Show when=move || !description.read().trim().is_empty()>
                <section class="po-card po-said" aria-label=tr!("forms.field.description")><Prose text=description /></section>
            </Show>
            <Linked title=Concept::Plans.name() of=Signal::derive(move || Answer::Ready(plans.get())) again=again
                nothing=tr!("milestones.detail.noPlansBody") row=works
                action=ViewFnOnce::from(move || view! {
                    <AddButton says=tr!("milestones.detail.linkPlan") on_press=move || doing.set(Some(Doing::APlan)) />
                }) />
            <Section title=tr!("planDetail.details.title")>{details}</Section>
        </article>
        {move || doing.get().map(|what| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            match what {
                Doing::Itself(it) => view! { <Write objective=it open=open on_done=again /> }.into_any(),
                Doing::APlan => {
                    let linked = plans.get_untracked().into_iter().filter(|it| it.linked);
                    let linked = linked.map(|it| it.id).collect();
                    view! { <LinkPlan to=place linked=linked open=open on_done=again /> }.into_any()
                }
            }
        })}
    }
}

/// A plan that works toward it, with how far those of its tasks that count are.
fn row_of(plan: PlanToward, unlink: Action) -> impl IntoView {
    let here = Here::using();
    let over = |it: &&TaskToward| it.status == TaskStatus::Completed;
    let done = TasksDone {
        total: plan.tasks.len() as u32,
        completed: plan.tasks.iter().filter(over).count() as u32,
    };
    // One whose tasks were put there one by one has no link to take off.
    let unlink = plan.linked.then_some(unlink);
    let (menu_of, status) = (plan.title.clone(), plan.status);
    let is_over = status.as_ref().is_some_and(|it| it.is_over());
    view! {
        <Row title=plan.title href=here.one(Concept::Plans, plan.id) over=Signal::stored(is_over)
            facts=ViewFnOnce::from(move || view! {
                {status.map(|status| shown(&status))}
                <Done of=Signal::stored(Some(done)) />
                {(!plan.linked).then(|| view! { <Fact says=tr!("front.objectives.someTasks") /> })}
            })
            menu=ViewFnOnce::from(move || unlink.map(|unlink| view! { <RowMenu of=menu_of actions=vec![unlink] /> })) />
    }
}

/// A plan of the workspace, that will work toward it.
#[component]
fn LinkPlan(
    /// The address of the objective.
    to: StoredValue<String>,
    /// Those that already do.
    linked: Vec<Uuid>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let plans = reading(move || {
        let slug = here.slug.get();
        async move { all_of::<PlanSeen>("/api/plans", &[("workspace_slug", Some(&*slug))]).await }
    });
    let named = |it: &PlanSeen| format!("{} — {}", it.title, it.status.word());
    let asks = move |it: &PlanSeen| {
        let plan_id = it.id.to_string();
        let at = format!("{}/plans", to.read_value());
        (at, AddPlanRequest { plan_id })
    };
    view! {
        <LinkOne title=tr!("milestones.detail.linkPlan") save=tr!("taskDetail.dialog.link")
            label=tr!("nomenclature.plans.singular") among=plans known=linked named=named asks=asks
            done=tr!("milestones.toast.planLinked") open=open on_done=on_done />
    }
}
