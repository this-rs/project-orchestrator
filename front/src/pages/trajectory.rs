//! Where the work goes, and the way there: the objectives, then each project with its plans, and the tasks of a plan.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Display;

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::objectives::{MilestoneStatus, ObjectiveSeen};
use po_contract::plans::{PlanSeen, PlanStatus};
use po_contract::tasks::{TaskListed, TaskStatus};
use po_contract::{events::EntityType, workspaces::ProjectSeen};
use uuid::Uuid;

use super::objectives::{self, HowFar};
use super::parts::{Due, Nothing};
use super::plans::{Counted, Done, Edits, PlanRow, how_far, of_it, plans};
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, Shape};
use crate::shell::{Here, listed};
use crate::tr;
use crate::ui::{
    Each, Empty, Explained, ListGroup, More, Page, Row, Rows, RowsToCome, Section, Status,
    TryAgain, icon, shown,
};

/// How many plans that go on are read at once: a workspace has few, whatever it did before.
const GOING_ON: usize = 100;
/// How many of those that are over, in a project: the way is long, and one looks at its end.
const OVER: usize = 20;
const OBJECTIVES: usize = 50;
const TASKS: usize = 50;

/// The states that are kept, as the server is asked.
fn among<S: Display>(all: impl IntoIterator<Item = S>, keep: impl Fn(&S) -> bool) -> String {
    let kept = all.into_iter().filter(keep).map(|it| it.to_string());
    kept.collect::<Vec<_>>().join(",")
}

fn plans_that(over: bool) -> String {
    among(PlanStatus::ALL, |it| it.is_over() == over)
}

fn objectives_that(over: bool) -> String {
    among(MilestoneStatus::ALL, |it| it.is_over() == over)
}

/// The plans that go on, by project: those that are done now first, then by what matters. Those of no project have none.
fn by_project(all: Vec<PlanSeen>) -> BTreeMap<Option<Uuid>, Vec<PlanSeen>> {
    let mut kept = BTreeMap::<_, Vec<_>>::new();
    for plan in all {
        kept.entry(plan.project_id).or_default().push(plan);
    }
    let place = |it: &PlanStatus| match it {
        PlanStatus::InProgress => 0,
        PlanStatus::Approved => 1,
        _ => 2,
    };
    for its in kept.values_mut() {
        its.sort_by_key(|it| (place(&it.status), std::cmp::Reverse(it.priority)));
    }
    kept
}

/// The projects where something goes on, then the others, each lot by its name.
fn in_order(mut projects: Vec<ProjectSeen>, live: impl Fn(Uuid) -> bool) -> Vec<ProjectSeen> {
    projects.sort_by_cached_key(|it| (!live(it.id), it.name.to_lowercase()));
    projects
}

fn items<T: Clone + Send + Sync + 'static>(of: Paged<T>) -> Signal<Vec<T>> {
    Signal::derive(move || match of.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    })
}

fn shape<T: Clone + Send + Sync + 'static>(of: Paged<T>) -> Memo<Shape> {
    Memo::new(move |_| {
        let state = of.state;
        state.with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    })
}

fn has_more<T: Known + Clone + Send + Sync + 'static>(of: Paged<T>) -> bool {
    of.ids().len() < of.total().unwrap_or_default()
}

#[component]
pub fn Trajectory() -> impl IntoView {
    let here = Here::using();
    let live = plans(GOING_ON, || vec![("status", plans_that(false))]);
    let ids = Memo::new(move |_| live.ids());
    let done = how_far("plan", move || ids.get());
    let projects = Memo::new(move |_| here.projects.ready().unwrap_or_default());
    let project_ids =
        Memo::new(move |_| projects.with(|all| all.iter().map(|it| it.id).collect::<Vec<_>>()));
    let projects_done = how_far("project", move || project_ids.get());
    let edits = RwSignal::new(None::<PlanSeen>);
    let goes_on = Memo::new(move |_| by_project(items(live).get()));

    let ahead = objectives::objectives(OBJECTIVES, || vec![("status", objectives_that(false))]);
    let ordered = Memo::new(move |_| {
        let live = goes_on.with(|all| all.keys().flatten().copied().collect::<HashSet<_>>());
        in_order(projects.get(), |id| live.contains(&id))
    });
    let of_none = Memo::new(move |_| goes_on.with(|all| all.get(&None).cloned()));
    let project = move |it: ProjectSeen| {
        let id = it.id;
        let its =
            Memo::new(move |_| goes_on.with(|all| all.get(&Some(id)).cloned().unwrap_or_default()));
        view! { <Way project=it goes_on=its plans=live done=done all_done=projects_done edits=edits /> }
    };
    let row = move |it| view! { <Step plan=it plans=live done=done edits=edits /> };
    let nothing = move || {
        let nowhere = matches!(here.projects.get(), Answer::Ready(all) if all.is_empty());
        nowhere && shape(ahead).get() == Shape::Nothing && of_none.with(Option::is_none)
    };
    let work = move || {
        match shape(live).get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| live.again());
            view! { <TryAgain title=tr!("intelLearning.trajectory.loadFailed") why=why again=again /> }.into_any()
        }
        _ => view! {
            <Each of=ordered row=project />
            {move || of_none.get().map(|its| {
                let title = tr!("intelLearning.trajectory.withoutProject", plans = Concept::Plans.name());
                let n = its.len();
                view! { <ListGroup title=title count=n>{its.into_iter().map(row).collect_view()}</ListGroup> }
            })}
            <Show when=move || has_more(live)><More list=live /></Show>
        }
        .into_any(),
    }
    };
    let whole = move || {
        if nothing() {
            let to = move || Concept::Plans.at(&here.slug.read());
            let opens = tr!(
                "intelLearning.trajectory.openPlans",
                plans = Concept::Plans.name().to_lowercase()
            );
            return view! {
                <Empty title=tr!("intelLearning.trajectory.emptyTitle") says=tr!("intelLearning.trajectory.emptyDescription")
                    action=ViewFnOnce::from(move || view! { <a class="vw-bouton" href=to>{opens}</a> }) />
            }
            .into_any();
        }
        view! {
            <Ahead ahead=ahead />
            <Section title=tr!("intelLearning.trajectory.work")>{work}</Section>
        }
        .into_any()
    };
    view! {
        <Page title=Concept::Trajectory.name() says=tr!("nomenclature.trajectory.description")
            under=ViewFnOnce::from(|| view! {
                <Explained key="trajectory" what=tr!("nomenclature.trajectory.what") why=tr!("nomenclature.trajectory.why")
                    different=tr!("nomenclature.trajectory.different") />
            })>
            {whole}
        </Page>
        <Edits edits=edits plans=live />
    }
}

/// What the work goes toward, the nearest first, and what was reached.
#[component]
fn Ahead(ahead: Paged<ObjectiveSeen>) -> impl IntoView {
    let looks = RwSignal::new(false);
    let some = Memo::new(move |_| ahead.total().unwrap_or_default());
    view! {
        <Section title=Concept::Objectives.name() count=Signal::derive(move || Some(some.get()).filter(|n| *n > 0))>
            <Toward all=ahead nothing=false />
            <Folded title=tr!("intelLearning.trajectory.reached") open=looks><Reached /></Folded>
        </Section>
    }
}

#[component]
fn Reached() -> impl IntoView {
    let over = objectives::objectives(OBJECTIVES, || vec![("status", objectives_that(true))]);
    view! { <Toward all=over nothing=true /> }
}

#[component]
fn Toward(
    all: Paged<ObjectiveSeen>,
    /// It says that there is nothing, to whoever asked for them.
    nothing: bool,
) -> impl IntoView {
    let here = Here::using();
    let in_sight = items(all);
    let far = HowFar::of(move || in_sight.get());
    let row = move |it: ObjectiveSeen| {
        let href = here.leads_to(objectives::kind_of(&it), &it.id.to_string());
        let done = far.done(&it);
        let (over, status) = (it.status.is_over(), it.status);
        let (due, whose) = (it.target_date, it.project_id);
        view! {
            <Row title=it.title href=href over=Signal::stored(over)
                facts=ViewFnOnce::from(move || view! {
                    {shown(&status)}
                    {due.map(|due| view! { <Due at=due over=over /> })}
                    {done}
                    {whose.map(|_| view! { <objectives::Whose project=whose /> })}
                }) />
        }
    };
    move || match shape(all).get() {
        Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing if nothing => {
            view! { <Nothing says=tr!("front.trajectory.noneReached") /> }.into_any()
        }
        Shape::Nothing => view! { <Nothing says=tr!("front.trajectory.noObjective") /> }.into_any(),
        Shape::Something => view! {
            <Rows label=Concept::Objectives.name()><Each of=in_sight row=row /></Rows>
            <Show when=move || has_more(all)><More list=all /></Show>
        }
        .into_any(),
    }
}

/// What is over, folded: it is read when one opens it.
#[component]
fn Folded(
    #[prop(into)] title: Signal<String>,
    open: RwSignal<bool>,
    children: ChildrenFn,
) -> impl IntoView {
    view! {
        <details class="po-group po-way-over" open=open on:toggle=move |event| open.set(is_open(&event))>
            <summary><h3>{title}</h3></summary>
            {move || open.get().then(|| children())}
        </details>
    }
}

fn is_open(event: &web_sys::Event) -> bool {
    event_target::<web_sys::HtmlDetailsElement>(event).open()
}

/// A project: how far it is, the plans that go on, and those that are behind.
#[component]
fn Way(
    project: ProjectSeen,
    goes_on: Memo<Vec<PlanSeen>>,
    plans: Paged<PlanSeen>,
    done: Counted,
    all_done: Counted,
    edits: RwSignal<Option<PlanSeen>>,
) -> impl IntoView {
    let here = Here::using();
    let id = project.id;
    // One where nothing goes on is folded, until one opens it.
    let chosen = RwSignal::new(None::<bool>);
    let open = Memo::new(move |_| {
        chosen
            .get()
            .unwrap_or_else(|| goes_on.with(|its| !its.is_empty()))
    });
    let turns = move |event: web_sys::Event| {
        let now = is_open(&event);
        if now != open.get_untracked() {
            chosen.set(Some(now));
        }
    };
    let row = move |it| view! { <Step plan=it plans=plans done=done edits=edits /> };
    let to = here.leads_to("project", &project.slug);
    let opens = tr!("intelLearning.trajectory.openProject", name = project.name);
    let live = move || {
        let n = goes_on.with(Vec::len);
        (n > 0).then(|| view! { <span class="po-fact">{crate::trn!("front.trajectory.goesOn.one", "front.trajectory.goesOn.other", n)}</span> })
    };
    view! {
        <details class="po-way" open=open on:toggle=turns>
            <summary>
                <bdi class="po-way-name">{project.name}</bdi>
                {live}
                <Done of=of_it(all_done, id) />
                <a class="po-way-opens" href=move || to.get() aria-label=opens.clone() title=opens
                    on:click=|event| event.stop_propagation()>{icon(lu::LuArrowUpRight)}</a>
            </summary>
            {move || open.get().then(|| view! {
                <Show when=move || goes_on.with(|its| !its.is_empty())
                    fallback=|| view! { <Nothing says=tr!("front.trajectory.nothingGoesOn") /> }>
                    <Rows><Each of=goes_on row=row /></Rows>
                </Show>
                <Behind project=id edits=edits />
            })}
        </details>
    }
}

/// The plans of a project that are over: how many, and which when one asks.
#[component]
fn Behind(project: Uuid, edits: RwSignal<Option<PlanSeen>>) -> impl IntoView {
    let over = plans(OVER, move || {
        vec![
            ("project_id", project.to_string()),
            ("status", plans_that(true)),
        ]
    });
    let ids = Memo::new(move |_| over.ids());
    let looks = RwSignal::new(false);
    // Their tasks are counted when they are looked at.
    let done = how_far(
        "plan",
        move || {
            if looks.get() { ids.get() } else { Vec::new() }
        },
    );
    let row = move |it| view! { <Step plan=it plans=over done=done edits=edits /> };
    let some = Memo::new(move |_| over.total().filter(|n| *n > 0));
    let title = Signal::derive(move || {
        let n = some.get().unwrap_or_default();
        tr!("intelLearning.trajectory.pathTravelled", count = n)
    });
    view! {
        <Show when=move || some.get().is_some()>
            <Folded title=title open=looks>
                <Rows label=title.get_untracked()><Each of=items(over) row=row /></Rows>
                <Show when=move || has_more(over)><More list=over /></Show>
            </Folded>
        </Show>
    }
}

/// A plan, and its tasks when one unfolds it.
#[component]
fn Step(
    plan: PlanSeen,
    plans: Paged<PlanSeen>,
    done: Counted,
    edits: RwSignal<Option<PlanSeen>>,
) -> impl IntoView {
    let id = plan.id;
    let unfolded = RwSignal::new(false);
    let says = tr!("front.trajectory.tasksOf", title = plan.title);
    let unfold = move || {
        view! {
            <button type="button" class="po-way-unfold" aria-expanded=move || unfolded.get().to_string()
                aria-label=says.clone() title=says on:click=move |_| unfolded.update(|it| *it = !*it)>
                {icon(lu::LuChevronRight)}
            </button>
        }
    };
    view! {
        <PlanRow plan=plan plans=plans done=done edits=edits leading=ViewFnOnce::from(unfold) />
        <Show when=move || unfolded.get()><li class="po-way-tasks"><Tasks plan=id /></li></Show>
    }
}

#[component]
fn Tasks(plan: Uuid) -> impl IntoView {
    let here = Here::using();
    let all = listed::<TaskListed>("/api/tasks", TASKS, EntityType::Task, move || {
        vec![
            ("plan_id", plan.to_string()),
            ("sort_by", "priority".to_string()),
            ("sort_order", "desc".to_string()),
        ]
    });
    let row = move |TaskListed { task: it, .. }: TaskListed| {
        let (tone, word) = (it.status.tone(), it.status.word());
        let over = it.status == TaskStatus::Completed;
        let title = it.title.unwrap_or(it.description);
        view! {
            <li class:po-way-task--over=over>
                <a href=here.one(Concept::Tasks, it.id)>
                    <span class=format!("po-status {}", tone.class()) role="img" aria-label=word.clone() title=word>{icon(tone.icon())}</span>
                    <bdi>{title}</bdi>
                </a>
            </li>
        }
    };
    move || match shape(all).get() {
        Shape::Waiting => {
            view! { <p class="po-hint">{tr!("intelLearning.trajectory.loading")}</p> }.into_any()
        }
        Shape::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => {
            view! { <p class="po-hint">{tr!("intelLearning.trajectory.noTasks")}</p> }.into_any()
        }
        Shape::Something => view! {
            <ul><Each of=items(all) row=row /></ul>
            <Show when=move || has_more(all)><More list=all /></Show>
        }
        .into_any(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn plan(title: &str, status: &str, priority: i32, project: Option<Uuid>) -> PlanSeen {
        serde_json::from_value(json!({
            "id": Uuid::nil(), "title": title, "description": "", "status": status, "priority": priority,
            "created_at": "2026-12-01T00:00:00Z", "created_by": "me", "project_id": project,
        }))
        .unwrap()
    }

    #[test]
    fn what_is_done_now_comes_first_then_what_matters() {
        let project = Some(Uuid::from_u128(1));
        let all = by_project(vec![
            plan("idea", "draft", 90, project),
            plan("later", "approved", 10, project),
            plan("now", "in_progress", 1, project),
            plan("soon", "approved", 50, project),
            plan("alone", "draft", 0, None),
        ]);
        let titles = |of| all[&of].iter().map(|it| &*it.title).collect::<Vec<_>>();
        assert_eq!(titles(project), ["now", "soon", "later", "idea"]);
        assert_eq!(titles(None), ["alone"]);
    }

    #[test]
    fn the_server_is_asked_for_the_states_that_are_shown() {
        assert_eq!(plans_that(false), "draft,approved,in_progress");
        assert_eq!(plans_that(true), "completed,cancelled");
        assert_eq!(objectives_that(true), "completed,closed");
    }
}
