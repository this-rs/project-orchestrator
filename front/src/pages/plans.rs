use std::collections::HashMap;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::events::EntityType;
use po_contract::plans::{
    CreatePlanRequest, LinkPlanToProjectRequest, PlanSeen, PlanStatus, TasksDone,
    UpdatePlanFullRequest, UpdatePlanRequest,
};
use uuid::Uuid;

use super::notes::with_all;
use super::parts::{AddButton, Nothing};
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api::{self, with_query};
use crate::live;
use crate::nav::{self, Concept};
use crate::reading::{Answer, Known, Paged, Reading, Shape, reading};
use crate::shell::{Here, PageOf, listed};
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, Field, FilterBar, Form, ListOrBoard, Listing,
    Notices, OnBoard, Page, Priority, RelativeTime, RemoveAll, Row, RowMenu, Rows, RowsToCome,
    Section, Select, Selection, Status, StatusChoice, TextArea, Tick, Tone, TryAgain, board, icon,
    on_the_board, use_notices, words,
};
use crate::{tr, trn};
use po_contract::workspaces::ProjectSeen;

/// How many are read at once: in the list, and in a column of the board.
const AT_ONCE: usize = 50;
const IN_A_COLUMN: usize = 20;
/// The filter that keeps everything.
pub const ALL: &str = "";
/// The priority of a plan that nobody gave one to.
const IN_THE_MIDDLE: i32 = 5;

impl Known for PlanSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

pub fn at(id: Uuid) -> String {
    format!("/api/plans/{id}")
}

pub fn to_status(status: PlanStatus) -> UpdatePlanFullRequest {
    UpdatePlanFullRequest {
        status: Some(status),
        ..Default::default()
    }
}

impl OnBoard for PlanSeen {
    type Status = PlanStatus;
    type Change = UpdatePlanFullRequest;
    const CARRIED: &'static str = "application/x-po-plan";

    fn at(&self) -> String {
        at(self.id())
    }

    fn to(status: PlanStatus) -> UpdatePlanFullRequest {
        to_status(status)
    }
}

/// Another status, shown at once: `failed` is called when the server refused it.
pub fn stands(notices: Notices, id: Uuid, status: PlanStatus, failed: impl FnOnce() + 'static) {
    leptos::task::spawn_local(async move {
        match api::change(Method::PATCH, &at(id), Some(&to_status(status))).await {
            Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
            Err(why) => {
                notices.failed(why.said());
                failed();
            }
        }
    });
}

/// What goes with a plan when it is removed, before one does.
pub fn delete(run: impl Fn() + Send + Sync + 'static) -> Action {
    Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, run).once_sure(
        tr!("plans.confirm.deleteTitle"),
        trn!("front.plans.bulkBody.one", "front.plans.bulkBody.other", 1),
    )
}

/// How far several things are, by their tasks.
pub type Counted = Reading<HashMap<Uuid, TasksDone>>;

/// How far each of these is. `kind`: `plan`, `project`, `milestone` or `workspace_milestone`.
pub fn how_far(kind: &'static str, ids: impl Fn() -> Vec<Uuid> + 'static) -> Counted {
    /// The most that the server counts at once.
    const MOST: usize = 200;
    let live = live::using();
    reading(move || {
        live.follow(EntityType::Task);
        let ids = ids();
        async move {
            let mut all = HashMap::new();
            for some in ids.chunks(MOST) {
                let some: Vec<String> = some.iter().map(Uuid::to_string).collect();
                let query = [("kind", Some(kind)), ("ids", Some(&*some.join(",")))];
                let counted: HashMap<Uuid, TasksDone> =
                    api::get(&with_query("/api/progress", &query)).await?;
                all.extend(counted);
            }
            Ok(all)
        }
    })
}

/// How far this one is, among those.
pub fn of_it(all: Counted, id: Uuid) -> Signal<Option<TasksDone>> {
    Signal::derive(move || {
        all.state.with(|all| match all {
            Answer::Ready(all) => all.get(&id).copied(),
            _ => None,
        })
    })
}

/// `3/7`, and how full that is. Nothing where there is nothing to do.
#[component]
pub fn Done(#[prop(into)] of: Signal<Option<TasksDone>>) -> impl IntoView {
    move || {
        let TasksDone { total, completed } = of.get().filter(|it| it.total != 0)?;
        let filled = format!("width:{}%", completed * 100 / total);
        let says = tr!(
            "planDetail.details.tasksDone",
            done = completed,
            total = total
        );
        Some(view! {
            <span class="po-done" title=says>
                <span class=format!("po-level {}", Tone::Success.class()) aria-hidden="true"><span style=filled></span></span>
                {completed}"/"{total}
            </span>
        })
    }
}

#[component]
pub fn Plans() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, project, view) = (kept("q"), kept("status"), kept("project"), kept("view"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("status", status),
        ("project", project),
        ("view", view),
    ]);
    let on_the_board = on_the_board(view);

    let statuses = PlanStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = with_all(tr!("plans.allStatuses"), statuses);
    let on = {
        let statuses = statuses.clone();
        Signal::derive(move || {
            let of_project = here.project_named(&project.read());
            let status = status.read();
            let known = statuses.iter().find(|it| it.value == *status);
            // The board has a column for each.
            let status = known.filter(|_| !status.is_empty() && !on_the_board.get());
            let on = of_project.into_iter();
            on.chain(status.map(|it| it.label.clone()))
                .collect::<Vec<_>>()
        })
    };
    let clear = Callback::new(move |()| {
        for filter in [status, project] {
            filter.set(ALL.to_string());
        }
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    // What the list and the board both look through.
    let through = move || {
        vec![
            ("search", looked_for.read().trim().to_string()),
            ("project_id", project.get()),
        ]
    };
    let (count, writes) = (RwSignal::new(None), RwSignal::new(false));
    let write = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("plans.newPlan")}
            </button>
        }
    };
    let nothing = ViewFn::from(move || {
        if looked_for.read().trim().is_empty() && on.read().is_empty() {
            return view! {
                <Empty title=tr!("plans.empty.pristineTitle") says=tr!("plans.empty.pristineBody") action=ViewFnOnce::from(write) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("plans.empty.filteredTitle") says=tr!("plans.empty.filteredBody")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("tasks.actions.clear")}</button>
                }) />
        }
        .into_any()
    });
    let statuses = StoredValue::new(statuses);
    let list = {
        let nothing = nothing.clone();
        move || {
            let nothing = nothing.clone();
            view! { <List through=through status=status count=count nothing=nothing /> }
        }
    };
    view! {
        <Page title=Concept::Plans.name() says=tr!("nomenclature.plans.description") count=count action=ViewFnOnce::from(write)
            under=ViewFnOnce::from(move || view! {
                <Explained key="plans" what=tr!("nomenclature.plans.what") why=tr!("nomenclature.plans.why")
                    different=tr!("nomenclature.plans.different") />
                <FilterBar words=typed hint=tr!("plans.searchPlaceholder") on=on on_clear=clear beside=ViewFnOnce::from(move || view! { <ListOrBoard view=view /> })>
                    <OfProject value=project />
                    <Show when=move || !on_the_board.get()>
                        <Select label=tr!("plans.allStatuses") choices=statuses.get_value() value=status />
                    </Show>
                </FilterBar>
            })>
            <Show when=move || on_the_board.get() fallback=list>
                <PlanBoard through=through count=count />
            </Show>
        </Page>
        <Show when=move || writes.get()>
            <Write open=writes on_done=Callback::new(|_| {}) />
        </Show>
    }
}

#[component]
fn PlanBoard(
    through: impl Fn() -> Vec<(&'static str, String)> + Copy + 'static,
    count: RwSignal<Option<usize>>,
) -> impl IntoView {
    let here = Here::using();
    let read = move |status: PlanStatus| {
        let status = status.to_string();
        plans(IN_A_COLUMN, move || {
            let mut kept = through();
            kept.push(("status", status.clone()));
            kept
        })
    };
    let card = move |plan: PlanSeen, moves| {
        view! {
            <a class="po-row-link" href=here.one(Concept::Plans, plan.id) draggable="false"><bdi>{plan.title}</bdi></a>
            <div class="po-row-facts">
                <StatusChoice status=Signal::stored(plan.status) on_choice=moves />
                <Priority of=Some(plan.priority) />
                <InProject id=plan.project_id />
            </div>
        }
    };
    board(read, count, tr!("kanban.empty.plan"), card)
}

/// The plans of the workspace, the latest first, page by page.
fn plans(
    at_once: usize,
    kept: impl Fn() -> Vec<(&'static str, String)> + 'static,
) -> Paged<PlanSeen> {
    listed("/api/plans", at_once, EntityType::Plan, kept)
}

#[component]
fn List(
    through: impl Fn() -> Vec<(&'static str, String)> + Copy + 'static,
    status: RwSignal<String>,
    count: RwSignal<Option<usize>>,
    #[prop(into)] nothing: ViewFn,
) -> impl IntoView {
    let kept = move || {
        let mut kept = through();
        kept.push(("status", status.get()));
        kept
    };
    let plans = plans(AT_ONCE, kept);
    Effect::new(move |_| count.set(plans.total()));
    let in_sight = Memo::new(move |_| plans.ids());
    let done = how_far("plan", move || in_sight.get());
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        let _ = kept();
        ticked.clear();
    });
    let (removes, edits) = (
        RwSignal::new(Vec::<Uuid>::new()),
        RwSignal::new(None::<PlanSeen>),
    );
    let row = move |plan: PlanSeen| {
        let (id, for_it) = (plan.id, plan.project_id);
        let of = tr!("plans.selectPlan", title = plan.title);
        let in_sight = Callback::new(move |()| plans.ids());
        view! {
            <PlanRow plan=plan plans=plans done=done edits=edits
                leading=ViewFnOnce::from(move || view! { <Tick id=id of=of selection=ticked shown=in_sight /> })
                facts=ViewFnOnce::from(move || view! { <InProject id=for_it /> }) />
        }
    };
    let how_many = |shown: usize, total: usize| {
        if shown < total {
            tr!("plans.loaded", loaded = shown, total = total)
        } else {
            trn!("plans.count.one", "plans.count.other", total)
        }
    };
    view! {
        <Listing list=plans ticked=ticked label=tr!("plans.listLabel") how_many=how_many nothing=nothing row=row
            on_delete=Callback::new(move |ids| removes.set(ids)) />
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("plans.confirm.bulkTitle.one", "plans.confirm.bulkTitle.other", n)
                says=|n| trn!("front.plans.bulkBody.one", "front.plans.bulkBody.other", n)
                gone=|n| trn!("plans.toast.deletedMany.one", "plans.toast.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); plans.again(); }) />
        </Show>
        <Edits edits=edits plans=plans />
    }
}

/// The plan of a list that is written again.
#[component]
fn Edits(edits: RwSignal<Option<PlanSeen>>, plans: Paged<PlanSeen>) -> impl IntoView {
    move || {
        edits.get().map(|plan| {
            let open = RwSignal::new(true);
            Effect::new(move |_| {
                if !open.get() {
                    edits.set(None);
                }
            });
            view! { <Write plan=plan open=open on_done=Callback::new(move |()| plans.again()) /> }
        })
    }
}

/// The plans of a project, on its page: the latest, and where the others are.
#[component]
pub fn PlansOf(project: Uuid) -> impl IntoView {
    const LATEST: usize = 5;
    let here = Here::using();
    let latest = plans(LATEST, move || vec![("project_id", project.to_string())]);
    let ids = Memo::new(move |_| latest.ids());
    let done = how_far("plan", move || ids.get());
    let (writes, edits) = (RwSignal::new(false), RwSignal::new(None::<PlanSeen>));
    let items = Signal::derive(move || match latest.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let shape = Memo::new(move |_| {
        let state = latest.state;
        state.with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let row =
        move |plan: PlanSeen| view! { <PlanRow plan=plan plans=latest done=done edits=edits /> };
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| latest.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => view! { <Nothing says=tr!("plans.empty.pristineTitle") /> }.into_any(),
        Shape::Something => {
            view! { <Rows label=Concept::Plans.name()><Each of=items row=row /></Rows> }.into_any()
        }
    };
    let more = move || latest.total().is_some_and(|total| total > LATEST);
    let all = move || format!("{}?project={project}", Concept::Plans.at(&here.slug.read()));
    view! {
        <Section title=Concept::Plans.name() count=Signal::derive(move || latest.total())
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("plans.newPlan") on_press=move || writes.set(true) />
            })>
            {body}
            <Show when=more><a class="po-link po-all" href=all>{tr!("front.projects.allPlans")}</a></Show>
        </Section>
        <Show when=move || writes.get()>
            <Write for_project=project open=writes on_done=Callback::new(|()| {}) />
        </Show>
        <Edits edits=edits plans=latest />
    }
}

#[component]
fn PlanRow(
    plan: PlanSeen,
    plans: Paged<PlanSeen>,
    done: Counted,
    edits: RwSignal<Option<PlanSeen>>,
    #[prop(optional, into)] leading: ViewFnOnce,
    /// What is known of it in this list, after how far it is.
    #[prop(optional, into)]
    facts: ViewFnOnce,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = plan.id;
    let choose = Callback::new(move |status: PlanStatus| {
        stands(notices, id, status.clone(), move || plans.again());
        plans.amend(id, |it| it.status = status);
    });
    let edited = plan.clone();
    let remove = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    plans.again();
                    notices.done(tr!("plans.toast.deleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.clone()))
        }),
        delete(remove),
    ];
    let menu_of = plan.title.clone();
    let (tone, over) = (plan.status.tone(), plan.status.is_over());
    let when = plan.created_at.timestamp_millis();
    view! {
        <Row title=plan.title href=here.one(Concept::Plans, id) says=words::gist(&plan.description)
            tone=Signal::stored(tone) over=Signal::stored(over)
            leading=leading
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(plan.status) on_choice=choose />
                <Priority of=Some(plan.priority) />
                <Done of=of_it(done, id) />
                {facts.run()}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// The project that it is for, in a line of facts.
#[component]
pub fn InProject(id: Option<Uuid>) -> impl IntoView {
    let here = Here::using();
    move || {
        let name = here.project_named(&id?.to_string())?;
        Some(
            view! { <Fact drawing=Concept::Projects.icon() title=tr!("plans.project") says=name /> },
        )
    }
}

/// One to write, or to write again. One that is new opens, for its tasks to be written.
#[component]
pub fn Write(
    #[prop(optional)] plan: Option<PlanSeen>,
    /// The project that a new one is for, until one says another.
    #[prop(optional)]
    for_project: Option<Uuid>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let go = StoredValue::new_local(use_navigate());
    let was = plan.as_ref().map(|it| (it.id, it.project_id));
    let priority = plan.as_ref().map_or(IN_THE_MIDDLE, |it| it.priority);
    let priority = RwSignal::new(priority.to_string());
    // A blank project keeps every current association on edit.
    let project = RwSignal::new(if was.is_some() {
        String::new()
    } else {
        for_project.map(|id| id.to_string()).unwrap_or_default()
    });
    let (title, description) = match plan {
        Some(plan) => (plan.title, plan.description),
        None => Default::default(),
    };
    let (title, description) = (RwSignal::new(title), RwSignal::new(description));
    let (untitled, unsaid, busy) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(false),
    );
    let live = live::using();
    let all_projects = reading(move || {
        live.follow(EntityType::Project);
        async move {
            let mut all = Vec::<ProjectSeen>::new();
            let mut offset = 0;
            if was.is_some() {
                loop {
                    let at = format!(
                        "/api/projects?limit=100&offset={offset}&sort_by=name&sort_order=asc"
                    );
                    let PageOf { items, total } = api::get::<PageOf<ProjectSeen>>(&at).await?;
                    if items.is_empty() && offset < total {
                        return Err(api::Failure::Unreadable { what: at });
                    }
                    offset += items.len();
                    for project in items {
                        if !all.iter().any(|it| it.id == project.id) {
                            all.push(project);
                        }
                    }
                    if offset >= total {
                        break;
                    }
                }
            }
            Ok(all)
        }
    });
    let projects = Signal::derive(move || {
        let known = if was.is_some() {
            all_projects.ready()
        } else {
            here.projects.ready()
        };
        let known = known.unwrap_or_default().into_iter();
        let known =
            known.map(|it| Choice::new(it.id.to_string(), format!("{} ({})", it.name, it.slug)));
        with_all(
            if was.is_some() {
                tr!("forms.keepPlanProjects")
            } else {
                tr!("forms.noProject")
            },
            known,
        )
    });
    let save = move || {
        let said = |of: RwSignal<String>| of.read_untracked().trim().to_string();
        let (called, says) = (said(title), said(description));
        let (no_title, says_nothing) = (called.is_empty(), was.is_none() && says.is_empty());
        untitled.set(no_title.then(|| tr!("forms.error.title")));
        unsaid.set(says_nothing.then(|| tr!("forms.error.description")));
        if no_title || says_nothing {
            return;
        }
        busy.set(true);
        let priority = priority.read_untracked().parse().ok();
        let project_id = project.read_untracked().parse::<Uuid>().ok();
        let slug = here.slug.get_untracked();
        leptos::task::spawn_local(async move {
            let written = match was {
                None => {
                    let new = CreatePlanRequest {
                        title: called,
                        description: says,
                        priority,
                        constraints: None,
                        project_id,
                    };
                    let new = api::write::<PlanSeen>(Method::POST, "/api/plans", &new).await;
                    new.map(|plan| Some(plan.id))
                }
                Some((id, was_for)) => {
                    let fields = UpdatePlanRequest {
                        title: Some(called),
                        description: Some(says),
                        priority,
                    };
                    let changed = UpdatePlanFullRequest {
                        fields,
                        status: None,
                    };
                    let written = api::change(Method::PATCH, &at(id), Some(&changed)).await;
                    match written {
                        Ok(()) if project_id.is_some() && was_for != project_id => {
                            is_for(id, project_id).await
                        }
                        written => written,
                    }
                    .map(|()| None)
                }
            };
            match written {
                Ok(new) => {
                    on_done.try_run(());
                    open.try_set(false);
                    match new {
                        None => notices.done(tr!("plans.toast.updated")),
                        Some(id) => {
                            notices.done(tr!("plans.toast.created"));
                            let to = Concept::Plans.one_at(&slug, &id.to_string());
                            go.try_with_value(|go| go(nav::within(&to), Default::default()));
                        }
                    }
                }
                Err(why) => {
                    untitled.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let (called, saves) = match was {
        Some(_) => (tr!("plans.dialog.edit"), tr!("siteKnowledge.note.save")),
        None => (tr!("plans.dialog.create"), tr!("ui.create")),
    };
    let project_label = if was.is_some() {
        tr!("forms.addDefaultProject")
    } else {
        tr!("forms.field.project")
    };
    let priorities: Vec<Choice> = (1..=10)
        .map(|n| Choice::new(n.to_string(), n.to_string()))
        .collect();
    view! {
        <Form title=called save=saves open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") hint=tr!("forms.placeholder.planTitle") value=title error=untitled autofocus=true />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.planDescription") value=description
                error=unsaid rows=6 />
            <div class="po-form-pair">
                <Select label=tr!("forms.field.priority") choices=priorities value=priority titled=true />
                <Select label=project_label choices=projects value=project titled=true />
            </div>
        </Form>
    }
}

/// Adds a membership and selects its execution default; blank means no change.
async fn is_for(plan: Uuid, project: Option<Uuid>) -> api::Asked<()> {
    let at = format!("{}/project", at(plan));
    match project {
        Some(project_id) => {
            let to = LinkPlanToProjectRequest { project_id };
            api::change(Method::PUT, &at, Some(&to)).await
        }
        None => Ok(()),
    }
}
